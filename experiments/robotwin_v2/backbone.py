"""SigLIP 2 dual-tower wrapper for Roll-JEPA V2.

SigLIP 2's NaFlex vision model consumes **patchified** pixels
``[B, max_num_patches, patch_size * patch_size * 3]`` plus
``pixel_attention_mask`` and ``spatial_shapes``.  The official image processor
produces exactly these tensors; callers can also build them directly in a
faster custom preprocessor.  The text tower returns per-token hidden states and
a pooled sentence representation used for role phrases.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import torch
from torch import nn

try:  # pragma: no cover - import guard only
    from transformers import AutoConfig, AutoProcessor, SiglipModel, Siglip2Model
except ImportError:  # pragma: no cover
    AutoConfig = AutoProcessor = SiglipModel = Siglip2Model = None  # type: ignore[assignment]


@dataclass
class VisionFeatures:
    patch_tokens: torch.Tensor
    pooled: torch.Tensor
    mask: torch.Tensor | None


@dataclass
class TextFeatures:
    token_states: torch.Tensor
    pooled: torch.Tensor
    attention_mask: torch.Tensor | None


class SigLIP2Backbone(nn.Module):
    """Thin trainable wrapper around a SigLIP 2 dual encoder."""

    def __init__(self, model: nn.Module, processor: Any = None) -> None:
        super().__init__()
        self.model = model
        self.processor = processor
        vision_config = model.config.vision_config
        text_config = model.config.text_config
        self.vision_dim = int(vision_config.hidden_size)
        self.text_dim = int(text_config.hidden_size)
        self.patch_size = int(getattr(vision_config, "patch_size", 16))
        self.max_num_patches = int(getattr(vision_config, "num_patches", 256))
        # The FixRes text head is a same-width linear projection; apply it to EOS
        # hidden states when present (matches the contrastive text embedding).
        head = getattr(model.text_model, "head", None)
        self._text_head = (
            head
            if isinstance(head, nn.Linear)
            and head.in_features == self.text_dim
            and head.out_features == self.text_dim
            else None
        )
        # SigLIP 2 ships both fixed-resolution models (transformers' SiglipModel,
        # config.model_type == "siglip") and NaFlex models (Siglip2Model,
        # config.model_type == "siglip2").  They use different vision inputs.
        self.architecture = str(getattr(model.config, "model_type", "siglip2"))
        self.is_naflex = self.architecture == "siglip2" or model.__class__.__name__.startswith(
            "Siglip2"
        )
        self.tokenizer = getattr(processor, "tokenizer", None)

    @classmethod
    def from_pretrained(
        cls,
        model_path: str | Path,
        *,
        device: str | torch.device = "cpu",
        dtype: torch.dtype | None = None,
        local_files_only: bool = True,
    ) -> "SigLIP2Backbone":
        if SiglipModel is None or AutoConfig is None:  # pragma: no cover
            raise ImportError("transformers with SigLIP support is required")
        path = str(model_path)
        kwargs: dict[str, Any] = {"local_files_only": local_files_only}
        config = AutoConfig.from_pretrained(path, **kwargs)
        model_class = Siglip2Model if str(getattr(config, "model_type", "")) == "siglip2" else SiglipModel
        if model_class is None:  # pragma: no cover
            raise ImportError(f"transformers does not provide the {config.model_type} model class")
        if dtype is not None:
            try:
                model = model_class.from_pretrained(path, dtype=dtype, **kwargs)
            except TypeError:  # pragma: no cover - older transformers keyword
                model = model_class.from_pretrained(path, torch_dtype=dtype, **kwargs)
        else:
            model = model_class.from_pretrained(path, **kwargs)
        processor = None
        if AutoProcessor is not None:
            try:
                processor = AutoProcessor.from_pretrained(path, local_files_only=local_files_only)
            except Exception:  # pragma: no cover - tokenizer can still work alone
                processor = None
        backbone = cls(model, processor)
        return backbone.to(device=device)

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    def encode_vision(
        self,
        pixel_values: torch.Tensor,
        pixel_attention_mask: torch.Tensor | None = None,
        spatial_shapes: torch.Tensor | None = None,
    ) -> VisionFeatures:
        if not self.is_naflex:
            # Fixed-resolution SigLIP (including google/siglip2-base-patch16-224):
            # ordinary normalized images [B, 3, H, W].
            if pixel_values.ndim != 4 or pixel_values.shape[1] != 3:
                raise ValueError(
                    "Fixed-resolution SigLIP expects pixel_values [B, 3, H, W], got "
                    f"{tuple(pixel_values.shape)}"
                )
            output = self.model.vision_model(pixel_values=pixel_values)
            mask = pixel_attention_mask.bool() if pixel_attention_mask is not None else None
            return VisionFeatures(
                patch_tokens=output.last_hidden_state,
                pooled=output.pooler_output,
                mask=mask,
            )
        if pixel_values.ndim != 3:
            raise ValueError(
                "pixel_values must be patchified [B, num_patches, patch_dim], got "
                f"{tuple(pixel_values.shape)}"
            )
        batch, num_patches, _ = pixel_values.shape
        if pixel_attention_mask is None:
            pixel_attention_mask = torch.ones(
                batch, num_patches, dtype=torch.long, device=pixel_values.device
            )
        if spatial_shapes is None:
            side = int(round(num_patches**0.5))
            if side * side != num_patches:
                raise ValueError(
                    "spatial_shapes is required when num_patches is not a square"
                )
            spatial_shapes = torch.tensor(
                [[side, side]] * batch, dtype=torch.long, device=pixel_values.device
            )
        output = self.model.vision_model(
            pixel_values=pixel_values,
            pixel_attention_mask=pixel_attention_mask,
            spatial_shapes=spatial_shapes,
        )
        mask = pixel_attention_mask.bool() if pixel_attention_mask is not None else None
        return VisionFeatures(
            patch_tokens=output.last_hidden_state,
            pooled=output.pooler_output,
            mask=mask,
        )

    def encode_text(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> TextFeatures:
        if input_ids.ndim != 2:
            raise ValueError(f"input_ids must be [B, L], got {tuple(input_ids.shape)}")
        output = self.model.text_model(
            input_ids=input_ids, attention_mask=attention_mask
        )
        hidden = output.last_hidden_state
        # SigLIP's built-in pooler takes the last padded position, which is a
        # pad token for short role phrases.  Pool the EOS token (last valid
        # position according to attention_mask) explicitly.
        if attention_mask is None:
            pooled = hidden[:, -1]
        else:
            lengths = attention_mask.long().sum(dim=-1).clamp_min(1)
            positions = lengths - 1
            pooled = hidden[
                torch.arange(hidden.shape[0], device=hidden.device), positions
            ]
        if self._text_head is not None:
            pooled = self._text_head(pooled)
        return TextFeatures(
            token_states=hidden,
            pooled=pooled,
            attention_mask=attention_mask,
        )

    def encode_text_phrases(
        self,
        texts: Sequence[str],
        *,
        max_length: int = 64,
    ) -> TextFeatures:
        if self.tokenizer is None:
            raise ValueError("A tokenizer/processor is required to encode raw phrases")
        encoded = self.tokenizer(
            list(texts),
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
            return_attention_mask=True,
        )
        input_ids = encoded["input_ids"].to(self.device)
        attention_mask = encoded["attention_mask"].to(self.device)
        return self.encode_text(input_ids, attention_mask)

    @torch.no_grad()
    def preprocess_images(self, images: Any) -> dict[str, torch.Tensor]:
        """Run the official SigLIP 2 image processor on PIL/numpy/tensor images.

        Returns tensors moved to the backbone device.  For training throughput,
        replace this with a tensor-only preprocessor that reproduces the same
        resize/patchify/normalize behavior.
        """
        if self.processor is None:
            raise ValueError("A Siglip2Processor is required to preprocess raw images")
        batch = self.processor(images=images, return_tensors="pt")
        return {key: value.to(self.device) for key, value in batch.items()}

    # ------------------------------------------------------------------
    # Freezing / progressive unfreezing helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _set_requires_grad(module: nn.Module, value: bool) -> None:
        for parameter in module.parameters():
            parameter.requires_grad = value

    @staticmethod
    def _unfreeze_last(tower: nn.Module, count: int) -> None:
        cls = SigLIP2Backbone
        cls._set_requires_grad(tower, False)
        if count <= 0:
            return
        encoder = getattr(tower, "encoder", None)
        layers = getattr(encoder, "layers", None) if encoder is not None else None
        if layers is None:
            # Unknown tower layout: unfreeze everything rather than silently
            # training nothing.
            cls._set_requires_grad(tower, True)
            return
        for layer in list(layers)[-min(count, len(layers)):]:
            cls._set_requires_grad(layer, True)
        for name in ("post_layernorm", "final_layer_norm", "head"):
            module = getattr(tower, name, None)
            if module is not None:
                cls._set_requires_grad(module, True)

    def set_vision_frozen(self, frozen: bool = True) -> None:
        self._set_requires_grad(self.model.vision_model, not frozen)

    def set_text_frozen(self, frozen: bool = True) -> None:
        self._set_requires_grad(self.model.text_model, not frozen)

    def unfreeze_vision_last_n(self, count: int) -> None:
        self._unfreeze_last(self.model.vision_model, int(count))
        # V2 consumes patch tokens, not the pooled MAP head; keep the unused
        # vision head frozen in the partial-unfreeze stage.
        head = getattr(self.model.vision_model, "head", None)
        if head is not None:
            self._set_requires_grad(head, False)

    def unfreeze_text_last_n(self, count: int) -> None:
        self._unfreeze_last(self.model.text_model, int(count))

    def set_vision_trainable(self, trainable: bool = True) -> None:
        self.set_vision_frozen(not trainable)

    def set_text_trainable(self, trainable: bool = True) -> None:
        self.set_text_frozen(not trainable)

    def parameter_summary(self) -> dict[str, int]:
        return {
            "vision_total": int(sum(p.numel() for p in self.model.vision_model.parameters())),
            "text_total": int(sum(p.numel() for p in self.model.text_model.parameters())),
            "vision_trainable": int(
                sum(p.numel() for p in self.model.vision_model.parameters() if p.requires_grad)
            ),
            "text_trainable": int(
                sum(p.numel() for p in self.model.text_model.parameters() if p.requires_grad)
            ),
        }


__all__ = ["SigLIP2Backbone", "TextFeatures", "VisionFeatures"]
