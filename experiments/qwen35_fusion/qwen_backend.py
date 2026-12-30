"""Frozen Qwen3.5-2B slow semantic-condition generator."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from .schema import (
    MAX_STEPS,
    ConditionParseError,
    StructuredCondition,
    build_messages,
    parse_condition_output,
)


@dataclass(frozen=True)
class GenerationResult:
    condition: StructuredCondition
    raw_output: str
    latency_ms: float
    prompt_tokens: int
    generated_tokens: int


class QwenSemanticGenerator:
    """Generate strict structured conditions using a local Qwen3.5-2B checkpoint.

    The model is loaded in BF16 by default and is never differentiated through.
    Text-only and image-conditioned calls share the same parser.
    """

    def __init__(
        self,
        model_id: str = "Qwen/Qwen3.5-2B",
        *,
        device: str | None = None,
        dtype: str | None = None,
        max_new_tokens: int = 160,
        max_steps: int = MAX_STEPS,
        local_files_only: bool = False,
        trust_remote_code: bool = False,
    ) -> None:
        try:
            import torch
            from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
        except ImportError as error:  # pragma: no cover - depends on environment
            raise ImportError(
                "Qwen3.5 fusion requires torch and a Transformers release with "
                "Qwen3_5ForConditionalGeneration (tested with 5.24.0)"
            ) from error

        self._torch = torch
        self.model_id = str(model_id)
        self.max_new_tokens = int(max_new_tokens)
        if self.max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive")
        if not 1 <= max_steps <= MAX_STEPS:
            raise ValueError(f"max_steps must be in [1, {MAX_STEPS}]")
        self.max_steps = int(max_steps)
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        if dtype is None or dtype == "auto":
            use_bf16 = self.device.type == "cuda" and torch.cuda.is_bf16_supported()
            self.torch_dtype = torch.bfloat16 if use_bf16 else torch.float32
        else:
            self.torch_dtype = getattr(torch, dtype)
        if not isinstance(self.torch_dtype, torch.dtype):
            raise ValueError(f"Unsupported dtype: {dtype!r}")

        self.processor = AutoProcessor.from_pretrained(
            self.model_id, local_files_only=local_files_only
        )
        model = Qwen3_5ForConditionalGeneration.from_pretrained(
            self.model_id,
            dtype=self.torch_dtype,
            local_files_only=local_files_only,
            trust_remote_code=trust_remote_code,
        )
        self.model = model.to(self.device).eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

    def _apply_chat_template(self, messages: list[dict[str, Any]]) -> Any:
        kwargs = dict(
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
            enable_thinking=False,
        )
        try:
            return self.processor.apply_chat_template(messages, **kwargs)
        except TypeError:
            # Older processor versions do not accept enable_thinking.
            kwargs.pop("enable_thinking")
            return self.processor.apply_chat_template(messages, **kwargs)

    def generate(self, instruction: str, image: Any | None = None) -> GenerationResult:
        """Run one synchronous slow-path inference and parse its JSON condition."""
        torch = self._torch
        messages = build_messages(instruction, image=image, max_steps=self.max_steps)
        inputs = self._apply_chat_template(messages)
        inputs = inputs.to(self.device)
        prompt_tokens = int(inputs["input_ids"].shape[1])
        autocast_enabled = self.device.type == "cuda" and self.torch_dtype in (
            torch.bfloat16, torch.float16,
        )
        started = time.perf_counter()
        with torch.inference_mode():
            with torch.autocast(
                device_type=self.device.type,
                dtype=self.torch_dtype,
                enabled=autocast_enabled,
            ):
                generated = self.model.generate(
                    **inputs,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=False,
                    use_cache=True,
                )
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        latency_ms = (time.perf_counter() - started) * 1000.0
        new_tokens = generated[:, prompt_tokens:]
        raw_output = self.processor.batch_decode(
            new_tokens, skip_special_tokens=True
        )[0].strip()
        try:
            condition = parse_condition_output(
                raw_output, max_steps=self.max_steps, instruction=instruction
            )
        except ConditionParseError as error:
            raise ConditionParseError(
                f"{error} (instruction={instruction!r}, raw_output={raw_output!r})"
            ) from error
        return GenerationResult(
            condition=condition,
            raw_output=raw_output,
            latency_ms=latency_ms,
            prompt_tokens=prompt_tokens,
            generated_tokens=int(new_tokens.shape[1]),
        )

    def generate_condition(self, instruction: str, image: Any | None = None) -> StructuredCondition:
        """Callable-friendly view used by :class:`AsyncSemanticConditioner`."""
        return self.generate(instruction, image=image).condition


__all__ = ["GenerationResult", "QwenSemanticGenerator"]
