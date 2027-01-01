"""Image preprocessing helpers for Roll-JEPA V2.

The RoboTwin data loader yields raw uint8 tensors ``[B, cameras, 3, H, W]``.
The first release uses the official SigLIP processor for correctness: the
downloaded fixed-resolution FixRes checkpoint receives direct resized
``[B, 3, 224, 224]`` tensors, while a NaFlex ``Siglip2Processor`` additionally
returns patchified values, masks and spatial shapes.  A tensor-only fast path
(and aspect-preserving letterboxing) can be added and validated later.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch


def raw_frames_to_numpy(pixel_values: torch.Tensor) -> list[np.ndarray]:
    """Convert ``[B, C=1, 3, H, W]`` uint8 frames to HWC numpy images."""
    if pixel_values.ndim != 5:
        raise ValueError(
            f"Expected raw frames [B, cameras, 3, H, W], got {tuple(pixel_values.shape)}"
        )
    if pixel_values.dtype != torch.uint8:
        raise ValueError(f"Expected uint8 raw frames, got {pixel_values.dtype}")
    batch, cameras, channels, height, width = pixel_values.shape
    if cameras != 1:
        raise ValueError(f"SigLIP2 V2 expects one head camera, got cameras={cameras}")
    if channels != 3:
        raise ValueError("Expected RGB frames")
    images = []
    for index in range(batch):
        image = pixel_values[index, 0].permute(1, 2, 0).cpu().numpy()
        images.append(np.ascontiguousarray(image))
    return images


def prepare_siglip_batch(backbone: Any, pixel_values: torch.Tensor) -> dict[str, torch.Tensor]:
    """Run the official SigLIP processor and move tensors to the model device.

    Fixed-resolution checkpoints return only ``pixel_values``; NaFlex
    checkpoints additionally return ``pixel_attention_mask`` and
    ``spatial_shapes``.  Both are passed through unchanged.
    """
    images = raw_frames_to_numpy(pixel_values)
    preprocessed = backbone.preprocess_images(images)
    if "pixel_values" not in preprocessed:
        raise RuntimeError("SigLIP image processor did not return pixel_values")
    output = {"pixel_values": preprocessed["pixel_values"]}
    for key in ("pixel_attention_mask", "spatial_shapes"):
        if key in preprocessed:
            output[key] = preprocessed[key]
    return output


__all__ = ["prepare_siglip_batch", "raw_frames_to_numpy"]
