"""Render V2.1 language attention maps for the first validation sample."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
CONDITIONS = (
    ("correct", "Correct (press switch)"),
    ("empty", "Empty language"),
    ("shuffled_object", "Shuffled object (press bell)"),
    ("counterfactual_skill", "Counterfactual skill (pick switch)"),
)
ROLES = (("source", "Source"), ("target", "Target"), ("task", "Task"))


def _font(size: int, bold: bool = False):
    try:
        return ImageFont.truetype(FONT_BOLD if bold else FONT, size)
    except OSError:
        return ImageFont.load_default()


def _colormap(value: float):
    # blue -> cyan -> yellow -> red
    stops = [
        (0.0, (24, 40, 160)),
        (0.35, (0, 190, 220)),
        (0.7, (250, 225, 60)),
        (1.0, (220, 40, 30)),
    ]
    value = max(0.0, min(1.0, float(value)))
    for index in range(len(stops) - 1):
        left, right = stops[index], stops[index + 1]
        if left[0] <= value <= right[0]:
            alpha = (value - left[0]) / max(1e-9, right[0] - left[0])
            return tuple(
                int(left[1][channel] * (1 - alpha) + right[1][channel] * alpha)
                for channel in range(3)
            )
    return stops[-1][1]


def _overlay(image: np.ndarray, attention: np.ndarray, grid: int) -> Image.Image:
    heat = attention.reshape(grid, grid)
    lo, hi = float(heat.min()), float(heat.max())
    heat = (heat - lo) / max(1e-9, hi - lo)
    heat = np.sqrt(heat)
    heat_image = Image.fromarray((heat * 255).astype(np.uint8)).resize(
        image.shape[1::-1], Image.Resampling.BICUBIC
    )
    heat_np = np.asarray(heat_image, dtype=np.float32) / 255.0
    base = image.astype(np.float32)
    out = base.copy()
    for y in range(heat_np.shape[0]):
        for x in range(heat_np.shape[1]):
            color = _colormap(heat_np[y, x])
            alpha = 0.15 + 0.55 * heat_np[y, x]
            out[y, x] = base[y, x] * (1 - alpha) + np.array(color, dtype=np.float32) * alpha
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--attention_dir",
        default="experiments/robotwin_v2/results/mini_ablations/v21/attention_maps",
    )
    parser.add_argument("--variant", default="full_v2")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    variant_dir = Path(args.attention_dir) / args.variant
    rgb_path = variant_dir / "sample0_rgb.npy"
    if not rgb_path.exists():
        raise FileNotFoundError(rgb_path)
    rgb = np.load(rgb_path)
    if rgb.ndim == 3 and rgb.shape[0] == 3:
        rgb = np.transpose(rgb, (1, 2, 0))
    rgb = rgb.astype(np.uint8)
    size = 224
    rgb_image = Image.fromarray(rgb).resize((size, size), Image.Resampling.BILINEAR)
    rgb_np = np.asarray(rgb_image)

    cell = 224
    margin_left, margin_top = 270, 100
    gap = 18
    title_font = _font(24, bold=True)
    label_font = _font(15)
    small_font = _font(13)
    width = margin_left + 3 * (cell + gap) + 30
    height = margin_top + len(CONDITIONS) * (cell + 36) + 40
    canvas = Image.new("RGB", (width, height), (250, 250, 248))
    draw = ImageDraw.Draw(canvas)
    draw.text((margin_left, 18), f"V2.1 language attention maps — {args.variant}", font=title_font, fill=(35, 35, 35))
    draw.text(
        (margin_left, 50),
        "Validation sample 0; attention over 14×14 patches; object-level labels unavailable.",
        font=small_font,
        fill=(90, 90, 90),
    )
    for col, (_, name) in enumerate(ROLES):
        x = margin_left + col * (cell + gap)
        draw.text((x, margin_top - 32), name, font=label_font, fill=(35, 35, 35))
    for row, (condition, display) in enumerate(CONDITIONS):
        y = margin_top + row * (cell + 36)
        draw.text((10, y + cell // 2 - 14), display, font=label_font, fill=(35, 35, 35))
        path = variant_dir / f"sample0_{condition}.npz"
        if not path.exists():
            draw.text((margin_left, y + cell // 2), "missing attention map", font=small_font, fill=(160, 40, 40))
            continue
        data = np.load(path)
        for col, (role, _) in enumerate(ROLES):
            x = margin_left + col * (cell + gap)
            if role not in data:
                continue
            attention = np.asarray(data[role][0], dtype=np.float64)
            grid = int(round(np.sqrt(attention.size)))
            overlay = _overlay(rgb_np, attention, grid).resize((cell, cell), Image.Resampling.BILINEAR)
            canvas.paste(overlay, (x, y))
            draw.rectangle([x, y, x + cell, y + cell], outline=(220, 220, 220), width=1)
    output = Path(args.output) if args.output else variant_dir / "attention_grid.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
