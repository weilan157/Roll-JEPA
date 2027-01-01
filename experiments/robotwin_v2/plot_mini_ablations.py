"""Render compact PNG charts for the V2 mini-benchmark ablation suite."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

FONT_REGULAR = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
PALETTE = ("#1f4e79", "#e07b39", "#2e8b57", "#c0392b", "#7d3c98")
SHORT = {
    "full_v2": "Full V2",
    "no_jepa": "w/o JEPA",
    "no_next_action": "w/o next-action",
    "no_language": "w/o language/plan",
    "frozen_backbones": "Frozen towers",
    "no_plan": "w/o plan",
}
BG = (250, 250, 248)
AXIS = (50, 50, 50)
GRID = (224, 224, 220)


def _font(size: int, bold: bool = False):
    try:
        return ImageFont.truetype(FONT_BOLD if bold else FONT_REGULAR, size)
    except OSError:
        return ImageFont.load_default()


def _nice_ticks(lo: float, hi: float, count: int = 5) -> list[float]:
    if hi <= lo:
        hi = lo + 1.0
    span = hi - lo
    raw = span / max(1, count - 1)
    magnitude = 10 ** math.floor(math.log10(raw))
    step = magnitude
    for candidate in (1, 2, 2.5, 5, 10):
        if raw <= candidate * magnitude:
            step = candidate * magnitude
            break
    start = math.floor(lo / step) * step
    ticks = []
    value = start
    while value <= hi + step * 0.5:
        if value >= lo - step * 0.5:
            ticks.append(value)
        value += step
    if ticks[-1] < hi:
        ticks.append(ticks[-1] + step)
    return ticks


def _draw_text_center(draw, xy, text, font, fill=AXIS):
    box = draw.textbbox((0, 0), text, font=font)
    x = xy[0] - (box[2] - box[0]) / 2
    y = xy[1] - (box[3] - box[1]) / 2
    draw.text((x, y), text, font=font, fill=fill)


def _wrap(draw, text: str, font, max_width: int) -> list[str]:
    words = text.split()
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if current and draw.textlength(candidate, font=font) > max_width:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    return lines


def draw_val_curves(records: list[dict[str, Any]], output: Path) -> None:
    width, height = 1200, 700
    left, right, top, bottom = 100, 50, 100, 95
    image = Image.new("RGB", (width, height), BG)
    draw = ImageDraw.Draw(image)
    title_font = _font(26, bold=True)
    label_font = _font(16)
    small_font = _font(13)
    tick_font = _font(13)
    draw.text((left, 28), "Validation action L1 across progressive-unfreezing stages", font=title_font, fill=AXIS)
    draw.text(
        (left, 63),
        "Held-out task: turn_switch (48 episodes, 3,280 frames); lower is better. One epoch per stage.",
        font=small_font,
        fill=(90, 90, 90),
    )
    series: list[tuple[str, list[tuple[int, float]]]] = []
    max_epoch = 0
    min_value, max_value = float("inf"), float("-inf")
    for record in records:
        points = [
            (int(entry["epoch"]), float(entry["val_action_normalized_weighted_l1"]))
            for entry in record.get("history", [])
            if entry.get("epoch") is not None
            and entry.get("val_action_normalized_weighted_l1") is not None
        ]
        if not points:
            continue
        points.sort()
        series.append((SHORT.get(record["variant"], record["variant"]), points))
        max_epoch = max(max_epoch, max(point[0] for point in points))
        min_value = min(min_value, min(point[1] for point in points))
        max_value = max(max_value, max(point[1] for point in points))
    if not series:
        draw.text((left, height // 2), "No validation curves available", font=label_font, fill=AXIS)
        image.save(output)
        return
    ticks = _nice_ticks(min(0.0, min_value * 0.9), max_value * 1.1)
    y_min, y_max = ticks[0], ticks[-1]
    plot_left, plot_right = left, width - right
    plot_top, plot_bottom = top, height - bottom

    def px(epoch: int) -> float:
        return plot_left + (epoch - 1) / max(1, max_epoch - 1) * (plot_right - plot_left)

    def py(value: float) -> float:
        return plot_bottom - (value - y_min) / max(1e-9, y_max - y_min) * (plot_bottom - plot_top)

    for tick in ticks:
        y = py(tick)
        draw.line([(plot_left, y), (plot_right, y)], fill=GRID, width=1)
        draw.text((plot_left - 12, y), f"{tick:.3f}", font=tick_font, fill=AXIS, anchor="rm")
    for epoch in range(1, max_epoch + 1):
        x = px(epoch)
        draw.line([(x, plot_top), (x, plot_bottom)], fill=GRID, width=1)
        _draw_text_center(draw, (x, plot_bottom + 24), f"Epoch {epoch}", tick_font)
    draw.line([(plot_left, plot_top), (plot_left, plot_bottom)], fill=AXIS, width=2)
    draw.line([(plot_left, plot_bottom), (plot_right, plot_bottom)], fill=AXIS, width=2)
    draw.text((22, (plot_top + plot_bottom) / 2), "val action L1", font=label_font, fill=AXIS, anchor="lm")
    legend_x, legend_y = plot_right - 330, plot_top + 10
    for index, (label, points) in enumerate(series):
        color = PALETTE[index % len(PALETTE)]
        coords = [(px(epoch), py(value)) for epoch, value in points]
        if len(coords) > 1:
            draw.line(coords, fill=color, width=4, joint="curve")
        for point_index, (x, y) in enumerate(coords):
            draw.ellipse([x - 6, y - 6, x + 6, y + 6], fill=color, outline=(255, 255, 255), width=2)
            draw.text((x + 9, y - 16), f"{points[point_index][1]:.3f}", font=small_font, fill=color)
        ly = legend_y + index * 28
        draw.line([(legend_x, ly + 9), (legend_x + 28, ly + 9)], fill=color, width=4)
        draw.text((legend_x + 38, ly), label, font=tick_font, fill=AXIS)
    image.save(output)


def draw_ablation_bars(records: list[dict[str, Any]], output: Path) -> None:
    width, height = 1240, 720
    left, right, top, bottom = 100, 45, 105, 135
    image = Image.new("RGB", (width, height), BG)
    draw = ImageDraw.Draw(image)
    title_font = _font(26, bold=True)
    label_font = _font(16)
    small_font = _font(13)
    tick_font = _font(13)
    draw.text((left, 28), "Ablation comparison: held-out validation and blind action L1", font=title_font, fill=AXIS)
    draw.text(
        (left, 63),
        "Offline demonstration metrics on best validation checkpoints; lower is better. Not closed-loop success.",
        font=small_font,
        fill=(90, 90, 90),
    )
    rows = []
    for record in records:
        val = (record.get("val") or {}).get("action_normalized_weighted_l1")
        blind = (record.get("blind") or {}).get("action_normalized_weighted_l1")
        if val is None and blind is None:
            continue
        rows.append((SHORT.get(record["variant"], record["variant"]), val, blind))
    if not rows:
        draw.text((left, height // 2), "No ablation metrics available", font=label_font, fill=AXIS)
        image.save(output)
        return
    all_values = [value for _, val, blind in rows for value in (val, blind) if value is not None]
    ticks = _nice_ticks(0.0, max(all_values) * 1.15)
    y_max = ticks[-1]
    plot_left, plot_right = left, width - right
    plot_top, plot_bottom = top, height - bottom

    def py(value: float) -> float:
        return plot_bottom - value / max(1e-9, y_max) * (plot_bottom - plot_top)

    for tick in ticks:
        y = py(tick)
        draw.line([(plot_left, y), (plot_right, y)], fill=GRID, width=1)
        draw.text((plot_left - 12, y), f"{tick:.3f}", font=tick_font, fill=AXIS, anchor="rm")
    draw.line([(plot_left, plot_top), (plot_left, plot_bottom)], fill=AXIS, width=2)
    draw.line([(plot_left, plot_bottom), (plot_right, plot_bottom)], fill=AXIS, width=2)
    draw.text((22, (plot_top + plot_bottom) / 2), "action L1", font=label_font, fill=AXIS, anchor="lm")
    group_width = (plot_right - plot_left) / len(rows)
    bar_width = min(64, group_width * 0.28)
    for group_index, (label, val, blind) in enumerate(rows):
        center = plot_left + (group_index + 0.5) * group_width
        for offset, value, color in (
            (-bar_width * 0.6, val, PALETTE[0]),
            (bar_width * 0.6, blind, PALETTE[1]),
        ):
            if value is None:
                continue
            x0 = center + offset - bar_width / 2
            x1 = center + offset + bar_width / 2
            y0 = py(value)
            draw.rectangle([x0, y0, x1, plot_bottom], fill=color)
            draw.text((center + offset, y0 - 10), f"{value:.3f}", font=small_font, fill=AXIS, anchor="mb")
        lines = _wrap(draw, label, tick_font, int(group_width * 0.92))
        for line_index, line in enumerate(lines[:3]):
            _draw_text_center(draw, (center, plot_bottom + 26 + line_index * 17), line, tick_font)
        if group_index:
            x = plot_left + group_index * group_width
            draw.line([(x, plot_top), (x, plot_bottom)], fill=GRID, width=1)
    legend_x = plot_right - 250
    legend_y = plot_top + 12
    for index, (label, color) in enumerate((("Validation (turn_switch)", PALETTE[0]), ("Blind 3-task", PALETTE[1]))):
        y = legend_y + index * 26
        draw.rectangle([legend_x, y, legend_x + 18, y + 18], fill=color)
        draw.text((legend_x + 28, y - 1), label, font=tick_font, fill=AXIS)
    image.save(output)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", default="experiments/robotwin_v2/results/mini_ablations/suite.json")
    parser.add_argument("--output_dir", default="experiments/robotwin_v2/results/mini_ablations")
    args = parser.parse_args()
    suite_path = Path(args.suite)
    payload = json.loads(suite_path.read_text(encoding="utf-8"))
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    records = payload["variants"]
    draw_val_curves(records, output_dir / "val_curves.png")
    draw_ablation_bars(records, output_dir / "ablation_bars.png")
    print(f"Wrote {output_dir / 'val_curves.png'} and {output_dir / 'ablation_bars.png'}")


if __name__ == "__main__":
    main()
