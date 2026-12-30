"""Build k-shot views, replay suites and merged labels for the few-shot ablation.

Expected input layout (produced by ``render_libero_suite_subset.py`` and
``render_libero90_fewshot.py``)::

    <rendered_root>/<exact_task_name>/demo_clean/
        data/episode_00000.hdf5
        instructions/episode_00000.json

Example::

    python experiments/qwen35_fusion/build_fewshot_views.py \
      --rendered-90 /home/weiqi/datasets/roll-jepa/libero90_5tasks_rendered/libero_90_hdf5_224 \
      --rendered-40 /home/weiqi/datasets/roll-jepa/libero_40_hdf5_224 \
      --labels-40 experiments/qwen35_fusion/runs/condition_labels.json \
      --labels-90 experiments/qwen35_fusion/runs/libero90_qwen_labels_v2.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.qwen35_fusion.labels import (
    load_condition_labels,
    load_label_entries,
    write_condition_labels,
)


DEFAULT_OUT = PROJECT_ROOT / "experiments/qwen35_fusion/runs/fewshot_ablation"

# Short names used throughout the ablation results.
UNSEEN_TASKS = {
    "ks10_close": "KITCHEN_SCENE10_close_the_top_drawer_of_the_cabinet",
    "ks2_open": "KITCHEN_SCENE2_open_the_top_drawer_of_the_cabinet",
    "ks3_stove": "KITCHEN_SCENE3_turn_on_the_stove",
    "ks5_close": "KITCHEN_SCENE5_close_the_top_drawer_of_the_cabinet",
    "lr6_pudding": "LIVING_ROOM_SCENE6_put_the_chocolate_pudding_to_the_right_of_the_plate",
}
TRAIN_SUITES = ("libero_goal", "libero_spatial", "libero_object", "libero_10")


def _link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    dst.symlink_to(src.resolve())


def _link_demo(src_demo: Path, dst_demo: Path, count: int) -> None:
    for index in range(count):
        for sub, ext in (("data", "hdf5"), ("instructions", "json")):
            name = f"episode_{index:05d}.{ext}"
            _link(src_demo / sub / name, dst_demo / sub / name)


def _base_view_config(template: Path, suite_root: Path) -> Any:
    config = OmegaConf.load(template)
    config.dataset.task_suites = ["libero_90_single"]
    config.dataset.dataset_dirs = {"libero_90_single": str(suite_root.resolve())}
    stats = PROJECT_ROOT / "configs/libero_all_stats_proprio7.json"
    if stats.exists():
        config.dataset.norm_stats_path = str(stats.resolve())
    return config


def build_single_task_views(
    rendered_90: Path, template: Path, out: Path, ks: list[int], tasks: dict[str, str]
) -> None:
    for k in ks:
        for short, task in tasks.items():
            src_demo = rendered_90 / task / "demo_clean"
            if not src_demo.is_dir():
                raise SystemExit(f"Missing rendered task directory: {src_demo}")
            suite_root = out / f"views/k{k}" / short / "libero_90_single"
            dst_demo = suite_root / task / "demo_clean"
            _link_demo(src_demo, dst_demo, k)
            config = _base_view_config(template, suite_root)
            OmegaConf.save(config, out / f"views/k{k}" / short / "config.yaml")


def build_replay_suite(rendered_40: Path, out: Path) -> Path:
    replay = out / "replay_suites/r1"
    count = 0
    for suite in TRAIN_SUITES:
        suite_dir = rendered_40 / f"{suite}_hdf5_224"
        if not suite_dir.is_dir():
            raise SystemExit(f"Missing rendered training suite: {suite_dir}")
        for task_dir in sorted(suite_dir.iterdir()):
            if not task_dir.is_dir():
                continue
            _link_demo(task_dir / "demo_clean", replay / task_dir.name / "demo_clean", 1)
            count += 1
    if count == 0:
        raise SystemExit("No replay tasks found")
    return replay


def build_replay_views(
    out: Path, ks: list[int], tasks: dict[str, str], replay: Path
) -> None:
    for k in ks:
        for short in tasks:
            source = out / f"views/k{k}" / short / "config.yaml"
            config = OmegaConf.load(source)
            config.dataset.task_suites = ["libero_90_single", "replay_40"]
            config.dataset.dataset_dirs = {
                "libero_90_single": str(
                    (out / f"views/k{k}" / short / "libero_90_single").resolve()
                ),
                "replay_40": str(replay.resolve()),
            }
            config.training.batch_size = 16
            config.training.epochs = 3
            config.training.warmup_steps = 0
            config.system.num_workers = 2
            destination = out / f"views/replay_k{k}" / short / "config.yaml"
            destination.parent.mkdir(parents=True, exist_ok=True)
            OmegaConf.save(config, destination)


def merge_labels(labels_40: Path, labels_90: Path, out: Path) -> Path:
    conditions = {
        **load_condition_labels(labels_40),
        **load_condition_labels(labels_90),
    }
    entries = {
        **load_label_entries(labels_40),
        **load_label_entries(labels_90),
    }
    instructions = {
        name: entry.get("instruction", name) for name, entry in entries.items()
    }
    raw_outputs = {
        name: entry.get("raw_output", "") for name, entry in entries.items()
    }
    latencies = {
        name: float(entry.get("latency_ms", 0.0)) for name, entry in entries.items()
    }
    return write_condition_labels(
        out / "labels_40plus90_v2.json",
        conditions,
        instructions=instructions,
        raw_outputs=raw_outputs,
        latencies_ms=latencies,
        generator={"merged": "40 training task labels + 90 LIBERO-90 v2 labels"},
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rendered-90", required=True, type=Path)
    parser.add_argument("--rendered-40", required=True, type=Path)
    parser.add_argument("--labels-40", required=True, type=Path)
    parser.add_argument("--labels-90", required=True, type=Path)
    parser.add_argument(
        "--template",
        type=Path,
        default=PROJECT_ROOT / "experiments/qwen35_fusion/roll_jepa_epoch45.yaml",
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--ks", nargs="+", type=int, default=[1, 3, 5])
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    build_single_task_views(args.rendered_90, args.template, args.out, args.ks, UNSEEN_TASKS)
    replay = build_replay_suite(args.rendered_40, args.out)
    build_replay_views(args.out, args.ks, UNSEEN_TASKS, replay)
    labels = merge_labels(args.labels_40, args.labels_90, args.out)
    print(f"views: k={args.ks} x {len(UNSEEN_TASKS)} tasks")
    print(f"replay: {replay}")
    print(f"labels: {labels}")


if __name__ == "__main__":
    main()
