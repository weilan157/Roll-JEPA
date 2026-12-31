"""Build k-shot single-task views for the six complex tasks.

Creates symlinked views and per-view YAML configs from either the rendered
wrist-only suite or the converted multi-view/reward suite.  Used by the
few-shot adaptation runs for the baseline and the new architectures.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from omegaconf import OmegaConf

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.qwen35_fusion.arch.tasks import (  # noqa: E402
    COMPLEX_TASKS,
    RUNS_ROOT,
)

DEFAULT_TEMPLATE = PROJECT_ROOT / "experiments/qwen35_fusion/roll_jepa_epoch45.yaml"


def _link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    dst.symlink_to(src.resolve())


def build_views(
    source_root: Path,
    out_root: Path,
    *,
    suite_name: str = "libero_90_complex_single",
    camera_names: tuple[str, ...] = ("robot0_eye_in_hand",),
    ks: tuple[int, ...] = (1, 3, 5),
    tasks: dict[str, str] | None = None,
    template: Path = DEFAULT_TEMPLATE,
) -> None:
    tasks = tasks or COMPLEX_TASKS
    for k in ks:
        for short, task in tasks.items():
            src_demo = source_root / task / "demo_clean"
            if not src_demo.is_dir():
                raise SystemExit(f"Missing source task directory: {src_demo}")
            suite_root = out_root / f"k{k}" / short / suite_name
            dst_demo = suite_root / task / "demo_clean"
            for index in range(k):
                for sub, ext in (("data", "hdf5"), ("instructions", "json")):
                    name = f"episode_{index:05d}.{ext}"
                    src = src_demo / sub / name
                    if not src.exists():
                        if sub == "instructions":
                            continue
                        raise SystemExit(f"Missing demo file: {src}")
                    _link(src, dst_demo / sub / name)
            config = OmegaConf.load(template)
            config.dataset.task_suites = [suite_name]
            config.dataset.dataset_dirs = {suite_name: str(suite_root.resolve())}
            config.dataset.camera_names = list(camera_names)
            stats = PROJECT_ROOT / "configs/libero_all_stats_proprio7.json"
            if stats.exists():
                config.dataset.norm_stats_path = str(stats.resolve())
            OmegaConf.save(config, out_root / f"k{k}" / short / "config.yaml")
    print(f"wrote {len(ks) * len(tasks)} views under {out_root}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--out-root", type=Path, default=RUNS_ROOT / "views")
    parser.add_argument("--suite-name", default="libero_90_complex_single")
    parser.add_argument("--camera-names", nargs="+", default=["robot0_eye_in_hand"])
    parser.add_argument("--ks", nargs="+", type=int, default=[1, 3, 5])
    args = parser.parse_args()
    build_views(
        args.source_root,
        args.out_root,
        suite_name=args.suite_name,
        camera_names=tuple(args.camera_names),
        ks=tuple(args.ks),
    )


if __name__ == "__main__":
    main()
