"""Render the first few demonstrations of one LIBERO suite to wrist JPEG-HDF5.

This is the subset-rendering helper used for action-native multi-task training.
It reuses the exact pre-action wrist-camera renderer from the unseen-fewshot
experiment, so the resulting HDF5 files match the LIBERO-90 adaptation data.
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.unseen_fewshot.render_libero90_fewshot import render_episode  # noqa: E402


def render_task(suite: str, raw_path: str, demos: int, out_root: str) -> tuple[str, int, int]:
    import cv2
    import h5py
    from render_support.libero_env_adapolicy import create_libero_env, get_task_suite

    cv2.setNumThreads(1)
    raw_file = Path(raw_path)
    task_name = raw_file.stem.removesuffix("_demo")
    benchmark = get_task_suite(suite)
    task = next(
        benchmark.get_task(i)
        for i in range(benchmark.n_tasks)
        if benchmark.get_task(i).name == task_name
    )
    directory = Path(out_root) / f"{suite}_hdf5_224" / task_name / "demo_clean"
    for subdir in ("data", "instructions"):
        (directory / subdir).mkdir(parents=True, exist_ok=True)
    env, instruction = create_libero_env(task, resolution=224)
    rendered = 0
    frames = 0
    try:
        env.seed(0)
        env.reset()
        with h5py.File(raw_file, "r") as source:
            keys = sorted(source["data"], key=lambda key: int(key.split("_")[-1]))
            if len(keys) < demos:
                raise ValueError(f"{raw_file} has only {len(keys)} demos, need {demos}")
            for index in range(demos):
                key = keys[index]
                stem = f"episode_{index:05d}"
                output = directory / "data" / (stem + ".hdf5")
                count, success = render_episode(env, source["data"][key], output, index)
                label = directory / "instructions" / (stem + ".json")
                label.write_text(
                    json.dumps({"seen": [instruction]}, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                rendered += 1
                frames += count
                print(
                    f"done {suite} {task_name} {key} {count} "
                    f"last_state_success={success}",
                    flush=True,
                )
    finally:
        env.close()
    return task_name, rendered, frames


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", required=True,
                        choices=["libero_goal", "libero_spatial", "libero_object",
                                 "libero_10", "libero_90"])
    parser.add_argument("--raw_dir", type=Path, required=True,
                        help="directory with <task>_demo.hdf5 files")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--demos", type=int, default=3)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--max_tasks", type=int, default=0)
    args = parser.parse_args()
    if args.demos < 1:
        raise SystemExit("--demos must be positive")
    paths = sorted(args.raw_dir.glob("*_demo.hdf5"))
    if args.max_tasks > 0:
        paths = paths[: args.max_tasks]
    if not paths:
        raise SystemExit(f"No *_demo.hdf5 under {args.raw_dir}")
    args.out.mkdir(parents=True, exist_ok=True)
    failures = []
    totals = [0, 0]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(
                render_task, args.suite, str(path), args.demos, str(args.out)
            ): path
            for path in paths
        }
        for future in as_completed(futures):
            try:
                _, rendered, frames = future.result()
                totals[0] += rendered
                totals[1] += frames
            except Exception as error:  # noqa: BLE001 - report all failed jobs
                print("ERROR", futures[future].name, repr(error), flush=True)
                failures.append(futures[future].name)
    print(
        f"rendered {len(paths) - len(failures)}/{len(paths)} tasks, "
        f"{totals[0]} demos, {totals[1]} frames -> {args.out}; failed={failures}",
        flush=True,
    )
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run rendering with assertions enabled")
    main()
