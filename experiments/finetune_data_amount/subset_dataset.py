"""Build per-task demonstration subsets of the converted LIBERO dataset.

This keeps the existing dataset untouched: for a subset size K it creates a new
directory tree with K episodes per task (the first K sorted episodes), using
symlinks to the original HDF5 files so disk usage stays tiny.  The output layout
matches what ``dataloader.libero_dataset`` expects:

    <out>/<suite>_hdf5_224/<task>/demo_clean/data/episode_00000.hdf5

and also copies the matching instructions JSON.
"""

import argparse
from pathlib import Path

SUITES = ("libero_goal", "libero_spatial", "libero_object", "libero_10")


def build_subset(src_root: Path, out_root: Path, k: int) -> dict:
    if src_root.resolve() == out_root.resolve():
        raise ValueError("Refusing to write the subset in place")
    counts = {}
    for suite in SUITES:
        suite_dir = src_root / f"{suite}_hdf5_224"
        for task_dir in sorted(p for p in suite_dir.iterdir() if p.is_dir()):
            data_dir = task_dir / "demo_clean" / "data"
            files = sorted(data_dir.glob("*.hdf5"))[:k]
            if not files:
                continue
            dst_data = out_root / suite_dir.name / task_dir.name / "demo_clean" / "data"
            dst_instr = out_root / suite_dir.name / task_dir.name / "demo_clean" / "instructions"
            dst_data.mkdir(parents=True, exist_ok=True)
            dst_instr.mkdir(parents=True, exist_ok=True)
            for f in files:
                link = dst_data / f.name
                if not link.exists():
                    link.symlink_to(f.resolve())
                instr = data_dir.parent / "instructions" / (f.stem + ".json")
                if instr.exists():
                    target = dst_instr / instr.name
                    if not target.exists():
                        target.symlink_to(instr.resolve())
            counts[f"{suite}/{task_dir.name}"] = len(files)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--k", type=int, required=True)
    args = parser.parse_args()
    counts = build_subset(args.src, args.out, args.k)
    print(f"subset k={args.k}: {len(counts)} tasks, {sum(counts.values())} episodes -> {args.out}")


if __name__ == "__main__":
    main()
