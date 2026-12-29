"""Build a small (one-suite) fine-tune dataset keeping the 40-task ID layout.

For task-transfer testing we fine-tune the epoch-44 model on ONE suite only
(10 tasks, k demos per task).  The model's task_embedding has 40 rows in the
order given by the epoch-44 checkpoint, so the small dataset must still map
each task to its ORIGINAL global task id (0..39), otherwise the learned
embedding rows would be misaligned.

Output layout:
    <out>/<suite>_hdf5_224/      (only the chosen suite is present)
To keep the dataloader happy we also create empty placeholder dirs for the
other suites and pass --task_suites=<suite> in the config.
We do NOT modify the original dataset or any training code.
"""
import argparse
import json
from pathlib import Path

SUITES = ("libero_goal", "libero_spatial", "libero_object", "libero_10")
DEFAULT_SRC = Path("/home/weiqi/datasets/roll-jepa/libero_dataset_hdf5_224")


def build(src_root: Path, out_root: Path, suite: str, k: int, seed=None):
    import json
    import random
    import torch
    ck = torch.load("/home/weiqi/Roll-JEPA/checkpoints/roll_jepa_40tasks/checkpoint_epoch_44.pt",
                    map_location="cpu", weights_only=False)
    global_names = list(ck["task_names"])
    global_to_id = {n: i for i, n in enumerate(global_names)}

    suite_dir = src_root / f"{suite}_hdf5_224"
    counts = {}
    selected_names = {}
    for task_dir in sorted(p for p in suite_dir.iterdir() if p.is_dir()):
        if task_dir.name not in global_to_id:
            raise ValueError(f"task {task_dir.name} not in checkpoint task_names")
        data_dir = task_dir / "demo_clean" / "data"
        all_files = sorted(data_dir.glob("*.hdf5"))
        if seed is None:
            files = all_files[:k]
        else:
            rng = random.Random(f"{seed}:{task_dir.name}")
            files = sorted(rng.sample(all_files, min(k, len(all_files))))
        if not files:
            continue
        selected_names[task_dir.name] = [f.name for f in files]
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
    return counts, selected_names


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=Path, default=DEFAULT_SRC)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--suite", choices=SUITES, required=True)
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--seed", type=int, default=None,
                    help="If set, randomly sample k demos per task (deterministic per task); "
                         "if omitted, take the first k files sorted by name")
    args = ap.parse_args()
    counts, selected = build(args.src, args.out, args.suite, args.k, args.seed)
    if args.seed is not None:
        manifest = {
            "suite": args.suite, "k": args.k, "seed": args.seed,
            "source": str(args.src), "tasks": selected,
        }
        (args.out / f"selected_demos_seed{args.seed}.json").write_text(
            json.dumps(manifest, indent=2))
    print(f"suite={args.suite} k={args.k} seed={args.seed}: {len(counts)} tasks, "
          f"{sum(counts.values())} episodes -> {args.out}")


if __name__ == "__main__":
    main()
