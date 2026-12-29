"""Compare ResNet-18 backbone parameters / BN buffers between checkpoints.

Used to verify that ``--train_mode heads`` really freezes the vision backbone
(weights AND BatchNorm running statistics) relative to the base checkpoint.
"""
import argparse
import json
from pathlib import Path

import torch


def compare(base_path, other_paths):
    base = torch.load(base_path, map_location="cpu", weights_only=False)["model_state_dict"]
    result = {"base": str(base_path), "checkpoints": {}}
    for other in other_paths:
        sd = torch.load(other, map_location="cpu", weights_only=False)["model_state_dict"]
        entry = {}
        for kind, pred in (
            ("params", lambda k: k.startswith("online_encoder.backbone")
             and "running_" not in k and "num_batches_tracked" not in k),
            ("buffers", lambda k: k.startswith("online_encoder.backbone")
             and ("running_" in k or "num_batches_tracked" in k)),
        ):
            keys = [k for k in base if pred(k)]
            changed = [k for k in keys if not torch.equal(sd[k].float(), base[k].float())]
            entry[kind] = {"total": len(keys), "changed": len(changed),
                           "changed_keys": changed[:10]}
        result["checkpoints"][str(other)] = entry
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--checkpoints", nargs="+", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    res = compare(args.base, args.checkpoints)
    text = json.dumps(res, indent=2)
    print(text)
    if args.out:
        Path(args.out).write_text(text)


if __name__ == "__main__":
    main()
