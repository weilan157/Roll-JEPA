"""Experiment 3b: which parameters did adapter-only finetuning change?

Compare the frozen base checkpoint with the only_adapter checkpoint and report
per-module parameter delta norms / relative changes, plus the adapter's
weight matrices.
"""
import argparse, json
from pathlib import Path
import torch

def param_delta(base, adapter):
    out = {"modules": {}, "total": {}}
    groups = ["online_encoder.backbone", "online_encoder.adapter",
              "task_embedding", "task_projection", "action_mlp",
              "action_output_norm", "action_output", "future_feature_mlp",
              "future_feature_output_norm", "future_feature_output",
              "future_action_projection"]
    sd_b = base["model_state_dict"]; sd_a = adapter["model_state_dict"]
    per = {g: {"l2": 0.0, "base_l2": 0.0, "n": 0} for g in groups}
    for k in sd_b:
        g = next((g for g in groups if k == g or k.startswith(g + ".")), None)
        if g is None:
            continue
        db = sd_b[k].float() - sd_a[k].float()
        per[g]["l2"] += float(db.pow(2).sum())
        per[g]["base_l2"] += float(sd_b[k].float().pow(2).sum())
        per[g]["n"] += sd_b[k].numel()
    for g, v in per.items():
        out["modules"][g] = {
            "delta_l2": v["l2"] ** 0.5,
            "base_l2": v["base_l2"] ** 0.5,
            "relative": (v["l2"] ** 0.5) / max(v["base_l2"] ** 0.5, 1e-12),
            "numel": v["n"],
        }
    out["total"] = {
        "delta_l2": sum(v["delta_l2"] ** 2 for v in out["modules"].values()) ** 0.5,
        "base_l2": sum(v["base_l2"] ** 2 for v in out["modules"].values()) ** 0.5,
    }
    return out

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    b = torch.load(a.base, map_location="cpu", weights_only=False)
    d = torch.load(a.adapter, map_location="cpu", weights_only=False)
    res = param_delta(b, d)
    Path(a.out).write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
