import json, glob
from pathlib import Path

def main():
    rows = []
    for f in sorted(glob.glob("experiments/unseen_fewshot/analysis/feature_*.json")):
        d = json.load(open(f)); rows.append(d)
    delta = {}
    for f in sorted(glob.glob("experiments/unseen_fewshot/analysis/delta_*.json")):
        d = json.load(open(f))
        name = Path(f).stem.replace("delta_", "")
        delta[name] = d["modules"]["online_encoder.adapter"]
    action = {}
    for f in sorted(glob.glob("experiments/unseen_fewshot/analysis/action_*.json")):
        d = json.load(open(f)); name = Path(f).stem.replace("action_", "")
        action[name] = {k: d[k] for k in ("base", "adapter", "action_l1_mean",
                        "gripper_agreement", "first_10_step_action_l1")}
        action[name]["task"] = d["task"]
    fail = {}
    for f in sorted(glob.glob("experiments/unseen_fewshot/analysis/fail_*.json")):
        d = json.load(open(f)); fail[Path(f).stem] = d["success"]
    out = {"features": rows, "adapter_weight_delta": delta,
           "action_trajectories": action, "failure_episodes": fail}
    Path("experiments/unseen_fewshot/analysis/AGGREGATE.json").write_text(json.dumps(out, indent=2))
    print("wrote analysis/AGGREGATE.json")

if __name__ == "__main__":
    main()
