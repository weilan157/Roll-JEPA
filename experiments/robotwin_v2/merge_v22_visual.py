"""Merge the two V2.2 visual counterfactual raw result files.

B2 was evaluated on val (4,674 valid-Exec16 frames) and blind (22,610 frames,
stride 1); B3 was evaluated on val (4,674 frames) and blind stride 2 (11,346
frames).  The merged JSON keeps both variants and documents the different
blind frame sets so B2-vs-B3 visual numbers are not mistaken for strictly
paired comparisons.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

SCOPE_NOTE = (
    "B2: val all 4,674 valid-Exec16 frames and blind all 22,610 frames (stride 1); "
    "B3: val all 4,674 valid-Exec16 frames and blind stride 2 (11,346 frames). "
    "B2 and B3 blind visual metrics are therefore not strictly paired; within-variant "
    "V0->V* deltas are the primary evidence. V1 gray is an out-of-distribution control; "
    "natural wrong-image conditions (V2-V5) carry the main evidence."
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--b2",
        default="experiments/robotwin_v2/results/mini_ablations/v22/p0/visual_counterfactual_B2.json",
    )
    parser.add_argument(
        "--b3",
        default="experiments/robotwin_v2/results/mini_ablations/v22/p0/visual_counterfactual_B3.json",
    )
    parser.add_argument(
        "--output",
        default="experiments/robotwin_v2/results/mini_ablations/v22/p0/visual_counterfactual.json",
    )
    args = parser.parse_args()
    b2 = json.loads(Path(args.b2).read_text(encoding="utf-8"))
    b3 = json.loads(Path(args.b3).read_text(encoding="utf-8"))
    merged = {
        "probe": "V2.2 P0.1 visual counterfactual",
        "conditions": b2["conditions"],
        "protocol": b2["protocol"],
        "scope_note": SCOPE_NOTE,
        "variants": {**b2["variants"], **b3["variants"]},
    }
    out = Path(args.output)
    out.write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out} with variants {list(merged['variants'])}")


if __name__ == "__main__":
    main()
