#!/usr/bin/env python3
"""Summarize the A-E split adaptation experiment (25 tasks x 10 trials)."""
import json, glob, os, sys

GROUPS = [
    ("A", "A_adapter_only", "Adapter-only (fixed mean embedding)"),
    ("B", "B_act_emb", "Action MLP + Task Embedding"),
    ("C", "C_adapter_emb", "Adapter + Task Embedding"),
    ("D", "D_adapter_action", "Adapter + Action MLP"),
    ("E", "E_full", "Adapter + Action MLP + Task Embedding"),
]

def main():
    base = "eval/split25"
    tasks = sorted(os.listdir("data/libero90_25tasks/libero_90_hdf5_224"))
    rows = {}
    for letter, name, desc in GROUPS:
        per = {}
        for t in tasks:
            p = f"{base}/k5_{name}__{t}__s8/success_rates.json"
            if os.path.exists(p):
                per[t] = json.load(open(p))["total_successes"]
        rows[letter] = per
    print("task | " + " | ".join(l for l,_,_ in GROUPS))
    for t in tasks:
        print(f"{t[:55]:55} | " + " | ".join(f"{rows[l].get(t, '-'):>2}" for l,_,_ in GROUPS))
    print("TOTAL | " + " | ".join(f"{sum(rows[l].values()):>3}" for l,_,_ in GROUPS))
    fz = {}
    for t in tasks:
        p = f"eval/25tasks_frozen/{t}/success_rates.json"
        if os.path.exists(p):
            fz[t] = json.load(open(p))["total_successes"]
    print("FROZEN n=", len(fz), "sum=", sum(fz.values()))
    print(json.dumps({l: sum(rows[l].values()) for l,_,_ in GROUPS}))

if __name__ == "__main__":
    main()
