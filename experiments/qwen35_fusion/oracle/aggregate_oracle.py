"""Aggregate D0-D3 oracle diagnostics into a compact JSON + Markdown tables.

Reads the per-task ``summary.json`` files produced by ``run_oracle.py`` under
``experiments/qwen35_fusion/runs/oracle/{condition}/{task_id}/`` and writes
``experiments/qwen35_fusion/results/oracle_diagnostics_summary.json``.
Latency percentiles are computed over every planner call recorded in the blind
suite (not from per-task means).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.qwen35_fusion.oracle.blind_suite import load_suite  # noqa: E402

CONDITIONS = ("D0", "D1", "D2", "D3")
DEFAULT_ROOT = PROJECT_ROOT / "experiments/qwen35_fusion/runs/oracle"
DEFAULT_OUTPUT = (
    PROJECT_ROOT / "experiments/qwen35_fusion/results/oracle_diagnostics_summary.json"
)


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return float(ordered[min(len(ordered) - 1, int(q * (len(ordered) - 1)))])


def _mean(values: list[float]) -> float:
    return float(sum(values) / max(len(values), 1))


def _mcnemar_exact(only_a: int, only_b: int) -> float:
    """Two-sided exact McNemar p-value (binomial test on discordant pairs)."""
    n = only_a + only_b
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(0, min(only_a, only_b) + 1))
    return float(min(1.0, 2.0 * tail / (2**n)))


def _load_condition(root: Path, condition: str, entries: list[dict]) -> dict:
    records: list[dict] = []
    task_rows: dict[str, dict] = {}
    missing: list[str] = []
    for entry in entries:
        summary_path = root / condition / entry["id"] / "summary.json"
        if not summary_path.exists():
            missing.append(entry["id"])
            continue
        data = json.loads(summary_path.read_text())
        records.extend(data.get("records", []))
        phases = [int(record.get("final_phase", 0)) for record in data.get("records", [])]
        task_rows[entry["id"]] = {
            "task_name": entry["task_name"],
            "categories": list(entry["categories"]),
            "successes": int(data["successes"]),
            "episodes": int(data["episodes"]),
            "success_rate": float(data["successes"]) / max(int(data["episodes"]), 1),
            "steps_mean": _mean([float(r["steps"]) for r in data.get("records", [])]),
            "plan_calls": int(data.get("plan_calls", 0)),
            "plan_latency_ms_p50": data.get("plan_latency_ms_p50"),
            "plan_latency_ms_p95": data.get("plan_latency_ms_p95"),
            "first_action_latency_ms_mean": data.get("first_action_latency_ms_mean"),
            "episode_wall_time_s_mean": data.get("episode_wall_time_s_mean"),
            "final_phases": phases,
        }
    plans = [
        float(value)
        for record in records
        for value in record.get("plan_latencies_ms", [])
    ]
    first = [float(r["first_action_latency_ms"]) for r in records]
    wall = [float(r["episode_wall_time_s"]) for r in records]
    policy_rows = [
        (float(r.get("policy_latency_ms_mean", 0.0)), int(r.get("plan_calls", 0)))
        for r in records
    ]
    oracle_rows = [
        (float(r.get("oracle_latency_ms_mean", 0.0)), int(r.get("plan_calls", 0)))
        for r in records
    ]
    policy_calls = sum(n for _, n in policy_rows)
    oracle_calls = sum(n for _, n in oracle_rows)
    successes = sum(int(r["success"]) for r in records)
    categories = sorted({c for entry in entries for c in entry["categories"]})
    category_summary = {
        category: {
            "successes": sum(
                int(r["success"])
                for r in records
                if category
                in next(e["categories"] for e in entries if e["id"] == r["task_id"])
            ),
            "episodes": sum(
                1
                for r in records
                if category
                in next(e["categories"] for e in entries if e["id"] == r["task_id"])
            ),
        }
        for category in categories
    }
    return {
        "condition": condition,
        "missing_tasks": missing,
        "total_successes": successes,
        "total_episodes": len(records),
        "success_rate": successes / max(len(records), 1),
        "plan_calls": len(plans),
        "plan_latency_ms_mean": _mean(plans),
        "plan_latency_ms_p50": _percentile(plans, 0.50),
        "plan_latency_ms_p95": _percentile(plans, 0.95),
        "plan_latency_ms_p99": _percentile(plans, 0.99),
        "plan_latency_ms_max": max(plans) if plans else 0.0,
        "policy_latency_ms_mean": (
            sum(value * n for value, n in policy_rows) / max(policy_calls, 1)
        ),
        "oracle_latency_ms_mean": (
            sum(value * n for value, n in oracle_rows) / max(oracle_calls, 1)
        ),
        "first_action_latency_ms_mean": _mean(first),
        "first_action_latency_ms_p50": _percentile(first, 0.50),
        "first_action_latency_ms_p95": _percentile(first, 0.95),
        "first_action_latency_ms_p99": _percentile(first, 0.99),
        "episode_wall_time_s_mean": _mean(wall),
        "episode_wall_time_s_total": float(sum(wall)),
        "categories": category_summary,
        "tasks": task_rows,
        "records": records,
    }


def _pairwise(loaded: dict[str, dict]) -> dict[str, dict]:
    pairs = [("D1", "D0"), ("D2", "D1"), ("D3", "D2"), ("D3", "D0")]
    output = {}
    for condition_a, condition_b in pairs:
        key = f"{condition_a}_vs_{condition_b}"
        if condition_a not in loaded or condition_b not in loaded:
            continue
        records_a = {
            (r["task_id"], int(r["episode"])): int(r["success"])
            for r in loaded[condition_a]["records"]
        }
        records_b = {
            (r["task_id"], int(r["episode"])): int(r["success"])
            for r in loaded[condition_b]["records"]
        }
        keys = sorted(set(records_a) & set(records_b))
        both = sum(1 for k in keys if records_a[k] and records_b[k])
        only_a = sum(1 for k in keys if records_a[k] and not records_b[k])
        only_b = sum(1 for k in keys if not records_a[k] and records_b[k])
        neither = sum(1 for k in keys if not records_a[k] and not records_b[k])
        output[key] = {
            "paired_episodes": len(keys),
            "both_success": both,
            "only_a_success": only_a,
            "only_b_success": only_b,
            "neither_success": neither,
            "mcnemar_exact_p": _mcnemar_exact(only_a, only_b),
        }
    return output


def _markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    suite = load_suite()
    entries = suite["tasks"]
    loaded = {}
    for condition in CONDITIONS:
        if not (args.root / condition).exists():
            continue
        data = _load_condition(args.root, condition, entries)
        if data["total_episodes"] == 0:
            continue
        loaded[condition] = data

    summary = {
        "suite": suite["name"],
        "protocol": suite["protocol"],
        "conditions": {
            condition: {k: v for k, v in data.items() if k != "records"}
            for condition, data in loaded.items()
        },
        "pairwise": _pairwise(loaded),
        "notes": {
            "latency_population": "all planner calls across 12 tasks x 2 trials per condition",
            "first_action_latency": (
                "first planner call of each episode; includes cold CUDA/adapter warmup and "
                "was measured with up to 5 evaluation processes sharing one GPU"
            ),
            "percentile_method": "nearest-rank via int(q * (n - 1))",
            "oracle_conditions": (
                "D2/D3 use simulator ground truth; diagnostic only, never deployable inputs"
            ),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(f"wrote {args.output}")

    overview_rows = []
    for condition in CONDITIONS:
        data = loaded.get(condition)
        if data is None:
            continue
        overview_rows.append([
            condition,
            f"{data['total_successes']}/{data['total_episodes']}",
            f"{data['success_rate']*100:.1f}%",
            f"{data['plan_latency_ms_p50']:.1f}",
            f"{data['plan_latency_ms_p95']:.1f}",
            f"{data['plan_latency_ms_p99']:.1f}",
            f"{data['first_action_latency_ms_mean']:.1f}",
            f"{data['episode_wall_time_s_mean']:.1f}",
        ])
    print()
    print(_markdown_table(
        ["条件", "成功", "成功率", "plan p50 ms", "plan p95 ms", "plan p99 ms",
         "首动作均值 ms", "单集耗时 s"],
        overview_rows,
    ))
    print()
    per_task_rows = []
    for entry in entries:
        row = [entry["id"]]
        for condition in CONDITIONS:
            data = loaded.get(condition)
            task = data["tasks"].get(entry["id"]) if data else None
            row.append(
                f"{task['successes']}/{task['episodes']}" if task else "-"
            )
        per_task_rows.append(row)
    print(_markdown_table(["task"] + list(CONDITIONS), per_task_rows))
    print()
    for key, value in summary["pairwise"].items():
        print(f"{key}: {value}")
    print()
    print("category summary:")
    for condition, data in loaded.items():
        print(condition, data["categories"])
    print()
    print("first-action p95 and wall totals:")
    for condition, data in loaded.items():
        print(
            condition,
            f"first_p95={data['first_action_latency_ms_p95']:.1f}ms",
            f"wall_total={data['episode_wall_time_s_total']:.1f}s",
            f"policy_mean={data['policy_latency_ms_mean']:.2f}ms",
            f"oracle_mean={data['oracle_latency_ms_mean']:.2f}ms",
        )


if __name__ == "__main__":
    main()
