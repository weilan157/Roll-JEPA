"""Score Qwen structured labels on unseen LIBERO-90 instructions.

The checklist checks three things for a 16-task subset:
  * exact coarse skill sequence;
  * per-step object/destination terms and relation labels;
  * strict mode additionally requires spatial/compartment qualifiers.
This is a manual structured-understanding probe, not a robot policy test.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.qwen35_fusion.interface import build_object_vocab  # noqa: E402
from experiments.qwen35_fusion.labels import (  # noqa: E402
    load_condition_labels,
    load_label_entries,
)
from experiments.qwen35_fusion.training import load_interface_checkpoint  # noqa: E402


def _step_text(step) -> str:
    return f"{step.source} {step.target}".lower()


def score_condition(condition, expected: dict) -> tuple[bool, bool, list[str]]:
    steps = condition.steps
    failures: list[str] = []
    skills = [step.skill for step in steps]
    if skills != list(expected["skills"]):
        failures.append(f"skills {skills} != {expected['skills']}")
    if len(steps) == len(expected["relations"]):
        relations = [step.relation for step in steps]
        if relations != list(expected["relations"]):
            failures.append(f"relations {relations} != {expected['relations']}")
    else:
        failures.append("step count does not match relation checklist")
    if len(steps) == len(expected["step_terms"]):
        for index, (step, terms) in enumerate(zip(steps, expected["step_terms"])):
            text = _step_text(step)
            missing = [term for term in terms if term not in text]
            if missing:
                failures.append(f"step {index} missing terms {missing}")
    else:
        failures.append("step count does not match term checklist")
    coarse = not failures
    strict = coarse
    if coarse:
        all_text = " ".join(_step_text(step) for step in steps)
        strict_missing = [
            term for term in expected.get("strict_terms", []) if term not in all_text
        ]
        if strict_missing:
            strict = False
            failures.append(f"strict qualifiers missing: {strict_missing}")
    return coarse, strict, failures


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--labels",
        default=str(PROJECT_ROOT / "experiments/qwen35_fusion/runs/libero90_qwen_labels.json"),
    )
    parser.add_argument(
        "--checklist",
        default=str(
            PROJECT_ROOT
            / "experiments/qwen35_fusion/libero90_understanding_checklist.json"
        ),
    )
    parser.add_argument(
        "--interface",
        default=str(PROJECT_ROOT / "checkpoints/llm_qwen35_fusion/fusion_interface.pt"),
    )
    parser.add_argument(
        "--output",
        default=str(
            PROJECT_ROOT
            / "experiments/qwen35_fusion/runs/libero90_understanding_results.json"
        ),
    )
    args = parser.parse_args()

    entries = load_label_entries(args.labels)
    labels = load_condition_labels(args.labels)
    checklist = json.loads(Path(args.checklist).read_text(encoding="utf-8"))
    results = {}
    coarse_passed = 0
    strict_passed = 0
    for task_name, expected in checklist.items():
        if task_name not in labels:
            results[task_name] = {
                "instruction": entries.get(task_name, {}).get("instruction"),
                "coarse": False,
                "strict": False,
                "failures": ["label missing"],
            }
            continue
        coarse, strict, failures = score_condition(labels[task_name], expected)
        coarse_passed += int(coarse)
        strict_passed += int(strict)
        results[task_name] = {
            "instruction": entries[task_name]["instruction"],
            "condition": labels[task_name].to_dict(),
            "coarse": coarse,
            "strict": strict,
            "failures": failures,
        }
    latencies = [
        float(entry["latency_ms"])
        for entry in entries.values()
        if "latency_ms" in entry
    ]
    phrase_vocab = build_object_vocab(labels.values())
    vocabulary = None
    if Path(args.interface).exists():
        encoder, _ = load_interface_checkpoint(args.interface)
        seen = set(encoder.object_vocab)
        unseen = sorted(phrase for phrase in phrase_vocab if phrase not in seen)
        vocabulary = {
            "interface_object_vocab_size": len(seen),
            "label_unique_phrases": len(phrase_vocab),
            "unseen_phrases": len(unseen),
            "tasks_with_unseen_phrase": sum(
                any(
                    value not in seen
                    for step in condition.steps
                    for value in (step.source, step.target)
                    if value != "none"
                )
                for condition in labels.values()
            ),
            "unseen_examples": unseen[:20],
        }
    summary = {
        "label_file": str(args.labels),
        "labels_total": len(labels),
        "labels_valid": len(labels),
        "mean_latency_ms": statistics.mean(latencies) if latencies else None,
        "skill_distribution": dict(
            Counter(
                step.skill for condition in labels.values() for step in condition.steps
            )
        ),
        "checklist_tasks": len(checklist),
        "coarse_passed": coarse_passed,
        "coarse_accuracy": coarse_passed / max(len(checklist), 1),
        "strict_passed": strict_passed,
        "strict_accuracy": strict_passed / max(len(checklist), 1),
        "vocabulary": vocabulary,
        "checklist_results": results,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"labels={summary['labels_total']} valid={summary['labels_valid']} "
        f"mean_latency_ms={summary['mean_latency_ms']:.1f}",
        flush=True,
    )
    print(
        f"checklist coarse={coarse_passed}/{len(checklist)} "
        f"strict={strict_passed}/{len(checklist)}",
        flush=True,
    )
    if vocabulary is not None:
        print(
            f"vocabulary: labels={vocabulary['label_unique_phrases']} "
            f"unseen={vocabulary['unseen_phrases']} "
            f"tasks_with_unseen={vocabulary['tasks_with_unseen_phrase']}/{len(labels)}",
            flush=True,
        )
    for task_name, result in results.items():
        status = "PASS" if result["strict"] else ("COARSE_ONLY" if result["coarse"] else "FAIL")
        print(f"{status:11s} {task_name}", flush=True)
        if result["failures"]:
            print("            " + "; ".join(result["failures"]), flush=True)
    print(f"saved: {output}", flush=True)


if __name__ == "__main__":
    main()
