"""Leave-one-task-out probe for the distilled structured-condition interface.

For each fold, one of the 40 base tasks is held out, the interface is distilled
from the other 39 condition labels, and the held-out condition is mapped to the
held-out task embedding. This measures zero-shot task generalization of the
condition interface; it does not run a robot policy or a simulator.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.qwen35_fusion.interface import (  # noqa: E402
    build_object_vocab,
    create_condition_encoder,
)
from experiments.qwen35_fusion.labels import load_condition_labels  # noqa: E402
from experiments.qwen35_fusion.model_io import load_base_model  # noqa: E402
from experiments.qwen35_fusion.training import distill_interface  # noqa: E402


def summarize(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        raise ValueError("No records to summarize")
    return {
        "n": len(records),
        "embedding_cosine_mean": statistics.mean(
            record["held_embedding_cosine"] for record in records
        ),
        "embedding_cosine_median": statistics.median(
            record["held_embedding_cosine"] for record in records
        ),
        "embedding_cosine_min": min(
            record["held_embedding_cosine"] for record in records
        ),
        "embedding_cosine_max": max(
            record["held_embedding_cosine"] for record in records
        ),
        "embedding_mse_mean": statistics.mean(
            record["held_embedding_mse"] for record in records
        ),
        "task_feature_cosine_mean": statistics.mean(
            record["held_task_feature_cosine"] for record in records
        ),
        "task_feature_cosine_median": statistics.median(
            record["held_task_feature_cosine"] for record in records
        ),
        "top1_retrieval": sum(record["top1"] for record in records) / len(records),
        "top5_retrieval": sum(record["top5"] for record in records) / len(records),
        "mean_reciprocal_rank": statistics.mean(
            1.0 / record["retrieval_rank"] for record in records
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--base_config",
        default=str(PROJECT_ROOT / "experiments/qwen35_fusion/roll_jepa_epoch45.yaml"),
    )
    parser.add_argument(
        "--base_checkpoint",
        default=str(
            PROJECT_ROOT
            / "checkpoints/llm_qwen35_fusion/roll_jepa_epoch_45.pt"
        ),
    )
    parser.add_argument(
        "--labels",
        default=str(PROJECT_ROOT / "experiments/qwen35_fusion/runs/condition_labels.json"),
    )
    parser.add_argument(
        "--output",
        default=str(PROJECT_ROOT / "experiments/qwen35_fusion/runs/generalization_loo.json"),
    )
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--feature_loss_weight", type=float, default=1.0)
    parser.add_argument(
        "--vocab_mode", choices=["inductive", "gold"], default="inductive",
        help="inductive excludes held-out phrases; gold includes all 40 labels",
    )
    parser.add_argument(
        "--encoder_type", choices=["mlp", "additive"], default="mlp",
        help="Condition encoder architecture to probe",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--max_folds", type=int, default=0,
        help="Evaluate only the first N tasks (0 = all); training still uses 39 tasks",
    )
    args = parser.parse_args()

    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    _, model, checkpoint = load_base_model(
        args.base_config, args.base_checkpoint, device="cpu"
    )
    labels = load_condition_labels(args.labels)
    names = list(model.task_names)
    missing = [name for name in names if name not in labels]
    if missing:
        raise SystemExit(f"Missing labels for tasks: {missing[:5]}")
    phrases = {
        name: {
            value
            for step in labels[name].steps
            for value in (step.source, step.target)
            if value != "none"
        }
        for name in names
    }
    projection_weight = model.task_projection.weight.detach().float().to(device)
    projection_bias = model.task_projection.bias.detach().float().to(device)
    all_embeddings = model.task_embedding.weight.detach().float().to(device)
    all_features = F.linear(all_embeddings, projection_weight, projection_bias)
    selected = names[: args.max_folds] if args.max_folds > 0 else names

    records: list[dict[str, Any]] = []
    started = time.perf_counter()
    for fold, held_name in enumerate(selected):
        others = [name for name in names if name != held_name]
        all_other_phrases = set().union(*(phrases[name] for name in others))
        unseen = sorted(phrases[held_name] - all_other_phrases)
        vocab_conditions = (
            [labels[name] for name in names]
            if args.vocab_mode == "gold"
            else [labels[name] for name in others]
        )
        torch.manual_seed(args.seed + fold)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed + fold)
        encoder = create_condition_encoder(
            {
                "encoder_type": args.encoder_type,
                "embed_dim": model.embed_dim,
                "object_vocab": build_object_vocab(vocab_conditions),
                "max_steps": 4,
            }
        )
        train_metrics = distill_interface(
            model,
            encoder,
            labels,
            others,
            steps=args.steps,
            lr=args.lr,
            feature_loss_weight=args.feature_loss_weight,
            device=device,
            log_every=0,
        )
        target_index = names.index(held_name)
        with torch.no_grad():
            predicted_embedding = encoder.forward_conditions(
                [labels[held_name]], device=device
            )[0]
            predicted_feature = F.linear(
                predicted_embedding, projection_weight, projection_bias
            )
            embedding_cosine = float(
                F.cosine_similarity(
                    predicted_embedding, all_embeddings[target_index], dim=0
                )
            )
            embedding_mse = float(
                F.mse_loss(predicted_embedding, all_embeddings[target_index])
            )
            feature_cosine = float(
                F.cosine_similarity(
                    predicted_feature, all_features[target_index], dim=0
                )
            )
            similarities = F.cosine_similarity(
                predicted_feature, all_features, dim=-1
            )
            rank = int(
                (similarities > similarities[target_index]).sum().item()
            ) + 1
        record = {
            "task": held_name,
            "unseen_phrases": unseen,
            "train_embedding_cosine": train_metrics["final_metrics"]["embedding"]["cosine"],
            "held_embedding_cosine": embedding_cosine,
            "held_embedding_mse": embedding_mse,
            "held_task_feature_cosine": feature_cosine,
            "retrieval_rank": rank,
            "top1": rank == 1,
            "top5": rank <= 5,
        }
        records.append(record)
        print(
            f"[{fold + 1:02d}/{len(selected)}] "
            f"held_cos={embedding_cosine:.4f} feat_cos={feature_cosine:.4f} "
            f"rank={rank:02d} unseen_phrases={len(unseen)} {held_name}",
            flush=True,
        )

    seen_phrases = [record for record in records if not record["unseen_phrases"]]
    unseen_phrases = [record for record in records if record["unseen_phrases"]]
    payload = {
        "setting": (
            f"leave-one-task-out, 39 train / 1 test, {args.vocab_mode} object "
            f"vocabulary, {args.encoder_type} encoder, {args.steps} distill steps, "
            f"{len(records)} tasks"
        ),
        "base_checkpoint": str(args.base_checkpoint),
        "labels": str(args.labels),
        "vocab_mode": args.vocab_mode,
        "encoder_type": args.encoder_type,
        "seed": args.seed,
        "steps": args.steps,
        "elapsed_seconds": time.perf_counter() - started,
        "overall": summarize(records),
        "all_phrases_seen": summarize(seen_phrases) if seen_phrases else None,
        "has_unseen_phrase": summarize(unseen_phrases) if unseen_phrases else None,
        "records": records,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print("--- SUMMARY ---", flush=True)
    print("elapsed_seconds:", round(payload["elapsed_seconds"], 1), flush=True)
    print("overall:", json.dumps(payload["overall"], indent=2), flush=True)
    print(
        "all_phrases_seen:",
        json.dumps(payload["all_phrases_seen"], indent=2),
        flush=True,
    )
    print(
        "has_unseen_phrase:",
        json.dumps(payload["has_unseen_phrase"], indent=2),
        flush=True,
    )
    print(f"saved: {output}", flush=True)


if __name__ == "__main__":
    main()
