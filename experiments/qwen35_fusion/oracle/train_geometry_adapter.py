"""Train the D2/D3 geometry residual adapter on source tasks only.

The cache is built by ``build_geometry_cache.py`` from the 40 source tasks and
their clean demonstrations.  No blind-suite demonstration, label or geometry is
loaded here.  The frozen base action is the anchor; the adapter learns a
residual from GT source geometry, the task condition embedding and the base
action chunk to the demonstrated next-action chunk.

Protocol:
* Split source tasks into train/validation task sets (grouped by task).
* Train on the train split and select the best epoch by validation masked L1.
* Retrain from scratch on all source cache tasks for the selected epoch count.
  The final adapter therefore still uses source tasks only; the validation
  split is used only to choose the number of epochs.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.qwen35_fusion.oracle.geometry_policy import (  # noqa: E402
    GeometryResidualAdapter,
    save_geometry_adapter,
)

DEFAULT_CACHE = (
    PROJECT_ROOT / "experiments/qwen35_fusion/runs/oracle/cache/geometry_source_lowrank.pt"
)
DEFAULT_OUTPUT = (
    PROJECT_ROOT / "checkpoints/arch_complex/oracle/geometry_lowrank/adapter.pt"
)


def _load_cache(path: Path) -> dict:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("format") != "roll_jepa_oracle_geometry_cache":
        raise ValueError(f"Unexpected cache format in {path}: {payload.get('format')}")
    required = (
        "geometry",
        "base_action",
        "target_action",
        "action_mask",
        "task_index",
        "tasks",
    )
    missing = [key for key in required if key not in payload]
    if missing:
        raise ValueError(f"Cache is missing keys: {missing}")
    return payload


def _masked_l1(
    prediction: torch.Tensor,
    target: torch.Tensor,
    action_mask: torch.Tensor,
) -> torch.Tensor:
    mask = action_mask.reshape(prediction.shape[0], -1, 1).expand_as(prediction)
    loss = (prediction - target).abs() * mask
    return loss.sum() / mask.sum().clamp_min(1.0)


def _make_split(task_ids: list[int], val_tasks: int, seed: int) -> tuple[list[int], list[int]]:
    if val_tasks <= 0:
        return list(task_ids), []
    if val_tasks >= len(task_ids):
        raise ValueError(f"val_tasks={val_tasks} leaves no training tasks")
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(task_ids))
    val = sorted(int(task_ids[i]) for i in order[:val_tasks])
    train = sorted(int(task_ids[i]) for i in order[val_tasks:])
    return train, val


def _task_subset(
    payload: dict, task_ids: list[int], task_embedding_dim: int = 384
) -> dict:
    wanted = torch.tensor(sorted(task_ids), dtype=torch.long)
    keep = torch.isin(payload["task_index"], wanted)
    embedding = torch.cat(
        [payload["tasks"][int(i)]["condition_embedding"] for i in sorted(task_ids)], dim=0
    ).float()
    if task_embedding_dim == 0:
        embedding = embedding[:, :0]
    elif task_embedding_dim < embedding.shape[1]:
        embedding = embedding[:, :task_embedding_dim]
    return {
        "geometry": payload["geometry"][keep],
        "base_action": payload["base_action"][keep],
        "target_action": payload["target_action"][keep],
        "action_mask": payload["action_mask"][keep],
        "task_index": payload["task_index"][keep],
        "condition_embedding": embedding,
        "task_ids": sorted(task_ids),
    }


def _batch(data: dict, indices: torch.Tensor, device: torch.device):
    geometry = data["geometry"][indices].to(device)
    base = data["base_action"][indices].to(device)
    target = data["target_action"][indices].to(device)
    mask = data["action_mask"][indices].to(device)
    local = torch.searchsorted(
        torch.tensor(data["task_ids"], dtype=torch.long, device=device),
        data["task_index"][indices].to(device),
    )
    embedding = data["condition_embedding"].to(device)[local]
    return geometry, embedding, base, target, mask


@torch.inference_mode()
def _evaluate(
    adapter: GeometryResidualAdapter,
    data: dict,
    device: torch.device,
    batch_size: int,
) -> dict:
    adapter.eval()
    total_loss = 0.0
    total_n = 0
    for start in range(0, data["geometry"].shape[0], batch_size):
        indices = torch.arange(start, min(start + batch_size, data["geometry"].shape[0]))
        geometry, embedding, base, target, mask = _batch(data, indices, device)
        residual_target = (target - base).reshape(target.shape[0], 16, 7)
        residual = adapter(geometry, embedding, base).reshape_as(residual_target)
        loss = _masked_l1(residual, residual_target, mask)
        n = int(indices.numel())
        total_loss += float(loss) * n
        total_n += n
    return {"masked_l1": total_loss / max(total_n, 1), "samples": total_n}


def _new_adapter(data: dict, args, device: torch.device) -> GeometryResidualAdapter:
    return GeometryResidualAdapter(
        geometry_dim=int(data["geometry"].shape[1]),
        task_embedding_dim=int(data["condition_embedding"].shape[1]),
        action_dim=int(data["base_action"].shape[1]),
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
    ).to(device)


@torch.inference_mode()
def _zero_residual_l1(data: dict, device: torch.device, batch_size: int) -> float:
    total_loss = 0.0
    total_n = 0
    for start in range(0, data["geometry"].shape[0], batch_size):
        end = min(start + batch_size, data["geometry"].shape[0])
        base = data["base_action"][start:end].to(device)
        target = data["target_action"][start:end].to(device)
        mask = data["action_mask"][start:end].to(device)
        target_residual = (target - base).reshape(target.shape[0], 16, 7)
        loss = _masked_l1(torch.zeros_like(target_residual), target_residual, mask)
        n = end - start
        total_loss += float(loss) * n
        total_n += n
    return total_loss / max(total_n, 1)


def _train(
    data: dict,
    args,
    device: torch.device,
    epochs: int,
    label: str,
    val_data: dict | None = None,
) -> tuple[GeometryResidualAdapter, list[dict], dict]:
    torch.manual_seed(args.seed)
    adapter = _new_adapter(data, args, device)
    optimizer = torch.optim.AdamW(
        adapter.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    n_samples = int(data["geometry"].shape[0])
    steps_per_epoch = max(1, math.ceil(n_samples / args.batch_size))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs * steps_per_epoch), eta_min=args.lr * 0.05
    )
    history: list[dict] = []
    best_epoch = 1
    best_val = float("inf")
    best_state = None
    started = time.perf_counter()
    for epoch in range(1, epochs + 1):
        adapter.train()
        permutation = torch.randperm(n_samples)
        running = 0.0
        seen = 0
        for start in range(0, n_samples, args.batch_size):
            indices = permutation[start : start + args.batch_size]
            geometry, embedding, base, target, mask = _batch(data, indices, device)
            residual_target = (target - base).reshape(target.shape[0], 16, 7)
            residual = adapter(geometry, embedding, base).reshape_as(residual_target)
            loss = _masked_l1(residual, residual_target, mask)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(adapter.parameters(), args.grad_clip)
            optimizer.step()
            scheduler.step()
            n = int(indices.numel())
            running += float(loss.detach()) * n
            seen += n
        entry = {
            "epoch": epoch,
            "train_masked_l1": running / max(seen, 1),
            "gate": float(adapter.gate.detach()),
            "lr": float(optimizer.param_groups[0]["lr"]),
        }
        marker = ""
        if val_data is not None:
            metrics = _evaluate(adapter, val_data, device, args.batch_size)
            entry["val_masked_l1"] = metrics["masked_l1"]
            if metrics["masked_l1"] < best_val:
                best_val = metrics["masked_l1"]
                best_epoch = epoch
                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in adapter.state_dict().items()
                }
                marker = " *best"
        history.append(entry)
        val_text = (
            f"val={entry.get('val_masked_l1', float('nan')):.5f} "
            if val_data is not None
            else ""
        )
        print(
            f"[{label}] epoch {epoch}/{epochs} train={entry['train_masked_l1']:.5f} "
            f"{val_text}gate={entry['gate']:.4f}{marker}",
            flush=True,
        )
    return adapter, history, {
        "train_seconds": time.perf_counter() - started,
        "best_epoch": best_epoch,
        "best_val_masked_l1": best_val if val_data is not None else None,
        "best_state": best_state,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--task-embedding-dim", type=int, default=384)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--val-tasks", type=int, default=5)
    parser.add_argument("--seed", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--retrain-all", action="store_true", default=True)
    parser.add_argument("--no-retrain-all", dest="retrain_all", action="store_false")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    payload = _load_cache(args.cache)
    all_tasks = [int(task["task_id"]) for task in payload["tasks"]]
    train_ids, val_ids = _make_split(all_tasks, args.val_tasks, args.seed)
    train_data = _task_subset(payload, train_ids, args.task_embedding_dim)
    val_data = _task_subset(payload, val_ids, args.task_embedding_dim) if val_ids else None
    print(
        f"cache={args.cache} samples={payload['geometry'].shape[0]} tasks={len(all_tasks)} "
        f"train_tasks={len(train_ids)} val_tasks={len(val_ids)} device={device}",
        flush=True,
    )
    for task_id in val_ids:
        task = payload["tasks"][task_id]
        print(f"  val task {task_id}: {task['task_name']} ({task['frames']} frames)", flush=True)

    val_zero = (
        _zero_residual_l1(val_data, device, args.batch_size) if val_data is not None else None
    )
    if val_zero is not None:
        print(f"[val] zero-residual baseline masked_l1={val_zero:.5f}", flush=True)

    split_adapter, split_history, split_info = _train(
        train_data,
        args,
        device,
        args.epochs,
        "split",
        val_data=val_data,
    )
    best_epoch = int(split_info["best_epoch"])
    best_val = split_info["best_val_masked_l1"]

    if args.retrain_all:
        all_data = _task_subset(payload, all_tasks, args.task_embedding_dim)
        final_adapter, final_history, final_info = _train(
            all_data, args, device, best_epoch, "final"
        )
        train_ids_final = list(all_tasks)
        val_ids_final: list[int] = []
        note = (
            "Final adapter retrained on all source cache tasks for the epoch count "
            "selected on held-out source tasks."
        )
    else:
        final_adapter = _new_adapter(train_data, args, device)
        final_adapter.load_state_dict(split_info["best_state"])
        final_adapter.eval()
        final_history = split_history
        final_info = split_info
        train_ids_final = list(train_ids)
        val_ids_final = list(val_ids)
        note = "Final adapter is the best validation epoch from the train split."

    metadata = {
        "purpose": "D2/D3 oracle diagnostic geometry residual adapter",
        "source_only": True,
        "cache": str(args.cache),
        "base_checkpoint": payload.get("base_checkpoint"),
        "train_task_ids": train_ids_final,
        "train_tasks": [payload["tasks"][i]["task_name"] for i in train_ids_final],
        "validation_task_ids": val_ids_final,
        "validation_tasks": [payload["tasks"][i]["task_name"] for i in val_ids_final],
        "epochs_requested": args.epochs,
        "best_epoch": best_epoch,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "hidden_dim": args.hidden_dim,
        "task_embedding_dim": args.task_embedding_dim,
        "dropout": args.dropout,
        "seed": args.seed,
        "gate": float(final_adapter.gate.detach()),
        "trainable_params": int(sum(p.numel() for p in final_adapter.parameters())),
        "final_train_history": final_history,
        "validation": {
            "zero_residual_masked_l1": val_zero,
            "best_val_masked_l1": best_val,
            "best_epoch": best_epoch,
            "history": split_history,
            "seconds": split_info["train_seconds"],
        },
        "final_train_seconds": final_info["train_seconds"],
        "notes": note,
        "target": (
            "demonstrated next-action chunk (normalized), residual = target - "
            "frozen base action"
        ),
        "blind_suite_used": False,
    }
    save_geometry_adapter(args.output, final_adapter, metadata)
    args.output.with_suffix(".json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n"
    )
    print(
        f"saved {args.output} best_epoch={best_epoch} "
        f"best_val_l1={best_val:.5f} zero_val_l1={val_zero:.5f} "
        f"final_train_l1={final_history[-1]['train_masked_l1']:.5f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
