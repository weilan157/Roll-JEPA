"""Action-native training / few-shot adaptation for the token cross-attention policy.

The condition interface is replaced by a token-level cross-attention module
that reads both semantic tokens (Qwen subword embeddings of the structured
plan) and the 49 visual tokens of the wrist encoder.  Base action head,
task_projection, adapter and future branch are trained jointly (backbone
frozen), mirroring the ``interface_heads`` action-native recipe used for the
``zeroshot_an_mlp`` baseline.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataloader.libero_dataset import collate_fn, create_jepa_dataset  # noqa: E402
from experiments.qwen35_fusion.arch.tasks import (  # noqa: E402
    BASE_CHECKPOINT,
    COMPLEX_TASKS,
    LABELS_TRAIN,
    RUNS_ROOT,
)
from experiments.qwen35_fusion.arch.token_policy import (  # noqa: E402
    ConditionTokenTable,
    TCAPolicy,
    TokenCrossAttentionConditioner,
    load_tca_checkpoint,
    save_tca_checkpoint,
)
from experiments.qwen35_fusion.labels import load_condition_labels  # noqa: E402
from experiments.qwen35_fusion.model_io import file_sha256, load_base_model  # noqa: E402
from models.losses import action_regression_loss, feature_regression_loss  # noqa: E402
from utils.training import set_seed  # noqa: E402

BASE_PREFIXES = (
    "action_mlp",
    "action_output_norm",
    "action_output",
    "future_feature_mlp",
    "future_feature_output_norm",
    "future_feature_output",
    "future_action_projection",
    "task_projection",
    "online_encoder.adapter",
)


def select_trainable(model, conditioner) -> list[torch.nn.Parameter]:
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for name, parameter in model.named_parameters():
        if name.startswith(BASE_PREFIXES):
            parameter.requires_grad_(True)
    for parameter in conditioner.parameters():
        parameter.requires_grad_(True)
    return [p for p in model.parameters() if p.requires_grad] + [
        p for p in conditioner.parameters() if p.requires_grad
    ]


def tca_loss(policy: TCAPolicy, table: ConditionTokenTable, conditions, batch, config):
    model = policy.base_model
    conditioner = policy.conditioner
    device = model.action_min.device
    pixel_values = batch["pixel_values"].to(device, non_blocking=True)
    future_pixel_values = batch["future_pixel_values"].to(device, non_blocking=True)
    state = batch["state"].to(device, non_blocking=True) if model.use_proprio else None
    future_state = (
        batch["future_state"].to(device, non_blocking=True) if model.use_proprio else None
    )
    task_ids = batch["task_id"].to(device, non_blocking=True).long()
    condition_batch = [conditions[int(index)] for index in task_ids.tolist()]
    tokens = table.vectorize(condition_batch, device=device)

    actions = model.normalize_action(batch["action_sequence"].to(device))
    next_actions = model.normalize_action(batch["next_action_sequence"].to(device))

    features_t = model.encode(pixel_values)
    features_future = model.encode(future_pixel_values)
    normalized_t = model.normalize_pixel_values(pixel_values)
    normalized_future = model.normalize_pixel_values(future_pixel_values)
    visual_t = model.online_encoder.encode_tokens(normalized_t.flatten(0, 1))
    visual_future = model.online_encoder.encode_tokens(normalized_future.flatten(0, 1))
    embedding_t = conditioner(visual_t, **tokens)
    embedding_future = conditioner(visual_future, **tokens)

    predictions_t = model.predict(
        features_t, state, action_sequence=actions, task_embedding=embedding_t
    )
    next_action_prediction = model.predict_action(
        features_future, future_state, task_embedding=embedding_future
    )

    loss_type = config.training.action_loss
    use_action_mask = config.training.get("use_action_mask", True)
    gripper_weight = config.training.get("gripper_loss_weight", 1.0)
    current_action_loss = action_regression_loss(
        predictions_t["action"], actions, batch["action_mask"].to(device),
        loss_type, use_action_mask, gripper_weight,
    )
    next_action_loss = action_regression_loss(
        next_action_prediction, next_actions, batch["next_action_mask"].to(device),
        loss_type, use_action_mask, gripper_weight,
    )
    future_feature_loss = feature_regression_loss(
        predictions_t["future_features"],
        features_future,
        batch["future_observation_mask"].to(device),
        config.training.future_feature_loss,
    )
    total_loss = (
        current_action_loss
        + config.training.lambda_next_action * next_action_loss
        + config.training.lambda_future_feature * future_feature_loss
    )
    return total_loss, {
        "current_action_loss": current_action_loss.detach(),
        "next_action_loss": next_action_loss.detach(),
        "future_feature_loss": future_feature_loss.detach(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-config", type=Path, required=True)
    parser.add_argument("--base-checkpoint", type=Path, default=BASE_CHECKPOINT)
    parser.add_argument("--labels", type=Path, default=LABELS_TRAIN)
    parser.add_argument("--token-assets", type=Path, default=RUNS_ROOT / "token_assets.pt")
    parser.add_argument("--init-checkpoint", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--conditioner-lr", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-batches", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--num-queries", type=int, default=4)
    parser.add_argument("--num-heads", type=int, default=8)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    args = parser.parse_args()

    set_seed(args.seed)
    config = OmegaConf.load(args.base_config)
    labels = load_condition_labels(args.labels)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    if args.init_checkpoint is not None:
        _, policy, init_metadata = load_tca_checkpoint(args.init_checkpoint, device="cpu")
        model = policy.base_model
        conditioner = policy.conditioner
        table = policy.token_table
        print(f"initialized TCA from {args.init_checkpoint}", flush=True)
    else:
        _, model, _ = load_base_model(args.base_config, args.base_checkpoint, device="cpu")
        table = ConditionTokenTable.from_file(args.token_assets)
        conditioner = TokenCrossAttentionConditioner(
            embed_dim=model.embed_dim,
            vocab_size=table.vocab_size,
            qwen_dim=table.qwen_dim,
            text_to_indices=table.text_to_indices,
            unk_indices=table.unk_indices,
            field_types=table.field_types,
            max_steps=table.max_steps,
            num_queries=args.num_queries,
            num_heads=args.num_heads,
            depth=args.depth,
            dropout=args.dropout,
            visual_token_dim=model.embed_dim,
            embedding=table.embedding,
        )
        policy = TCAPolicy(model, conditioner, table)

    dataset = create_jepa_dataset(config)
    task_names = list(dataset.task_names)
    missing = [name for name in task_names if name not in labels]
    if missing:
        raise SystemExit(f"labels missing tasks: {missing[:5]}")
    conditions = [labels[name] for name in task_names]

    model.to(device=device, dtype=torch.float32)
    conditioner.to(device=device, dtype=torch.float32)
    table.to(device) if hasattr(table, "to") else None
    parameters = select_trainable(model, conditioner)
    if not parameters:
        raise SystemExit("no trainable parameters")
    trainable_count = sum(p.numel() for p in parameters)
    print(
        f"TCA train: tasks={len(task_names)} samples={len(dataset)} demos={len(dataset.episodes)} "
        f"trainable_params={trainable_count} epochs={args.epochs} batch={args.batch_size} "
        f"lr={args.lr} conditioner_lr={args.conditioner_lr} device={device}",
        flush=True,
    )

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=config.system.get("pin_memory", True),
        drop_last=True,
        collate_fn=collate_fn,
        persistent_workers=args.num_workers > 0,
        prefetch_factor=config.system.get("prefetch_factor", 4) if args.num_workers > 0 else None,
    )
    batches_per_epoch = len(loader)
    if args.max_batches > 0:
        batches_per_epoch = min(batches_per_epoch, args.max_batches)
    total_steps = max(1, args.epochs * batches_per_epoch)

    base_parameters = [p for p in model.parameters() if p.requires_grad]
    condition_parameters = [p for p in conditioner.parameters() if p.requires_grad]
    betas = tuple(config.training.get("betas", (0.9, 0.99)))
    weight_decay = config.training.get("weight_decay", 0.01)
    optimizer = torch.optim.AdamW(
        [
            {"params": base_parameters, "lr": args.lr, "group_name": "base"},
            {"params": condition_parameters, "lr": args.conditioner_lr, "group_name": "conditioner"},
        ],
        betas=betas,
        weight_decay=weight_decay,
        fused=device.type == "cuda",
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step: 0.4
        + 0.6 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, step / max(1, total_steps)))),
    )
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    started = time.perf_counter()
    global_step = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        model.online_encoder.backbone.eval()
        conditioner.train()
        epoch_loss = 0.0
        batches = 0
        for batch_index, batch in enumerate(loader):
            if args.max_batches > 0 and batch_index >= args.max_batches:
                break
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                loss, info = tca_loss(policy, table, conditions, batch, config)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                parameters, config.training.get("grad_clip_norm", 1.0)
            )
            optimizer.step()
            scheduler.step()
            global_step += 1
            batches += 1
            epoch_loss += float(loss.detach())
            if batches == 1 or batches % args.log_every == 0:
                print(
                    f"epoch={epoch} step={global_step} loss={float(loss.detach()):.6f} "
                    f"action={float(info['current_action_loss']):.6f} "
                    f"next={float(info['next_action_loss']):.6f} "
                    f"future={float(info['future_feature_loss']):.6f} "
                    f"lr_base={optimizer.param_groups[0]['lr']:.2e} "
                    f"lr_cond={optimizer.param_groups[1]['lr']:.2e}",
                    flush=True,
                )
        if batches == 0:
            raise RuntimeError("no training batches")
        print(
            f"epoch={epoch}/{args.epochs} mean_loss={epoch_loss / batches:.6f}",
            flush=True,
        )

    metadata = {
        "arch": "tca",
        "base_config": str(args.base_config),
        "base_checkpoint": str(args.base_checkpoint),
        "base_checkpoint_sha256": file_sha256(args.base_checkpoint),
        "labels": str(args.labels),
        "token_assets": str(args.token_assets),
        "init_checkpoint": str(args.init_checkpoint) if args.init_checkpoint else None,
        "epochs": args.epochs,
        "global_step": global_step,
        "lr": args.lr,
        "conditioner_lr": args.conditioner_lr,
        "trainable_params": trainable_count,
        "trainable_base_prefixes": list(BASE_PREFIXES),
        "seconds": time.perf_counter() - started,
        "qwen_in_training_graph": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_tca_checkpoint(args.output, policy, metadata=metadata)
    args.output.with_suffix(".metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n"
    )
    print(f"Saved TCA checkpoint: {args.output}", flush=True)


if __name__ == "__main__":
    main()
