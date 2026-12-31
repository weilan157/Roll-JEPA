"""Train the adapter-centric architecture on 40 tasks or k-shot views.

The base ResNet-18 backbone and action MLP are loaded from the Roll-JEPA
epoch-45 checkpoint; the Qwen condition encoder is initialized from the
distilled 40-task interface.  Only the modules selected by the architecture
mode are trained:

* adapter_mode=base|conditioned   -- visual adapter (main transfer module)
* interface                       -- structured Qwen condition encoder
* action_mode=full|residual|frozen -- stable action module (head or residual)

The ResNet-18 backbone is always frozen.  See ``ADAPTER_CENTRIC_ARCH.md``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.qwen35_fusion.arch.adapter_centric import (  # noqa: E402
    ACTION_MODES,
    ADAPTER_MODES,
    build_adapter_centric_policy,
    save_adapter_centric_checkpoint,
    select_adapter_centric_parameters,
)
from experiments.qwen35_fusion.arch.data import (  # noqa: E402
    collate_fn,
    create_arch_dataset,
)
from experiments.qwen35_fusion.arch.tasks import (  # noqa: E402
    BASE_CHECKPOINT,
    BASE_INTERFACE,
    LABELS_LIBERO90_V2,
)
from experiments.qwen35_fusion.interface import expand_object_vocab  # noqa: E402
from experiments.qwen35_fusion.labels import load_condition_labels  # noqa: E402
from experiments.qwen35_fusion.model_io import file_sha256, load_base_model  # noqa: E402
from experiments.qwen35_fusion.training import load_interface_checkpoint  # noqa: E402
from models.losses import action_regression_loss, feature_regression_loss  # noqa: E402
from utils.training import set_seed  # noqa: E402


def _set_train_mode(policy, action_mode: str) -> None:
    """Keep frozen base modules deterministic during adaptation.

    The ResNet-18 backbone always stays in eval mode (frozen BatchNorm).  When
    the action MLP is frozen (residual/frozen modes), its dropout is disabled so
    the stable base is a deterministic teacher; the residual branch keeps its
    own dropout and stays in train mode.
    """
    policy.train()
    policy.base_model.online_encoder.backbone.eval()
    policy.base_model.future_feature_mlp.eval()
    policy.base_model.future_feature_output_norm.eval()
    policy.base_model.future_feature_output.eval()
    policy.base_model.future_action_projection.eval()
    if action_mode != "full":
        policy.base_model.action_mlp.eval()
        policy.base_model.action_output_norm.eval()
        policy.base_model.action_output.eval()


def _parameter_count(parameters) -> int:
    return int(sum(parameter.numel() for parameter in parameters))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-config", type=Path, required=True)
    parser.add_argument("--base-checkpoint", type=Path, default=BASE_CHECKPOINT)
    parser.add_argument("--interface", type=Path, default=BASE_INTERFACE)
    parser.add_argument("--labels", type=Path, default=LABELS_LIBERO90_V2)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--adapter-mode", choices=list(ADAPTER_MODES), default="conditioned")
    parser.add_argument("--action-mode", choices=list(ACTION_MODES), default="residual")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--adapter-lr", type=float, default=1e-4)
    parser.add_argument("--interface-lr", type=float, default=1e-4)
    parser.add_argument("--action-lr", type=float, default=2e-5)
    parser.add_argument("--residual-lr", type=float, default=2e-5)
    parser.add_argument("--lowrank-lr", type=float, default=1e-4)
    parser.add_argument("--lowrank-rank", type=int, default=32)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--future-loss-weight", type=float, default=None,
                        help="override config training.lambda_future_feature")
    parser.add_argument("--adapter-hidden-dim", type=int, default=256)
    parser.add_argument("--adapter-max-tokens", type=int, default=49)
    parser.add_argument("--adapter-use-position", action=argparse.BooleanOptionalAction, default=True,
                        help="enable learned 7x7 grid position embeddings in CVA")
    parser.add_argument("--adapter-use-film", action=argparse.BooleanOptionalAction, default=True,
                        help="enable condition FiLM in CVA")
    parser.add_argument("--adapter-use-query", action=argparse.BooleanOptionalAction, default=True,
                        help="enable condition query offset in CVA")
    parser.add_argument("--residual-hidden-dim", type=int, default=256)
    parser.add_argument("--residual-mid-dim", type=int, default=512)
    parser.add_argument("--residual-gate-init", type=float, default=1.0)
    parser.add_argument("--action-use-hidden", action=argparse.BooleanOptionalAction, default=True,
                        help="use the low-rank hidden residual in StableActionAdapter")
    parser.add_argument("--action-use-output", action=argparse.BooleanOptionalAction, default=True,
                        help="use the low-rank output residual in StableActionAdapter")
    parser.add_argument("--seed", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-batches", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=20)
    args = parser.parse_args()

    set_seed(args.seed)
    config, base_model, _ = load_base_model(
        args.base_config, args.base_checkpoint, device="cpu"
    )
    encoder, _ = load_interface_checkpoint(args.interface, map_location="cpu")
    if getattr(encoder, "encoder_type", "mlp") != "mlp":
        raise SystemExit("adapter-centric training expects the distilled MLP interface")
    labels = load_condition_labels(args.labels)

    dataset = create_arch_dataset(
        config,
        history=1,
        require_rewards=False,
        camera_names=("robot0_eye_in_hand",),
    )
    task_names = list(dataset.task_names)
    missing = [name for name in task_names if name not in labels]
    if missing:
        raise SystemExit(f"labels missing tasks: {missing[:5]}")
    conditions = [labels[name] for name in task_names]
    encoder = expand_object_vocab(encoder, conditions)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    policy = build_adapter_centric_policy(
        config,
        base_model,
        encoder,
        adapter_mode=args.adapter_mode,
        action_mode=args.action_mode,
        adapter_kwargs={
            "condition_dim": int(encoder.embed_dim),
            "hidden_dim": args.adapter_hidden_dim,
            "max_position_tokens": args.adapter_max_tokens,
            "dropout": float(config.model.vision_dropout),
            "use_position": bool(args.adapter_use_position),
            "use_film": bool(args.adapter_use_film),
            "use_query": bool(args.adapter_use_query),
        },
        residual_kwargs={
            "hidden_dim": args.residual_hidden_dim,
            "mid_dim": args.residual_mid_dim,
            "dropout": float(config.model.action_dropout),
            "init_gate": args.residual_gate_init,
        },
        action_adapter_kwargs={
            "rank": args.lowrank_rank,
            "dropout": float(config.model.action_dropout),
            "use_hidden": bool(args.action_use_hidden),
            "use_output": bool(args.action_use_output),
        },
    )
    policy.to(device)
    groups = select_adapter_centric_parameters(policy)
    group_lrs = {
        "interface": args.interface_lr,
        "adapter": args.adapter_lr,
        "action": args.action_lr,
        "residual": args.residual_lr,
        "lowrank": args.lowrank_lr,
    }
    opt_groups = []
    for name, parameters in groups.items():
        if not parameters:
            continue
        opt_groups.append({
            "params": parameters,
            "lr": float(group_lrs[name]),
            "group_name": name,
        })
    if not opt_groups:
        raise SystemExit("no trainable parameters selected")
    trainable = [parameter for group in opt_groups for parameter in group["params"]]

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
        collate_fn=collate_fn,
        persistent_workers=args.num_workers > 0,
        prefetch_factor=4 if args.num_workers > 0 else None,
    )
    batches_per_epoch = len(loader)
    if args.max_batches > 0:
        batches_per_epoch = min(batches_per_epoch, args.max_batches)
    if batches_per_epoch <= 0:
        raise SystemExit("no training batches produced")
    total_steps = max(1, args.epochs * batches_per_epoch)
    optimizer = torch.optim.AdamW(
        opt_groups,
        betas=tuple(config.training.get("betas", (0.9, 0.99))),
        weight_decay=args.weight_decay,
        fused=device.type == "cuda",
    )
    # Same cosine shape as the existing fusion few-shot recipe (floor 0.4).
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step: 0.4
        + 0.6 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, step / max(1, total_steps)))),
    )

    loss_type = config.training.action_loss
    use_action_mask = bool(config.training.get("use_action_mask", True))
    gripper_weight = float(config.training.get("gripper_loss_weight", 1.0))
    lambda_next = float(config.training.get("lambda_next_action", 1.0))
    future_loss_weight = (
        float(args.future_loss_weight)
        if args.future_loss_weight is not None
        else float(config.training.get("lambda_future_feature", 1.0))
    )
    future_loss_type = config.training.future_feature_loss
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    counts = {name: _parameter_count(parameters) for name, parameters in groups.items()}
    print(
        f"adapter-centric train: tasks={len(task_names)} samples={len(dataset)} "
        f"demos={len(dataset.episodes)} adapter_mode={args.adapter_mode} "
        f"action_mode={args.action_mode} groups={ {k: v for k, v in counts.items() if v} } "
        f"trainable={_parameter_count(trainable)} epochs={args.epochs} "
        f"batch={args.batch_size} lrs={ {k: v for k, v in group_lrs.items() if counts.get(k)} } "
        f"future_weight={future_loss_weight} device={device}",
        flush=True,
    )

    started = time.perf_counter()
    global_step = 0
    for epoch in range(1, args.epochs + 1):
        _set_train_mode(policy, args.action_mode)
        epoch_loss = 0.0
        batches = 0
        for batch_index, batch in enumerate(loader):
            if args.max_batches > 0 and batch_index >= args.max_batches:
                break
            task_ids = batch["task_id"].to(device).long()
            condition_batch = [conditions[int(index)] for index in task_ids.tolist()]
            pixel_values = batch["pixel_values"].to(device)
            future_pixel_values = batch["future_pixel_values"].to(device)
            state = batch["state"].to(device) if base_model.use_proprio else None
            future_state = batch["future_state"].to(device) if base_model.use_proprio else None
            actions = base_model.normalize_action(batch["action_sequence"].to(device))
            next_actions = base_model.normalize_action(batch["next_action_sequence"].to(device))
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                output = policy.forward_for_training(
                    pixel_values,
                    state,
                    condition_batch,
                    future_pixel_values=future_pixel_values,
                    future_state=future_state,
                    action_sequence=actions,
                )
                current_loss = action_regression_loss(
                    output["action"], actions, batch["action_mask"].to(device),
                    loss_type, use_action_mask, gripper_weight,
                )
                next_loss = action_regression_loss(
                    output["next_action"], next_actions, batch["next_action_mask"].to(device),
                    loss_type, use_action_mask, gripper_weight,
                )
                total_loss = current_loss + lambda_next * next_loss
                future_loss = None
                if future_loss_weight > 0.0:
                    future_loss = feature_regression_loss(
                        output["future_features_prediction"],
                        output["future_features"],
                        batch["future_observation_mask"].to(device),
                        future_loss_type,
                    )
                    total_loss = total_loss + future_loss_weight * future_loss
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            scheduler.step()
            global_step += 1
            batches += 1
            epoch_loss += float(total_loss.detach())
            if batches == 1 or batches % args.log_every == 0:
                extra = (
                    f" future={float(future_loss.detach()):.6f}"
                    if future_loss is not None else ""
                )
                lrs = " ".join(
                    f"lr_{group['group_name']}={group['lr']:.2e}" for group in opt_groups
                )
                print(
                    f"epoch={epoch} step={global_step} loss={float(total_loss.detach()):.6f} "
                    f"action={float(current_loss.detach()):.6f} "
                    f"next={float(next_loss.detach()):.6f}{extra} {lrs}",
                    flush=True,
                )
        if batches == 0:
            raise RuntimeError("no training batches")
        print(
            f"epoch={epoch}/{args.epochs} mean_loss={epoch_loss / batches:.6f} "
            f"seconds={time.perf_counter() - started:.1f}",
            flush=True,
        )

    metadata = {
        "arch": "adapter_centric",
        "adapter_mode": args.adapter_mode,
        "action_mode": args.action_mode,
        "base_checkpoint": str(args.base_checkpoint),
        "base_checkpoint_sha256": file_sha256(args.base_checkpoint),
        "interface": str(args.interface),
        "interface_sha256": file_sha256(args.interface),
        "labels": str(args.labels),
        "data_config": str(args.base_config),
        "epochs": args.epochs,
        "global_step": global_step,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "adapter_lr": args.adapter_lr,
        "interface_lr": args.interface_lr,
        "action_lr": args.action_lr,
        "residual_lr": args.residual_lr,
        "lowrank_lr": args.lowrank_lr,
        "lowrank_rank": args.lowrank_rank,
        "adapter_use_position": args.adapter_use_position,
        "adapter_use_film": args.adapter_use_film,
        "adapter_use_query": args.adapter_use_query,
        "action_use_hidden": args.action_use_hidden,
        "action_use_output": args.action_use_output,
        "weight_decay": args.weight_decay,
        "future_loss_weight": future_loss_weight,
        "param_counts": {name: count for name, count in counts.items() if count},
        "trainable_params": _parameter_count(trainable),
        "camera_names": list(policy.camera_names),
        "history_len": int(policy.history_len),
        "qwen_in_training_graph": False,
        "seconds": time.perf_counter() - started,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_adapter_centric_checkpoint(
        args.output,
        policy,
        config,
        task_names=task_names,
        labels=labels,
        metadata=metadata,
    )
    args.output.with_suffix(".metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n"
    )
    print(f"Saved adapter-centric checkpoint: {args.output}", flush=True)
    dataset.close()


if __name__ == "__main__":
    main()
