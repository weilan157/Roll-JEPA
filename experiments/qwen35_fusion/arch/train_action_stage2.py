"""Stage-2 action-head calibration after adapter-first adaptation.

This implements the second half of the role-aligned protocol implied by the
module-responsibility diagram:

1. Stage 1 trains the *visual adapter* (the primary transfer module) with the
   action head frozen (that checkpoint is produced by
   ``train_adapter_centric.py --action-mode frozen``).
2. Stage 2, implemented here, freezes the adapter and condition interface and
   lightly calibrates the full action MLP (the stable-gain module) for a small
   number of epochs.

Only the action-head parameters are optimized in stage 2; the ResNet-18
backbone, visual adapter, condition encoder and future-feature branch stay
frozen.  The resulting checkpoint is still a normal adapter-centric checkpoint
and can be evaluated with ``eval_arch.py``.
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
    StableActionResidual,
    load_adapter_centric_checkpoint,
    save_adapter_centric_checkpoint,
)
from experiments.qwen35_fusion.arch.data import (  # noqa: E402
    collate_fn,
    create_arch_dataset,
)
from experiments.qwen35_fusion.labels import load_condition_labels  # noqa: E402
from models.losses import action_regression_loss, feature_regression_loss  # noqa: E402
from utils.training import set_seed  # noqa: E402

_ACTION_PREFIXES = ("action_mlp", "action_output_norm", "action_output")


def _set_train_mode(policy) -> None:
    """Action module train; all frozen modules deterministic."""
    policy.train()
    policy.base_model.online_encoder.backbone.eval()
    policy.base_model.future_feature_mlp.eval()
    policy.base_model.future_feature_output_norm.eval()
    policy.base_model.future_feature_output.eval()
    policy.base_model.future_action_projection.eval()
    policy.condition_encoder.eval()
    if policy.adapter_mode == "conditioned":
        policy.visual_adapter.eval()
    else:
        policy.base_model.online_encoder.adapter.eval()
    if policy.action_mode == "full":
        policy.base_model.action_mlp.train()
        policy.base_model.action_output_norm.train()
        policy.base_model.action_output.train()
        if policy.action_residual is not None:
            policy.action_residual.eval()
    else:
        policy.base_model.action_mlp.eval()
        policy.base_model.action_output_norm.eval()
        policy.base_model.action_output.eval()
        if policy.action_residual is not None:
            policy.action_residual.train()


def _parameter_count(parameters) -> int:
    return int(sum(parameter.numel() for parameter in parameters))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--init-checkpoint", type=Path, required=True,
                        help="stage-1 adapter-centric checkpoint")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--labels", type=Path, default=None,
                        help="optional label file overriding checkpoint labels")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--action-lr", type=float, default=2e-5)
    parser.add_argument("--residual", action="store_true",
                        help="stage 2 trains a fresh StableActionResidual on the frozen action MLP")
    parser.add_argument("--residual-hidden-dim", type=int, default=256)
    parser.add_argument("--residual-mid-dim", type=int, default=512)
    parser.add_argument("--residual-gate-init", type=float, default=1.0)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--future-loss-weight", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-batches", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=20)
    args = parser.parse_args()

    set_seed(args.seed)
    config, policy, checkpoint_labels, stage1_metadata = load_adapter_centric_checkpoint(
        args.init_checkpoint, device="cpu"
    )
    if policy.action_residual is not None:
        raise SystemExit(
            "stage-2 checkpoint must not already contain an action residual"
        )
    for parameter in policy.parameters():
        parameter.requires_grad_(False)
    if args.residual:
        # Add a fresh stable residual after adapter-first adaptation.
        residual = StableActionResidual(
            int(policy.base_model.action_mlp_input_dim),
            int(policy.base_model.action_chunk_size * policy.base_model.action_dim),
            hidden_dim=args.residual_hidden_dim,
            mid_dim=args.residual_mid_dim,
            dropout=float(config.model.action_dropout),
            init_gate=args.residual_gate_init,
        )
        policy.action_residual = residual
        policy.action_mode = "residual"
        action_params = list(residual.parameters())
    else:
        # Switch the policy from its frozen action mode to full-head mode so the
        # action MLP can be trained while the adapter/interface stay frozen.
        policy.action_mode = "full"
        action_params = [
            parameter
            for name, parameter in policy.base_model.named_parameters()
            if any(name == prefix or name.startswith(prefix + ".") for prefix in _ACTION_PREFIXES)
        ]
    for parameter in action_params:
        parameter.requires_grad_(True)
    if not action_params:
        raise SystemExit("no action-head or residual parameters found")

    if args.labels is not None:
        labels = load_condition_labels(args.labels)
    else:
        labels = checkpoint_labels
    if not labels:
        raise SystemExit("checkpoint has no labels; provide --labels")
    # Rebuild the dataset from the checkpoint config (same k-shot view).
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
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    policy.to(device)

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
        action_params,
        lr=args.action_lr,
        betas=tuple(config.training.get("betas", (0.9, 0.99))),
        weight_decay=args.weight_decay,
        fused=device.type == "cuda",
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step: 0.4
        + 0.6 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, step / max(1, total_steps)))),
    )

    loss_type = config.training.action_loss
    use_action_mask = bool(config.training.get("use_action_mask", True))
    gripper_weight = float(config.training.get("gripper_loss_weight", 1.0))
    lambda_next = float(config.training.get("lambda_next_action", 1.0))
    future_loss_weight = float(args.future_loss_weight)
    future_loss_type = config.training.future_feature_loss
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    print(
        f"stage2 action calibration: adapter_mode={policy.adapter_mode} "
        f"action_mode={policy.action_mode} tasks={len(task_names)} samples={len(dataset)} "
        f"action_params={_parameter_count(action_params)} epochs={args.epochs} "
        f"batch={args.batch_size} action_lr={args.action_lr} device={device}",
        flush=True,
    )
    started = time.perf_counter()
    global_step = 0
    for epoch in range(1, args.epochs + 1):
        _set_train_mode(policy)
        epoch_loss = 0.0
        batches = 0
        for batch_index, batch in enumerate(loader):
            if args.max_batches > 0 and batch_index >= args.max_batches:
                break
            task_ids = batch["task_id"].to(device).long()
            condition_batch = [conditions[int(index)] for index in task_ids.tolist()]
            pixel_values = batch["pixel_values"].to(device)
            future_pixel_values = batch["future_pixel_values"].to(device)
            state = batch["state"].to(device) if policy.base_model.use_proprio else None
            future_state = batch["future_state"].to(device) if policy.base_model.use_proprio else None
            actions = policy.base_model.normalize_action(batch["action_sequence"].to(device))
            next_actions = policy.base_model.normalize_action(
                batch["next_action_sequence"].to(device)
            )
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
                    output["next_action"], next_actions,
                    batch["next_action_mask"].to(device),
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
            torch.nn.utils.clip_grad_norm_(action_params, 1.0)
            optimizer.step()
            scheduler.step()
            global_step += 1
            batches += 1
            epoch_loss += float(total_loss.detach())
            if batches == 1 or batches % args.log_every == 0:
                print(
                    f"stage2 epoch={epoch} step={global_step} "
                    f"loss={float(total_loss.detach()):.6f} "
                    f"action={float(current_loss.detach()):.6f} "
                    f"next={float(next_loss.detach()):.6f} "
                    f"lr={optimizer.param_groups[0]['lr']:.2e}",
                    flush=True,
                )
        if batches == 0:
            raise RuntimeError("no training batches")
        print(
            f"stage2 epoch={epoch}/{args.epochs} mean_loss={epoch_loss / batches:.6f} "
            f"seconds={time.perf_counter() - started:.1f}",
            flush=True,
        )

    metadata = {
        "arch": "adapter_centric",
        "protocol": "adapter_first_then_action_calibration",
        "adapter_mode": policy.adapter_mode,
        "action_mode": policy.action_mode,
        "init_checkpoint": str(args.init_checkpoint),
        "stage1_metadata": {
            key: value for key, value in (stage1_metadata or {}).items()
            if isinstance(value, (str, int, float, bool, type(None)))
        },
        "labels": str(args.labels) if args.labels else None,
        "stage2_epochs": args.epochs,
        "stage2_global_step": global_step,
        "stage2_action_lr": args.action_lr,
        "stage2_batch_size": args.batch_size,
        "stage2_seed": args.seed,
        "stage2_future_loss_weight": future_loss_weight,
        "stage2_trainable_params": _parameter_count(action_params),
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
    print(f"Saved stage-2 checkpoint: {args.output}", flush=True)
    dataset.close()


if __name__ == "__main__":
    main()
