"""Train multi-view and/or temporal fusion modules on 40 tasks or adapt few-shot.

The base wrist-only action-native policy (from ``zeroshot_an_mlp``) is frozen.
For ``multiview`` a fresh agentview encoder (initialized from the wrist encoder)
and a gated cross-view fusion module are trained.  For ``temporal`` a short
history of wrist frames is fused by a small temporal module.  ``multi_temporal``
combines both.  ``--train-base`` additionally adapts the condition encoder,
wrist adapter and action head, mirroring the few-shot baseline recipe.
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

from experiments.qwen35_fusion.arch.data import collate_fn, create_arch_dataset  # noqa: E402
from experiments.qwen35_fusion.arch.multiview_policy import (  # noqa: E402
    build_policy_from_base,
    load_multiview_checkpoint,
    save_multiview_checkpoint,
)
from experiments.qwen35_fusion.arch.tasks import (  # noqa: E402
    ACTION_NATIVE_MLP_CHECKPOINT,
    LABELS_LIBERO90_V2,
    LABELS_TRAIN,
)
from experiments.qwen35_fusion.labels import load_condition_labels  # noqa: E402
from experiments.qwen35_fusion.training import load_fusion_checkpoint  # noqa: E402
from models.losses import action_regression_loss, feature_regression_loss  # noqa: E402
from utils.training import set_seed  # noqa: E402


def configure_data_dirs(config, data_root: Path | None) -> None:
    if data_root is None:
        return
    mapping = {}
    for suite in config.dataset.task_suites:
        for candidate in (data_root / f"{suite}_hdf5_224", data_root / suite):
            if candidate.is_dir():
                mapping[suite] = str(candidate)
                break
        else:
            raise SystemExit(f"Could not find converted data for {suite} under {data_root}")
    config.dataset.dataset_dirs = mapping


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["multiview", "temporal", "multi_temporal"], required=True)
    parser.add_argument("--data-config", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--labels", type=Path, default=LABELS_TRAIN)
    parser.add_argument("--base-fusion-checkpoint", type=Path, default=ACTION_NATIVE_MLP_CHECKPOINT)
    parser.add_argument("--init-checkpoint", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--history-len", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4, help="learning rate for the new fusion modules")
    parser.add_argument("--base-lr", type=float, default=2e-5)
    parser.add_argument("--interface-lr", type=float, default=1e-4)
    parser.add_argument("--future-loss-weight", type=float, default=0.0)
    parser.add_argument("--train-base", action="store_true", help="also adapt condition encoder, wrist adapter and action head")
    parser.add_argument("--seed", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-batches", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=20)
    args = parser.parse_args()

    set_seed(args.seed)
    data_config = OmegaConf.load(args.data_config)
    configure_data_dirs(data_config, args.data_root)
    labels = load_condition_labels(args.labels)
    base_labels = {
        **load_condition_labels(LABELS_TRAIN),
        **load_condition_labels(LABELS_LIBERO90_V2),
    }

    if args.init_checkpoint is not None:
        config, policy, _, init_metadata = load_multiview_checkpoint(
            args.init_checkpoint, device="cpu"
        )
        base_model = policy.base_model
        encoder = policy.condition_encoder
        print(f"initialized {args.mode} policy from {args.init_checkpoint}", flush=True)
    else:
        config, base_model, encoder, _, _ = load_fusion_checkpoint(
            args.base_fusion_checkpoint, map_location="cpu"
        )
        policy = build_policy_from_base(
            config,
            base_model,
            encoder,
            args.mode,
            camera_names=(
                ("robot0_eye_in_hand", "agentview")
                if args.mode in ("multiview", "multi_temporal")
                else ("robot0_eye_in_hand",)
            ),
            history_len=1 if args.mode == "multiview" else args.history_len,
        )
    camera_names = tuple(policy.camera_names)
    history_len = int(policy.history_len)
    dataset = create_arch_dataset(
        data_config,
        history=history_len,
        require_rewards=False,
        camera_names=camera_names,
    )
    task_names = list(dataset.task_names)
    missing = [name for name in task_names if name not in labels]
    if missing:
        raise SystemExit(f"labels missing tasks: {missing[:5]}")
    conditions = [labels[name] for name in task_names]
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    policy.to(device)

    # Freeze everything, then unfreeze the new fusion modules and (optionally) a
    # small matched subset of base modules for few-shot adaptation.
    for parameter in policy.parameters():
        parameter.requires_grad_(False)
    new_names = tuple(policy.new_module_names)
    new_params = []
    for name, parameter in policy.named_parameters():
        if name.startswith(new_names) and ".backbone." not in name:
            parameter.requires_grad_(True)
            new_params.append(parameter)
    base_params = []
    interface_params = []
    if args.train_base:
        for name, parameter in base_model.named_parameters():
            if name.startswith((
                "online_encoder.adapter",
                "action_mlp",
                "action_output_norm",
                "action_output",
            )):
                parameter.requires_grad_(True)
                base_params.append(parameter)
        for parameter in encoder.parameters():
            parameter.requires_grad_(True)
            interface_params.append(parameter)
    if not new_params:
        raise SystemExit("no trainable new fusion parameters")
    trainable = new_params + base_params + interface_params
    print(
        f"{args.mode} train: tasks={len(task_names)} samples={len(dataset)} demos={len(dataset.episodes)} "
        f"new_params={sum(p.numel() for p in new_params)} base_params={sum(p.numel() for p in base_params)} "
        f"interface_params={sum(p.numel() for p in interface_params)} epochs={args.epochs} "
        f"batch={args.batch_size} lr={args.lr} history={history_len} cameras={camera_names} device={device}",
        flush=True,
    )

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
    total_steps = max(1, args.epochs * batches_per_epoch)
    groups = [{"params": new_params, "lr": args.lr, "group_name": "new"}]
    if base_params:
        groups.append({"params": base_params, "lr": args.base_lr, "group_name": "base"})
    if interface_params:
        groups.append({"params": interface_params, "lr": args.interface_lr, "group_name": "interface"})
    optimizer = torch.optim.AdamW(
        groups,
        betas=tuple(config.training.get("betas", (0.9, 0.99))),
        weight_decay=config.training.get("weight_decay", 0.01),
        fused=device.type == "cuda",
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step: 0.4
        + 0.6 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, step / max(1, total_steps)))),
    )
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    loss_type = config.training.action_loss
    use_action_mask = config.training.get("use_action_mask", True)
    gripper_weight = config.training.get("gripper_loss_weight", 1.0)
    lambda_next = float(config.training.get("lambda_next_action", 1.0))
    future_loss_type = config.training.future_feature_loss

    started = time.perf_counter()
    global_step = 0
    for epoch in range(1, args.epochs + 1):
        policy.train()
        base_model.online_encoder.backbone.eval()
        if hasattr(policy, "agentview_encoder"):
            policy.agentview_encoder.backbone.eval()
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
                if args.future_loss_weight > 0.0:
                    future_loss = feature_regression_loss(
                        output["future_features_prediction"],
                        output["future_features"].detach(),
                        batch["future_observation_mask"].to(device),
                        future_loss_type,
                    )
                    total_loss = total_loss + args.future_loss_weight * future_loss
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            scheduler.step()
            global_step += 1
            batches += 1
            epoch_loss += float(total_loss.detach())
            if batches == 1 or batches % args.log_every == 0:
                extra = f" future={float(future_loss.detach()):.5f}" if future_loss is not None else ""
                print(
                    f"epoch={epoch} step={global_step} loss={float(total_loss.detach()):.5f} "
                    f"action={float(current_loss.detach()):.5f} next={float(next_loss.detach()):.5f}"
                    f"{extra} lr_new={optimizer.param_groups[0]['lr']:.2e}",
                    flush=True,
                )
        if batches == 0:
            raise RuntimeError("no training batches")
        print(f"epoch={epoch}/{args.epochs} mean_loss={epoch_loss / batches:.5f}", flush=True)

    metadata = {
        "arch": args.mode,
        "base_fusion_checkpoint": str(args.base_fusion_checkpoint),
        "init_checkpoint": str(args.init_checkpoint) if args.init_checkpoint else None,
        "data_config": str(args.data_config),
        "data_root": str(args.data_root) if args.data_root else None,
        "labels": str(args.labels),
        "epochs": args.epochs,
        "global_step": global_step,
        "lr": args.lr,
        "base_lr": args.base_lr,
        "interface_lr": args.interface_lr,
        "train_base": args.train_base,
        "future_loss_weight": args.future_loss_weight,
        "new_params": sum(p.numel() for p in new_params),
        "base_params": sum(p.numel() for p in base_params),
        "interface_params": sum(p.numel() for p in interface_params),
        "camera_names": list(camera_names),
        "history_len": history_len,
        "seconds": time.perf_counter() - started,
        "qwen_in_training_graph": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_multiview_checkpoint(
        args.output,
        policy,
        config,
        base_task_names=list(base_model.task_names),
        base_labels=base_labels,
        mode=args.mode,
        metadata=metadata,
    )
    args.output.with_suffix(".metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n"
    )
    print(f"Saved {args.mode} checkpoint: {args.output}", flush=True)


if __name__ == "__main__":
    main()
