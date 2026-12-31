"""Train the flow-matching action expert + V/Q value expert on 40 tasks.

The base wrist encoder, condition interface, task projection and normalization
statistics are taken from the action-native MLP fusion checkpoint and frozen by
default.  The flow head is trained with conditional rectified-flow matching on
normalized 16x7 action chunks; the V/Q value expert is trained on reward-derived
return-to-go / success / progress targets from the converted multi-view data.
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
from experiments.qwen35_fusion.arch.flow_value import (  # noqa: E402
    FlowActionHead,
    FlowVQPolicy,
    ValueExpert,
    load_flow_checkpoint,
    save_flow_checkpoint,
)
from experiments.qwen35_fusion.arch.tasks import (  # noqa: E402
    ACTION_NATIVE_MLP_CHECKPOINT,
    LABELS_TRAIN,
    RUNS_ROOT,
)
from experiments.qwen35_fusion.labels import load_condition_labels  # noqa: E402
from experiments.qwen35_fusion.training import load_fusion_checkpoint  # noqa: E402
from utils.training import set_seed  # noqa: E402


def configure_data_dirs(config, data_root: Path | None) -> None:
    if data_root is None:
        return
    mapping = {}
    for suite in config.dataset.task_suites:
        for candidate in (
            data_root / f"{suite}_hdf5_224",
            data_root / suite,
        ):
            if candidate.is_dir():
                mapping[suite] = str(candidate)
                break
        else:
            raise SystemExit(f"Could not find converted data directory for {suite} under {data_root}")
    config.dataset.dataset_dirs = mapping


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-config", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--labels", type=Path, default=LABELS_TRAIN)
    parser.add_argument("--base-checkpoint", type=Path, default=ACTION_NATIVE_MLP_CHECKPOINT)
    parser.add_argument("--init-checkpoint", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--flow-lr", type=float, default=2e-4)
    parser.add_argument("--value-lr", type=float, default=2e-4)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--interface-lr", type=float, default=1e-4)
    parser.add_argument("--value-weight", type=float, default=0.1)
    parser.add_argument("--value-target", choices=["return_to_go", "success_to_go", "progress"], default="return_to_go")
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--hidden-dim", type=int, default=1024)
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--time-dim", type=int, default=128)
    parser.add_argument("--value-hidden-dim", type=int, default=512)
    parser.add_argument("--value-depth", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--flow-steps", type=int, default=8)
    parser.add_argument("--train-base", action="store_true", help="also train condition encoder, wrist adapter and task_projection (few-shot adaptation)")
    parser.add_argument("--seed", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-batches", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=20)
    args = parser.parse_args()

    set_seed(args.seed)
    data_config = OmegaConf.load(args.data_config)
    configure_data_dirs(data_config, args.data_root)
    dataset = create_arch_dataset(
        data_config,
        history=1,
        require_rewards=True,
        camera_names=("robot0_eye_in_hand",),
        gamma=args.gamma,
    )
    labels = load_condition_labels(args.labels)
    task_names = list(dataset.task_names)
    missing = [name for name in task_names if name not in labels]
    if missing:
        raise SystemExit(f"labels missing tasks: {missing[:5]}")
    conditions = [labels[name] for name in task_names]
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    if args.init_checkpoint is not None:
        _, policy, _ = load_flow_checkpoint(args.init_checkpoint, device="cpu")
        base_model = policy.base_model
        encoder = policy.condition_encoder
        flow_head = policy.flow_head
        value_expert = policy.value_expert
        print(f"initialized flow policy from {args.init_checkpoint}", flush=True)
    else:
        _, base_model, encoder, _, _ = load_fusion_checkpoint(
            args.base_checkpoint, map_location="cpu"
        )
        context_dim = base_model.action_mlp_input_dim
        flow_head = FlowActionHead(
            context_dim=context_dim,
            action_chunk_size=base_model.action_chunk_size,
            action_dim=base_model.action_dim,
            hidden_dim=args.hidden_dim,
            depth=args.depth,
            time_dim=args.time_dim,
            dropout=args.dropout,
        )
        value_expert = ValueExpert(
            context_dim=context_dim,
            action_chunk_size=base_model.action_chunk_size,
            action_dim=base_model.action_dim,
            hidden_dim=args.value_hidden_dim,
            depth=args.value_depth,
            dropout=0.0,
        )
        policy = FlowVQPolicy(
            base_model=base_model,
            condition_encoder=encoder,
            flow_head=flow_head,
            value_expert=value_expert,
            flow_steps=args.flow_steps,
            num_samples=1,
            selection="q",
        )

    if value_expert is None:
        raise SystemExit("flow training requires a ValueExpert")
    policy.to(device)
    for parameter in base_model.parameters():
        parameter.requires_grad_(False)
    for parameter in encoder.parameters():
        parameter.requires_grad_(False)
    flow_params = list(flow_head.parameters())
    value_params = list(value_expert.parameters())
    base_params: list[torch.nn.Parameter] = []
    interface_params: list[torch.nn.Parameter] = []
    if args.train_base:
        for name, parameter in base_model.named_parameters():
            if name.startswith(("online_encoder.adapter", "task_projection")):
                parameter.requires_grad_(True)
                base_params.append(parameter)
        for parameter in encoder.parameters():
            parameter.requires_grad_(True)
            interface_params.append(parameter)
    trainable = (
        flow_params
        + value_params
        + base_params
        + interface_params
    )
    print(
        f"flow train: tasks={len(task_names)} samples={len(dataset)} demos={len(dataset.episodes)} "
        f"flow_params={sum(p.numel() for p in flow_params)} value_params={sum(p.numel() for p in value_params)} "
        f"base_params={sum(p.numel() for p in base_params)} interface_params={sum(p.numel() for p in interface_params)} "
        f"epochs={args.epochs} batch={args.batch_size} flow_lr={args.flow_lr} device={device}",
        flush=True,
    )
    if not flow_params:
        raise SystemExit("flow head has no trainable parameters")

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
    groups = [
        {"params": flow_params, "lr": args.flow_lr, "group_name": "flow"},
        {"params": value_params, "lr": args.value_lr, "group_name": "value"},
    ]
    if base_params:
        groups.append({"params": base_params, "lr": args.lr, "group_name": "base"})
    if interface_params:
        groups.append({"params": interface_params, "lr": args.interface_lr, "group_name": "interface"})
    optimizer = torch.optim.AdamW(
        groups, betas=(0.9, 0.99), weight_decay=0.01, fused=device.type == "cuda"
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
        policy.train()
        base_model.online_encoder.backbone.eval()
        encoder.eval()
        base_model.eval()
        epoch_loss = 0.0
        batches = 0
        for batch_index, batch in enumerate(loader):
            if args.max_batches > 0 and batch_index >= args.max_batches:
                break
            task_ids = batch["task_id"].to(device).long()
            condition_batch = [conditions[int(index)] for index in task_ids.tolist()]
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                context = policy.build_context(
                    batch["pixel_values"].to(device), batch["state"].to(device), condition_batch
                )
                actions = base_model.normalize_action(batch["action_sequence"].to(device))
                flow_loss, flow_info = flow_head.flow_matching_loss(
                    context, actions, batch["action_mask"].to(device)
                )
                target = batch[args.value_target].to(device).float()
                v_pred = value_expert.forward_v(context)
                q_pred = value_expert.forward_q(context, actions)
                v_loss = value_expert.v_loss(v_pred, target)
                q_loss = value_expert.q_loss(q_pred, target)
                loss = flow_loss + args.value_weight * (v_loss + q_loss)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            scheduler.step()
            global_step += 1
            batches += 1
            epoch_loss += float(loss.detach())
            if batches == 1 or batches % args.log_every == 0:
                print(
                    f"epoch={epoch} step={global_step} loss={float(loss.detach()):.5f} "
                    f"flow={float(flow_loss.detach()):.5f} v={float(v_loss.detach()):.5f} "
                    f"q={float(q_loss.detach()):.5f} lr_flow={optimizer.param_groups[0]['lr']:.2e}",
                    flush=True,
                )
        if batches == 0:
            raise RuntimeError("no training batches")
        print(f"epoch={epoch}/{args.epochs} mean_loss={epoch_loss / batches:.5f}", flush=True)

    metadata = {
        "arch": "flowvq",
        "base_checkpoint": str(args.base_checkpoint),
        "init_checkpoint": str(args.init_checkpoint) if args.init_checkpoint else None,
        "data_config": str(args.data_config),
        "data_root": str(args.data_root) if args.data_root else None,
        "labels": str(args.labels),
        "epochs": args.epochs,
        "global_step": global_step,
        "flow_lr": args.flow_lr,
        "value_lr": args.value_lr,
        "lr": args.lr,
        "interface_lr": args.interface_lr,
        "value_target": args.value_target,
        "gamma": args.gamma,
        "train_base": args.train_base,
        "flow_steps": args.flow_steps,
        "flow_params": sum(p.numel() for p in flow_params),
        "value_params": sum(p.numel() for p in value_params),
        "base_params": sum(p.numel() for p in base_params),
        "interface_params": sum(p.numel() for p in interface_params),
        "seconds": time.perf_counter() - started,
        "qwen_in_training_graph": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_flow_checkpoint(args.output, policy, metadata=metadata)
    args.output.with_suffix(".metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n"
    )
    print(f"Saved flow checkpoint: {args.output}", flush=True)


if __name__ == "__main__":
    main()
