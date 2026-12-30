"""Train the Qwen3.5 structured-condition interface offline.

Modes:
  distill  - fit the interface to existing 40-task embeddings (no demos needed)
  finetune - action-supervised fine-tuning with structured conditions on demos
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

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataloader.libero_dataset import collate_fn, create_jepa_dataset  # noqa: E402
from experiments.qwen35_fusion.interface import (  # noqa: E402
    AdditiveConditionEncoder,
    StructuredConditionEncoder,
    build_object_vocab,
    expand_object_vocab,
)
from experiments.qwen35_fusion.labels import load_condition_labels  # noqa: E402
from experiments.qwen35_fusion.model_io import (  # noqa: E402
    file_sha256,
    load_base_model,
)
from experiments.qwen35_fusion.training import (  # noqa: E402
    TRAINABLE_GROUPS,
    distill_interface,
    fusion_jepa_loss,
    load_interface_checkpoint,
    make_condition_table,
    save_fusion_checkpoint,
    save_interface_checkpoint,
    select_trainable_parameters,
)
from utils.training import create_lr_scheduler, set_seed  # noqa: E402


def _make_encoder(args, model, conditions):
    if args.encoder_type == "additive":
        if args.interface:
            encoder, _ = load_interface_checkpoint(args.interface, map_location="cpu")
            if getattr(encoder, "encoder_type", "mlp") != "additive":
                raise SystemExit("--interface must contain an additive encoder")
        else:
            encoder = AdditiveConditionEncoder(
                model.embed_dim,
                object_vocab=build_object_vocab(conditions),
                max_steps=args.max_steps,
                dropout=args.dropout,
                field_dropout=args.field_dropout,
            )
        if encoder.embed_dim != model.embed_dim:
            raise SystemExit(
                f"Interface embed_dim={encoder.embed_dim} does not match "
                f"Roll-JEPA embed_dim={model.embed_dim}"
            )
        expanded = expand_object_vocab(encoder, conditions)
        added = len(expanded.object_vocab) - len(encoder.object_vocab)
        if added:
            print(
                f"expanded additive interface object vocabulary by {added} phrase(s)",
                flush=True,
            )
        return expanded
    if args.interface:
        encoder, _ = load_interface_checkpoint(args.interface, map_location="cpu")
        if getattr(encoder, "encoder_type", "mlp") != "mlp":
            raise SystemExit("--interface must contain an mlp encoder for --encoder_type mlp")
        if encoder.embed_dim != model.embed_dim:
            raise SystemExit(
                f"Interface embed_dim={encoder.embed_dim} does not match "
                f"Roll-JEPA embed_dim={model.embed_dim}"
            )
        expanded = expand_object_vocab(encoder, conditions)
        added = len(expanded.object_vocab) - len(encoder.object_vocab)
        if added:
            print(
                f"expanded interface object vocabulary by {added} phrase(s) for the "
                "new condition labels",
                flush=True,
            )
        return expanded
    return StructuredConditionEncoder(
        model.embed_dim,
        object_vocab=build_object_vocab(conditions),
        max_steps=args.max_steps,
        dropout=args.dropout,
    )


def _run_distill(args, config, model, checkpoint) -> None:
    labels = load_condition_labels(args.labels)
    task_names = list(model.task_names)
    missing = [name for name in task_names if name not in labels]
    if missing:
        raise SystemExit(f"Label file is missing {len(missing)} base task(s): {missing[:5]}")
    conditions = [labels[name] for name in task_names]
    encoder = _make_encoder(args, model, conditions)
    if args.interface:
        print("Resuming interface initialization from", args.interface, flush=True)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"distill: tasks={len(task_names)} labels={args.labels} device={device} "
        f"steps={args.steps} lr={args.lr}",
        flush=True,
    )
    metrics = distill_interface(
        model,
        encoder,
        labels,
        task_names,
        steps=args.steps,
        lr=args.lr,
        weight_decay=args.weight_decay,
        feature_loss_weight=args.feature_loss_weight,
        device=device,
        log_every=args.log_every,
    )
    output = Path(args.output or PROJECT_ROOT / "checkpoints/llm_qwen35_fusion/fusion_interface.pt")
    metadata = {
        "mode": "distill",
        "base_checkpoint": str(args.base_checkpoint),
        "base_checkpoint_sha256": file_sha256(args.base_checkpoint),
        "label_file": str(args.labels),
        "label_sha256": file_sha256(args.labels),
        "metrics": metrics,
        "qwen_in_training_graph": False,
    }
    save_interface_checkpoint(
        output, encoder, task_names=task_names, labels=labels, metadata=metadata
    )
    metrics_path = output.with_suffix(".metrics.json")
    metrics_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)
    print(f"Saved interface: {output}", flush=True)
    print(f"Saved metrics:   {metrics_path}", flush=True)


def _run_finetune(args, config, model, checkpoint) -> None:
    labels = load_condition_labels(args.labels)
    dataset = create_jepa_dataset(config)
    task_names = list(dataset.task_names)
    missing = [name for name in task_names if name not in labels]
    if missing:
        raise SystemExit(f"Label file is missing {len(missing)} dataset task(s): {missing[:5]}")
    conditions = [labels[name] for name in task_names]
    encoder = _make_encoder(args, model, conditions)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model.to(device=device, dtype=torch.float32)
    encoder.to(device=device, dtype=torch.float32)
    parameters = select_trainable_parameters(model, encoder, args.trainable)
    if not parameters:
        raise SystemExit(f"No trainable parameters for mode {args.trainable}")
    condition_table = make_condition_table(encoder, conditions)

    batch_size = args.batch_size or config.training.batch_size
    num_workers = args.num_workers if args.num_workers is not None else config.system.num_workers
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=config.system.get("pin_memory", True),
        drop_last=True,
        collate_fn=collate_fn,
        persistent_workers=num_workers > 0,
        prefetch_factor=config.system.get("prefetch_factor", 4) if num_workers > 0 else None,
    )
    batches_per_epoch = len(loader)
    if args.max_batches > 0:
        batches_per_epoch = min(batches_per_epoch, args.max_batches)
    total_steps = max(1, args.epochs * batches_per_epoch)
    warmup_steps = min(int(config.training.get("warmup_steps", 0)), total_steps)
    interface_lr = args.interface_lr if args.interface_lr is not None else args.lr
    betas = tuple(config.training.get("betas", (0.9, 0.99)))
    weight_decay = config.training.get("weight_decay", 0.01)
    if args.interface_lr is not None and args.interface_lr != args.lr:
        interface_ids = {id(parameter) for parameter in encoder.parameters()}
        interface_parameters = [
            parameter for parameter in parameters if id(parameter) in interface_ids
        ]
        base_parameters = [
            parameter for parameter in parameters if id(parameter) not in interface_ids
        ]
        groups = []
        if interface_parameters:
            groups.append({
                "params": interface_parameters, "lr": interface_lr,
                "group_name": "interface",
            })
        if base_parameters:
            groups.append({
                "params": base_parameters, "lr": args.lr, "group_name": "base",
            })
        optimizer = torch.optim.AdamW(
            groups, betas=betas, weight_decay=weight_decay,
            fused=device.type == "cuda",
        )
        # Keep separate peak LRs but apply one cosine factor to both groups.
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lr_lambda=lambda step: 0.4 + 0.6 * 0.5 * (
                1.0 + math.cos(math.pi * min(1.0, step / max(1, total_steps)))
            ),
        )
    else:
        optimizer = torch.optim.AdamW(
            parameters, lr=args.lr, betas=betas, weight_decay=weight_decay,
            fused=device.type == "cuda",
        )
        scheduler = create_lr_scheduler(
            optimizer, warmup_steps, total_steps, lr_min=args.lr * 0.4
        )
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    output = Path(args.output or PROJECT_ROOT / "checkpoints/llm_qwen35_fusion/fusion_checkpoint.pt")
    base_sha = file_sha256(args.base_checkpoint)
    print(
        f"finetune: tasks={len(task_names)} samples={len(dataset)} demos={len(dataset.episodes)} "
        f"mode={args.trainable} encoder={getattr(encoder, 'encoder_type', 'unknown')} "
        f"trainable_params={sum(p.numel() for p in parameters)} "
        f"batch={batch_size} epochs={args.epochs} lr={args.lr} "
        f"interface_lr={interface_lr} device={device}",
        flush=True,
    )

    global_step = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        # The ResNet-18 backbone is never unfrozen by these modes.
        model.online_encoder.backbone.eval()
        encoder.train()
        started = time.perf_counter()
        epoch_loss = 0.0
        batches = 0
        for batch_index, batch in enumerate(loader):
            if args.max_batches > 0 and batch_index >= args.max_batches:
                break
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                loss, info = fusion_jepa_loss(
                    model, encoder, batch, config, condition_table
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                parameters, config.training.get("grad_clip_norm", 1.0)
            )
            optimizer.step()
            scheduler.step()
            global_step += 1
            batches += 1
            epoch_loss += float(loss.detach())
            if batches == 1 or batches % 20 == 0:
                print(
                    f"epoch={epoch} step={global_step} loss={float(loss.detach()):.6f} "
                    f"action={float(info['current_action_loss']):.6f} "
                    f"next_action={float(info['next_action_loss']):.6f} "
                    f"future={float(info['future_feature_loss']):.6f} "
                    f"lr={optimizer.param_groups[0]['lr']:.2e}",
                    flush=True,
                )
        if batches == 0:
            raise RuntimeError("No training batches were produced")
        print(
            f"epoch={epoch}/{args.epochs} mean_loss={epoch_loss / batches:.6f} "
            f"seconds={time.perf_counter() - started:.1f}",
            flush=True,
        )

    metadata = {
        "mode": "finetune",
        "trainable": args.trainable,
        "trainable_groups": list(TRAINABLE_GROUPS),
        "base_checkpoint": str(args.base_checkpoint),
        "base_checkpoint_sha256": base_sha,
        "label_file": str(args.labels),
        "label_sha256": file_sha256(args.labels),
        "epochs": args.epochs,
        "global_step": global_step,
        "encoder_type": getattr(encoder, "encoder_type", "unknown"),
        "lr": args.lr,
        "interface_lr": interface_lr,
        "dropout": getattr(encoder, "dropout", None),
        "field_dropout": getattr(encoder, "field_dropout", None),
        "qwen_in_training_graph": False,
    }
    save_fusion_checkpoint(
        output, model, encoder, config, task_names=task_names, labels=labels,
        base_checkpoint_sha256=base_sha, metadata=metadata,
    )
    interface_output = output.with_name("fusion_interface.pt")
    save_interface_checkpoint(
        interface_output, encoder, task_names=task_names, labels=labels, metadata=metadata
    )
    print(f"Saved fusion checkpoint: {output}", flush=True)
    print(f"Saved interface:        {interface_output}", flush=True)
    dataset.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["distill", "finetune"], required=True)
    parser.add_argument(
        "--base_config",
        default=str(PROJECT_ROOT / "experiments/qwen35_fusion/roll_jepa_epoch45.yaml"),
    )
    parser.add_argument(
        "--base_checkpoint",
        default=str(PROJECT_ROOT / "checkpoints/llm_qwen35_fusion/roll_jepa_epoch_45.pt"),
    )
    parser.add_argument("--labels", required=True)
    parser.add_argument("--output", default=None)
    parser.add_argument("--interface", default=None,
                        help="Optional interface checkpoint for initialization/resume")
    parser.add_argument("--encoder_type", choices=["mlp", "additive"], default="mlp",
                        help="mlp: distilled whole-condition encoder; additive: π1-inspired "
                             "factorized encoder for action-native training")
    parser.add_argument("--dropout", type=float, default=0.0,
                        help="Encoder internal dropout for a freshly built encoder")
    parser.add_argument("--field_dropout", type=float, default=0.0,
                        help="Additive encoder field dropout during action-native training")
    parser.add_argument("--max_steps", type=int, default=4)
    parser.add_argument("--steps", type=int, default=1200, help="Distillation steps")
    parser.add_argument("--epochs", type=int, default=3, help="Fine-tuning epochs")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--max_batches", type=int, default=0)
    parser.add_argument("--lr", type=float, default=None,
                        help="Default: 1e-3 for distill, 2e-5 for finetune")
    parser.add_argument("--interface_lr", type=float, default=None,
                        help="Optional separate LR for the condition encoder; base "
                             "modules keep --lr")
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--feature_loss_weight", type=float, default=1.0)
    parser.add_argument("--trainable", choices=list(TRAINABLE_GROUPS), default="interface_action")
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=8)
    parser.add_argument("--log_every", type=int, default=100)
    args = parser.parse_args()
    set_seed(args.seed)
    if args.lr is None:
        args.lr = 1e-3 if args.mode == "distill" else 2e-5
    if args.max_steps < 1 or args.max_steps > 4:
        raise SystemExit("--max_steps must be in [1, 4]")

    config, model, checkpoint = load_base_model(
        args.base_config, args.base_checkpoint, device="cpu"
    )
    if args.mode == "distill":
        _run_distill(args, config, model, checkpoint)
    else:
        _run_finetune(args, config, model, checkpoint)


if __name__ == "__main__":
    main()
