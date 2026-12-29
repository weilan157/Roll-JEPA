"""Fine-tune the LIBERO base policy (epoch 44) on a small per-task subset.

This reuses the repository model/loss/optimizer pieces but never touches the
existing training checkpoints or configs.  It loads the epoch-44 base weights,
then runs a short fine-tuning phase on a subset dataset produced by
``subset_dataset.py``.

Typical usage:
    python experiments/finetune_data_amount/finetune_from_epoch44.py \
        --subset_root data/subset_k10 --run_name ft_k10 --epochs 3
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from dataloader.libero_dataset import collate_fn, create_jepa_dataset
from models.losses import jepa_action_loss
from models.policy import create_jepa_model
from utils.training import create_lr_scheduler, save_checkpoint, set_seed


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def make_subset_config(base_config_path: Path, subset_root: Path):
    cfg = OmegaConf.load(base_config_path)
    for suite in cfg.dataset.task_suites:
        cfg.dataset.dataset_dirs[suite] = str(subset_root / f"{suite}_hdf5_224")
    return cfg


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_config", default=str(PROJECT_ROOT / "configs/roll_jepa_local_train.yaml"))
    parser.add_argument("--base_checkpoint", default=str(PROJECT_ROOT / "checkpoints/roll_jepa_40tasks/checkpoint_epoch_44.pt"))
    parser.add_argument("--subset_root", required=True)
    parser.add_argument("--run_name", required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--save_dir", default=str(PROJECT_ROOT / "experiments/finetune_data_amount/runs"))
    parser.add_argument("--seed", type=int, default=8)
    # Which parameters to train.  "all" mirrors the repo default schedule; "heads"
    # keeps the visual backbone frozen (like always-frozen LIBERO config).
    parser.add_argument("--train_mode", choices=["all", "heads"], default="all")
    args = parser.parse_args()

    set_seed(args.seed)
    base_config = OmegaConf.load(args.base_config)
    cfg = make_subset_config(args.base_config, Path(args.subset_root))
    cfg.training.epochs = args.epochs
    cfg.training.batch_size = args.batch_size
    cfg.training.vision_learning_rate = args.lr
    cfg.training.action_learning_rate = args.lr
    cfg.training.future_feature_learning_rate = args.lr
    cfg.training.lr_min = args.lr * 0.4
    cfg.training.warmup_steps = min(cfg.training.warmup_steps, 200)
    cfg.training.save_interval_epoch = 1
    cfg.system.num_workers = args.num_workers
    cfg.system.prefetch_factor = 2
    cfg.system.hdf5_cache_size = 4

    run_dir = Path(args.save_dir) / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, run_dir / "config_finetune.yaml")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")

    dataset = create_jepa_dataset(cfg)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
        collate_fn=collate_fn,
        persistent_workers=args.num_workers > 0,
        prefetch_factor=2 if args.num_workers > 0 else None,
    )

    model = create_jepa_model(cfg, dataset.task_names, cfg.dataset.norm_stats_path)
    ckpt = torch.load(args.base_checkpoint, map_location="cpu", weights_only=False)
    if list(ckpt["task_names"]) != list(dataset.task_names):
        raise ValueError(
            "Subset dataset task order differs from the base checkpoint. Use the "
            "same four suites so task IDs stay consistent."
        )
    missing, unexpected = model.load_state_dict(ckpt["model_state_dict"], strict=False)
    if missing:
        raise RuntimeError(f"Missing keys when loading base checkpoint: {missing[:5]}")
    model.to(device=device, dtype=torch.float32)
    model.train()

    # Freeze visual backbone when requested (keeps BN stats frozen too, as in the
    # repo's always-frozen cells).
    if args.train_mode == "heads":
        for p in model.online_encoder.backbone.parameters():
            p.requires_grad = False
        model.online_encoder.backbone.eval()

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        [
            {
                "params": [p for n, p in model.named_parameters()
                           if p.requires_grad and ("online_encoder.backbone" not in n)],
                "lr": args.lr,
                "group_name": "shared",
            }
        ] if args.train_mode == "heads" else [
            {"params": trainable, "lr": args.lr, "group_name": "all"}
        ],
        betas=tuple(cfg.training.betas),
        weight_decay=cfg.training.weight_decay,
        fused=device.type == "cuda",
    )
    total_steps = args.epochs * len(loader)
    scheduler = create_lr_scheduler(optimizer, cfg.training.warmup_steps, total_steps, cfg.training.lr_min)

    print(
        f"fine-tune run={args.run_name} epochs={args.epochs} batch={args.batch_size} "
        f"lr={args.lr} mode={args.train_mode} samples={len(dataset)} "
        f"steps={total_steps} device={device} bf16={use_bf16}"
    )

    for epoch in range(args.epochs):
        # Re-apply frozen BN every epoch in case train() toggled it.
        if args.train_mode == "heads":
            model.online_encoder.backbone.eval()
        model.train()
        epoch_loss = 0.0
        batches = 0
        for batch in loader:
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                loss, info = jepa_action_loss(model, batch, cfg)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, cfg.training.grad_clip_norm)
            optimizer.step()
            scheduler.step()
            epoch_loss += float(loss.detach())
            batches += 1
        mean_loss = epoch_loss / max(batches, 1)
        print(f"epoch={epoch + 1}/{args.epochs} mean_loss={mean_loss:.6f}")
        ckpt_path = run_dir / f"checkpoint_finetune_epoch_{epoch + 1}.pt"
        save_checkpoint(
            ckpt_path, model, optimizer, scheduler, epoch + 1,
            (epoch + 1) * len(loader), dataset.task_names,
            backbone_unfreeze_epoch=cfg.model.vision_encoder.get("unfreeze_epoch", 1),
        )

    meta = {
        "run_name": args.run_name,
        "base_checkpoint": str(args.base_checkpoint),
        "subset_root": str(args.subset_root),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "train_mode": args.train_mode,
        "samples": len(dataset),
        "steps": total_steps,
        "finished_at": datetime.now().isoformat(timespec="seconds"),
    }
    (run_dir / "finetune_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"done: {ckpt_path}")


if __name__ == "__main__":
    main()
