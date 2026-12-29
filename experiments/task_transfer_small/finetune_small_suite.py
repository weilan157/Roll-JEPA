"""Fine-tune epoch-44 on ONE small suite and test cross-suite task transfer.

Small dataset = one LIBERO suite (10 tasks) with k demos per task (k=1..5).
Base = checkpoint_epoch_44.pt (trained on 40 tasks, unchanged).
After fine-tuning on the small suite we evaluate on:
  * the fine-tuned suite itself (in-suite adaptation), and
  * the other 3 suites (cross-suite transfer / forgetting).

This reuses the repo model/loss/optimizer but never edits training code,
configs or the epoch-44 checkpoint.  Outputs go to
``experiments/task_transfer_small/runs/<run_name>/``.

Typical usage:
    python experiments/task_transfer_small/finetune_small_suite.py \
        --suite libero_object --k 5 --run_name tt_obj_k5_heads --train_mode heads
"""
import argparse
import json
from datetime import datetime
from pathlib import Path
import sys

import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataloader.libero_dataset import (LiberoJEPAProprioActionDataset, collate_fn,
                                        create_jepa_dataset)
from models.losses import jepa_action_loss
from models.policy import create_jepa_model
from utils.training import create_lr_scheduler, save_checkpoint, set_seed
from experiments.task_transfer_small.transfer_config import (
    DEFAULT_BASE_CHECKPOINT, DEFAULT_BASE_CONFIG, SUITES, TaskIdRemapDataset)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_config", default=str(DEFAULT_BASE_CONFIG))
    ap.add_argument("--base_checkpoint", default=str(DEFAULT_BASE_CHECKPOINT))
    ap.add_argument("--small_root", required=True,
                    help="root produced by build_small_suite_dataset.py")
    ap.add_argument("--suite", choices=SUITES, required=True)
    ap.add_argument("--run_name", required=True)
    ap.add_argument("--save_dir", default=str(PROJECT_ROOT / "experiments/task_transfer_small/runs"))
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=8)
    ap.add_argument("--train_mode", choices=["all", "heads", "embedding"], default="heads")
    args = ap.parse_args()

    set_seed(args.seed)
    cfg = OmegaConf.load(args.base_config)
    cfg.training.epochs = args.epochs
    cfg.training.batch_size = args.batch_size
    cfg.training.vision_learning_rate = args.lr
    cfg.training.action_learning_rate = args.lr
    cfg.training.future_feature_learning_rate = args.lr
    cfg.training.lr_min = args.lr * 0.4
    cfg.training.warmup_steps = min(cfg.training.warmup_steps, 100)
    cfg.training.save_interval_epoch = 1
    cfg.system.num_workers = args.num_workers
    cfg.system.prefetch_factor = 2
    cfg.system.hdf5_cache_size = 2

    # Dataset for the small suite only (local ids 0..9)
    cfg.dataset.dataset_dirs[args.suite] = str(Path(args.small_root) / f"{args.suite}_hdf5_224")
    base_ds = LiberoJEPAProprioActionDataset(
        dataset_dir=cfg.dataset.dataset_dirs[args.suite],
        camera_names=list(cfg.dataset.camera_names),
        image_size=tuple(cfg.dataset.image_size),
        action_chunk_size=cfg.common.action_chunk_size,
        data_mode=cfg.dataset.data_mode,
        hdf5_cache_size=cfg.system.hdf5_cache_size,
        use_proprio=cfg.model.use_proprio,
    )
    ckpt = torch.load(args.base_checkpoint, map_location="cpu", weights_only=False)
    global_task_names = list(ckpt["task_names"])
    ds = TaskIdRemapDataset(base_ds, base_ds.task_names, global_task_names)

    loader = DataLoader(
        ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True, drop_last=True,
        collate_fn=collate_fn,
        persistent_workers=args.num_workers > 0,
        prefetch_factor=2 if args.num_workers > 0 else None,
    )
    if len(loader) == 0:
        raise SystemExit(f"not enough samples ({len(ds)}) for batch_size {args.batch_size}")

    model = create_jepa_model(cfg, global_task_names, cfg.dataset.norm_stats_path)
    missing, unexpected = model.load_state_dict(ckpt["model_state_dict"], strict=False)
    if missing:
        raise RuntimeError(f"missing keys: {missing[:5]}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    model.to(device=device, dtype=torch.float32)
    model.train()

    if args.train_mode == "embedding":
        for p in model.parameters():
            p.requires_grad = False
        model.task_embedding.weight.requires_grad = True
        params = [model.task_embedding.weight]
    elif args.train_mode == "heads":
        for n, p in model.named_parameters():
            p.requires_grad = ("online_encoder.backbone" not in n)
            if "online_encoder.backbone" in n:
                p.requires_grad = False
        params = [p for p in model.parameters() if p.requires_grad]
    else:  # all
        for p in model.parameters():
            p.requires_grad = True
        params = [p for p in model.parameters() if p.requires_grad]

    # Record the frozen-backbone BN buffers before training so the run log
    # proves whether the backbone (including BN statistics) stayed unchanged.
    bn_before = {
        k: v.detach().clone() for k, v in model.named_buffers()
        if "online_encoder.backbone" in k
    }

    optimizer = torch.optim.AdamW(params, lr=args.lr,
                                  betas=tuple(cfg.training.betas),
                                  weight_decay=cfg.training.weight_decay,
                                  fused=device.type == "cuda")
    scheduler = create_lr_scheduler(optimizer, cfg.training.warmup_steps,
                                    args.epochs * len(loader), cfg.training.lr_min)

    run_dir = Path(args.save_dir) / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, run_dir / "config_finetune.yaml")

    print(f"small-suite transfer run={args.run_name} suite={args.suite} "
          f"samples={len(ds)} mode={args.train_mode} lr={args.lr} "
          f"epochs={args.epochs} device={device} bf16={use_bf16}", flush=True)
    for epoch in range(args.epochs):
        model.train()
        if args.train_mode == "heads":
            # model.train() re-enables BN updates for ALL submodules, including
            # the frozen ResNet-18.  Switch the backbone to eval AFTER
            # model.train() so its running_mean/running_var/num_batches_tracked
            # stay frozen for the whole epoch.
            model.online_encoder.backbone.eval()
        elif args.train_mode == "embedding":
            # Only the task embedding is trained; keep the rest of the model
            # in eval mode (dropout off, BN statistics frozen).
            model.eval()
        total, n = 0.0, 0
        for batch in loader:
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                loss, info = jepa_action_loss(model, batch, cfg)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, cfg.training.grad_clip_norm)
            optimizer.step()
            scheduler.step()
            total += float(loss.detach())
            n += 1
        print(f"epoch={epoch+1}/{args.epochs} mean_loss={total/max(n,1):.6f}", flush=True)
        save_checkpoint(run_dir / f"checkpoint_finetune_epoch_{epoch+1}.pt",
                        model, optimizer, scheduler, epoch + 1,
                        (epoch + 1) * len(loader), global_task_names,
                        backbone_unfreeze_epoch=cfg.model.vision_encoder.get("unfreeze_epoch", 1))

    bn_unchanged = all(
        torch.equal(bn_before[k], v)
        for k, v in model.named_buffers() if k in bn_before
    )
    meta = {
        "run_name": args.run_name, "suite": args.suite,
        "small_root": args.small_root, "train_mode": args.train_mode,
        "lr": args.lr, "epochs": args.epochs, "batch_size": args.batch_size,
        "samples": len(ds),
        "base_checkpoint": str(args.base_checkpoint),
        "backbone_bn_buffers_unchanged": bool(bn_unchanged),
        "backbone_bn_buffers_tracked": len(bn_before),
        "finished_at": datetime.now().isoformat(timespec="seconds"),
    }
    (run_dir / "finetune_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"done: {run_dir}", flush=True)


if __name__ == "__main__":
    main()
