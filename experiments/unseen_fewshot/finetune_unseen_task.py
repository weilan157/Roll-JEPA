"""Few-shot fine-tune epoch-44 on an UNSEEN libero_90 task in a new embedding row.

Steps:
  1. Load ``checkpoint_epoch_44.pt`` (40-task model, 40-row ``task_embedding``).
  2. Grow ``task_embedding`` to 41 rows; row 40 is new, initialised as the mean
     of the 40 existing rows (deterministic, seed-independent).
  3. Fine-tune on k demos of the unseen task (all samples mapped to task_id 40):
       --train_mode embedding                 : only row 40 (A)
       --train_mode embedding_action          : A + action MLP/head (B)
       --train_mode embedding_action_adapter  : B + vision adapter (C)
       --train_mode embedding_action_adapter_future : C + future feature branch (D)
       --train_mode heads                     : D + task_projection (E)
       --train_mode all                       : everything
     (ResNet-18 backbone is always frozen incl. BN stats in all but `all`.)
  4. Save checkpoints + ``finetune_meta.json``; evaluate later with
     ``eval_unseen.py --fixed_task_id 40``.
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

from dataloader.libero_dataset import (LiberoJEPAProprioActionDataset, collate_fn)
from models.losses import jepa_action_loss
from models.policy import create_jepa_model
from utils.training import create_lr_scheduler, save_checkpoint, set_seed
from experiments.unseen_fewshot.transfer_config import (
    DEFAULT_BASE_CHECKPOINT, DEFAULT_BASE_CONFIG, NEW_TASK_ID)


class NewTaskDataset(torch.utils.data.Dataset):
    """Wrap a small libero_90 dataset so every sample uses the new row 40."""

    def __init__(self, base, new_task_id=NEW_TASK_ID):
        self.base = base
        self.new_task_id = new_task_id
        self.task_names = ["__unseen__"]

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        item = dict(self.base[idx])
        item["task_id"] = torch.tensor(self.new_task_id, dtype=torch.long)
        return item

    def close(self):
        if hasattr(self.base, "close"):
            self.base.close()


# Module-name prefixes that belong to each trainable group (ablation A..E).
TRAIN_MODES = {
    "embedding": [
        "task_embedding",
    ],
    "embedding_action": [
        "task_embedding", "action_mlp", "action_output_norm", "action_output",
    ],
    "embedding_action_adapter": [
        "task_embedding", "action_mlp", "action_output_norm", "action_output",
        "online_encoder.adapter",
    ],
    "embedding_action_adapter_future": [
        "task_embedding", "action_mlp", "action_output_norm", "action_output",
        "online_encoder.adapter", "future_feature_mlp",
        "future_feature_output_norm", "future_feature_output",
        "future_action_projection",
    ],
    "heads": [
        "task_embedding", "action_mlp", "action_output_norm", "action_output",
        "online_encoder.adapter", "future_feature_mlp",
        "future_feature_output_norm", "future_feature_output",
        "future_action_projection", "task_projection",
    ],
    "all": None,
    # Split adaptation capabilities (Adapter / Action MLP / Task Embedding).
    # A-E use the exact same settings as heads (adapter + action MLP +
    # task_embedding; no future-feature / task_projection) so the comparison
    # isolates the three adaptation knobs.
    "A_adapter_only": ["online_encoder.adapter"],
    "B_act_emb": [
        "action_mlp", "action_output_norm", "action_output",
        "task_embedding",
    ],
    "C_adapter_emb": ["online_encoder.adapter", "task_embedding"],
    "D_adapter_action": [
        "online_encoder.adapter", "action_mlp", "action_output_norm",
        "action_output",
    ],
    "E_full": [
        "online_encoder.adapter", "action_mlp", "action_output_norm",
        "action_output", "task_embedding",
    ],
    # Single-module ablations: each trains ONE candidate module on top of the
    # frozen base (no other trainable parameter).
    "only_adapter": ["online_encoder.adapter"],
    "only_action": ["action_mlp", "action_output_norm", "action_output"],
    "only_task_projection": ["task_projection"],
    "only_future": [
        "future_feature_mlp", "future_feature_output_norm",
        "future_feature_output", "future_action_projection",
    ],
}


def expand_task_embedding(model, old_n, new_n, init_mode="mean"):
    old = model.task_embedding.weight.data[:old_n]
    if init_mode == "mean":
        new_rows = old.mean(dim=0, keepdim=True).repeat(new_n - old_n, 1)
    elif init_mode == "last":
        new_rows = old[-1:].repeat(new_n - old_n, 1)
    else:
        raise ValueError(init_mode)
    model.task_embedding = torch.nn.Embedding(new_n, model.embed_dim)
    with torch.no_grad():
        model.task_embedding.weight[:old_n].copy_(old)
        model.task_embedding.weight[old_n:].copy_(new_rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_config", default=str(DEFAULT_BASE_CONFIG))
    ap.add_argument("--base_checkpoint", default=str(DEFAULT_BASE_CHECKPOINT))
    ap.add_argument("--small_root", required=True,
                    help="suite root (with libero_90_hdf5_224/) or a single task dir")
    ap.add_argument("--task_name", default=None,
                    help="If small_root contains several tasks, fine-tune only this one")
    ap.add_argument("--run_name", required=True)
    ap.add_argument("--save_dir",
                    default=str(PROJECT_ROOT / "experiments/unseen_fewshot/runs"))
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=8)
    ap.add_argument("--train_mode", choices=list(TRAIN_MODES), default="heads")
    ap.add_argument("--embed_init", choices=["mean", "last"], default="mean")
    ap.add_argument("--k_demos", type=int, default=0,
                    help="If >0, use only the first k demo files of the task (default 0 = all)")
    args = ap.parse_args()

    set_seed(args.seed)
    cfg = OmegaConf.load(args.base_config)
    cfg.training.epochs = args.epochs
    cfg.training.batch_size = args.batch_size
    cfg.training.vision_learning_rate = args.lr
    cfg.training.action_learning_rate = args.lr
    cfg.training.future_feature_learning_rate = args.lr
    cfg.training.lr_min = args.lr * 0.4
    cfg.training.save_interval_epoch = 1
    cfg.system.num_workers = args.num_workers
    cfg.system.prefetch_factor = 2
    cfg.system.hdf5_cache_size = 2

    small_root = Path(args.small_root)
    # Accept either a suite root (containing libero_90_hdf5_224/) or a single
    # task directory (containing demo_clean/data/*.hdf5).
    if (small_root / "libero_90_hdf5_224").is_dir():
        dataset_dir = small_root / "libero_90_hdf5_224"
    elif (small_root / "demo_clean").is_dir():
        dataset_dir = small_root.parent
    else:
        raise SystemExit(f"no libero_90_hdf5_224 or demo_clean under {small_root}")
    if args.task_name:
        # Build a single-task view: symlink only the requested task dir.
        # Always start from a clean directory for this run name.
        tmp_root = Path(args.save_dir) / args.run_name / "dataset_view"
        view = tmp_root / "libero_90_hdf5_224" / args.task_name
        if view.parent.is_dir():
            import shutil
            shutil.rmtree(view.parent)
        view.parent.mkdir(parents=True, exist_ok=True)
        if args.k_demos > 0:
            src_task = (dataset_dir / args.task_name).resolve()
            for sub in ("data", "instructions"):
                sdir = src_task / "demo_clean" / sub
                ddir = view / "demo_clean" / sub
                ddir.mkdir(parents=True, exist_ok=True)
                for i, f in enumerate(sorted(sdir.iterdir())[: args.k_demos]):
                    (ddir / f.name).symlink_to(f.resolve())
        else:
            view.symlink_to((dataset_dir / args.task_name).resolve())
        dataset_dir = tmp_root / "libero_90_hdf5_224"
    base_ds = LiberoJEPAProprioActionDataset(
        dataset_dir=dataset_dir,
        camera_names=list(cfg.dataset.camera_names),
        image_size=tuple(cfg.dataset.image_size),
        action_chunk_size=cfg.common.action_chunk_size,
        data_mode=cfg.dataset.data_mode,
        hdf5_cache_size=cfg.system.hdf5_cache_size,
        use_proprio=cfg.model.use_proprio,
    )
    task_names = list(base_ds.task_names)
    if len(task_names) != 1:
        raise SystemExit(f"expected 1 unseen task in {dataset_dir}, got {task_names}")
    ds = NewTaskDataset(base_ds)

    loader = DataLoader(
        ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True, drop_last=False,
        collate_fn=collate_fn,
        persistent_workers=args.num_workers > 0,
        prefetch_factor=2 if args.num_workers > 0 else None,
    )

    ckpt = torch.load(args.base_checkpoint, map_location="cpu", weights_only=False)
    old_names = list(ckpt["task_names"])
    if NEW_TASK_ID != len(old_names):
        raise SystemExit(f"NEW_TASK_ID {NEW_TASK_ID} != {len(old_names)}")
    # Build the 40-row model first so the checkpoint loads exactly, then grow
    # the embedding table to 41 rows (new row initialised from the old rows).
    model = create_jepa_model(cfg, old_names, cfg.dataset.norm_stats_path)
    missing, unexpected = model.load_state_dict(ckpt["model_state_dict"], strict=True)
    if missing or unexpected:
        raise RuntimeError(f"missing={missing[:5]} unexpected={unexpected[:5]}")
    expand_task_embedding(model, len(old_names), NEW_TASK_ID + 1, args.embed_init)
    model.task_names = old_names + [task_names[0]]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    model.to(device=device, dtype=torch.float32)
    model.train()

    # The old 40 embedding rows must stay bit-exact: weight decay on the
    # whole (41,384) matrix would otherwise shrink them.  Keep a copy and
    # restore the old rows after every optimizer step.
    old_embedding = model.task_embedding.weight.data[:NEW_TASK_ID].clone()
    emb = model.task_embedding.weight

    if args.train_mode == "all":
        for p in model.parameters():
            p.requires_grad = True
    else:
        prefixes = TRAIN_MODES[args.train_mode]
        for n, p in model.named_parameters():
            p.requires_grad = any(
                n == pref or n.startswith(pref + ".") for pref in prefixes)
        if "task_embedding" in prefixes:
            # New row trainable, but zero the grad of the old 40 rows so the
            # decay term is the only remaining effect (neutralised below).
            emb.requires_grad_(True)
            emb.register_hook(lambda grad: torch.cat([
                torch.zeros_like(grad[:NEW_TASK_ID]), grad[NEW_TASK_ID:]], dim=0))
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise SystemExit(f"no trainable parameters for mode {args.train_mode}")
    optimizer = torch.optim.AdamW(params, lr=args.lr,
                                  betas=tuple(cfg.training.betas),
                                  weight_decay=cfg.training.weight_decay,
                                  fused=device.type == "cuda")
    total_steps = args.epochs * len(loader)
    warmup_steps = min(int(cfg.training.warmup_steps), total_steps)
    scheduler = create_lr_scheduler(optimizer, warmup_steps,
                                    total_steps, cfg.training.lr_min)

    run_dir = Path(args.save_dir) / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, run_dir / "config_finetune.yaml")

    print(f"unseen fewshot run={args.run_name} task={task_names[0]} "
          f"samples={len(ds)} demos={len(base_ds.episodes)} mode={args.train_mode} "
          f"lr={args.lr} epochs={args.epochs} new_task_id={NEW_TASK_ID}", flush=True)
    for epoch in range(args.epochs):
        model.train()
        if args.train_mode != "all":
            # Frozen ResNet-18: BN stats must not move either.
            model.online_encoder.backbone.eval()
        total, n = 0.0, 0
        for batch in loader:
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                loss, info = jepa_action_loss(model, batch, cfg)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, cfg.training.grad_clip_norm)
            optimizer.step()
            if args.train_mode != "all":
                # Undo decoupled weight decay on the old 40 embedding rows.
                with torch.no_grad():
                    model.task_embedding.weight[:NEW_TASK_ID].copy_(old_embedding)
            scheduler.step()
            total += float(loss.detach())
            n += 1
        print(f"epoch={epoch+1}/{args.epochs} mean_loss={total/max(n,1):.6f}", flush=True)
        save_checkpoint(
            run_dir / f"checkpoint_finetune_epoch_{epoch+1}.pt",
            model, optimizer, scheduler, epoch + 1, (epoch + 1) * len(loader),
            old_names + [task_names[0]],
            backbone_unfreeze_epoch=cfg.model.vision_encoder.get("unfreeze_epoch", 1))

    old_diff = (model.task_embedding.weight.data[:NEW_TASK_ID]
                - old_embedding).abs().max().item()
    meta = {
        "run_name": args.run_name, "task_name": task_names[0],
        "suite": "libero_90", "small_root": args.small_root,
        "train_mode": args.train_mode, "embed_init": args.embed_init,
        "lr": args.lr, "epochs": args.epochs, "batch_size": args.batch_size,
        "samples": len(ds), "demos": len(base_ds.episodes),
        "new_task_id": NEW_TASK_ID,
        "old_embedding_rows_max_diff": float(old_diff),
        "old_embedding_rows_frozen": bool(old_diff == 0.0),
        "base_checkpoint": str(args.base_checkpoint),
        "finished_at": datetime.now().isoformat(timespec="seconds"),
    }
    (run_dir / "finetune_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"done: {run_dir}", flush=True)


if __name__ == "__main__":
    main()
