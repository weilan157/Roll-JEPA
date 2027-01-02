"""Progressive-unfreezing training entry point for Roll-JEPA V2."""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from .checkpoint import save_v2_checkpoint
from .data import make_v2_dataset, v2_collate_fn
from .image import prepare_siglip_batch
from .metrics import evaluate_policy, evaluation_config
from .policy import build_v2_policy
from .text import tokenize_role_phrases


def _set_requires_grad(module: torch.nn.Module, value: bool) -> None:
    for parameter in module.parameters():
        parameter.requires_grad = value


_PATH_KEYS = (
    "dataset.dataset_dir",
    "dataset.norm_stats_path",
    "dataset.index_path",
    "dataset.vectors_path",
    "dataset.qpos_vectors_path",
    "dataset.plans_path",
    "model.siglip.path",
    "training.progress_labels_path",
)


def resolve_config_paths(config: Any) -> Any:
    """Return a copy of the config with asset paths made absolute.

    Checkpoints must survive evaluation workers changing the working directory
    to the RoboTwin checkout, so saved configs cannot carry repo-relative data,
    normalization or SigLIP paths.
    """
    resolved = OmegaConf.create(OmegaConf.to_container(config, resolve=True))
    for key in _PATH_KEYS:
        value = OmegaConf.select(resolved, key)
        if value is None or str(value).strip() in ("", "null", "None"):
            continue
        path = Path(str(value)).expanduser()
        if not path.is_absolute():
            path = (Path.cwd() / path).resolve()
        OmegaConf.update(resolved, key, str(path), merge=False)
    evaluation = resolved.get("evaluation", None)
    if evaluation is not None:
        for split_name in list(evaluation.keys()):
            for field in (
                "dataset_dir",
                "index_path",
                "vectors_path",
                "qpos_vectors_path",
                "norm_stats_path",
                "plans_path",
            ):
                dotted = f"evaluation.{split_name}.{field}"
                value = OmegaConf.select(resolved, dotted)
                if value is None or str(value).strip() in ("", "null", "None"):
                    continue
                path = Path(str(value)).expanduser()
                if not path.is_absolute():
                    path = (Path.cwd() / path).resolve()
                OmegaConf.update(resolved, dotted, str(path), merge=False)
    return resolved


def stage_schedule(config: Any) -> list[dict[str, Any]]:
    """Return 1-indexed epoch ranges for each progressive-unfreezing stage."""
    stages = list(config.training.stages)
    if not stages:
        raise ValueError("training.stages must not be empty")
    schedule: list[dict[str, Any]] = []
    start = 1
    for stage in stages:
        epochs = int(stage.epochs)
        if epochs <= 0:
            raise ValueError("Each training stage needs a positive epoch count")
        schedule.append(
            {
                "name": str(stage.name),
                "start_epoch": start,
                "end_epoch": start + epochs - 1,
                "config": stage,
            }
        )
        start += epochs
    total = int(config.training.epochs)
    if start - 1 != total:
        raise ValueError(
            f"Stage epochs sum to {start - 1}, but training.epochs={total}"
        )
    return schedule


def resume_warmup_steps(
    *,
    resumed: bool,
    resume_stage: str | None,
    stage_name: str,
    start_epoch: int,
    stage_start_epoch: int,
    configured: int,
) -> int:
    """Warmup steps for a possibly resumed stage.

    A stage-boundary resume starts a fresh stage and must keep the configured
    warmup (skipping it was a confound in the first full_v2 run).  Only a
    mid-stage resume, where optimizer/scheduler state is rebuilt, uses warmup=0.
    Mid-stage resume still restarts the remaining cosine schedule; matched
    conclusions should use uninterrupted runs.
    """
    resumes_mid_stage = bool(
        resumed
        and resume_stage == stage_name
        and start_epoch > stage_start_epoch
    )
    return 0 if resumes_mid_stage else int(configured)


def apply_stage(policy, stage_config: Any) -> None:
    """Apply vision/text trainability for a progressive-unfreezing stage."""
    vision = str(stage_config.vision)
    text = str(stage_config.text)

    def configure(kind: str, tower_name: str) -> None:
        if kind == "frozen":
            if tower_name == "vision":
                policy.backbone.set_vision_frozen(True)
            else:
                policy.backbone.set_text_frozen(True)
        elif kind == "all":
            if tower_name == "vision":
                policy.backbone.set_vision_trainable(True)
            else:
                policy.backbone.set_text_trainable(True)
        elif kind.startswith("last_"):
            count = int(kind.split("_", 1)[1])
            if tower_name == "vision":
                policy.backbone.unfreeze_vision_last_n(count)
            else:
                policy.backbone.unfreeze_text_last_n(count)
        else:
            raise ValueError(f"Unknown trainability mode {kind!r} for {tower_name}")

    configure(vision, "vision")
    configure(text, "text")
    # Non-backbone policy modules are never permanently frozen in V2.
    for module in (
        policy.semantic_encoder,
        policy.fusion,
        policy.state_encoder,
        policy.action_head,
        policy.dynamics,
        policy.progress_head,
    ):
        if module is not None:
            _set_requires_grad(module, True)


def sync_frozen_eval(policy) -> None:
    """Keep fully frozen towers in eval mode; partially tuned towers train."""
    vision_trainable = any(
        parameter.requires_grad for parameter in policy.backbone.model.vision_model.parameters()
    )
    text_trainable = any(
        parameter.requires_grad for parameter in policy.backbone.model.text_model.parameters()
    )
    if not vision_trainable:
        policy.backbone.model.vision_model.eval()
    if not text_trainable:
        policy.backbone.model.text_model.eval()


def parameter_groups(policy, stage_config: Any) -> list[dict[str, Any]]:
    """Group trainable parameters by module family for stage-specific LRs."""
    modules = {
        "vision": [policy.backbone.model.vision_model],
        "text": [policy.backbone.model.text_model],
        "fusion": [policy.fusion, policy.semantic_encoder],
        "state": [policy.state_encoder],
        "action": [policy.action_head],
        "dynamics": [policy.dynamics],
        "progress": [policy.progress_head],
    }
    lrs = stage_config.lrs
    groups = []
    for name, module_list in modules.items():
        parameters = [
            parameter
            for module in module_list
            if module is not None
            for parameter in module.parameters()
            if parameter.requires_grad
        ]
        if not parameters:
            continue
        lr = float(lrs.get(name, 0.0))
        if lr <= 0.0:
            raise ValueError(
                f"Stage has trainable {name} parameters but lrs.{name}={lr}; "
                "set the learning rate or freeze the module"
            )
        groups.append({"params": parameters, "lr": lr, "group_name": name})
    if not groups:
        raise ValueError("No trainable parameters in this stage")
    return groups


def build_optimizer(policy, stage_config: Any, config: Any, device: torch.device):
    groups = parameter_groups(policy, stage_config)
    optimizer = torch.optim.AdamW(
        groups,
        betas=tuple(config.training.betas),
        weight_decay=float(config.training.weight_decay),
        fused=device.type == "cuda",
    )
    return optimizer, groups


def build_scheduler(optimizer, *, total_steps: int, warmup_steps: int, lr_min_ratio: float):
    total_steps = max(1, int(total_steps))
    warmup_steps = min(max(0, int(warmup_steps)), total_steps)
    lr_min_ratio = float(lr_min_ratio)

    def factor(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        progress = min(1.0, max(0.0, progress))
        return lr_min_ratio + (1.0 - lr_min_ratio) * 0.5 * (
            1.0 + math.cos(math.pi * progress)
        )

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def prepare_batch(
    batch: Mapping[str, Any],
    policy,
    config: Any,
    device: torch.device,
) -> dict[str, Any]:
    """Convert a collated V2 batch into the kwargs expected by the policy."""
    batch = dict(batch)
    phrases = batch.pop("role_phrases")
    tokenizer = getattr(policy.backbone, "tokenizer", None)
    if tokenizer is None:
        raise ValueError("SigLIP 2 tokenizer is required to encode role phrases")
    tokenized = tokenize_role_phrases(
        tokenizer,
        phrases,
        max_length=int(config.dataset.get("role_max_length", 64)),
    )
    tokens = {
        "role_input_ids": tokenized["input_ids"].to(device, non_blocking=True),
        "role_attention_mask": tokenized["attention_mask"].to(device, non_blocking=True),
        "field_ids": {
            key: value.to(device, non_blocking=True)
            for key, value in batch.pop("field_ids").items()
        },
    }
    # Raw frames are processed on CPU by the official SigLIP 2 processor; the
    # resulting tensors are already moved to the backbone device.
    current = prepare_siglip_batch(policy.backbone, batch["pixel_values"])
    state = batch["state"].reshape(batch["state"].shape[0], -1)
    output = {
        "pixel_values": current["pixel_values"],
        "state": state.to(device, non_blocking=True),
        **tokens,
    }
    for key in ("pixel_attention_mask", "spatial_shapes"):
        if key in current:
            output[key] = current[key]
    if "future_pixel_values" in batch:
        future = prepare_siglip_batch(policy.backbone, batch["future_pixel_values"])
        future_state = batch["future_state"].reshape(batch["future_state"].shape[0], -1)
        output.update(
            {
                "future_pixel_values": future["pixel_values"],
                "future_state": future_state.to(device, non_blocking=True),
            }
        )
        for key, target in (
            ("pixel_attention_mask", "future_pixel_attention_mask"),
            ("spatial_shapes", "future_spatial_shapes"),
        ):
            if key in future:
                output[target] = future[key]
    for key in (
        "previous_action",
        "previous_action_mask",
        "next_previous_action",
        "next_previous_action_mask",
        "current_qpos",
        "future_qpos",
        "action_sequence",
        "action_mask",
        "next_action_sequence",
        "next_action_mask",
        "future_observation_mask",
        "progress_labels",
        "completion_targets",
    ):
        if key in batch:
            output[key] = batch[key].to(device, non_blocking=True)
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="experiments/robotwin_v2/configs/robotwin_v2.yaml")
    parser.add_argument("--plans", default=None)
    parser.add_argument("--save_dir", default="checkpoints/robotwin_v2")
    parser.add_argument("--run_name", default=None)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--stop_epoch", type=int, default=None)
    parser.add_argument("--max_batches", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--num_workers", type=int, default=None)
    parser.add_argument("--seed", type=int, default=8)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    config = OmegaConf.load(args.config)
    # Keep the saved checkpoint config in sync with the actual run seed so
    # multi-seed runs are self-describing even when sharing one YAML recipe.
    OmegaConf.update(config, "training.seed", int(args.seed))
    if args.plans is not None:
        config.dataset.plans_path = args.plans
    checkpoint_config = resolve_config_paths(config)
    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    dataset = make_v2_dataset(config)
    batch_size = int(args.batch_size or config.training.batch_size)
    num_workers = (
        int(config.system.num_workers) if args.num_workers is None else int(args.num_workers)
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=bool(config.system.get("pin_memory", True)),
        drop_last=True,
        collate_fn=v2_collate_fn,
        persistent_workers=num_workers > 0
        and bool(config.system.get("persistent_workers", True)),
        prefetch_factor=int(config.system.get("prefetch_factor", 2))
        if num_workers > 0
        else None,
    )
    if len(loader) == 0:
        raise RuntimeError("No training batches were produced; check dataset/cache size")

    validation_every = int(config.training.get("validation_every_epochs", 1))
    val_loader = None
    val_config = None
    val_max_batches = 0
    has_validation_spec = (
        checkpoint_config.get("evaluation", None) is not None
        and "val" in checkpoint_config.evaluation
    )
    if validation_every > 0 and has_validation_spec:
        val_config = evaluation_config(checkpoint_config, "val")
        val_dataset = make_v2_dataset(val_config)
        val_spec = checkpoint_config.evaluation.val
        val_batch_size = int(val_spec.get("batch_size", batch_size))
        val_workers = int(val_spec.get("num_workers", 2))
        val_max_batches = int(val_spec.get("max_batches", 0))
        val_loader = DataLoader(
            val_dataset,
            batch_size=val_batch_size,
            shuffle=False,
            num_workers=val_workers,
            pin_memory=bool(config.system.get("pin_memory", True)),
            drop_last=False,
            collate_fn=v2_collate_fn,
            persistent_workers=val_workers > 0,
            prefetch_factor=2 if val_workers > 0 else None,
        )

    policy = build_v2_policy(config, device=device)
    start_epoch = 1
    resumed_global_step = 0
    resume_stage: str | None = None
    if args.resume:
        payload = torch.load(args.resume, map_location="cpu", weights_only=False)
        policy.load_state_dict(payload["model_state_dict"])
        start_epoch = int(payload.get("epoch") or 0) + 1
        resumed_global_step = int(payload.get("global_step") or 0)
        resume_stage = str((payload.get("metadata") or {}).get("stage") or "") or None
        print(
            "Resume: model weights loaded; optimizer/scheduler are rebuilt for the stage. "
            "A stage-boundary resume keeps the configured warmup for the new stage."
        )
    policy.train()
    schedule = stage_schedule(config)
    schedule = [stage for stage in schedule if stage["end_epoch"] >= start_epoch]
    if not schedule:
        raise SystemExit(f"No epochs remain after resume (start_epoch={start_epoch})")

    run_name = args.run_name or datetime.now().strftime("rolljepa_v2_%Y%m%d_%H%M%S")
    run_dir = Path(args.save_dir) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(checkpoint_config, run_dir / "config_robotwin_v2.yaml")
    print(
        f"device={device} bf16_autocast={use_bf16} frames={len(dataset)} batches={len(loader)} "
        f"tasks={dataset.task_names} batch_size={batch_size} run_dir={run_dir} "
        f"val_frames={0 if val_loader is None else len(val_loader.dataset)} "
        f"val_every={validation_every}",
        flush=True,
    )

    global_step = resumed_global_step
    metrics_log = (run_dir / "metrics.jsonl").open("a", encoding="utf-8")
    best_val = float("inf")
    best_val_epoch: int | None = None
    best_val_metrics: dict[str, Any] | None = None
    run_started = time.perf_counter()
    total_epochs = int(config.training.epochs)
    stop_epoch = min(total_epochs, int(args.stop_epoch or total_epochs))
    grad_accum = max(1, int(config.training.grad_accum_steps))
    for stage in schedule:
        if stage["start_epoch"] > stop_epoch:
            break
        stage_cfg = stage["config"]
        apply_stage(policy, stage_cfg)
        optimizer, _ = build_optimizer(policy, stage_cfg, config, device)
        first_epoch = max(stage["start_epoch"], start_epoch)
        last_epoch = min(stage["end_epoch"], stop_epoch)
        effective_epochs = max(0, last_epoch - first_epoch + 1)
        warmup_steps = resume_warmup_steps(
            resumed=bool(args.resume),
            resume_stage=resume_stage,
            stage_name=stage["name"],
            start_epoch=start_epoch,
            stage_start_epoch=stage["start_epoch"],
            configured=int(config.training.get("warmup_steps", 0)),
        )
        total_steps = max(1, (effective_epochs * len(loader)) // grad_accum)
        scheduler = build_scheduler(
            optimizer,
            total_steps=total_steps,
            warmup_steps=warmup_steps,
            lr_min_ratio=float(config.training.get("lr_min_ratio", 0.05)),
        )
        print(
            f"[stage {stage['name']}] epochs {stage['start_epoch']}-{stage['end_epoch']} "
            f"warmup={warmup_steps} "
            + " ".join(f"{group['group_name']}={group['lr']:.2e}" for group in optimizer.param_groups),
            flush=True,
        )
        stage_start = time.perf_counter()
        stage_loss = 0.0
        stage_steps = 0
        for epoch in range(stage["start_epoch"], min(stage["end_epoch"], stop_epoch) + 1):
            if epoch < start_epoch:
                continue
            epoch_started = time.perf_counter()
            policy.train()
            sync_frozen_eval(policy)
            optimizer.zero_grad(set_to_none=True)
            epoch_loss = 0.0
            epoch_components: dict[str, float] = defaultdict(float)
            epoch_steps = 0
            epoch_optimizer_steps = 0
            micro = 0
            last_output = None
            for batch_index, batch in enumerate(loader):
                if args.max_batches > 0 and batch_index >= args.max_batches:
                    break
                inputs = prepare_batch(batch, policy, config, device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    output = policy(**inputs)
                loss = output["loss"]
                if loss is None:
                    raise RuntimeError("Policy returned no loss for a training batch")
                (loss / grad_accum).backward()
                micro += 1
                epoch_loss += float(loss.detach())
                for name, value in output["losses"].items():
                    epoch_components[name] += float(value.detach())
                epoch_steps += 1
                last_output = output
                is_last = batch_index + 1 == len(loader) or (
                    args.max_batches > 0 and batch_index + 1 >= args.max_batches
                )
                if micro == grad_accum or is_last:
                    torch.nn.utils.clip_grad_norm_(
                        [p for group in optimizer.param_groups for p in group["params"]],
                        float(config.training.grad_clip_norm),
                    )
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    global_step += 1
                    stage_steps += 1
                    epoch_optimizer_steps += 1
                    stage_loss += float(loss.detach())
                    micro = 0
                    if global_step % 20 == 0 or global_step == 1:
                        losses = {key: float(value.detach()) for key, value in last_output["losses"].items()}
                        print(
                            f"stage={stage['name']} epoch={epoch} step={global_step} "
                            f"loss={float(loss.detach()):.5f} {losses}",
                            flush=True,
                        )
            if epoch_steps == 0:
                raise RuntimeError("No training batches were produced")
            print(
                f"stage={stage['name']} epoch={epoch} mean_loss={epoch_loss / epoch_steps:.5f} "
                f"optimizer_steps={stage_steps}",
                flush=True,
            )
            train_components = {
                name: value / epoch_steps for name, value in epoch_components.items()
            }
            val_metrics = None
            if val_loader is not None:
                last_stage_epoch = min(stage["end_epoch"], stop_epoch)
                validate_now = (
                    epoch % validation_every == 0
                    or epoch == stop_epoch
                    or epoch == last_stage_epoch
                )
                if validate_now:
                    val_metrics = evaluate_policy(
                        policy,
                        val_loader,
                        val_config,
                        device,
                        use_bf16=use_bf16,
                        max_batches=val_max_batches,
                    )
                    policy.train()
                    sync_frozen_eval(policy)
                    primary = float(
                        val_metrics.get("action_normalized_weighted_l1", float("nan"))
                    )
                    next_metrics = val_metrics.get("next_action") or {}
                    jepa_metrics = val_metrics.get("jepa") or {}
                    print(
                        f"val stage={stage['name']} epoch={epoch} action_l1={primary:.5f} "
                        f"raw_mae={val_metrics['action_raw_mae']:.5f} "
                        f"next_l1={next_metrics.get('normalized_weighted_l1', float('nan')):.5f} "
                        f"jepa_mse={jepa_metrics.get('mse', float('nan')):.5f}",
                        flush=True,
                    )
                    if math.isfinite(primary) and primary < best_val:
                        best_val = primary
                        best_val_epoch = epoch
                        best_val_metrics = val_metrics
                        best_path = run_dir / "best.pt"
                        save_v2_checkpoint(
                            best_path,
                            policy,
                            checkpoint_config,
                            metadata={
                                "stage": stage["name"],
                                "epoch": epoch,
                                "global_step": global_step,
                                "selection_metric": "val_action_normalized_weighted_l1",
                                "val_metrics": val_metrics,
                                "trainable_params": int(
                                    sum(p.numel() for p in policy.parameters() if p.requires_grad)
                                ),
                                "dataset_frames": len(dataset),
                                "tasks": dataset.task_names,
                                "plans_path": str(
                                    OmegaConf.select(checkpoint_config, "dataset.plans_path")
                                ),
                            },
                            epoch=epoch,
                            global_step=global_step,
                        )
                        print(
                            f"Saved best {best_path} (val_action_l1={best_val:.5f})",
                            flush=True,
                        )
            metrics_log.write(
                json.dumps(
                    {
                        "stage": stage["name"],
                        "epoch": epoch,
                        "global_step": global_step,
                        "optimizer_steps": epoch_optimizer_steps,
                        "train_loss": epoch_loss / epoch_steps,
                        "train_components": train_components,
                        "val": val_metrics,
                        "epoch_seconds": time.perf_counter() - epoch_started,
                        "elapsed_seconds": time.perf_counter() - run_started,
                    }
                )
                + "\n"
            )
            metrics_log.flush()
            save = (
                epoch == stop_epoch
                or epoch == stage["end_epoch"]
                or epoch % int(config.training.get("save_interval_epoch", 1)) == 0
            )
            if save:
                checkpoint_path = run_dir / f"checkpoint_epoch_{epoch}.pt"
                save_v2_checkpoint(
                    checkpoint_path,
                    policy,
                    checkpoint_config,
                    metadata={
                        "stage": stage["name"],
                        "epoch": epoch,
                        "global_step": global_step,
                        "trainable_params": int(
                            sum(p.numel() for p in policy.parameters() if p.requires_grad)
                        ),
                        "dataset_frames": len(dataset),
                        "tasks": dataset.task_names,
                        "plans_path": str(OmegaConf.select(checkpoint_config, "dataset.plans_path")),
                    },
                    optimizer=optimizer,
                    scheduler=scheduler,
                    epoch=epoch,
                    global_step=global_step,
                )
                print(f"Saved {checkpoint_path}", flush=True)
        print(
            f"stage={stage['name']} done in {time.perf_counter() - stage_start:.1f}s "
            f"mean_loss={stage_loss / max(stage_steps, 1):.5f}",
            flush=True,
        )
    metrics_log.close()
    if best_val_epoch is not None:
        print(
            f"best val epoch={best_val_epoch} action_l1={best_val:.5f} "
            f"(selection metric: val_action_normalized_weighted_l1)",
            flush=True,
        )


__all__ = [
    "apply_stage",
    "build_optimizer",
    "build_scheduler",
    "parameter_groups",
    "prepare_batch",
    "resolve_config_paths",
    "resume_warmup_steps",
    "stage_schedule",
    "sync_frozen_eval",
]


if __name__ == "__main__":
    main()
