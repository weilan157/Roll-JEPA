"""Experiment 3: what does the Adapter change?

Compare, on the 5 unseen tasks: frozen-base (no adapter finetune, 41-row
checkpoint) vs Adapter-only (only_adapter, k=5, epoch 3).
 * backbone features (ResNet-18 layer4 before the adapter)
 * adapter output features (returned by the encoder)
 * cosine similarity between the two
 * distribution shift: mean cosine vs base features, per-channel std, etc.
 * robot action trajectories on identical initial states (base vs adapter)
 * failure episodes: action error relative to the demonstration & visual state.
"""
import argparse
import json
from pathlib import Path
import sys

import h5py
import numpy as np
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.policy import create_jepa_model
from omegaconf import OmegaConf
from utils.libero_env_roll_jepa import create_libero_env, get_task_suite
from utils.image_preprocess_roll_jepa import prepare_libero_rgb_uint8


def load_model(checkpoint, task_names, cfg):
    model = create_jepa_model(cfg, task_names, cfg.dataset.norm_stats_path)
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()
    return model


def backbone_and_adapter_features(model, pixel_values):
    """Return (backbone layer4 feature [B, 7*7?..., C] pooled? , adapter output [B, 384])."""
    pv = model.normalize_pixel_values(pixel_values)
    b, c = pv.shape[:2]
    x = pv.flatten(0, 1)
    backbone = model.online_encoder.backbone
    f = backbone.conv1(x); f = backbone.bn1(f); f = backbone.relu(f); f = backbone.maxpool(f)
    f = backbone.layer1(f); f = backbone.layer2(f); f = backbone.layer3(f); f = backbone.layer4(f)
    f = f.flatten(2).transpose(1, 2)  # [B*C, HW, 512]
    adapter = model.online_encoder.adapter(f)  # [B*C, 1, 384]
    adapter = adapter.squeeze(1).reshape(b, c * model.embed_dim)
    # backbone feature pooled: mean over spatial & camera -> [B, 512]
    bb = f.mean(dim=1).reshape(b, c * f.shape[-1])
    return bb, adapter


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task_name", required=True)
    ap.add_argument("--demo_hdf5", required=True, help="rendered demo hdf5 used to sample frames")
    ap.add_argument("--base_ckpt", required=True)
    ap.add_argument("--adapter_ckpt", required=True)
    ap.add_argument("--task_id", type=int, default=40)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cfg = OmegaConf.load("configs/roll_jepa_local_train.yaml")
    ck = torch.load(args.adapter_ckpt, map_location="cpu", weights_only=False)
    names = list(ck["task_names"])
    base = load_model(args.base_ckpt, names, cfg)
    adapter = load_model(args.adapter_ckpt, names, cfg)

    with h5py.File(args.demo_hdf5, "r") as f:
        imgs = f["observation/robot0_eye_in_hand/rgb"][:]  # [T,224,224,3]
    T = imgs.shape[0]
    sel = np.linspace(0, T - 1, min(T, 40)).astype(int)
    pv = torch.from_numpy(imgs[sel]).float().permute(0, 3, 1, 2).unsqueeze(1) / 255.0  # [N,1,3,224,224]

    with torch.no_grad():
        bb_b, ad_b = backbone_and_adapter_features(base, pv)
        bb_a, ad_a = backbone_and_adapter_features(adapter, pv)
    def cos(x, y):
        return F.cosine_similarity(x, y, dim=-1)
    res = {
        "task": args.task_name,
        "frames": int(len(sel)),
        "backbone_feat_cos_base_vs_adapter": float(cos(bb_b, bb_a).mean()),
        "adapter_feat_cos_base_vs_adapter": float(cos(ad_b, ad_a).mean()),
        # backbone layer4 has 512 channels, adapter output 384; compare across
        # spatial/camera mean only via shared projection (feature_proj) is
        # omitted; report norms instead.
        "backbone_feat_norm_base": float(bb_b.norm(dim=-1).mean()),
        "backbone_feat_norm_adapter": float(bb_a.norm(dim=-1).mean()),
        "adapter_feat_norm_base": float(ad_b.norm(dim=-1).mean()),
        "adapter_feat_norm_adapter": float(ad_a.norm(dim=-1).mean()),
        "adapter_feat_shift_l2": float((ad_a - ad_b).norm(dim=-1).mean()),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
