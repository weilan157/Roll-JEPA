"""Stage-wise training memory/time probe for Roll-JEPA V2 (real SigLIP).

Run from the repository root with PYTHONPATH or as a script:
    .venv/bin/python experiments/robotwin_v2/stage_probe.py
This is a one-step budget probe, not a throughput benchmark.
"""
import json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import torch
from omegaconf import OmegaConf
from experiments.robotwin_v2.backbone import SigLIP2Backbone
from experiments.robotwin_v2.image import prepare_siglip_batch
from experiments.robotwin_v2.policy import build_v2_policy
from experiments.robotwin_v2.schema import TaskPlan
from experiments.robotwin_v2.text import build_role_phrases, collate_field_ids, tokenize_role_phrases
from experiments.robotwin_v2.train_v2 import apply_stage, parameter_groups

PLAN = TaskPlan.from_dict({"goal":"put the red block on the blue target","steps":[{"skill":"pick","arm":"left","source":"red block"},{"skill":"place","arm":"left","source":"red block","target":"blue target","relation":"on"}]})
config = OmegaConf.load("experiments/robotwin_v2/configs/robotwin_v2.yaml")
device = torch.device("cuda")
backbone = SigLIP2Backbone.from_pretrained("/home/weiqi/models/SigLIP2-base", device=device).eval()
policy = build_v2_policy(config, backbone=backbone, action_min=torch.full((14,),-1.), action_max=torch.ones(14), state_min=torch.full((16,),-1.), state_max=torch.ones(16), device=device)
stages = {
  "stage1": OmegaConf.create({"vision":"frozen","text":"frozen","lrs":{k:1e-4 for k in ["fusion","state","action","dynamics","progress"]}}),
  "stage2": OmegaConf.create({"vision":"last_4","text":"frozen","lrs":{**{k:1e-4 for k in ["fusion","state","action","dynamics","progress"]},"vision":1e-5}}),
  "stage3": OmegaConf.create({"vision":"all","text":"all","lrs":{**{k:2e-5 for k in ["fusion","state","action","dynamics","progress"]},"vision":5e-6,"text":1e-6}}),
}
# shared prepared inputs (images preprocessed once)
def make_batch(batch):
    frames = torch.randint(0,256,(batch,1,3,240,320),dtype=torch.uint8)
    vis = prepare_siglip_batch(backbone, frames)
    phrases = [build_role_phrases(PLAN,1) for _ in range(batch)]
    tok = tokenize_role_phrases(backbone.tokenizer, phrases, max_length=64)
    fields = collate_field_ids([{"skill":1,"arm":0,"relation":1,"direction":0,"from_arm":0,"to_arm":0}]*batch)
    kwargs = {"pixel_values": vis["pixel_values"], "state": torch.randn(batch,16,device=device),
        "role_input_ids": tok["input_ids"].to(device), "role_attention_mask": tok["attention_mask"].to(device),
        "field_ids": {k:v.to(device) for k,v in fields.items()},
        "action_sequence": torch.randn(batch,32,14,device=device).clamp(-1,1),
        "action_mask": torch.ones(batch,32,dtype=torch.bool,device=device),
        "future_pixel_values": vis["pixel_values"], "future_state": torch.randn(batch,16,device=device),
        "next_action_sequence": torch.randn(batch,32,14,device=device).clamp(-1,1),
        "next_action_mask": torch.ones(batch,32,dtype=torch.bool,device=device),
        "future_observation_mask": torch.ones(batch,dtype=torch.bool,device=device),
        "progress_labels": torch.zeros(batch,dtype=torch.long,device=device)}
    for k in ("pixel_attention_mask","spatial_shapes"):
        if k in vis:
            kwargs[k] = vis[k]; kwargs["future_"+k] = vis[k]
    return kwargs

results = {}
for stage_name in ("stage1","stage2","stage3"):
    stage = stages[stage_name]
    apply_stage(policy, stage)
    groups = parameter_groups(policy, stage)
    optimizer = torch.optim.AdamW(groups, lr=1e-4, weight_decay=0.01, fused=True)
    policy.train()
    for batch in ([4,8] if stage_name=="stage1" else [1,2,4] if stage_name=="stage2" else [1,2,4]):
        kwargs = make_batch(batch)
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()/2**30
        try:
            start=time.perf_counter()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=True):
                out = policy(**kwargs)
                loss = out["loss"]
            loss.backward()
            optimizer.step()
            torch.cuda.synchronize()
            sec=time.perf_counter()-start
            peak=torch.cuda.max_memory_allocated()/2**30
            trainable=sum(p.numel() for g in groups for p in g["params"])
            results[f"{stage_name}_B{batch}"]={"seconds":sec,"peak_gb":peak,"base_gb":base,"trainable_m":trainable/1e6,"loss":float(loss.detach())}
            print(f"{stage_name} B={batch} time={sec:.2f}s peak={peak:.2f}GB base={base:.2f}GB trainable={trainable/1e6:.1f}M loss={float(loss.detach()):.3f}", flush=True)
        except RuntimeError as e:
            print(f"{stage_name} B={batch} FAILED {type(e).__name__}: {str(e)[:120]}", flush=True)
            results[f"{stage_name}_B{batch}"]={"error":str(e)[:200]}
            break
        del kwargs
    optimizer.zero_grad(set_to_none=True)
    del optimizer
    torch.cuda.empty_cache()
Path("experiments/robotwin_v2/runs/fullstep_probe.json").write_text(json.dumps(results, indent=2)+"\n")
print("wrote fullstep_probe.json")
