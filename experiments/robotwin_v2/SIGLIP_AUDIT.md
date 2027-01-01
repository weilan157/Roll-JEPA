# SigLIP 2 Audit — Roll-JEPA V2

Audit date: 2027-01-01. Repo: `/home/weiqi/Roll-JEPA`, branch `experiment/rolljepa-v2` (HEAD `382aba2`).
Model: `google/siglip2-base-patch16-224` from ModelScope (license apache-2.0), downloaded to `/home/weiqi/models/SigLIP2-base`.
Environment: `.venv` Python 3.12.15, torch `2.15.0+cu132`, transformers `5.24.0`, modelscope `1.40.3`; GPU NVIDIA RTX 3080 20480 MiB, CUDA available.
All tests used `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `local_files_only=True`.

> **STATUS OF LATENCY/MEMORY BENCHMARKS: audit-time GPU/CPU benchmark was NOT RUN.** WSL was stuck in
> `Compacting` before `bench.py` could execute; §9 therefore reports only derived memory facts. After the
> audit, the lead ran two real-weight probes on the RTX 3080 (details and numbers in §13 and
> `results/first_probe_siglip.json`): SigLIP vision/text forward latencies and V2 stage-1/2/3 one-step
> memory. Those are short probes, not sustained throughput; the full audit `bench.py` was not run.

## 1. Verdict (most important finding)

**This checkpoint is the FixRes (fixed-resolution) SigLIP 2 variant, stored in the old SigLIP-1 format.** It is
*not* a NaFlex checkpoint and cannot be loaded by `Siglip2Model.from_pretrained(local_dir)`.

- `AutoModel.from_pretrained(local_dir)` → **`SiglipModel`**, all **408/408** weight tensors loaded. Works offline.
- `AutoProcessor.from_pretrained(local_dir)` → **`SiglipProcessor`** (legacy `SiglipImageProcessor` + `GemmaTokenizer`). Works offline.
- `Siglip2Model.from_pretrained(local_dir)` → **fails** (see §3). `Siglip2Processor.from_pretrained(local_dir)` loads but **every call raises `TypeError`**.
- HF docs confirm the split: FixRes "is backwards compatible with SigLIP" and uses `SiglipModel`; `Siglip2Model` is the NaFlex API. The repo's `config.json` and a [HF discussion](https://huggingface.co/google/siglip2-base-patch16-224/discussions/5) confirm this checkpoint uses `SiglipModel`.
- The weights *can* be remapped into `Siglip2Model` (validated, §6) if V2 insists on the NaFlex call signature.
- **Text gotcha:** with right-padded short prompts, `text_model.pooler_output` pools the final **pad** position, not EOS. Pool EOS manually (§7).

## 2. Download and integrity

Command that succeeded (first attempt was interrupted at 43%; re-running the same command resumed and completed):

```bash
cd /home/weiqi/Roll-JEPA
.venv/bin/modelscope download --model google/siglip2-base-patch16-224 \
  --local_dir /home/weiqi/models/SigLIP2-base
```

`python -m modelscope` is **not** supported in this env (no `modelscope.__main__`); use `.venv/bin/modelscope`.
A 1,800 s keepalive `sleep` was insufficient to prevent WSL from re-entering `Compacting` during benchmarking.

`/home/weiqi/models/SigLIP2-base` is complete: 10 files (total ~1.51 GB).

| File | Bytes | SHA-256 |
|---|---:|---|
| `model.safetensors` | 1,500,800,904 | `612923381c76ec5a9bed335d1c48827e3f2e506ac31b044b63b2031fadee6a0b` |
| `config.json` | 253 | `fe8b5fe6d5734360678fd71c11c21e1ea3364bd8598d34295d9206335973ffd7` |
| `preprocessor_config.json` | 394 | `9b36b57ebaf20f09bf4c22100ccc21877ea6bfe5aead0c00c59f8af8ccefacfc` |
| `tokenizer.json` | 34,363,039 | `cb9140fae3ac5122c972d37adf83e1248471a38147ad76f8215c8872c6fd8322` |
| `tokenizer.model` | 4,241,003 | `61a7b147390c64585d6c3543dd6fc636906c9af3865a5548f27f31aee1d4c8e2` |
| `tokenizer_config.json`, `special_tokens_map.json`, `README.md`, `.gitattributes`, `configuration.json` | 47,164 / 636 / 3,375 / 2,127 / 88 | not hashed |

Verified safetensors content: **408 tensors, all `torch.float32`, 375,187,970 parameters**, metadata `{'format': 'pt'}`.
Key examples: `vision_model.embeddings.patch_embedding.weight [768,3,16,16]` (Conv2d), `vision_model.embeddings.position_embedding.weight [196,768]`, `vision_model.encoder.layers.{0..11}.*`, `vision_model.head.*`, `text_model.*`, `logit_scale`, `logit_bias`.

Raw `config.json` (old format): `model_type: "siglip"`, `text_config: {model_type: "siglip_text_model", vocab_size: 256000}`, `vision_config: {model_type: "siglip_vision_model"}`, `transformers_version: "4.49.0.dev0"`.
Loaded `SiglipConfig` resolves to: image_size 224, patch_size 16, hidden 768, 12 vision layers, 12 heads, `vision_use_head=True`, text vocab 256,000, max_position_embeddings 64, projection_size 768. `preprocessor_config.json`: `SiglipImageProcessor`, RGB, resize to 224×224, rescale 1/255, normalize mean/std 0.5, resample=2 (BILINEAR).

## 3. Loading matrix (all offline, `local_files_only=True`)

| Call | Result |
|---|---|
| `AutoConfig.from_pretrained(local)` | OK → `SiglipConfig` |
| `AutoModel.from_pretrained(local)` | **OK → `SiglipModel`, 408/408 weights** |
| `AutoProcessor.from_pretrained(local)` | **OK → `SiglipProcessor`** (`SiglipImageProcessor`, `GemmaTokenizer`, vocab 256,000) |
| `Siglip2Model.from_pretrained(local, ignore_mismatched_sizes=False)` | **FAIL** `RuntimeError`: mismatched sizes for `vision_model.embeddings.patch_embedding.weight` (ckpt `[768,3,16,16]` vs model `[768,768]`) and `position_embedding.weight` (ckpt `[196,768]` vs model `[256,768]`); warning "using a model of type `siglip` to instantiate a model of type `siglip2`" |
| `Siglip2VisionModel.from_pretrained(local)` | **FAIL** same two mismatches, plus all `text_model.*` keys UNEXPECTED |
| `Siglip2Processor.from_pretrained(local)` | Loads (wraps legacy `SiglipImageProcessor` + `GemmaTokenizer`) but **calling it fails**: `TypeError: merged_typed_dict.__init__() got an unexpected keyword argument 'max_num_patches'` — for both image-only and text-only calls |
| `Siglip2Config.from_pretrained(local)` | Loads, but fills Siglip2 defaults (`num_patches=256`, projection_size=768, etc.); not a working weight loader |

Warnings during `SiglipModel` load: `bos_token_id` 49406 / `eos_token_id` 49407 out of range for default 32,000 vocab (config defaults; non-fatal, loaded config text vocab is 256,000). No missing files/keys were reported by the `SiglipModel` load.

## 4. Working FixRes API and tensor shapes (measured)

Signatures (transformers 5.24):
- `SiglipModel.forward(input_ids=None, pixel_values=None, attention_mask=None, position_ids=None, return_loss=None, interpolate_pos_encoding=False, **kwargs) -> SiglipOutput`
- `SiglipModel.get_image_features(pixel_values, interpolate_pos_encoding=False, **kwargs) -> BaseModelOutputWithPooling`
- `SiglipModel.get_text_features(input_ids, attention_mask=None, position_ids=None, **kwargs) -> BaseModelOutputWithPooling`
- `vision_model(pixel_values [B,3,224,224]) -> BaseModelOutputWithPooling`; `text_model(input_ids, attention_mask) -> BaseModelOutputWithPooling`.

In transformers 5.24 the two `get_*_features` helpers return **`BaseModelOutputWithPooling` objects, not tensors** (use `.last_hidden_state` / `.pooler_output`).

Measured (Synthetic RGB 224×224, `SiglipModel` fp32):

| Forward | `last_hidden_state` | `pooler_output` |
|---|---|---|
| vision B=1 / 4 / 8 | `[1,196,768]` / `[4,196,768]` / `[8,196,768]` | `[1,768]` / `[4,768]` / `[8,768]` |
| text N=5 (max_length=64) | `[5,64,768]` | `[5,768]` |
| `get_image_features` B=1 | `[1,196,768]` | `[1,768]` (returns output object) |
| `get_text_features` N=5 | `[5,64,768]` | `[5,768]` |
| full `forward` B=1, N=5, `return_loss=True` | loss `15.9291`; `logits_per_image [1,5]`; `image_embeds [1,768]`; `text_embeds [5,768]` | — |

`N=196` is **196 patch tokens (14×14), no CLS token**; `vision_model(..., output_hidden_states=True)` returns 13 tensors, each `[B,196,768]` (embedding layer + 12 blocks). `pooler_output` is the MAP (multi-head attention pooling) head with a learned probe, not a CLS token.

## 5. Image preprocessing outputs (measured)

**FixRes path — `SiglipProcessor(images=..., return_tensors="pt")`** (the only working processor; test image 320×240 was manually letterboxed to 224×168 + 28 px top/bottom gray-128 padding on a 224×224 canvas):

| Input | Returned keys | `pixel_values` | dtype / range |
|---|---|---|---|
| 224×224 | `['pixel_values']` | `[1,3,224,224]` | float32, [-1,1] |
| 320×240 direct resize | `['pixel_values']` | `[1,3,224,224]` | float32, [-1,1] |
| 320×240 → letterbox 224×168+28 pad | `['pixel_values']` | `[1,3,224,224]` | float32, [-1,1] |
| 320×240 → patch-aligned letterbox 192×144 at (16,32) | `['pixel_values']` | `[1,3,224,224]` | float32, [-1,1] |
| mixed batch of 2 | `['pixel_values']` | `[2,3,224,224]` | float32, [-1,1] |

The FixRes processor **never** returns `pixel_attention_mask` or `spatial_shapes`; it direct-resizes any input to 224×224 (squashing 4:3 to 1:1). Letterboxing must be done manually before the processor and is not maskable in `SiglipModel`. Calling `Siglip2Processor.from_pretrained(local)` does not work at all (§3).

**NaFlex-style path — fresh `Siglip2ImageProcessor(patch_size=16, max_num_patches=M)`** (use only with the remapped `Siglip2Model`, §6):

| M | Input | `pixel_values` | `pixel_attention_mask` | valid tokens | `spatial_shapes` |
|---:|---|---|---|---:|---|
| 196 | 224×224 | `[1,196,768]` float32 | `[1,196]` int32 | 196 | `[[14,14]]` |
| 196 | 320×240 direct | `[1,196,768]` | `[1,196]` int32 | 192 | `[[12,16]]` |
| 196 | 320×240 letterbox | `[1,196,768]` | `[1,196]` int32 | 196 | `[[14,14]]` |
| 196 | mixed B=2 | `[2,196,768]` | `[2,196]` int32 | [196,196] | `[[14,14],[14,14]]` |
| 256 | 224×224 | `[1,256,768]` | `[1,256]` int32 | 256 | `[[16,16]]` |
| 256 | 320×240 direct | `[1,256,768]` | `[1,256]` int32 | 252 | `[[14,18]]` |

So `Siglip2ImageProcessor` default `max_num_patches=256` actually **upsamples 224×224 to 256×256** (16×16 patches); for a 14×14 grid on 224 input use `max_num_patches=196`. For 320×240 it preserves aspect ratio by patch-aligned resize (224×288 with 256 budget; 192×256 with 196), padding token rows with `pixel_attention_mask=0`. `spatial_shapes` is int64 `[B,2]`, `pixel_attention_mask` int32 `[B,N]`. The fresh processor returns keys `pixel_values`, `pixel_attention_mask`, `spatial_shapes`.

## 6. If V2 requires the `Siglip2Model` signature: validated weight remap

`Siglip2Config.from_pretrained(local)` + `Siglip2Model(cfg)` with `cfg.vision_config.num_patches=196` and `vision_use_head=True`, then:
`patch_embedding.weight` Conv2d `[768,3,16,16]` → `permute(0,2,3,1).reshape(768, -1)` (matches the processor's patch flatten order); all other state-dict keys are identical. `load_state_dict(..., strict=True)` → **all 408 keys matched**.

Measured on 224×224 with `Siglip2ImageProcessor(patch_size=16, max_num_patches=196)`: `vision_model(pixel_values=[1,196,768], pixel_attention_mask=[1,196] all-ones, spatial_shapes=[[14,14]])` output `last_hidden_state [1,196,768]`, `pooler_output [1,768]`. Against `SiglipModel`: max abs diff `2.56e-4` (lhs), `2.44e-6` (pooler), cosine ≈1.0; remapped text `pooler_output` identical (diff 0.0); full forward loss `15.929146` vs `15.929144`. On 320×240 direct the remapped model ran with `spatial_shapes=[[12,16]]`, 192 valid + 4 masked tokens, output `[1,196,768]`/`[1,768]`; letterboxed 224×224 gave `[[14,14]]`. Mixed B=2 returned `[2,196,768]`/`[2,768]`.

Caveat: this repurposes a fixed-224 checkpoint; position embeddings outside 14×14 are interpolated, so NaFlex/aspect-preserving outputs are out-of-distribution and need validation. A true NaFlex checkpoint (`google/siglip2-base-patch16-naflex`) was **not** downloaded or tested.

## 7. Text tokenization and role embeddings (measured)

Tokenizer: `GemmaTokenizer`, vocab 256,000, pad id 0, EOS id 1, BOS id 2, UNK id 3, `padding_side="right"`, adds EOS, no BOS. `SiglipProcessor` returns **only `input_ids`** by default; pass `return_attention_mask=True`. It does **not** apply padding by default: variable-length batched phrases without explicit padding/truncation raise `ValueError`.

Verified call: `proc(text=ROLES, padding="max_length", truncation=True, max_length=64, return_tensors="pt", return_attention_mask=True)` → `input_ids [5,64]` int64, `attention_mask [5,64]` int64; token lengths incl. EOS `[4,5,5,4,4]`; phrase 0 ids `[1175,18571,7762,1]` = `the ▁robot ▁arm <eos>`, then 60 pad tokens. IDs for other phrases: lengths 5,5,4,4 with EOS at indices 4,4,3,3; all final positions (index 63) are pad id 0.

**Pooling quirk:** with `attention_mask` passed, `text_model.pooler_output` equals `head(last_hidden_state[:, -1])` exactly (cos=1.0), i.e. it pools the **pad token at index 63**, not EOS. Cosine between `pooler_output` and `head(EOS hidden)` was `[0.9311, 0.8956, 0.9388, 0.9142, 0.9296]`; vs mean over non-pad tokens `[0.9373, 0.8986, 0.9482, 0.9249, 0.9326]`. For V2, compute EOS pooling manually:
`eos_pos = attention_mask.sum(-1) - 1; eos_hidden = last_hidden_state[torch.arange(N), eos_pos]`; then optionally `text_model.head(eos_hidden)` for the 768-d projected embedding. Keep `attention_mask` in the text forward so pad tokens are masked in attention. (The model head is still trained; whether EOS-pooled or mean-pooled is better for V2 must be validated.)

## 8. Parameters, freezing, and unfreezing

**Total 375,187,970 params** (checkpoint fp32 = 1,500,751,880 B ≈ 1.40 GiB; bf16 = 750,375,940 B ≈ 0.70 GiB).

| Component | Params | Notes |
|---|---:|---|
| Vision tower | 92,884,224 (24.76%) | encoder 85,054,464 = 12 × 7,087,872; MAP head 7,087,104; embeddings 741,120; post-LN 1,536 |
| Text tower | 282,303,744 (75.24%) | token+position embeddings 196,657,152 (256000×768 + 64×768); encoder 85,054,464; head 590,592; final-LN 1,536 |
| `logit_scale` + `logit_bias` | 2 | contrastive scaling |

Unfreezing is straightforward (verified with requires_grad + backward): freeze all parameters first, then unfreeze `model.vision_model.encoder.layers[-N:]`, plus `model.vision_model.post_layernorm` if patch tokens feed the adapter. Module names: `model.vision_model.encoder.layers[0..11]` (each `SiglipEncoderLayer`, 7,087,872 params), `model.vision_model.embeddings.*`, `model.vision_model.head.*`, `model.text_model.*`. Last 4 blocks + post-LN = **28,353,024 trainable**; gradients appeared in layer 8–11 and post-LN; layer 0 and embeddings stayed `grad=None`/frozen. Last 2 blocks + post-LN would be 14,177,280 (derived). For a training step, fp32 weights+grads+AdamW moments for last 4 blocks add ~0.45 GB (derived from 4×params×4 B); activation memory was not measured. If using the remapped `Siglip2Model`, the same paths (`model.vision_model.encoder.layers[i]`, `post_layernorm`) apply.

Recommended freeze schedule: (1) adapter-only warm-up with vision and text fully frozen (cheap, 0 base trainable params); (2) unfreeze last 2–4 vision blocks + post-LN with a lower LR for blocks than for the adapter; keep embeddings, early blocks, and text frozen; (3) only if needed, unfreeze the vision MAP head for pooled-feature losses. Text tower is 75% of parameters and useless at inference if role phrases are fixed/cached — precompute and drop it.

## 9. Latency / memory measurement status and protocol

**Not measured on this pass.** The WSL VM was in `Compacting` before the benchmark command could run; CUDA was confirmed available earlier (`torch 2.15.0+cu132`, RTX 3080 20,480 MiB), and the model loading/forward checks in §4–§7 ran on CPU. The benchmark script is staged at `C:\Users\20311\AppData\Local\Temp\siglip_audit\bench.py`; run it from WSL when healthy:
```bash
wsl.exe -d Ubuntu-26.04 --cd /home/weiqi/Roll-JEPA -- .venv/bin/python /mnt/c/Users/20311/AppData/Local/Temp/siglip_audit/bench.py
```
It measures, with warmup and CUDA events: vision B=1/4/8 at 224×224 (fp32 and bf16), text N=5 and N=20 (5 role phrases × 4 frames, fp32/bf16), combined image+text, peak allocated/reserved memory deltas, and a last-4-blocks unfrozen forward+backward memory step; then the same vision/text cases on CPU fp32 (plus a small CPU bf16 probe). Report mean/p50/p90/min/std.

Derived memory facts (not latency measurements): a vision `last_hidden_state` is `196×768` values → 0.574 MiB/frame fp32 (B=1/4/8: 0.57/2.30/4.59 MiB); bf16 halves that. Text states are `N×64×768` → 0.94 MiB for N=5, 3.75 MiB for N=20 (fp32). Model weight memory is 1.40 GiB fp32 / 0.70 GiB bf16. No throughput budget can be signed off until the benchmark runs.

## 10. Recommendations for Roll-JEPA V2

1. **Use the FixRes path for this checkpoint:** `SiglipModel` + `SiglipProcessor` (or `AutoModel`/`AutoProcessor`). Do not call `Siglip2Model.from_pretrained(local)` / `Siglip2Processor.from_pretrained(local)` in V2. If V2's code contract is hard-wired to `Siglip2Model(pixel_values, pixel_attention_mask, spatial_shapes)`, either use the validated §6 remap or switch to the NaFlex checkpoint; otherwise expect a load failure at startup.
2. **Adapter extraction:** call `vision_model(pixel_values).last_hidden_state` → `[B,196,768]` (post-LayerNorm patch tokens, 14×14, no CLS); reshape to `[B,14,14,768]` for a conv/2-D adapter or flatten to 196 tokens for cross-attention. `pooler_output` `[B,768]` is the MAP global feature — use it for global/contrastive terms, not as the sole spatial representation. For letterboxed/padded inputs under the remap, pass a correct `pixel_attention_mask` and gather valid tokens before the adapter.
3. **Image handling for 320×240:** with FixRes, default `SiglipProcessor` direct-resizes to 224×224 (4:3 → 1:1 distortion); manual letterbox (224×168 + 28 px pad) yields the same `[B,3,224,224]` tensor but the padded region cannot be masked in `SiglipModel`. Baseline: direct resize. If aspect ratio is critical, prefer the remapped/NaFlex path with `max_num_patches=196` (320×240 → 12×16 grid, 192 valid + 4 masked) or the NaFlex checkpoint; validate quality since the position embeddings are interpolated/OOD.
4. **Text encoding for structured roles:** encode all role phrases in one batch, explicitly `padding="max_length"`, `truncation=True`, `max_length=64`, `return_attention_mask=True`. Pool by EOS (or masked mean) from `last_hidden_state`, optionally through `text_model.head`; **do not use `pooler_output`** for short right-padded phrases. Because 5 role phrases are fixed, cache their embeddings (or just the text tower output) and avoid running the 282M-param text tower per training/inference batch; if role prompts vary per sample, use N=5×B and expect small token-state memory (see §9). Prefer one consistent caption-like template (e.g. "a photo of ...") for text-image compatibility; audit only verified raw role phrases, not template quality.
5. **Memory/freezing plan:** keep vision+text frozen for the first adapter-only baseline; then unfreeze last 2–4 vision blocks + post-LN. This is simple via module paths and measured gradient flow (§8). Cache text role embeddings; use bf16 once the pending benchmark/quality check is done (weights drop to ~0.70 GiB). No latency numbers are claimed until benchmark reruns.

## 11. Minimal reproducible snippets

**FixRes (recommended).** No existing repo code was modified.
```python
import os, torch
os.environ["HF_HUB_OFFLINE"] = "1"; os.environ["TRANSFORMERS_OFFLINE"] = "1"
from transformers import SiglipModel, SiglipProcessor
LOCAL = "/home/weiqi/models/SigLIP2-base"
ROLES = ["the robot arm", "the robot gripper", "the object being manipulated",
         "the target location", "the workspace background"]
model = SiglipModel.from_pretrained(LOCAL, local_files_only=True).eval()
proc = SiglipProcessor.from_pretrained(LOCAL, local_files_only=True)
images = [pil_rgb_224]                                  # PIL RGB; resize/letterbox to 224x224
img = proc(images=images, return_tensors="pt")          # {'pixel_values': [B,3,224,224]} fp32
txt = proc(text=ROLES, padding="max_length", truncation=True, max_length=64,
           return_tensors="pt", return_attention_mask=True)
with torch.no_grad():
    v = model.vision_model(pixel_values=img["pixel_values"].to(model.device))
    patch_tokens = v.last_hidden_state                   # [B,196,768] (14x14, no CLS)
    pooled = v.pooler_output                             # [B,768] MAP head
    t = model.text_model(input_ids=txt["input_ids"].to(model.device),
                         attention_mask=txt["attention_mask"].to(model.device))
    pos = (txt["attention_mask"].sum(-1) - 1).to(t.last_hidden_state.device)
    role_eos = t.last_hidden_state[torch.arange(len(ROLES), device=pos.device), pos]  # [N,768]
    role_embed = model.text_model.head(role_eos)         # [N,768] projected EOS embedding (optional)
```
**`Siglip2Model` signature via validated remap.**
```python
import torch
from transformers import (SiglipModel, Siglip2Config, Siglip2Model, Siglip2ImageProcessor)
LOCAL = "/home/weiqi/models/SigLIP2-base"
base = SiglipModel.from_pretrained(LOCAL, local_files_only=True).eval()
cfg = Siglip2Config.from_pretrained(LOCAL, local_files_only=True)
cfg.vision_config.num_patches = 196
cfg.vision_config.vision_use_head = True
sd = {}
for k, v in base.state_dict().items():
    if k == "vision_model.embeddings.patch_embedding.weight":
        v = v.permute(0, 2, 3, 1).reshape(v.shape[0], -1)   # Conv2d -> Linear [768,768]
    sd[k] = v
m2 = Siglip2Model(cfg).eval()
m2.load_state_dict(sd, strict=True)                       # all 408 keys matched
ip = Siglip2ImageProcessor(patch_size=16, max_num_patches=196)
im = ip(images=[pil_rgb_224], return_tensors="pt")        # 224x224 -> pv [1,196,768], mask [1,196], spatial [[14,14]]
with torch.no_grad():
    out = m2.vision_model(**im)                           # lhs [1,196,768], pooler [1,768]
# 320x240 direct: ip(images=[img320]) -> pv [1,196,768], mask sum=192, spatial [[12,16]]
# 320x240 letterboxed to 224x224: pv [1,196,768], mask sum=196, spatial [[14,14]]
```
## 12. Artifacts and commands
- Weights: `/home/weiqi/models/SigLIP2-base` (complete, verified). No repo files were modified; no git commit.
- Logs/scripts in `C:\Users\20311\AppData\Local\Temp\siglip_audit\`: `{verify,shapes,text_probe}.out` and `{verify,inspect_api,shapes,text_probe,bench}.py`; main check: `wsl.exe -d Ubuntu-26.04 --cd /home/weiqi/Roll-JEPA -- .venv/bin/python /mnt/c/Users/20311/AppData/Local/Temp/siglip_audit/shapes.py`.
- Pending: run `bench.py` after WSL recovers; copy this audit to `experiments/robotwin_v2/SIGLIP_AUDIT.md` (directory did not exist and WSL writes were blocked during this pass).


## 13. Post-audit real-weight probes (lead, 2027-01-01)

After the audit, WSL recovered and two short probes were run with the real FixRes weights
on the RTX 3080 20 GB (branch `experiment/rolljepa-v2`; outputs in
`experiments/robotwin_v2/results/first_probe_siglip.json`). They do **not** replace the
full `bench.py`; they are first measurements and are single-step/short-run only.

**SigLIP tower probe** (`.venv/bin/python -m experiments.robotwin_v2.probe_siglip`,
fp32 weights, fp32 inference, 3 repeats after warmup; no autocast):
- load: 2.0 s (page cache; 408/408 weights, arch `siglip`, non-NaFlex);
- vision forward (`vision_model(pixel_values)`): B=1 **5.54 ms**, B=4 **13.21 ms**,
  output patch tokens `[B,196,768]`; vision peak memory ~1.41–1.43 GB (includes the
  1.40 GiB fp32 weights);
- text forward (tokenized role phrases, max_length=64): 3 phrases **4.10 ms**,
  12 phrases **5.60 ms**, pooled `[N,768]`; text peak memory ~1.41–1.43 GB;
- EOS pooling and tokenizer `return_attention_mask=True` were required (confirmed by
  the real probe; see §7).

**V2 stage-step probe** (`experiments/robotwin_v2/stage_probe.py`, bf16 autocast, fp32
weights, AdamW includes optimizer states, synthetic repeated current/future images;
one step per cell; warm timing is not sustained throughput):
- whole V2 policy: **392,054,214** parameters; trainable stage-1 16,866,246,
  stage-2 45.2M, stage-3 392.1M;
- stage-1 (vision/text frozen) B=8: peak **~1.73 GB**, ~0.10 s/step;
- stage-2 (vision last 4 blocks + post-LN) B=4: peak **~2.19 GB**, ~0.07 s/step;
- stage-3 (all trainable) B=4: peak **~5.81 GB**, ~0.14 s/step;
- probe policy stage-1 forward+backward B=1 fp32 (without optimizer) was 0.369 s at
  ~1.56 GB peak.

These numbers say a batch-4 stage-3 step fits on the 20 GB card in this short probe;
they do **not** cover dataloader/CPU image preprocessing, multi-worker throughput,
long-run allocator fragmentation, or real RoboTwin data. The audit `bench.py` (bf16/fp32,
CPU, last-4-block training, N=5/20 text) remains unrun; treat all timings above as
provisional.
