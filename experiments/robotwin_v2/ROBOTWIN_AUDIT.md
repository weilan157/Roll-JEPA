# RoboTwin 2.0 Audit for Roll-JEPA V2

**Scope.** Read-only audit of the existing RoboTwin 2.0 path in `/home/weiqi/Roll-JEPA` on `experiment/rolljepa-v2` at `382aba2` (2027-01-01). No existing code was modified and nothing was committed. V2 files created by the lead under `experiments/robotwin_v2/` were not used.

**Evidence.** Read the requested files; ran `python -m unittest benchmarks.robotwin.test_robotwin -v` with `.venv` (4/4 pass, including parameter count 26,393,504 and the gripper-loss assertion); ran a synthetic 40-frame HDF5 episode through `prepare` + `RoboTwinDataset` + `DataLoader` to verify the batch below; probed local filesystem and environments. No RoboTwin data, cache, simulator, or RoboTwin checkpoint exists on this machine at audit time, so simulator behavior is code-reading only.

**Bottom line.** Current RoboTwin is a task-ID-conditioned, one-horizon (t to t+32 retained frames) policy with joint-position targets, 16D end-pose state, a 32-step action chunk (first 16 executed), and weights-in-checkpoint normalization. V2 needs new text/plan, progress/subtask, and multi-horizon labels; only the original HDF5 images and the cached action/state vectors already exist.

## 1. Existing training contract

### 1.1 Batch keys, dtypes, shapes

`RoboTwinDataset.__getitem__` (`dataloader/robotwin_dataset.py:83-111`) returns one sample per **retained** frame; `collate_fn` is `default_collate` (`dataloader/libero_dataset.py:210-211`). Verified batch for B=2:

| Key | Per-sample | Batch | Exact semantics |
| --- | --- | --- | --- |
| `pixel_values` | `uint8 (1,3,240,320)` | `uint8 (B,1,3,240,320)` | Head-camera RGB at retained frame `t`; resize to width 320, height 240 (`image_size=[320,240]`). |
| `future_pixel_values` | `uint8 (1,3,240,320)` | `uint8 (B,1,3,240,320)` | Same at retained `min(t+32, L-1)`; clamped to last frame near episode end. |
| `action_sequence` | `float32 (32,14)` | `float32 (B,32,14)` | Raw 14D joint-position (qpos) targets at retained `t..t+31`, tail clamped to last real action. |
| `action_mask` | `bool (32,)` | `bool (B,32)` | `t+k < L`; invalid tail actions excluded from loss. |
| `next_action_sequence` | `float32 (32,14)` | `float32 (B,32,14)` | Raw targets at retained `t+32..t+63`, tail clamped. |
| `next_action_mask` | `bool (32,)` | `bool (B,32)` | `t+32+k < L`; can be all False near the end. |
| `future_observation_mask` | `bool` scalar | `bool (B,)` | `t+32 < L`; masks the future-feature loss. |
| `task_id` | Python `int` | `int64 (B,)` | Index into the sorted task vocabulary. |
| `state` | `float32 (1,16)` | `float32 (B,1,16)` | End-pose state at retained `t`: left pose 7 + left gripper 1 + right pose 7 + right gripper 1. |
| `future_state` | `float32 (1,16)` | `float32 (B,1,16)` | Same at retained `min(t+32, L-1)`. |

Semantics from `dataloader/robotwin_dataset.py:37-111` and `benchmarks/robotwin/prepare.py:20-25`:
- `h = common.action_chunk_size = 32`; `len(dataset)` is total retained frames, sampled uniformly one frame per retained index (not task- or episode-balanced). `self.frames[idx]` maps retained index to original HDF5 frame; `start = ends[ep] - length`, `t = idx - start`. With `use_proprio: false`, `state`/`future_state` are omitted; the config uses `true`.
- **Horizons are in retained frames, not raw simulator steps.** Preparation removes interior frames of stationary runs while keeping both endpoints (`retained_frames`); therefore one retained step can span more than one raw action, and by an episode-dependent amount. `t+32` means 32 retained frames unless the cache is rebuilt with `--already-cleaned` (see §2.2).
- `action_state.f32` columns `0:14` are actions and `14:30` are state (`prepare.py:55-59`); actions are 6 joints + 1 gripper per arm and state is end-pose (7+1+7+1, `utils/robotwin_inputs.py:4-19`; `README.md:47`). Gripper coordinates are explicitly indices **6 and 13** (`models/losses.py:24-28`); left arm first is consistent with `state`/qpos evaluation but not asserted by the loader, so verify arm ordering on real HDF5/simulator.
- Padding repeats the last real action/frame; it does **not** zero padded targets. Loss masks exclude invalid entries. When `future_observation_mask` is False (`t+32 >= L`), future pixels/state are the clamped last frame and `next_action_mask` is all False; when it is True, `next_action_mask` can still be partial near the end.
- **Action mirroring/augmentation: none.** There is no left-right arm swap, image flip, color jitter, or other augmentation in the RoboTwin loader or trainer (no mirroring matches in `dataloader/`, `train_roll_jepa.py`, or `benchmarks/robotwin/`). Images are decoded and resized only.
- **Channel-order caveat:** `read_images` uses `cv2.imdecode(..., IMREAD_COLOR)` without a BGR-to-RGB swap, with the comment that RoboTwin compressed frames already decode in RGB order (`robotwin_dataset.py:17-19`); the model applies RGB-ordered ImageNet mean/std (`utils/image_preprocess_roll_jepa.py:4-5`). The offline test only checks byte preservation, not semantic RGB/BGR order. Confirm this on real HDF5 and simulator frames, especially before swapping in SigLIP2 preprocessing.

### 1.2 Normalization bounds and gripper weights

- **Bounds source:** `prepare.py:94-105,134-138` computes per-coordinate min/max over **all** retained 30D vectors across the cache (every included task and `data_mode`), written to `robotwin_stats.json` as `{"robotwin2": {"meta": ..., "action": {"min":[14],"max":[14]}, "state": {"min":[16],"max":[16]}}}`. It is min/max, not mean/std; there is no fixed reference bounds file and no train/val split for statistics. Bounds for a 35-task subset (or a raw-step cache) differ from the 50-task reference cache.
- **Model mapping:** for `domain: robotwin2`, actions use `action_*` and proprio uses the stats key `state` (`models/policy.py:122-136`). Shape checks are strict (14 and 16). `_normalize` maps `x -> 2*(x-min)/max(max-min,1e-6) - 1`; denormalize maps `(x+1)*0.5*max(max-min,1e-6)+min` (`policy.py:168-180`); no clipping. `action_min/max` and `proprio_min/max` are **persistent buffers** (in `state_dict` and checkpoints); `image_mean/std` are non-persistent and rebuilt from constants.
- **Image normalization:** uint8 to float/255, then `(x - ImageNet mean)/std`, cast to model weight dtype (`policy.py:161-166`). State/action are normalized inside the model; pixel values remain uint8 in the loader.
- **Gripper loss weights:** both action heads use `weights = ones(14)` with `weights[[6,13]] = gripper_loss_weight` (config 0.2; `configs/robotwin_roll_jepa.yaml:65`); per-timestep error is `sum_j w_j*err_j / 12.4`. The unit test asserts 0.4/12.4 for the synthetic case (`test_robotwin.py:35-42`). This changes loss scaling only; targets and normalization are unchanged.

### 1.3 Losses, optimization, checkpoints

From `models/losses.py:14-84` and config (`configs/robotwin_roll_jepa.yaml:48-69`):
- `L_action` (current head): per-coordinate L1, gripper-weighted `/12.4`, then masked mean over `(B,32)` (`action_mask`), denominator `max(sum(mask),1)`.
- `L_next` (future-observation head): same loss for the action chunk at `t+32`, using future-frame features/state and `next_action_mask`.
- `L_future`: MSE between predicted latent and future-image latent, averaged over 384 dims per sample, then masked mean by `future_observation_mask`.
- `L_total = L_action + 1.0*L_next + 0.5*L_future` (`lambda_next_action=1.0`, `lambda_future_feature=0.5`).
- **Rollout:** current features and the 32 current actions are split into four 8-step chunks; each 8-step chunk (112D) is projected to 384D and fed with the current latent through the shared future-feature MLP for 4 steps; only the final predicted latent is supervised against `encode(future_pixel_values)`. Gradients flow through all four action chunks and both encoder branches (no target encoder/EMA/stop-gradient); verified by `test_robotwin.py:44-55`.
- **Training config:** seed 8, batch 192, 24 epochs, `drop_last=True`, bf16 autocast on CUDA, AdamW fused, lr 1e-4 for all three groups (`vision`, `action`, `future_feature`), betas (0.9,0.99), weight decay 0.01, warmup 1000, cosine to 3e-5, grad clip 1.0; ResNet-18 + BN frozen for epochs 1-3 and unfrozen at epoch 4. Parameter count 26,393,504 (ResNet-18 + 4-layer adapter, 4x1024 action MLP, 3x1024 feature MLP). Full reference data gives 5,005,508//192 = 26,070 batches/epoch and 625,680 total steps (`README.md:55-57`).
- **Checkpoint keys** (`utils/training.py:57-74`, `train_roll_jepa.py:232-240`): `epoch`, `use_proprio`, `global_step`, `model_state_dict`, `optimizer_state_dict`, `scheduler_state_dict`, `task_names`, `backbone_unfreeze_epoch`; for `domain == robotwin2` also `config` (full resolved YAML dict). No EMA is saved by this trainer; `ema_state_dict` exists only as an unused optional arg. Resume checks exact `task_names`, `use_proprio`, `warmup_steps`, and `unfreeze_epoch` (`train_roll_jepa.py:129-151`), so a 50-task checkpoint cannot be directly resumed on a 35-task split. Verified state dict has 220 tensors including the 4 normalization-bound buffers.

## 2. Dataset, cache, and local assets

### 2.1 Layout and verification

Expected HDF5 input (`README.md:27-35`; `prepare.py:49-80`): `data/robotwin/<task>/demo_{clean,randomized}/data/episodeN.hdf5` with `joint_action/vector [n,14]`, `endpose/{left_endpose,left_gripper,right_endpose,right_gripper}`, and `observation/<camera>/rgb [n]` (PNG/JPEG bytes or uint8 images). Only `head_camera` is configured.

Cache files (`prepare.py:83-141`): `episodes.json` (`meta` + entries `[rel_path, task_id, length, size, mtime_ns, offsets]`), `action_state.f32` (`float32 [N,30]`), `frames.i32` (`int32 [N]`, retained-to-source frame), and `robotwin_stats.json` (stats above; `frames.i32` always sits next to `index_path`). Reference full cache: 50 tasks, 26,806 valid episodes (2,450 clean + 24,356 randomized), **5,005,508 frames**, SHA-256 `6cb1aca4...` pinned by `prepare.py:16`; `excluded.txt` lists 265 archive paths. At N=5,005,508 the vector file is ~600.7 MB and `frames.i32` ~20.0 MB; index/stats are small. No image cache or feature cache exists: frames are decoded from original HDF5 on demand.

Verification chain:
- `prepare.py:124-132`: with `verify_reference: true`, requires exactly 50 tasks, 26,806 files, 5,005,508 frames, and matching ordered-vector SHA-256. `read_episode` validates action/state shapes, finiteness, and camera length (`prepare.py:49-80`).
- Loader (`robotwin_dataset.py:45-77`): checks `meta.vector_sha256` (when `verify_reference` true), equality of `meta` with stats and config (`task_names`, `camera_names`, `data_mode`, resolved `dataset_dir`, episode count), and each episode's path/size/`mtime_ns`; stale or moved files raise RuntimeError/ValueError. It also checks vector/frame array lengths.
- `download.py:18-24,60-112`: validates archive byte size + SHA-256, extracts only matching HDF5 members, writes `.archive_sha256` marker; re-runs skip only if marker matches.

### 2.2 Tiny subset cache (options and pitfalls)

`prepare.py` has **no subset/sample flag**. It always inventories all task dirs under `dataset.dataset_dir` (sorted), filters `excluded.txt`, and requires the selected `data_mode` folder(s) to exist for every included task (`prepare.py:28-46`). To build a tiny cache:
1. Use a **separate config** (do not edit the reference YAML) with `dataset.dataset_dir` pointing to a subset root (e.g. one or two task directories), `dataset.verify_reference: false`, separate `index_path`/`vectors_path`/`norm_stats_path` (and hence `frames.i32`), `data_mode: clean` or `both`, `domain: robotwin2`, `task_suites: [robotwin2]`.
2. Run `.venv/bin/python -m benchmarks.robotwin.prepare --config <subset-yaml>` (default `--config configs/robotwin_roll_jepa.yaml`; `--already-cleaned` skips stationary trimming, `prepare.py:144-153`). New self-computed stats/meta are written; reference checks must stay off for subsets/raw caches.
3. Subset archives can be fetched with `python -m benchmarks.robotwin.download --config <yaml> --tasks click_bell turn_switch` (archive sizes ~1.58 + 1.83 GiB); `--archives` selects the archive dir. Extracted HDF5 and cache need additional space. `--tasks` requires exact archive names and downloads the whole task.
4. For an **offline synthetic** smoke, follow `test_robotwin.py:57-93`: write one HDF5 with `joint_action/vector`, `endpose/*`, `observation/head_camera/rgb` (PNG bytes), call `prepare(cfg.dataset)`, then `create_jepa_dataset(cfg)`. This worked with 38 retained frames from a 40-frame episode and yields the batch above. Loader validation means editing HDF5 after preparation or moving the root invalidates the cache; rebuild.
5. Using `--already-cleaned` on raw full archives (or a custom raw index) is needed for **raw-step** horizons; it changes frame counts, stats, and `t+32` meaning, and cannot pass `verify_reference: true`. For 35-task training with default trimmed archives, use `verify_reference: false` and a fresh 35-task cache.

### 2.3 Archives and what exists locally

`archives.json` has 50 entries `{Path, Revision, Size, Sha256}`; total **241,710,830,044 B = 225.11 GiB** (241.71 GB). Per task: min `click_bell` 1.69 GB (1.58 GiB), median 3.44 GiB, mean 4.50 GiB, max `open_microwave` 16.05 GB (14.95 GiB); `adjust_bottle` 2.88 GiB. README advises ~500 GiB all-in for 50 archives + HDF5 + cache (`README.md:20`). Under the proposed split, train archives are 166,975,021,506 B (155.51 GiB), validation 22,284,344,275 B (20.75 GiB), blind 52,451,464,263 B (48.85 GiB); only training archives are needed for training.

Local probes: **no** `data/`, `data/robotwin_cache/`, or `data/robotwin_archives/`; no RoboTwin checkout (filesystem search found only this repo's code); no SAPIEN/`sapien`; no conda; `ROBOTWIN_ROOT` unset. `.venv` is Python 3.12 / torch 2.15.0+cu132 / torchvision 0.29.2 / numpy 2.6.0 / h5py 3.16 / cv2 4.11 / omegaconf 2.4; GPU RTX 3080 20 GiB. `.venv-libero` is separate; no `~/.cache/torch` weights and no `tensorboard` in `.venv` (config does not enable it). `checkpoints/` contains only `llm_qwen35_fusion` files; there is **no RoboTwin reference checkpoint** (`checkpoint_epoch_18.pt` is absent). Training dependencies (`requirements-train.txt`) and simulator pins are documented in `ENVIRONMENT.md:7-15,50-71`; eval needs Python 3.10/torch 2.4.1+cu121/SAPIEN, a separate environment from `.venv`.

## 3. Tasks and proposed Benchmark B split

### 3.1 50-task vocabulary (training IDs = sorted order from `inventory`)

`archives.json` and `step_limits.yaml` cover the same 50 tasks (asserted in `test_robotwin.py:26-33`); `results.json` lists the same 50 keys. Sorted order, which `prepare.py` assigns as `task_id`:

```text
adjust_bottle, beat_block_hammer, blocks_ranking_rgb, blocks_ranking_size, click_alarmclock,
click_bell, dump_bin_bigbin, grab_roller, handover_block, handover_mic, hanging_mug, lift_pot,
move_can_pot, move_pillbottle_pad, move_playingcard_away, move_stapler_pad, open_laptop,
open_microwave, pick_diverse_bottles, pick_dual_bottles, place_a2b_left, place_a2b_right,
place_bread_basket, place_bread_skillet, place_burger_fries, place_can_basket,
place_cans_plasticbox, place_container_plate, place_dual_shoes, place_empty_cup, place_fan,
place_mouse_pad, place_object_basket, place_object_scale, place_object_stand, place_phone_stand,
place_shoe, press_stapler, put_bottles_dustbin, put_object_cabinet, rotate_qrcode, scan_object,
shake_bottle, shake_bottle_horizontally, stack_blocks_three, stack_blocks_two, stack_bowls_three,
stack_bowls_two, stamp_seal, turn_switch
```

### 3.2 Unverified 35 / 5 / 10 proposal

**No user-design split or candidate-pair document exists in the checkout at audit time**; this is a first proposal inferred from task names and reference scores, assuming a **task-level split** (validation and blind tasks unseen during training). Not implemented or verified; task difficulty and held-out labels must be checked after data download.

**Train (35):**
`adjust_bottle, beat_block_hammer, blocks_ranking_rgb, click_bell, grab_roller, handover_block, hanging_mug, lift_pot, move_can_pot, move_pillbottle_pad, move_playingcard_away, move_stapler_pad, open_microwave, pick_diverse_bottles, pick_dual_bottles, place_a2b_left, place_bread_basket, place_burger_fries, place_can_basket, place_cans_plasticbox, place_container_plate, place_empty_cup, place_fan, place_mouse_pad, place_object_basket, place_object_stand, place_phone_stand, place_shoe, press_stapler, put_bottles_dustbin, rotate_qrcode, shake_bottle, stack_blocks_two, stack_bowls_three, stamp_seal`

**Held-out 15 (validation + blind):**

| Split | Task (nearest train support) | Skill/target coverage | Ref clean/rand (out of 50) |
| --- | --- | --- | --- |
| Val | `stack_bowls_two` (`stack_bowls_three`, `stack_blocks_two`) | 2-bowl stacking | 46/47 |
| Val | `place_bread_skillet` (`place_bread_basket`) | bread to different container | 48/35 |
| Val | `dump_bin_bigbin` (`put_bottles_dustbin`, `shake_bottle`) | pouring/dumping balls | 48/47 |
| Val | `turn_switch` (`press_stapler`, `click_bell`) | toggle/switch | 37/32 |
| Val | `put_object_cabinet` (`place_container_plate`, `place_object_basket`) | object into cabinet/container | 41/37 |
| Blind | `click_alarmclock` (`click_bell`, `press_stapler`) | precision press, new object | 50/49 |
| Blind | `blocks_ranking_size` (`blocks_ranking_rgb`) | ranking by new attribute (size) | 41/34 |
| Blind | `stack_blocks_three` (`stack_blocks_two`, `stack_bowls_three`) | 3-object long-horizon stacking | 48/50 |
| Blind | `handover_mic` (`handover_block`) | bimanual handover, new object | 50/50 |
| Blind | `place_a2b_right` (`place_a2b_left`) | spatial relation mirror | 26/21 |
| Blind | `place_dual_shoes` (`place_shoe`) | dual-arm paired placement | 29/30 |
| Blind | `shake_bottle_horizontally` (`shake_bottle`) | bottle, new trajectory/plan | 50/48 |
| Blind | `scan_object` (`grab_roller`, `lift_pot`) | tool + object bimanual scan | 33/36 |
| Blind | `open_laptop` (`open_microwave`) | articulated opening, new object | 47/49 |
| Blind | `place_object_scale` (`place_mouse_pad`, `move_pillbottle_pad`, `place_object_stand`) | precision placement on scale | 40/37 |

**Reasoning.** Held-out tasks span 10 distinct blind-test families (precision press, attribute ranking, 3-step stacking, handover, spatial relation, dual-object placement, bottle shaking, bimanual scanning, articulated opening, precision scale placement) plus 5 validation families (bowl stacking, bread placement, pouring, switch toggling, cabinet placement). Every held-out task has at least one close train counterpart, so structured plans/instructions can transfer while the object, target, or attribute changes. Train retains unique/harder skills (`hanging_mug`, dual/diverse bottle picking, `place_can_basket`, etc.) so the blind set does not remove an entire capability without support. Both groups should be evaluated under `demo_clean` and `demo_randomized`; that is a scene factor, not a task split. Reference epoch-18 clean/rand task means: blind 414/500 = **82.8%** / 404/500 = **80.8%**; validation 220/250 = 88.0% / 198/250 = 79.2%; full 50-task reference 86.32% / 83.68% (`results.json`). The blind set is slightly harder and includes `place_a2b_right`, `place_dual_shoes`, and `scan_object`; validation is disjoint and should be used for model selection only.

**Candidate train-to-held-out pairs used by this proposal:** `click_bell -> click_alarmclock`, `blocks_ranking_rgb -> blocks_ranking_size`, `stack_blocks_two -> stack_blocks_three`, `handover_block -> handover_mic`, `place_a2b_left -> place_a2b_right`, `place_shoe -> place_dual_shoes`, `shake_bottle -> shake_bottle_horizontally`, `grab_roller`/`lift_pot -> scan_object`, `open_microwave -> open_laptop`, `place_mouse_pad`/`move_pillbottle_pad -> place_object_scale`; validation: `stack_bowls_three -> stack_bowls_two`, `place_bread_basket -> place_bread_skillet`, `put_bottles_dustbin -> dump_bin_bigbin`, `press_stapler`/`click_bell -> turn_switch`, `place_container_plate`/`place_object_basket -> put_object_cabinet`. Other natural mirror pairs available if the user's design prefers them: `pick_dual_bottles <-> pick_diverse_bottles`, `place_can_basket <-> place_object_basket`, `place_bread_basket <-> place_bread_skillet`, `stack_bowls_two <-> stack_bowls_three`. Substitute the design's pairs if they differ. Task-role labels were inferred from names and cross-checked against public RoboTwin task descriptions ([RLinf guide](https://rlinf.readthedocs.io/en/release-v0.2/rst_source/examples/embodied/robotwin.html)); they remain unverified against this pinned simulator.

## 4. V2 labels: what exists, what must be added

The existing cache is a **trimmed-frame** store: `action_state.f32` and `frames.i32` contain only retained frames, not raw frames removed by stationary trimming. Consequently, horizons/progress in *retained frames* are derivable cheaply; raw-step labels need a raw cache (`--already-cleaned` on raw archives) or new indexing from raw HDF5.

| V2 need | Existing status | Required V2 change |
| --- | --- | --- |
| Structured plan per task (subtasks, ordered steps, targets/success criteria), instructions | **Absent.** Loader yields only `task_id`; `prepare.py` reads only actions/endpose/rgb; no plan/instruction JSON exists in the repo, and eval's generated instruction reaches the simulator but not the policy. | Add a task-to-plan/instruction asset (plain JSON is safest) for the 35 train tasks and all 50 eval tasks; add `task_name`, `instruction`/`plan` fields and collate; checkpoint/eval must carry or resolve plans. HDF5 may contain extra text keys, but there is no local data to check and current prepare ignores them. |
| Current subtask, step index | Step index `t` and episode length `L` exist internally (`robotwin_dataset.py:86-89`) but are not returned; semantic subtask ID/ground truth is absent. | Expose `step`, `episode_length`, `task_name`; define time progress. Semantic subtask labels require annotation/alignment (e.g. from plans) and must be added and validated; do not mistake time progress for subtask truth. |
| Progress labels | **Absent.** No per-step success/progress/phase field in cache. | Time progress `t/(L-1)` and future progress `min((t+h)/(L-1),1)` can be derived from cache; success-relative/semantic progress needs labels. Progress on retained frames differs from raw simulator steps; pick and document one definition. |
| Future frames at `t+8/16/24/32` | Only one future: `min(t+32,L-1)` alongside the current frame. | Add multi-horizon pixels (and states) with per-horizon masks `t+h<L`; near the end clamp to the last frame and mask. Intermediate retained frames are in HDF5 via `frames.i32` + offsets, so **no `prepare.py` rerun is needed** for retained-step horizons; decode cost rises from 2 to 5 images/sample (2.5x) and there is no image cache, so consider a resized-frame cache if I/O is the bottleneck. |
| Future state/action labels at intermediate horizons | `action_state.f32` stores all 30 dims for every retained frame; current batch exposes only states at `t`/`t+32` and action chunks at `t`/`t+32`. | Can slice states for `t+8/16/24` from the same cache. The current batch already spans actions `t..t+63`, so 32-step chunks starting at `t+8/16/24` can be assembled from `action_sequence` + `next_action_sequence` without more cache reads; near the end, masks/clamping apply. Longer horizons or chunks are available from the memmap but are not currently returned. |
| Episode/split/task metadata | Cache has sorted `task_names`; the sample does not return task name, clean/randomized mode, split, or episode length. Package split membership is not in the repo. | Add a split JSON (35/5/10) in experiment code; expose `task_name`, `episode_length`, optionally mode/rel path. No new prepare fields strictly required for task-level metadata. |

The four existing BPTT steps (8 actions each) already align with `t+8/16/24/32`; supervising intermediate decoded frames/states is a natural V2 extension, but it changes the data-loader contract and preprocessing (SigLIP2 letterboxing must be identical for current and all future frames).

## 5. Plugging a V2 policy into training and evaluation

### 5.1 Training interface

- **Dispatch:** `create_jepa_dataset` sends `dataset.domain == robotwin2` to `RoboTwinDataset` (`dataloader/libero_dataset.py:191-197`); `create_jepa_model` builds `CNNBPTTPolicy` (`models/policy.py:276-277`); `jepa_action_loss` consumes the batch keys above (`models/losses.py:41-84`). Any V2 loader must preserve these keys or its trainer must be separate.
- **Model contract used by trainer/loss:** `domain`, `use_proprio`, `action_dim=14`, `state_dim=16`, `action_chunk_size=32`, `latent_dim=384`, `action_mlp/action_output_norm/action_output`, `future_action_projection`, `future_feature_mlp/future_feature_output_norm/future_feature_output`, `online_encoder.backbone`, methods `encode`, `predict_action`, `predict`, `normalize_action`, `denormalize_action`, and finite norm bounds. `train_roll_jepa.py:72-122` hard-codes those module names for its three AdamW groups; `train_roll_jepa.py:15-29,188-189` freezes `online_encoder.backbone` for epochs 1-3. V2 can subclass/extend while retaining names, or use a V2 trainer; modules not explicitly added to the action/future lists fall into the shared optimizer group.
- **Existing condition hook:** `_prepare_mlp_input` accepts either `task_ids` or an external `task_embedding` of shape `[B,384]`; the embedding passes through trained `task_projection` and is concatenated with visual features (+ normalized state) for the action head (`models/policy.py:188-221`). This is the cleanest seam for a plan/instruction encoder to replace the task-ID lookup during initial V2 integration. `predict_action(..., task_embedding=...)`, `predict(...)`, and `forward(...)` already expose it, but `jepa_action_loss` currently passes `task_id` only.
- **Vision side:** existing encoder is ResNet-18 + 4-layer, 12-head concat self-attention adapter, one 384D query per camera (`models/vision_encoder.py:6-92`); `encode_tokens` exposes layer-4 tokens for token-level fusion if V2 reuses this encoder. Its docstring says 49 tokens for 224x224, but RoboTwin's 240x320 input gives an 8x10 = 80-token layer-4 map by ResNet-18 geometry; verify before reusing token-level fusion. A SigLIP2 replacement must carry its modules, preprocessing, and identifiers through the checkpoint and eval wrapper.
- **Task ID vs language:** current training/eval condition solely on learned `task_embedding` (50 rows). There are no language labels in training batches. A 35-task split yields a 35-row embedding; unseen validation/blind tasks cannot be looked up. If V2 uses structured plans/text, make that the primary condition and do not rely on task-ID embeddings for blind tasks.
- **Checkpoint compatibility:** `RobotWinInference` requires `saved["config"]`, `saved["task_names"]`, `saved["model_state_dict"]`, rejects non-`robotwin2` or missing `config.model.action_mlp`, sets `pretrained=False`, and calls `load_state_dict(..., strict=True)` (`benchmarks/robotwin/policy.py:17-35`). Keep the config dict, task metadata, and norm-bound buffers in V2 checkpoints; construct every new module from the saved config. Plan/preprocessing metadata must be self-contained or at an absolute path because eval children `os.chdir` to the simulator root (`eval_robotwin_roll_jepa.py:61`). `weights_only=True` is used: avoid custom objects in checkpoints; plain dict/list/str/tensors only. `ema_state_dict` is not produced by `train_roll_jepa.py`.

### 5.2 Inference/evaluation interface and queue

- `RobotWinInference` (`benchmarks/robotwin/policy.py:13-78`) loads the checkpoint on CPU/GPU, builds the model, sets `horizon = config.inference.action_execution_horizon` (16, must be <=32), and holds `self.queue`. `set_task(name)` clears the queue and maps the name to a task ID (KeyError if missing); `reset()` only clears the queue.
- `predict_chunk(observation)` requires `set_task`; builds `[C,3,240,320]` uint8 from `observation["observation"][camera]["rgb"]` using `rgb_chw`; builds state via `observation_pose(observation["endpose"])` (left/right endpose + gripper); calls `model(pixels, state, ids)["action"]` under optional bf16 autocast; denormalizes and checks finite, returning `[32,14]` float32. It takes **no instruction/plan/progress** argument.
- `step(observation, instruction=None)` ignores `instruction`: if the queue is empty it predicts a 32-step chunk, pushes the first 16 actions, and pops one 14D copy per call. The evaluator refreshes the observation only when the queue is empty (plus dynamic-light/pointcloud cases): `refresh = not model.queue or ...` (`eval_robotwin_roll_jepa.py:124-129`), so during the 16-action open-loop execution `step` receives `obs=None`.
- **Eval protocol** (`eval_robotwin_roll_jepa.py:76-139,163-224`): seeds start at `100000*(1+seed)`; an expert episode must succeed before the policy replays the same seed; rejected expert seeds advance; every accepted policy episode counts in the denominator; success is `env.eval_success` within the task limit; default trials 50, workers 4, default limits from `step_limits.yaml` (`--limits release`), with `--limits simulator` using the checkout YAML. Outputs per-task JSON + `protocol.json` (checkpoint SHA-256, tasks, limits, scene) + `summary.json`; changed settings require a new output directory. Two scenes (`demo_clean`, `demo_randomized`) are run separately by `scripts/eval_robotwin.sh`.
- **For V2 eval:** keep the queue/horizon (16) for comparability. Add a plan/instruction/context argument or a plan registry keyed by task name instead of relying on `set_task` membership; support unseen task names. Add an internal progress counter (increment in `step`, clear in `reset`/`set_task`) if the policy conditions on progress; note that training progress on retained frames and eval progress on raw simulator steps are not the same clock, and the env loop does not pass `env.take_action_cnt` or subtask state into the policy. If V2 needs fresh observations or plan-stage updates every step, the refresh condition and `step` call in `eval_robotwin_roll_jepa.py` must change. For 10 blind + 5 validation tasks, `--tasks` already accepts any of the 50 names, but the checkpoint must condition on them; a 35-task model with strict checkpoint loading cannot use `set_task` for those names.
- **Dependencies/preprocessing:** the simulator env is Python 3.10/torch 2.4.1+cu121/SAPIEN 3.0.0b1 (`ENVIRONMENT.md:9-15`), distinct from the training `.venv`; any V2 vision-language stack must be installed there or precomputed/embedded. The eval wrapper currently enforces `camera_names == ["head_camera"]` (`eval_robotwin_roll_jepa.py:71-72`), so wrist views need changes. Resolve plan/tokenizer paths before child `chdir` or embed them.

### 5.3 What cannot be verified without simulator/data

- **No simulator available:** actual `envs.<task>` modules, `env.setup_demo`, `env.play_once`, `env.take_action(..., action_type="qpos")` semantics/arm ordering, `env.eval_success`, `step_lim` behavior, expert seed rejection, `generate_episode_descriptions(...)["unseen"]`, `env.crazy_random_light`/`clear_cache_freq`, SAPIEN/Vulkan/cuRobo compatibility, and a real `check_env.py` pass are all unverified. Closed-loop V2 success, plan/progress benefit, latency, GPU memory, and multi-worker stability cannot be measured locally.
- **No RoboTwin HDF5 data/cache/archives:** actual HDF5 keys, image encoding/channel order, action arm ordering, stationary-frame counts, normalization values, archive download success, and reference frame counts/digest are not independently checked. `results.json` numbers are recorded reference results, not reproduced.
- **No RoboTwin checkpoint:** no `checkpoint_epoch_18.pt` exists locally; the reference baseline cannot be run. A matched 35-task baseline would have to be trained (or obtained) for a fair V2 comparison; the 50-task reference scores are context only.

## 6. Recommendations for first implementation and smoke

1. **Freeze split and plan assets first:** write `experiments/robotwin_v2/robotwin_b_split.json` (35/5/10 above), tests asserting the three sets partition the 50 tasks, and a `plans/` JSON/instruction registry for all 50 tasks (train plans + held-out plans). Do not modify `benchmarks/robotwin/*` or the reference YAML; keep V2-specific configs/caches separate. Download only the 35 training archives (~155.5 GiB) and simulator assets; validation/blind can be evaluated in the simulator without training demos.
2. **Build the 35-task training cache** with a V2 YAML: `dataset_dir` = directory containing only the 35 training task folders, `data_mode: both` (or clean/randomized separately for ablations), fresh cache paths, `verify_reference: false`, `domain: robotwin2`. Confirm stats/meta are regenerated and use the new bounds (do not reuse full-50 stats). If raw-step horizons/progress are required, add a separate raw-step cache (`--already-cleaned` on raw archives) and document that `t+32` semantics and stats change.
3. **Implement V2 data as a wrapper/subclass** of `RoboTwinDataset`: preserve all existing keys, add `task_name`, `plan`/instruction id, `step`, `episode_length`, progress, and multi-horizon pixels/states/masks. Derive scalar/horizon fields from the existing index/vectors; only plan/subtask/semantic progress need new assets. Unit-test shapes/dtypes, near-end clamping/masks, horizon masks, plan lookup for train and held-out names, and determinism; benchmark 5-frame decode throughput before committing to full training.
4. **Keep the V2 policy checkpoint self-contained and eval-compatible:** preserve required module names/attributes or write a V2 inference class; use the `task_embedding` hook for plan features; save config, all-50 plan metadata (separate from the learned task vocabulary if needed), norm bounds, preprocessing parameters, and tokenizer identifiers in/alongside the checkpoint. Ensure strict `weights_only=True` loading, no downloads, and absolute paths for external assets. Evaluate with the 16-step queue/horizon and plan/progress passed outside the action head.
5. **Smoke in this order:** (a) run existing offline tests: `.venv/bin/python -m unittest benchmarks.robotwin.test_robotwin -v` (currently 4/4 pass); (b) synthetic 2-task/2-episode HDF5 subset -> prepare -> V2 DataLoader -> one batch forward/backward; assert finite total/aux losses and nonzero gradients for every new module; overfit a fixed tiny batch for a few steps; (c) optional real-data smoke with one task (`download --tasks click_bell`, ~1.58 GiB archive) into a separate cache/config, with `pretrained: false` (no cached ResNet weights locally), batch size 2-4, `num_workers 0`, `max_batches` 2, separate run name; (d) only then download the 35 training tasks and launch V2 training with a schedule/LR appropriate to the smaller, split-specific step count (the reference 24-epoch/26,070-steps-per-epoch plan was for all 50 tasks).
6. **Evaluation discipline:** keep `demo_clean` and `demo_randomized` separate; use validation 5 only for model/HP selection and touch blind 10 once per frozen configuration; evaluate per-task plus macro average, and report both scenes. A matched 35-task baseline (original architecture trained on the same 35 tasks) is needed to attribute V2 gains; reference 50-task results are not an apples-to-apples baseline. Since no simulator/checkpoint exists here, first obtain the pinned simulator checkout/assets and a working baseline, run `check_env`, then do a 1-trial `click_bell` + one held-out task smoke before the full 50-trial protocol.
