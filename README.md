# Roll-JEPA: Compressing the World Without Losing Control

Fan Yang<sup>1</sup>, Yuting Su<sup>1</sup>, Yuncheng You<sup>1</sup>, Zesen Gan<sup>2</sup>, Fugui Fan, Ningyuan Zhao<sup>1</sup>, Xiaobo Wang<sup>3</sup>, Peiguang Jing<sup>1</sup>

<sup>1</sup> Tianjin University · <sup>2</sup> HKUST · <sup>3</sup> SUAT

**[arXiv](https://arxiv.org/abs/2612.37438)** · **[Project page](https://teee000.github.io/Roll-JEPA/)** · [Demos](https://teee000.github.io/Roll-JEPA/#demos) · [Architecture](assets/roll-jepa/Roll-JEPA-Architecture.pdf) · [Full results](assets/roll-jepa/Roll-JEPA-Results-v2.pdf) · **[Reproduce LIBERO](benchmarks/libero/README.md)** · **[Reproduce MT50](benchmarks/metaworld/README.md)** · **[Reproduce RoboTwin](benchmarks/robotwin/README.md)**

**How can a robot extract compact, control-relevant features from visual observations?** Roll-JEPA trains a visual encoder end to end with two complementary objectives. Future prediction encourages compression, while action supervision helps preserve the details needed for precise control.

[![Roll-JEPA results on five simulation benchmarks with 23–28M parameters. The base LIBERO policy trains in about two hours and the RoboTwin policy in about 23 hours on one RTX 5090.](assets/roll-jepa/Roll-JEPA-Highlights-v2.png)](assets/roll-jepa/Roll-JEPA-Highlights-v2.png)

## Benchmarks

Each benchmark has its own guide. See the [environment comparison](benchmarks/robotwin/ENVIRONMENT.md) for compatible training and simulator setups.

| Environment | Setting | Success | Release status |
| --- | --- | --- | --- |
| [LIBERO](benchmarks/libero/README.md) | 40 tasks | **96.7%** base · **97.3%** augmented | [Base code available](benchmarks/libero/README.md) |
| [RoboTwin 2.0](benchmarks/robotwin/README.md) | 50 bimanual tasks | **86.3%** clean · **83.7%** randomized | [Training and evaluation](benchmarks/robotwin/README.md) |
| [DexJoCo](benchmarks/dexjoco/README.md) | 6 dexterous tasks | **64.3%** | Code release planned |
| [Meta-World MT50](benchmarks/metaworld/README.md) | 50 tasks | **91.7%** by task | [Training, rendering and evaluation](benchmarks/metaworld/README.md) |

We train the augmented LIBERO policy by applying independently sampled image transformations to the current and future observations. The same checkpoint achieves **97.3%** on LIBERO and **86.1%** on [LIBERO-Plus](benchmarks/libero/README.md#libero-plus) without fine-tuning.

## How Roll-JEPA works

**Roll** refers to an action-conditioned rollout in latent space. A shared predictor updates the visual representation using short blocks of expert actions. We supervise only the final predicted representation. An action head predicts expert actions from both observed endpoints.

Prediction gradients reach both branches of the joint-embedding predictive architecture (JEPA). Action supervision helps counter representation collapse without a separate target encoder, stop-gradient or an explicit anti-collapse loss. At deployment, the policy acts from the current inputs.

[![The shared encoder and action head learn from both observations. A recurrent predictor rolls the latent state forward using expert actions.](assets/roll-jepa/Roll-JEPA-Architecture.png)](assets/roll-jepa/Roll-JEPA-Architecture.pdf)

## Interesting Findings

In a [closed-loop LIBERO test](benchmarks/libero/README.md#representation-analysis), Roll-JEPA succeeded in **113 of 120 trials** using only the leading **32 principal components** of a 384-dimensional visual token. The intervention required no retraining.

## Real-world manipulation

On an AgileX PiPER arm, future prediction improved plug insertion from **58% to 68%** and block stacking from **64% to 76%** over 50 trials per task and policy. [Watch the robot](https://teee000.github.io/Roll-JEPA/#real-world).

## Qwen3.5-2B semantic-conditioning experiment

An experimental branch tests an asynchronous slow/fast interface: a frozen
Qwen3.5-2B parses instructions into structured plans, a small learnable interface
maps those plans into Roll-JEPA's task-embedding slot, and the original action
head remains the fast policy. No end-to-end gradient passes through the LLM.
See the [experiment guide](experiments/qwen35_fusion/README.md) for the
architecture, commands, measured latency, and current limitations. On five
unseen LIBERO-90 tasks, the branch reaches **1/10 zero-shot** and **44/50 after
five-demonstration adaptation per task**; after a deterministic parser guardrail,
the semantic checklist reaches **14/16 coarse** and **12/16 strict**. See the
[LIBERO-90 report](experiments/qwen35_fusion/LIBERO90_EVAL.md). A subsequent
π1-inspired zero-shot study did not reliably improve the 1/10 result; see the
[π1 zero-shot report](experiments/qwen35_fusion/ZERO_SHOT_PI1.md).

A few-shot ablation on the same five tasks (k=1/3/5, 20+ configurations with
5-trial screening and 10-trial validation) reaches **50/50 (100%) at k=3** and
**48/50 (96%) at k=5** with interface + adapter adaptation, and **45/50 (90%)
at k=1** with nearest-training-prototype initialisation plus adapter-only
training for 10 epochs (43/50 = 86% with the Qwen condition and
interface + adapter + action training). Adapter-only at 3 epochs reaches only
6/25 at k=1; adaptation budget, adapter training and condition initialisation
are the dominant factors, while replay and extra action/future heads did not
help. See the [few-shot ablation report](experiments/qwen35_fusion/FEWSHOT_ABLATION.md).

Three architecture directions from the [architecture review](experiments/qwen35_fusion/ARCHITECTURE_REVIEW.md)
were implemented and evaluated on five **complex** unseen LIBERO-90 tasks (multi-step,
relative placement, OOV objects). Zero-shot closed-loop success remained **0** for every
variant at the 40-task x 3-demo scale. With 3 demonstrations, the wrist baseline reached
18/25 (72%), multi-view wrist+agentview 19/25 (76%, best on the 3-step OOV task), token
cross-attention 17/25, 3-frame temporal 15/25, and flow-matching 12/25 (K=1) / 11/25
(K=8+Q rerank). See the [complex-task architecture report](experiments/qwen35_fusion/COMPLEX_TASKS_ARCH.md).

A follow-up **adapter-centric** study aligned the modules with a frozen visual backbone,
a visual adapter as the main transfer module, and a stable-gain action module. Keeping the
action MLP frozen and adding a rank-32 low-rank action adapter (103k parameters) reached
**40/50 (80%)** with 3 demonstrations and 10 trials per task on the same five complex tasks,
versus **36/50 (72%)** for the previous strong recipe; a 389k-parameter residual variant
also reached 40/50. The low-rank variant preserved relative placement (9/10 vs 8/10) and
improved the 3-step OOV task (7/10 vs 3/10); the overall difference is not statistically
significant, C4 remains hard (6/10), and zero-shot remains 0/10. A second training seed
(seed 9, 5 trials per task) also slightly favoured the low-rank variant (18/25 vs 16/25),
though relative-placement performance varied across seeds. A second ablation round
(CVA components, rank/LR, action hidden/output, k=1/3/5 budget, zero-shot variants) found
that with 5 demonstrations and 10 trials/task the low-rank variant reaches **46/50 (92%)**
versus **38/50 (76%)** for the previous recipe (paired McNemar p≈0.022); at k=1/3/5
(5 trials/task) it reaches 18/19/25 vs 17/18/20, and zero-shot remains 0/10 for all three
action-module variants. See the [ablation report](experiments/qwen35_fusion/ADAPTER_CENTRIC_ABLATIONS.md)
and the [adapter-centric architecture report](experiments/qwen35_fusion/ADAPTER_CENTRIC_ARCH.md).

## Roll-JEPA V2 (RoboTwin 2.0, in progress)

A new branch, `experiment/rolljepa-v2`, starts a from-scratch bimanual architecture
for RoboTwin 2.0 rather than adding modules to the frozen LIBERO policy. The V2
policy combines a SigLIP 2 vision/text encoder, a task-guided fusion adapter with
an independent scene token, a shared bimanual state encoder, a fully trainable
32x14 action head, an action-conditioned JEPA latent dynamics model, and a learned
progress head plus subtask manager. The geometry adapter, hand-written phase
machine and low-rank adapter are removed from the V2 path; legacy experiments and
checkpoints remain intact for reproduction.

The current release includes the core architecture, a plan-conditioned
`V2Inference` adapter, an offline Qwen V2 planner, and a strict real-data
RoboTwin mini-benchmark: 3 train tasks (`click_bell`, `handover_block`,
`place_a2b_left`; 148 clean episodes / 21,785 frames), 1 held-out validation
task (`turn_switch`; 48 / 3,280), and 3 blind tasks (`click_alarmclock`,
`handover_mic`, `place_a2b_right`; 149 / 19,832). Normalization bounds are
recomputed from the training split only; the blind tasks are evaluated offline
and never used for model selection.

Five matched-budget runs were completed (3 epochs, one per progressive-unfreezing
stage): full V2 plus four ablations (no JEPA, no next-action, no language/plan,
frozen SigLIP towers). After fixing a resume-warmup confound, a clean uninterrupted
full-V2 rerun selected **stage 3** and reaches **val action L1 0.2599 / raw MAE
0.2985 / next-action L1 0.2622 / JEPA MSE 0.1556** on `turn_switch`, with blind
frame-aggregate action L1 **0.1541** (task-equal 0.1273). The V2.1 P0 diagnostics
correct the earlier reading in several ways:

- **Persistence is still far stronger than every model.** Repeating the current
  expert action gives val L1 0.09685 (exec16 0.04975) and blind 0.07814 (exec16
  0.04489); the previous-action version gives 0.10439 / 0.08305. Even on the
  executed 16-step horizon, all P0-suite models remain 2.6–4.9x worse (val
  3.5–4.9x, blind 2.6–3.1x). The earlier
  "next-action beats next-persistence" claim is retracted: it compared against a
  time-misaligned `a_t` baseline. The time-aligned `a_{t+31}` reference is 0.0600
  (val) / 0.0631 (blind), far below the model's 0.2622 / 0.1794.
- **The current language condition is not validated.** `no_language` still improves
  val action L1 by 16.9%, but the blind gain is 7.7% frame-weighted and only 4.8%
  task-equal, almost all from `handover_mic`; `click_alarmclock` is worse without
  language and the first-two-task mean is better for full V2. On counterfactual
  inputs, empty language improves val action L1 from 0.2599 to **0.1769**, wrong
  object/skill barely changes the predicted actions, and visual attention is nearly
  invariant to language (cosine > 0.9989; scene tokens/attention unchanged).
- **JEPA's world-MSE advantage is mostly robot state.** World MSE falls from 0.1983
  (identity) to 0.1556, but the split shows robot 0.4911→0.3658 while scene
  prediction becomes **5.1x worse than identity** (0.0030→0.0154). The dynamics
  head is action-conditioned (correct expert actions are best), yet policy-predicted
  actions degrade it; the overall action-vs-JEPA gradient cosine is weakly positive
  (+0.046), not a simple cancellation. Gripper transition F1 is ~0 on val and
  0.077–0.127 on blind despite low MAE, so the model still fails contact timing.
- **P1 follow-up: previous-action history (A1) gives the first clear action gain.**
  Two matched 3-epoch runs append the previous executed command (14D) to the
  action/progress head only; the JEPA world latent is unchanged. `full_v2_prev_action`
  reaches val action L1 **0.2288** (−12.0%) and blind task-equal **0.1114** (−12.5%);
  `no_language` + history reaches val **0.1849** (−14.4% vs no_language) and blind
  **0.1291** / task-equal **0.1102** (−9.2% / −9.1%). A history probe degrades from
  0.2288 to 0.2604 (no history) and 0.2832 (mismatched history) on val, confirming
  the model uses the history. These gains are real but small relative to the
  persistence gap: even the best A1 run's exec16 is still 2.2–3.6x worse, val
  gripper accuracy drops, and offline evaluation teacher-forces expert history,
  so there is still no closed-loop or deployment-history evidence.
- **P1 A2: real joint qpos was collected and tested, but is not yet a consistent
  gain.** A rendering-free expert-action replay over all 345 clean episodes
  (52,604 raw rows, 7 tasks) produced measured 14D joint qpos; the verified
  convention is row t (after action row t) = HDF5 endpose row t (offset 0),
  with pilot mean position error 1.89 mm vs 6.70/7.58 mm for offsets −1/+1.
  Adding qpos to the per-arm state (8→15D; 30D total) gave mixed results in two
  matched runs: val action L1 worsened by 2.6% (no_language) / 1.6% (full), while
  blind improved by 3.1% / 4.2% (task-equal −2.5% / −3.2%). A qpos probe confirms
  both models use it (replacing qpos with the train centre worsens val by 42–78%).
  Replay qpos has dynamic-segment errors (train handover_block >5 mm on 9.4% of
  retained frames; max 51 mm), so error-aware masking/weighting and better qpos
  collection are the next steps. Relative-qpos actions (A3) were designed at
  that point and are tested in P1.5 below; 35-task training remains deferred.
- **P1.5: timing audit found and fixed the action-observation causality offset,
  then A3 relative arms / gripper heads and raster protocol validation were tested.**
  RoboTwin HDF5 `joint_action/vector` is the current drive target (not measured
  qpos), and RGB/endpose/qpos are captured after `a_t` was applied; the legacy
  target `a_t..a_{t+31}` therefore starts with an already-executed command and
  A1's `a_{t-1}` history is one command stale. Retained cache frames cover only
  85.35% of raw rows and 32 retained steps span 35-37 raw steps. We built
  raw-frame caches and the causal protocol `pi(o_t, q_t, a_t) -> [a_{t+1}..a_{t+32}]`
  (future obs at raw t+32, next target `a_{t+33}..`, JEPA conditioned on the new
  chunk). Under this protocol raw causal persistence Exec16 is 0.0399 (val) /
  0.0449 (blind); active-motion and delta-action diagnostics were added.
  A3.1 predicts arm deltas relative to the measured start-of-block qpos (decoded
  in-head, zero-residual init) with absolute gripper commands, an optional
  independent gripper head and open/close event head. In the causal-protocol
  screen, relative arms cut Exec16 from B1's 0.1336/0.0942 to **0.0667/0.0488**
  (val/blind, −50%/−48%) and Prefix1 by 83–85%; blind Active-motion L1
  (0.0576) is better than raw causal persistence (0.0771), while val Exec16
  (1.67×) and Delta Action L1 still trail persistence. An independent gripper
  head (B3) lowers gripper MAE by 22–27% and raises the stitched blind event F1
  under teacher history to 0.1975 (0.0837 under self-history); the event BCE
  loss (B4) did not improve event F1. Self-history block rollout raises blind
  Exec16 by +37.8% for causal absolute A1 (B0) versus +17.8%/+8.6%/+6.2% for
  B2/B3/B4. These are single-seed, 3-epoch offline results, not closed-loop
  success; B2/B4 selected epoch 1 as best.
  A2 30D online observation building (`state30` or 14D qpos) is implemented and
  verified with real checkpoints. WSL raster rendering (non-reference shader)
  now exercises get_obs/take_action, the 16-step queue, success/step-limit reads
  and A1/A2/A3 checkpoints; **raster results are not RT benchmark scores and no
  reference-RT closed-loop success exists yet.** Details in
  [V2.1 P1.5 causal/A3 report](experiments/robotwin_v2/V21_P15_CAUSAL_A3.md),
  [raster validation](experiments/robotwin_v2/RASTER_CLOSED_LOOP.md) and the
  [independent timing audit](experiments/robotwin_v2/TIMING_AUDIT_INDEPENDENT.md).
- **V2.2 P0 behavior diagnostics: visual input matters, but state/history
  shortcuts are strong; gripper failures are mostly timing and block-boundary
  artifacts in H16 teacher/self-history.** Natural wrong-image interventions degrade blind Exec16 by
  14–21% / active-motion by 27–35% and reduce dominant-arm accuracy (B2
  0.945→0.84, B3 0.957→0.89–0.90). A gray image changes Exec16 little in
  blind (+2.9–7.9%) and mixed in val (−14.6–+4.0%), and a fixed initial frame
  even improves blind Exec16 by 4–7% (but collapses B3's gripper event F1 from
  0.141 to 0.027). B3 on val (`turn_switch`) shows no consistent positive
  visual grounding: V1/V3/V4 are better (−3 to −15%), while V2/V5 are only
  +3.1%/+1.1% worse. Gripper event F1 rises strongly with tolerance (B3 blind
  self-history 0.084→0.226→0.369 at ±1/4/8). In H16 teacher/self-history
  45–65% of blind false alarms fall in the first two or last step of a
  16-step chunk (uniform 18.8%), but self-command reduces this to 21–28% and
  H4 is 85–86% vs a 75% baseline, so boundary concentration is regime-specific;
  B3 self-history predicts 682 events vs 298 target (median interval 5 vs
  135 steps) and its gain is concentrated in `place_a2b_right`, with
  `handover_mic` at 8.9 FP/episode and 11 side confusions. `Self-Command`
  (own gripper command in state) worsens B3 blind ExecAll by 21.6% and B2 by
  7.4%, reverses the B2/B3 blind ordering, and cuts B3 predicted events
  682→180; B2's F1@8 also drops 0.320→0.241. Shortening replanning to H=4/8/16
  is a clear offline gain: B3 blind ExecAll 0.0555→0.0333→**0.0197**, gripper
  F1@1 0.084→0.130→**0.242**, F1@8 0.369→0.455→**0.729**, boundary action jump
  ~0.088→0.024, at 4.0–4.2 ms/sample offline (blind) and ~4× decisions. These
  are offline diagnostics on expert observations, not closed-loop success.
- **V2.2 P1.2 gripper decoupling: the independent gripper head gives no gain;
  B2-G is the strongest best-checkpoint run on aggregate metrics, but the loss-weight effect is
  confounded with best epoch/vision state.** At matched epochs the independent
  head loses under both losses (weighted e1: B3-L vs B2 blind Exec16 0.0511 vs
  0.0488; grouped e3: B3 vs B2-G 0.0500 vs 0.0463). B2-G's best checkpoint is
  e3 (vision unfrozen) while B2/B3-L's is e1 (vision frozen); the same-epoch
  2×2 shows the loss effect is epoch-conditional (weighted loss better at e1,
  grouped loss better at e3; see below). B2-G relative to B2 gives
  val/blind Exec16 −6.4%/−5.1% and blind Event F1 0.0823→**0.1663**, but the
  blind gain is handover-driven (task-equal Exec16 only −2.1%), click Exec16
  is +23.4% worse and blind Prefix1 is 1.2% worse than B3. JEPA MSE rises
  mainly with grouped loss (B2 0.04–0.05, B2-G 0.18–0.25, B3 0.50–0.57) and
  is not world-model evidence. B2-G is the leading candidate for the next
  stage, pending self-command/H4/closed-loop checks. Full details, tables and
  limitations are in the
  [V2.2 P0/P1 report](experiments/robotwin_v2/V22_P0_P1.md) and
  [V2.2 tables](experiments/robotwin_v2/results/mini_ablations/v22/p0/tables.md).
- **V2.2 P1.2 same-epoch 2×2**: at e1 (vision frozen) grouped loss worsens
  Exec16 (shared head blind +0.0031, val +0.0054) while improving Event F1
  (+0.042); at e3 (vision unfrozen) it improves Exec16 (shared blind −0.0034,
  val −0.0027) and Event F1 (+0.024). The independent head gives no action
  gain at either epoch and lowers Event F1 under grouped loss (−0.0193 e1,
  −0.0134 e3) and at e3 under weighted loss (−0.0202). Hence B2-G's best-checkpoint lead is "grouped loss + training
  through vision unfreeze", not loss alone; it still dominates B3 and B2 on
  aggregate metrics at e3, while B2-G's click Exec16 and click Event F1 regress
  at both epochs (split-head B3's click F1 is higher than B3-L). B2-G is
  single-seed and untested under self-command/H4/closed loop.
- **V2.2 P1.1 multi-seed (B1/B2/B3 × seeds 8/17/42)**: the relative-arm action
  gain is robust (blind task-equal [episode-mean] Exec16 0.0805→0.0451/0.0452, −44%; val
  0.1303→0.0685/0.0715), but relative arm alone lowers gripper event F1
  (B1 0.1119 → B2 0.0850). B3 restores event F1 to 0.1187, yet its blind
  Exec16 is statistically tied with B2 and its val Exec16 is 4.3% worse;
  B3's event-F1 gain is concentrated in `place_a2b_right` (0.221 vs 0.109),
  while B1 has the highest click F1 (0.139). Val event F1 remains ≈0. Best
  epochs vary (B2 1/2/1, B3 3/3/1); both fixed-e3 and best-checkpoint numbers
  are reported in the [V2.2 seed tables](experiments/robotwin_v2/results/mini_ablations/v22/seed_tables.md).

These are offline demonstration metrics from 3 training tasks and 3 epochs, not
closed-loop success. B1/B2/B3 were replicated at seeds 8/17/42; B2-G/B3-L and
the P0 diagnostics are seed 8 only, and all H4/H8 and self-command results are
offline self-history rollouts on B2/B3. Current plans are conditioned at step 0 only,
the progress head is untrained, and the HDF5 data contain no measured joint qpos.
A P1 batch collector now obtains measured 14D joint qpos for all 345 clean
episodes (52,604 raw rows; ~11 min with 3 workers, seed from the archive) and
retained-frame alignment is verified, but A2 shows mixed results (val worse,
blind better) and replay qpos has dynamic-segment errors. The language and JEPA
designs also need revision before scaling to the full 35-task recipe (24 epochs),
and 35-task training remains deferred. 86 V2 tests pass (231 combined
with the legacy suites; the optional `benchmarks/metaworld` test needs a separate
`metaworld` environment). The
downloaded 224 checkpoint is a FixRes SigLIP 2 model (375M parameters;
`SiglipModel` format) loaded offline; the audit documents its API and EOS-pooling
requirement. A RoboTwin 2.0 environment was also set up on WSL and its
`check_env` passes, but SAPIEN ray tracing fails with `Vulkan Device is not
visible to CUDA`; reference-RT closed-loop rollout is therefore still blocked.
WSL raster validation is non-reference protocol evidence only and no RT success
rate is claimed (see the [simulator setup audit](experiments/robotwin_v2/SIM_SETUP_AUDIT.md)
and [raster validation](experiments/robotwin_v2/RASTER_CLOSED_LOOP.md)).

See the [V2 guide](experiments/robotwin_v2/README.md), the
[training and ablation report](experiments/robotwin_v2/TRAINING_AND_ABLATIONS.md),
the [V2.1 P0 diagnostics and protocol corrections](experiments/robotwin_v2/V21_P0_DIAGNOSTICS.md),
the [V2.1 P1 action-history report](experiments/robotwin_v2/V21_P1_ACTION_HISTORY.md),
the [V2.1 P1 qpos/A2 report](experiments/robotwin_v2/V21_P1_QPOS_A2.md),
the [V2.1 P1.5 causal/A3 report](experiments/robotwin_v2/V21_P15_CAUSAL_A3.md),
the [raster closed-loop validation](experiments/robotwin_v2/RASTER_CLOSED_LOOP.md),
the [independent timing audit](experiments/robotwin_v2/TIMING_AUDIT_INDEPENDENT.md),
the [full qpos collection audit](experiments/robotwin_v2/QPOS_COLLECTION.md),
the [qpos replay probe](experiments/robotwin_v2/QPOS_PROBE.md),
the [RoboTwin audit](experiments/robotwin_v2/ROBOTWIN_AUDIT.md), the
[SigLIP audit](experiments/robotwin_v2/SIGLIP_AUDIT.md), the
[mini-benchmark results](experiments/robotwin_v2/results/mini_ablations/table.md)
and the [first real-weight probe](experiments/robotwin_v2/results/first_probe_siglip.json).

<details>
<summary><b>View the detailed results poster</b></summary>

[![Benchmark comparisons, training costs, representation analysis and real-world results](assets/roll-jepa/Roll-JEPA-Results-v2.png)](assets/roll-jepa/Roll-JEPA-Results-v2.png)

</details>

### Figures

| Figure | PNG | PDF |
| --- | --- | --- |
| Highlights | [Image](assets/roll-jepa/Roll-JEPA-Highlights-v2.png) | [PDF](assets/roll-jepa/Roll-JEPA-Highlights-v2.pdf) |
| Benchmark comparisons and experiments | [Image](assets/roll-jepa/Roll-JEPA-Results-v2.png) | [PDF](assets/roll-jepa/Roll-JEPA-Results-v2.pdf) |
| Architecture | [Image](assets/roll-jepa/Roll-JEPA-Architecture.png) | [PDF](assets/roll-jepa/Roll-JEPA-Architecture.pdf) |

[Project page](https://teee000.github.io/Roll-JEPA/) · [Dragonfly logo](assets/roll-jepa/dragonfly.png)
