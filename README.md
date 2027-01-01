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
frozen SigLIP towers). The best full-V2 checkpoint (stage2) reaches **val action
L1 0.2606 / raw MAE 0.2994 / next-action L1 0.2629 / JEPA MSE 0.1583** on
`turn_switch`, and blind aggregate action L1 **0.1549**. The ablations are
informative and partly negative: removing the current task-level language/plan
condition improves validation action L1 by **17.1%** and blind aggregate by
**8.2%**, though it is worse on `click_alarmclock`; removing JEPA improves action
by **1.7%** despite JEPA dynamics beating an identity baseline (MSE 0.1583 vs
0.1994); next-action helps action; progressive unfreezing is roughly neutral.
These are offline demonstration metrics from 3 training tasks, one seed and
3 epochs, not closed-loop success. Current plans are conditioned at step 0 only
and the progress head is untrained; the language and JEPA designs need revision
before scaling to the full 35-task recipe (24 epochs). 54 V2 tests pass (195 with
the legacy suites); no RoboTwin simulator is present, so no closed-loop V2
success rate is claimed. The downloaded 224 checkpoint is a FixRes SigLIP 2 model
(375M parameters; `SiglipModel` format) loaded offline; the audit documents its
API and EOS-pooling requirement.

See the [V2 guide](experiments/robotwin_v2/README.md), the
[training and ablation report](experiments/robotwin_v2/TRAINING_AND_ABLATIONS.md),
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
