# Roll-JEPA V2 mini-benchmark：训练与消融实验

> 日期：2027-01-01（Australia/Perth）  
> 分支：`experiment/rolljepa-v2`  
> 范围：RoboTwin 2.0 **clean** 真实示范上的 3 训练 / 1 验证 / 3 盲测任务
> mini-benchmark；3 个渐进解冻 epoch（每阶段 1 epoch）的匹配预算训练与 4 组消融。

> [!WARNING]
> **V2.1 P0 更正声明（2027-01-02）**：本文件是 **V2.0 的历史记录**，以下内容已被
> [V2.1 P0 诊断与评测修正](V21_P0_DIAGNOSTICS.md) 取代：
> - `full_v2` 旧结果是中断恢复 run（stage2/3 跳过 warmup）。已修复 resume-warmup
>   并在 `legacy_resumed_full_v2/` 保留旧结果；后续主对照使用**未中断重跑**的
>   clean `full_v2`：val action L1 **0.2599**、raw MAE 0.2985、next L1 0.2622、
>   JEPA MSE 0.1556、blind frame L1 0.1541（task-equal 0.1273）。排序与结论不变。
> - **“next-action 优于 next-persistence（0.2629 vs 0.3583）”结论撤回**：旧基线
>   时间不对齐。时间对齐后重复 `a_{t+31}` 的 val L1 仅 **0.0600**，仍远优于模型
>   next-action 0.2622；详见 V2.1 报告 §2。
> - JEPA 的 world MSE 优势主要来自 **robot 子空间**；**scene 子空间反而比恒等预测
>   差 3.5–7.1 倍**。语言反事实（正确语言不优于错误语言、清空语言反而更好）与
>   梯度诊断见 V2.1 报告 §5–§7。
> 本文件其余 4 个变体的数值仍然有效；与 `full_v2` 的百分比差异请以 clean full 为准。

## 0. 结论先行

- 本轮**完成了**：严格 3/1/3 任务划分与训练集独立归一化、三阶段渐进解冻训练、
  完整验证曲线、最佳 checkpoint 选择、4 组同预算消融、3 个未见任务的离线评估、
  5 个最佳 checkpoint 的独立复评、离线基线、JEPA 动力学诊断、推理兼容性检查。
- 本轮**没有完成**：35/50 任务全量训练、24-epoch 生产配方、Progress Head 监督训练、
  RoboTwin/SAPIEN 闭环评测、Benchmark A–D 正式结果。本机没有仿真器，因此
  **没有任何闭环成功率**；下面所有数字都是真实示范上的离线预测指标。
- `full_v2` 最佳验证 checkpoint（**stage3**，clean 未中断重跑）在留出任务
  `turn_switch` 上取得 **action L1 0.2599 / raw MAE 0.2985 / next-action L1 0.2622 /
  JEPA MSE 0.1556**；3 个盲测任务聚合 action L1 为 **0.1541**（raw MAE 0.1745）。
  旧 resumed run（最佳 stage2，0.2606 / 0.1549）保留在 `legacy_resumed_full_v2/`。
- 4 组消融的核心发现（均为同 split / seed / 3-epoch / 三阶段预算；越低越好）：

| 被消融组件 | 最佳验证 action L1 | 相对 full_v2 | 盲测聚合 action L1 | 相对 full_v2 | 解释 |
| --- | ---: | ---: | ---: | ---: | --- |
| `full_v2`（旧 resumed；clean 重跑为 0.2599 / 0.1541） | 0.2606 | — | 0.1549 | — | 完整 V2 |
| 去掉任务语言/结构化 plan（`no_language`） | **0.2160** | **−17.1%** | **0.1423** | **−8.2%** | 当前语言条件未带来收益；`full_v2` 在 `turn_switch`/`handover_mic` 上明显更差，但 `click_alarmclock` 上反而更好，不是一致结论 |
| 去掉 JEPA（`no_jepa`） | 0.2562 | −1.7% | 0.1518 | −2.0% | JEPA 动力学本身优于恒等预测，但没有转化为动作收益 |
| 冻结 SigLIP 双塔（`frozen_backbones`） | 0.2579 | −1.0% | 0.1564 | +0.9% | 渐进解冻在 val 上略优、盲测上略差，基本中性 |
| 去掉 next-action（`no_next_action`） | 0.2677 | +2.7% | 0.1576 | +1.8% | next-action 辅助对当前动作有帮助，但其 JEPA MSE 反而最好，说明两项辅助目标存在竞争 |

- **JEPA 不是“没学到”**：在 1,744 个有效 future 帧上，`full_v2` 学到的动力学
  MSE **0.1583** / cosine **0.9178**，优于恒等预测（future world = current world）
  的 MSE **0.1994** / cosine **0.8978**。但在 `no_jepa` 中 action 指标反而更好，
  且 `no_next_action` 取得最低 JEPA MSE（0.1162）。这说明“能预测未来 latent”
  尚未转化为“能改善动作预测”。**V2.1 进一步拆分**：world MSE 优势几乎全部来自
  robot 子空间，scene 子空间预测反而比恒等差 3.5–7.1 倍（见 V2.1 §6）。
- **离线基线提醒（V2.1 更正）**：验证集上 persistence（重复当前 ground-truth
  action）的 action L1 为 **0.0968**（exec16 0.0498），仍优于所有模型；旧
  “next-action 优于 next-persistence（0.3583）”的比较时间不对齐，**结论撤回**。
  时间对齐的 `a_{t+31}` 参考 L1 仅 **0.0600**，远优于模型 next-action 0.2622；
  因此 next-action/JEPA 指标目前也不能证明规划能力。详见
  [V2.1 报告](V21_P0_DIAGNOSTICS.md) §2 与 §3.4。
- **可复现性**：5 个 run 的验证指标与独立 `eval_v2` 复评在 1e-4 内一致；
  `frozen_backbones` 的 stage1 与 `full_v2` 的 stage1 配置相同，二者指标逐项
  完全一致（action L1 0.26485、raw MAE 0.30134、next-action L1 0.27095、JEPA
  MSE 0.13350）。这说明训练、数据顺序与评估口径可复现。
- 结论应限定于本 mini-benchmark：3 个训练任务 / 148 episodes / 单 seed /
  3 epochs / 单验证任务 / 离线指标。它**没有验证** V2 的语言/JEPA/解冻假设，
  反而给出明确的负结果和下一步修改方向（§7）。

## 1. 数据与 split 协议

数据来自 RoboTwin 2.0 clean 示范（`head_camera`，原始 320×240，SigLIP 输入
224×224）。任务级严格不相交：

| Split | 任务 | Episodes | Retained frames | 用途 |
| --- | --- | ---: | ---: | --- |
| Train | `click_bell`, `handover_block`, `place_a2b_left` | 148 | 21,785 | 训练（唯一参与梯度更新的数据） |
| Val | `turn_switch` | 48 | 3,280 | checkpoint / 超参选择 |
| Blind | `click_alarmclock`, `handover_mic`, `place_a2b_right` | 149 | 19,832 | 不参与训练/选择的离线盲测 |

- 任务划分沿用 `robotwin_b_split.json` 的 35/5/10 提案：3 个训练任务取自 train，
  验证任务取自 validation，3 个盲测任务取自 blind_test。
- 原始 4 任务开发子集 196 episodes / 25,065 frames 被拆成 train（148 / 21,785）与
  val（48 / 3,280）；盲测另下载 3 任务（clean 149 episodes / 19,832 frames；
  archives 约 3.2 GB + 4.3 GB + 3.1 GB）。
- **不泄漏归一化统计**：训练 cache 的 action/state min–max 只在 3 个训练任务上
  重新计算（`data/robotwin_v2_cache_train/robotwin_stats.json`）；验证/盲测 cache
  仅提供读取帧所需的元数据，策略的归一化/反归一化始终使用训练集 bounds。
- 验证只使用 `turn_switch`（单步 press，与训练任务 `click_bell` 同技能、不同
  物体/开关场景）；盲测任务不在验证选择中使用。
- 盲测数据注意：`click_alarmclock` 50 episodes / 3,811 frames；`handover_mic`
  50 / 9,691；`place_a2b_right` 49 / 6,330。pinned archive 缺少
  `place_a2b_right` clean `episode46`，因此盲测总数为 149 而非 150。
- Plans：训练使用 `plans/robotwin_task_plans_train_mini.json`，验证使用
  `plans/robotwin_task_plans_val.json`，盲测使用
  `plans/robotwin_task_plans_blind_draft.json`（均为 draft/draft-reviewed，
  盲测三个为 draft/unreviewed）。审计细节见 `results/blind_task_audit.json`
  与 `plans/README.md`。

### 1.1 已知的 V2.0 条件限制

当前训练/离线评估把每个采样帧都关联到计划的第 0 步
（`dataset.plan_step_index: 0`），不会按时间或夹爪事件推进到后续子任务。因此：

- 多步 plan 的后续步骤（如 handover 的 `place`、place 的 relation `left_of/right_of`）
  目前只用于 schema/计划完整性和未来 Progress Head/SubtaskManager，不参与逐帧
  策略条件。对 `handover_mic`、`place_a2b_right` 的评估也只在 step 0 条件下进行。
- T2 的计划条件实际上只是**任务级首步条件**；本轮结果不能用来判断“分阶段计划
  条件”是否有价值，也不能解读为完整 handover/place 计划执行能力。
- 盲测计划本身的限制：`handover_mic` 方向不固定（right→left 34/50、
  left→right 16/50），单条 task-level plan 固定为多数方向；`place_a2b_right`
  的 object A/B 每集变化，只能使用开放角色短语。`click_alarmclock` 臂在
  left/right 间变化，计划用 `arm: both`（任一臂）。这些限制放大了盲测的噪声，
  也说明后续需要 per-episode/direction-conditioned plan 或场景物体清单。
- 因此 §4 的消融主要回答：**当前 step-0 任务级语言条件、当前 JEPA 配方、
  当前渐进解冻策略与 next-action 辅助，在离线动作/next-action/JEPA 指标上
  是否有收益**；并不覆盖完整结构化计划执行。

## 2. 训练设置

### 2.1 模型与损失

- 总参数 **392.05M**；SigLIP 2 backbone 375.19M（vision 92.88M + text 282.30M）。
- 可训练参数随阶段：stage1 **16.87M**（vision/text 冻结，fusion/semantic/state/
  action/dynamics/progress 可训练）；stage2 **45.22M**（vision 末 4 层 + post-LN
  解冻，text 仍冻结）；stage3 **392.05M**（vision/text 全部解冻，小学习率）。
- 损失：`action`（L1，gripper 维度 6/13 权重 0.2）+ `next_action`（同权重）+
  `0.5 × JEPA`（t+32 的 scene+state world latent MSE）。`progress` 无标签，
  未加入监督；grounding lambda 固定为 0。
- JEPA 的 future world target 对 target encoder stop-gradient；V2.0 没有 EMA
  target encoder、没有多 horizon 中间帧监督。
- 语义模式 `normal`：SigLIP 文本 tower 编码 source/target/task 三组角色短语，
  结构化字段（skill/arm/relation/direction/from_arm/to_arm）嵌入对应角色 token。

### 2.2 优化与渐进解冻

- 3 epochs，每阶段 1 epoch；batch=4，grad_accum=2，5446 microbatches/epoch，
  2723 optimizer steps/epoch；AdamW（betas 0.9/0.99，wd 0.01），bf16 autocast，
  grad clip 1.0，warmup 20 steps，cosine 到 5% 最低 LR；seed=8。
- 阶段 LR（其余模块）：stage1 fusion/state/action/dynamics = 1e-4；stage2 vision
  = 1e-5，其余 1e-4；stage3 vision = 5e-6，text = 1e-6，fusion/state/action/
  dynamics = 2e-5。
- 每 epoch 在完整 `turn_switch` 3,280 帧上做一次 forward-only 验证；选择指标为
  **验证 action L1（归一化、gripper 加权，越低越好）**，保存 `best.pt` 与每个
  epoch 的完整 checkpoint。
- 训练从 `torch.manual_seed(8)` 开始；backbone 为本地 SigLIP 2 FixRes 权重；
  数据加载 4 workers，验证 2 workers。

### 2.3 离线评估指标

`eval_v2.py` / `metrics.py` 统一计算：

- `action_normalized_weighted_l1`：与训练 action L1 同定义的验证损失（主指标，
  越低越好）。
- `action_raw_mae`：反归一化回原始动作单位后的 14 维 MAE；另给 arm MAE
  （12 维）与 gripper MAE（2 维）和 gripper 阈值准确率（raw ≥ 0.5 视为 open）。
- `next_action.*`：t+32 动作块的对应指标（只在 `future_observation_mask` 有效帧
  上统计）。
- `jepa.mse` / `jepa.cosine`：t+32 world latent（640 维）的 MSE / 余弦相似度。
- `mae_by_step`：32 步动作块逐 horizon 的 raw MAE，用于诊断误差随预测步长变化。
- 这些是**离线示范预测指标**，不是闭环任务成功率。主表中的 val/blind 指标由
  独立 `eval_v2` 重新加载各 run 的 `best.pt` 计算（batch=8、4 workers），不是直接
  抄训练日志；与训练时验证（batch=4）差异在 1e-4 内。

### 2.4 训练成本

| Variant | Stage1 (s) | Stage2 (s) | Stage3 (s) | 合计 (min) |
| --- | ---: | ---: | ---: | ---: |
| `full_v2` | 558.0 | 611.2 | 953.0 | 35.4 |
| `no_jepa` | 519.3 | 568.3 | 930.6 | 33.6 |
| `no_next_action` | 465.4 | 496.8 | 661.3 | 27.1 |
| `no_language` | 381.6 | 437.6 | 579.2 | 23.3 |
| `frozen_backbones` | 447.3 | 437.4 | 433.9 | 22.0 |

- 硬件：RTX 3080 20 GB、20 vCPU、30 GB RAM；bf16 autocast。
- `full_v2` 的一次 stage2 首次尝试在 global step ≈3080 遇到瞬态
  `CUDA_ERROR_UNKNOWN`，从 `checkpoint_epoch_1.pt` 恢复；表中为成功 run 的阶段
  耗时，不含失败尝试（详见 §8）。其余 4 个 run 均在 attempt 1 完成。
- 存储：每个 run 保存 `checkpoint_epoch_{1,2,3}.pt` 与 `best.pt`；`full_v2` 的
  stage1/2/3 checkpoint 分别约 1.6 / 1.8 / 4.4 GB（模型 + 该阶段优化器状态），
  `frozen_backbones` 的 checkpoint 约 1.6 GB。全量 35 任务训练前需重新估算保存
  间隔和磁盘预算。

## 3. 完整 V2 主结果（full_v2）

### 3.1 验证曲线（训练日志）

| Epoch / Stage | Train loss | Val action L1 ↓ | Val raw MAE ↓ | Val next-action L1 ↓ | Val JEPA MSE ↓ | Val JEPA cos ↑ | Gripper acc ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 / stage1（vision/text frozen） | 0.14500 | 0.26485 | 0.30134 | 0.27095 | 0.13350 | 0.9308 | 0.9060 |
| 2 / stage2（vision last-4） | 0.07699 | **0.26057** | **0.29946** | 0.26291 | 0.15826 | 0.9178 | 0.9135 |
| 3 / stage3（vision/text all） | 0.04719 | 0.26068 | 0.29973 | **0.26186** | 0.15512 | 0.9192 | 0.9122 |

- 训练 loss 持续下降（0.145 → 0.077 → 0.047），但验证 action L1 在 stage2 后基本
  饱和，stage3 略回退（+0.00011），因此按验证指标选出的 `best.pt` 是 **stage2**。
- 全量解冻（stage3）改善了 next-action L1（0.2629 → 0.2619）与 JEPA MSE
  （0.1583 → 0.1551），但没有改善当前动作 chunk 的 L1/raw MAE；在这个
  148-episode 小数据设置下，stage3 的 392M 可训练参数可能更容易过拟合当前动作
  头（单次运行、单 seed，不能据此判断更大数据上的行为）。
- JEPA MSE/cosine 在 stage1 最好（0.1335 / 0.9308），partial/full unfreeze 后
  latent target 随 encoder 变化，JEPA 指标反而变差；这提示后续需要 EMA target
  encoder 或更稳的 target 表示，不能仅凭 JEPA loss 下降判断表征质量。
- 独立复评（`best.pt`，batch=8）为 action L1 0.26055、raw MAE 0.29944、next L1
  0.26290、JEPA MSE 0.15826、JEPA cos 0.91781，与训练时验证一致。
- **可复现性一致性检查**：`frozen_backbones` 的 stage1 与 `full_v2` 的 stage1
  配置完全相同（vision/text frozen、相同 seed/数据顺序/损失/优化器），二者
  验证指标逐项一致：action L1 0.26485、raw MAE 0.30134、next-action L1 0.27095、
  JEPA MSE 0.13350。这说明数据顺序、初始化和评估口径在不同 run 之间可复现。

### 3.2 最佳 checkpoint 与推理检查

- 最佳 checkpoint：`checkpoints/robotwin_v2/mini_ablations/full_v2/best.pt`
  （epoch 2 / stage2），同时保留 `checkpoint_epoch_{1,2,3}.pt` 与 `metrics.jsonl`。
- `V2Inference` 从 `/tmp` 工作目录以 `best.pt` + 真实验证帧运行：输出有限
  `[32,14]` 动作块，执行一步后 queue 剩余 15；`progress_enabled=False`（progress
  head 未训练）。CPU 加载约 4.3 s、单次预测约 0.30 s；详见
  `results/mini_ablations/inference_smoke.json`。

### 3.3 盲测（离线）

`full_v2` 最佳 checkpoint 在 3 个未见任务上的独立离线复评：

| Task | Frames | Action L1 ↓ | Raw MAE ↓ | Next-action L1 ↓ | JEPA MSE ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| `click_alarmclock` | 3,811 | 0.0698 | 0.0828 | 0.0670 | 0.0287 |
| `place_a2b_right` | 6,330 | 0.0758 | 0.0952 | 0.0666 | 0.0136 |
| `handover_mic` | 9,691 | 0.2401 | 0.2573 | 0.2763 | 0.1032 |
| Blind aggregate（frame-weighted） | 19,832 | 0.1549 | 0.1755 | 0.1793 | 0.0639 |

- `click_alarmclock`（press）与 `place_a2b_right`（pick/place）的 action L1 很低
  （0.07 左右），与这些任务的动作/场景较平滑、且 step-0 条件足以覆盖主要
  运动有关；`handover_mic` 明显更难（0.2401），也是盲测聚合误差的主要来源
  （占 49% frames）。
- 盲测计划为 draft，且 `handover_mic`/`place_a2b_right` 只按 step 0 条件评估；
  这些数字不能作为闭环成功率或完整计划执行能力证据。

### 3.4 离线基线参照（重要）

为了判断 0.26 的 action L1 是否“足够好”，我们在同一验证/盲测帧上、使用相同
训练集归一化 bounds 与 32 步 mask，计算了三个不使用图像/模型的动作 chunk 基线
（`offline_baselines.py` → `results/mini_ablations/offline_baselines.json`）：

| Baseline / Model（旧版 next 列时间不对齐，仅保留作历史记录） | Val current L1 ↓ | Val old next L1 ↓ | Blind current L1 ↓ | Blind old next L1 ↓ |
| --- | ---: | ---: | ---: | ---: |
| Train-set mean action | 0.4204 | 0.4660 | 0.4018 | 0.4018 |
| Zero normalized action | 0.5710 | 0.5791 | 0.4925 | 0.4859 |
| Persistence（重复当前 ground-truth action） | **0.0968** | 0.3583 | **0.0781** | 0.2027 |
| `full_v2` old resumed best | 0.2606 | 0.2629 | 0.1549 | 0.1793 |
| `w/o language/plan` best | 0.2160 | **0.2012** | 0.1423 | **0.1621** |
| `w/o JEPA` best | 0.2562 | **0.2603** | 0.1518 | **0.1778** |

- 对当前动作 chunk，所有策略都明显优于均值/零基线，但都**差于 persistence**
  （`full_v2` 0.2606 vs 0.0968）。原因是 persistence 直接使用 ground-truth
  当前动作，而策略输入只有当前图像与 state，没有上一时刻动作/指令；动作序列
  本身很平滑，因此这是一个很强的离线参照（时间对齐的 exec16 仅 0.0498）；
  后续可测试把上一动作作为输入或 residual action head。
- **V2.1 更正**：`next-persistence` 两列（0.3583 / 0.2027）用 `a_t` 去预测
  t+32..t+63 chunk，而 V2 next-action 分支输入的是 **t+32 真实未来观测**，二者
  时间线不一致，**不能据此说模型 next-action 优于 persistence**。时间对齐的
  参考（重复 `a_{t+31}`）val L1 仅 **0.0600**、blind **0.0631**，远优于模型
  next-action（clean full 0.2622 / 0.1794）。完整时间对齐对照见
  [V2.1 报告](V21_P0_DIAGNOSTICS.md) §2.1 与
  `results/mini_ablations/v21/time_aligned_baselines.json`。
- 分任务看（盲测）：`click_alarmclock` 的 persistence 为 0.0758，`full_v2`
  0.0698（略优），`no_language` 0.0773（略差）；`place_a2b_right` 的
  persistence 0.0704，`full_v2` 0.0758、`no_language` 0.0736、`no_jepa` 0.0709；
  `handover_mic` 的 persistence 0.0841，所有模型均明显更差（0.21–0.24），说明
  handover 的跨任务泛化仍远未解决。
- 因此消融比较不应只看当前 action L1；但也不能把 next-action/JEPA 指标当成
  规划能力的证据（见上条更正）。语言/JEPA 的因果作用需要 V2.1 的反事实与
  分项诊断；上表也说明不能把“比 train-mean 好”直接解读为闭环可用性。

### 3.5 JEPA 动力学诊断

为判断 JEPA 是否只是学到恒等映射（future world = current world），在
`full_v2/best.pt` 上对完整验证集 1,744 个有效 future 帧（470 个 batch）比较：

- identity（future world ← current world）：MSE **0.1994**，cosine **0.8978**；
- 学到的 JEPA 预测：MSE **0.1583**，cosine **0.9178**；预测相对 current world 的
  平均 Δworld RMSE 为 0.4605。

因此 dynamics head 确实学到了非平凡的未来 latent 变化，而不是塌缩到恒等或
常数。但即便如此，本轮 `no_jepa` 的验证 action 指标在三个 epoch 上均略优于
`full_v2`，盲测聚合也略优（0.1518 vs 0.1549）；且 `no_next_action` 取得更低
JEPA MSE（0.1162，cosine 0.9394）：
`full_v2` 0.1583、`frozen_backbones` 0.1519、`no_language` 0.1540。这说明
“能预测未来 latent”与“能改善动作预测”之间仍有落差；可能的解释包括单 horizon、
无 EMA target、JEPA 与动作头共享表征但目标不完全一致、loss 权重或小样本波动。
这个落差本身是本轮最值得继续研究的问题之一，不能把 JEPA 当作已经验证有效的
组件。

## 4. 消融实验

### 4.1 设计与匹配预算

5 个变体使用同一数据 split、同一随机种子、同一 3-epoch / 三阶段优化预算
（除被消融模块外），只改变一个因素：

| Variant | 改动 | 目的 |
| --- | --- | --- |
| `full_v2` | 完整 V2 | 参考 |
| `no_jepa` | `lambdas.jepa = 0`，并完全跳过 dynamics/JEPA 计算 | JEPA 辅助监督对动作预测的贡献 |
| `no_next_action` | `lambdas.next_action = 0`，并跳过 next-action head/loss | t+32 动作辅助监督的贡献 |
| `no_language` | `model.semantic.mode = none`，跳过 SigLIP 文本 tower 与结构化字段，只保留 learned role bias | 任务语言/结构化 plan 条件的贡献 |
| `frozen_backbones` | 三阶段 vision/text 始终冻结 | 渐进解冻 SigLIP 的贡献 |

说明：`no_language` 不是把文本输入置零后仍走 text tower，而是直接绕过文本 tower
和 field IDs，避免无意义的文本前向；其余优化器、数据、调度完全一致。
消融配置见 `configs/ablations/*.yaml`，runner 见
`scripts/run_robotwin_v2_mini_ablations.sh`。`no_jepa` 的 total loss 不含 JEPA 项、
`no_next_action` 不含 next 项，因此**不能直接比较不同变体训练 loss 的绝对值**；
比较应以同一指标（如 val action L1）为准。

### 4.2 主结果

独立复评每个变体的 `best.pt`（batch=8、4 workers；val 为 `turn_switch`，blind 为
3 个未见任务）结果：

| Variant | Best epoch | Val action L1 ↓ | Val raw MAE ↓ | Val next-action L1 ↓ | Val JEPA MSE ↓ | Val JEPA cos ↑ | Blind action L1 ↓ | Blind raw MAE ↓ | Blind next-action L1 ↓ | Blind JEPA MSE ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full V2 | 2 | 0.2606 | 0.2994 | 0.2629 | 0.1583 | 0.9178 | 0.1549 | 0.1755 | 0.1793 | 0.0639 |
| w/o JEPA | 3 | 0.2562 | 0.2941 | 0.2603 | - | - | 0.1518 | 0.1727 | 0.1778 | - |
| w/o next-action | 2 | 0.2677 | 0.3080 | - | **0.1162** | **0.9394** | 0.1576 | 0.1781 | - | **0.0509** |
| w/o language/plan | 3 | **0.2160** | **0.2490** | **0.2012** | 0.1540 | 0.9201 | **0.1423** | **0.1560** | **0.1621** | 0.0676 |
| Frozen SigLIP towers | 2 | 0.2579 | 0.2955 | 0.2601 | 0.1519 | 0.9211 | 0.1564 | 0.1766 | 0.1809 | 0.0622 |

![Validation curves](results/mini_ablations/val_curves.png)

![Ablation comparison](results/mini_ablations/ablation_bars.png)

验证曲线（训练时 action L1）：

| Variant | Epoch 1 | Epoch 2 | Epoch 3 |
| --- | ---: | ---: | ---: |
| Full V2 | 0.2648 | 0.2606 | 0.2607 |
| w/o JEPA | 0.2630 | 0.2574 | 0.2562 |
| w/o next-action | 0.2702 | 0.2677 | 0.2678 |
| w/o language/plan | 0.2271 | 0.2179 | 0.2161 |
| Frozen SigLIP towers | 0.2648 | 0.2579 | 0.2600 |

盲测分任务 action L1 / raw MAE（括号内为相对于 `full_v2` 同任务的变化）：

| Variant | `click_alarmclock` | `place_a2b_right` | `handover_mic` |
| --- | ---: | ---: | ---: |
| Full V2 | 0.0698 / 0.0828 | 0.0758 / 0.0952 | 0.2401 / 0.2573 |
| w/o JEPA | 0.0643 / 0.0770（−8.0%） | 0.0709 / 0.0887（−6.4%） | 0.2392 / 0.2577（−0.4%） |
| w/o next-action | 0.0687 / 0.0821（−1.6%） | 0.0813 / 0.1024（+7.4%） | 0.2425 / 0.2580（+1.0%） |
| w/o language/plan | 0.0773 / 0.0949（**+10.7%**） | 0.0736 / 0.0917（−2.9%） | 0.2127 / 0.2171（**−11.4%**） |
| Frozen SigLIP towers | 0.0695 / 0.0824（−0.5%） | 0.0750 / 0.0943（−1.1%） | 0.2437 / 0.2600（+1.5%） |

### 4.3 分项解读

**1）语言 / 结构化计划条件（本轮最大、也最出人意料的效应）**

- `no_language` 的最佳验证 action L1 为 **0.2160**，比 `full_v2` 的 0.2606 低
  **17.1%**；raw MAE 0.2490 vs 0.2994（−16.8%）；next-action L1 0.2012 vs
  0.2629（−23.5%）。验证曲线从 stage1 到 stage3 均大幅领先（0.2271/0.2179/
  0.2161 vs 0.2648/0.2606/0.2607），其中 stage1 是除语义模式外完全相同的受控
  比较（相同 seed/数据/损失/优化器）。
- 盲测聚合 action L1 0.1423 vs 0.1549（−8.2%），raw MAE 0.1560 vs 0.1755
  （−11.1%）。但这**不是所有任务都更好**：
  - `handover_mic` 明显更好：0.2127 vs 0.2401（−11.4%），next L1 0.2440 vs 0.2763；
  - `place_a2b_right` 略好：0.0736 vs 0.0758（−2.9%）；
  - `click_alarmclock` 反而更差：0.0773 vs 0.0698（**+10.7%**），next L1 0.0708 vs 0.0670。
- 解释：在只有 3 个训练任务、文本 tower 在 stage1/2 冻结、且只使用 step-0
  task-level 短语的设定下，语言条件没有带来一致的泛化收益；在某些任务上
  （未见任务短语 `switch`/`microphone`、或长任务 handover）可能引入 OOD 条件，
  而 task-agnostic 的视觉-状态策略反而更稳。`click_alarmclock` 上 full_v2 更好，
  说明语言也不是完全无效。可能原因包括：训练任务/短语太少、冻结 SigLIP 文本
  表示未适配、文本条件与视觉目标不匹配、以及任务级 step-0 条件无法表达阶段。
- 这**不能**推出“语言无用”：当前评估只有一个验证任务、盲测多步任务也只按
  step 0 条件、单 seed、3 epoch；没有测语言反事实、跨任务路由或分阶段计划。
  它说明的是：**当前实现的 task-level step-0 语言条件没有通过本轮消融检验，
  需要重新设计/增强训练协议**，而不是继续假定其有效。

**2）JEPA（负结果但模块确实学到了动力学）**

- `no_jepa` 验证 action L1 0.2562 vs 0.2606（−1.7%），raw MAE −1.8%，盲测聚合
  0.1518 vs 0.1549（−2.0%）；三个 epoch 均略优于 `full_v2`。移除 JEPA 后训练
  速度也更快（33.6 vs 35.4 min）。
- 另一方面，JEPA 预测并非恒等：完整验证集 identity MSE 0.1994/cos 0.8978，
  学到预测 MSE 0.1583/cos 0.9178；`no_next_action` 更低至 MSE 0.1162/
  cos 0.9394。也就是说，动力学头确实在学习未来 latent，但当前 JEPA 目标与
  动作预测目标不完全一致，其梯度可能对共享 encoder 造成干扰，或当前
  t+32-only/无 EMA 的配方太弱/太容易。
- 这里有一个清晰的 trade-off：保留 JEPA 会降低 JEPA MSE（尤其在没有
  next-action 时），但当前动作指标反而由 `no_jepa` 最好；不能仅凭 JEPA loss
  判断 V2 的动作收益。
- 结论：**当前 JEPA 实现没有在动作指标上产生可测收益**；需要 EMA target、
  多 horizon、λ sweep、表征探针与更大数据来重新验证。它不是“未实现的空壳”，
  但也不是“已证明有效”的组件。

**3）next-action 辅助监督**

- 去掉 next-action 后，验证 action L1 变差 +2.7%（0.2677 vs 0.2606），raw MAE
  +2.9%，盲测聚合 +1.8%（0.1576 vs 0.1549）；`place_a2b_right` 明显变差
  （0.0813 vs 0.0758，+7.4%），`click_alarmclock` 略好、`handover_mic` 略差。
- 但 `no_next_action` 的 JEPA 指标最好（val MSE 0.1162、blind MSE 0.0509），
  说明 next-action loss 与 JEPA loss 在共享的 future encoder/target 表示上存在
  竞争/耦合。去除 next-action 让模型更专注于 latent dynamics，但牺牲了当前
  动作预测。
- 结论：**next-action 是当前配方中对动作最有帮助的辅助目标**；保留它是合理的。
  若要同时获得更好的 JEPA 表征，可考虑把 JEPA target encoder 与 next-action
  encoder 解耦、或调低 JEPA/next 权重。

**4）渐进解冻 SigLIP 双塔**

- stage1 中 `frozen_backbones` 与 `full_v2` 完全相同且指标逐项一致；stage2/3
  frozen 的验证 action L1 略优于 full（0.2579 vs 0.2606；0.2600 vs 0.2607），
  但盲测聚合 0.1564 vs 0.1549（+0.9%），分任务互有胜负（click/place 略好，
  handover 略差）。总体效应接近中性。
- 全量解冻的 stage3 对 full 也没有带来验证收益（0.2607 vs stage2 0.2606），
  说明在 148 episodes / 每阶段 1 epoch 的小预算下，解冻 28M–392M 参数没有
  体现预期收益；更可能受益于更大数据/更长训练/更细的解冻 schedule。
- 结论：**渐进解冻在当前 mini-benchmark 上未被验证为有效增益**；它不是负作用
  很大的组件，但也还不能声称“stage2 last-4、stage3 all”的配方优于冻结。
  由于 `frozen_backbones` 盲测略差，不能简单得出“永远冻结更好”的结论；应
  在完整 35 任务上重新做解冻消融。

### 4.4 综合结论

- 在本 mini-benchmark（3 训练任务 / 148 episodes / 1 验证任务 / 3 盲测任务 /
  单 seed / 3 epochs / 离线指标）中：
  - **最强离线动作结果来自去掉语言/结构化 plan 条件**（val −17.1%，blind
    aggregate −8.2%），但盲测分任务不一致，且缺少分阶段计划条件；
  - **去掉 JEPA 小幅但稳定地改善 action**，尽管 JEPA 动力学本身优于恒等预测；
  - **next-action 辅助对 action 有帮助**，但与 JEPA 指标存在 trade-off；
  - **渐进解冻在 val 上略好、blind 上略差，基本中性**。
- 因此本轮**没有验证**“结构语言 + JEPA + 渐进解冻”这三项 V2 核心设计能在
  离线动作预测上带来收益；相反，消融暴露了语言条件与 JEPA 目标的设计问题。
  这是有价值的负结果：V2 实现已端到端跑通，但在进入 35 任务/闭环评测前，应先
  修复这两个组件，而不是直接扩大训练规模声称 V2 有效。
- 所有结论受 §7 限制；盲测是离线示范指标，不是闭环成功率。

## 5. 复现

```bash
# 0) 前提：WSL 仓库根目录；真实数据 archives 已下载到 data/robotwin_v2_archives
# 下载命令（约 23 GB archives）见 scripts/prepare_robotwin_v2_mini_data.sh 头部注释。
# 1) 重建 train/val（及可选 blind）cache；只使用训练任务重算归一化 bounds
bash scripts/prepare_robotwin_v2_mini_data.sh
# 2) 训练 5 个变体（每个 3 epochs），并自动跳过已完成/失败重试
bash scripts/run_robotwin_v2_mini_ablations.sh
# 3) 独立复评 val + blind、生成 suite.json/table.md、基线与 JEPA 诊断、图表
bash scripts/collect_robotwin_v2_mini_results.sh
# 4) 单独复评某个 checkpoint
.venv/bin/python -m experiments.robotwin_v2.eval_v2 \
  --checkpoint checkpoints/robotwin_v2/mini_ablations/full_v2/best.pt \
  --split val
# 5) 测试
.venv/bin/python -m pytest experiments/robotwin_v2/tests -q
```

完整训练配置：`configs/robotwin_v2_mini.yaml`；消融：
`configs/ablations/{full_v2,no_jepa,no_next_action,no_language,frozen_backbones}.yaml`。
数据准备配置：训练/验证使用 `configs/robotwin_v2_mini.yaml` 的 `dataset` 与
`evaluation.val`；盲测使用 `configs/robotwin_v2_blind.yaml`。

## 6. 结果文件

- 训练日志（清理后的 stage1 + resume）：`results/mini_ablations/train_logs/full_v2.txt`
- 原始失败尝试日志：`results/mini_ablations/train_logs/full_v2_initial_attempt.txt`
- 全部变体训练日志：`results/mini_ablations/train_logs/{no_jepa,no_next_action,no_language,frozen_backbones}.txt`
- 逐 epoch 训练/验证 JSONL：`results/mini_ablations/training_metrics/*.jsonl`
- 独立离线复评：`results/mini_ablations/{variant}_{val,blind}.json`
- 汇总：`results/mini_ablations/suite.json`、`table.md`
- 图表：`results/mini_ablations/val_curves.png`、`ablation_bars.png`
- 离线基线：`results/mini_ablations/offline_baselines.json`
- JEPA 诊断：`results/mini_ablations/jepa_identity_diagnostic.json`
- 推理 smoke：`results/mini_ablations/inference_smoke.json`
- 盲测审计：`results/blind_task_audit.json`
- 配置：`configs/robotwin_v2_mini.yaml`、`configs/ablations/`、`configs/robotwin_v2_blind.yaml`

## 7. 局限与下一步

1. **没有闭环评测**：本机无 RoboTwin/SAPIEN，不同时具备 Python 3.10 + SAPIEN +
   renderer 环境；本轮所有数字是离线示范预测指标，不是 Benchmark A/B/C/D。
2. **样本与预算小**：3 个训练任务 / 148 episodes / 单 seed / 3 epochs / 1 个
   验证任务；不是 35 任务、24-epoch 生产配方。差异需多 seed、更长训练和完整
   5 任务验证集复核。`no_language`/`no_jepa` 的 val 优势可能在更多任务/更长期
   训练下改变。
3. **计划条件仍是 step 0**：多步计划未被逐帧使用；progress head 未训练。
   `handover_mic`/`place_a2b_right` 的盲测只在 step 0 条件下评估。下一步需从
   夹爪事件/人工边界生成 progress/子任务标签，并对比 oracle step 与 learned
   Progress Head 的分阶段条件收益；在此之前不能判断“完整结构化计划”的价值。
4. **语言条件需要重新设计**：当前只有 3 个任务短语、SigLIP text tower 在
   stage1/2 冻结，step-0 条件在 `turn_switch` 与 `handover_mic` 上反而变差。
   建议：增加任务/短语多样性、语言反事实/短语 dropout、场景物体清单、文本
   tower 更早解冻、per-episode/direction-conditioned plan、以及用更接近闭环的
   任务歧义场景评估语言作用。
5. **JEPA 需要更好配方**：当前只监督 t+32、无 EMA target、无多 horizon 中间帧、
   无在线 MPC；JEPA 动力学优于恒等但未转化为动作收益。建议：EMA target
   encoder、多 horizon（t+8/16/24/32）、λ/权重 sweep、JEPA-vs-next-action 解耦、
   latent 线性 probe/动作敏感性诊断，并在更大数据上重测。阶段 3 的 JEPA MSE
   退化也提示 target 表示稳定性值得单独研究。
6. **渐进解冻需要更大数据**：本 mini-benchmark 上解冻收益不明确；需在 35 任务、
   24 epochs 上重新做解冻 depth/LR/schedule 消融，不能据此外推。
7. **盲测计划与任务变体**：`handover_mic` 方向不固定（34/50 vs 16/50），
   `place_a2b_right` 与 `place_a2b_left` 物体 A/B 每集变化。后续应支持
   per-episode/direction-conditioned plan 或场景物体清单；`handover_mic` 的
   step-0 条件和方向风险必须在盲测解读中保留。
8. **完整训练资产与正式 Benchmark**：35 训练任务 archives 约 155.5 GiB，另需
   解压、HDF5、cache 与仿真器预算；A（50 任务回归）、B（35/5/10 冻结划分）、
   C（语言改写/反事实）、D（few-shot）都尚未运行。

## 8. 工程备注

- **一次瞬态 CUDA 失败与恢复**：`full_v2` 首次 stage2 在 global step ≈3080
  报 `CUDA_ERROR_UNKNOWN`（cuStreamSynchronize）。CUDA sanity 检查通过后，从
  `checkpoint_epoch_1.pt` 恢复：保留模型权重，重建 stage2 优化器/scheduler；
  失败尝试日志保留在 `train_logs/full_v2_initial_attempt.txt`。恢复后 stage2/3
  正常完成。`full_v2` 的 stage2/3 训练曲线可能受优化器重置影响，因此对
  `full_v2` 的严格对比应优先看未中断的 stage1；stage1 中 `no_language` 和
  `no_jepa` 已分别领先 full，且 `full_v2` 与 `frozen_backbones` stage1 完全一致。
  其余 4 个 run 均一次完成。
- 消融 runner 自带最多 3 次从最新 epoch checkpoint 恢复的自动重试；本次 4 个
  消融 run 都第一次即成功。
- 训练日志中的初始 LR 5e-6 是 warmup 20 步在第 0 步的调度值，会在 20 步内升到
  阶段配置 LR；不是配置错误。
- 所有 V2 单测在随机 tiny SigLIP 上运行；真实 SigLIP 路径由真实数据 smoke、
  5 个真实训练 run 与独立复评覆盖。全仓测试结果见 README / 最终提交说明。
