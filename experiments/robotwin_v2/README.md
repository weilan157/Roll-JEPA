# Roll-JEPA V2：Structured Language-Guided Predictive Action Model

> 分支：`experiment/rolljepa-v2`（从 `experiment/qwen35-2b-fusion` 的 `382aba2` 切出）。
> 本目录是 V2 的独立实现与首轮基础设施；旧 LIBERO/Qwen adapter-centric 代码与历史
> 权重保持不变，仅用于复现。

## 1. 当前进度（V2 骨架 + mini-benchmark 训练/消融）

本轮完成 **V2 核心策略、真实数据训练链路、mini-benchmark 三阶段训练与 4 组消融**；
这不是 35 任务 24-epoch 生产训练，也不是闭环评测：

- [x] 双臂结构化任务 schema（14 个基础技能、left/right/both、handover、关系/方向、
  open-vocabulary source/target、严格校验与 JSON 序列化）。
- [x] SigLIP 2 双塔封装（NaFlex patchified vision、text token/pooled、角色短语编码、
  冻结/末 N 层解冻）。
- [x] 任务引导视觉融合适配器（独立 scene query + source/target/task 角色交叉注意力；
  scene 不依赖任务条件）。
- [x] 双臂状态编码器（16→2×128，左右共享权重 + arm identity）。
- [x] 全可训练 32×14 双臂 Action MLP（1792→1024×4→448）。
- [x] JEPA 动作条件潜在动力学（scene+state 世界潜变量、32 步动作按 4×8 分组、
  支持多 horizon 预测；V2.0 默认只监督 t+32）。
- [x] 学习式 Progress Head（RUNNING/SUCCEEDED/FAILED + completion）与
  SubtaskManager（成功推进、失败重试/重规划、阶段切换时丢弃旧 action chunk）。
- [x] RollJEPAV2Policy（当前动作/下一动作/JEPA/progress 联合损失、动作/状态归一化、
  checkpoint 保存加载、配置构建）。
- [x] 源任务训练脚手架：RoboTwin 数据包装器、结构化 plan 表、阶段式解冻与
  分组学习率、SigLIP 图像预处理接入、官方评测/未知任务盲测仍待接入真实数据。
- [x] CPU 单测（**86 个 V2 测试**，随机 tiny SigLIP，不依赖预训练权重；覆盖任务
  过滤、离线指标、语义/损失消融开关、推理与规划器、V2.1 诊断、resume-warmup
  与 A1 历史动作）与完整 V2 smoke；V2 + 旧 Qwen/legacy/robotwin 测试
  **231 passed**（可选
  `benchmarks/metaworld` 需单独的 metaworld 环境；裸 `pytest` 会在收集该文件时
  报缺包）。
- [x] 两份基础设施审计：`ROBOTWIN_AUDIT.md`（数据/训练/评测接口、任务划分提案）
  与 `SIGLIP_AUDIT.md`（真实 224 权重加载、FixRes/NaFlex API、EOS 池化、
  参数/冻结）；真实 SigLIP 权重已下载到 `/home/weiqi/models/SigLIP2-base`。
- [x] 真实 SigLIP 权重上的 V2 前向/反传/延迟/显存 probe（`probe_siglip.py` +
  分阶段训练 step probe；结果见 §5.2；仍只是单步/短测，不是完整训练基准）。
- [x] **真实 RoboTwin 4 任务开发子集**：`click_bell`、`handover_block`、
  `place_a2b_left`、`turn_switch`（clean：196 episodes / 25,065 retained frames；
  archives 13 GB，解压 15 GB），构建了 V2 专用 cache 和结构化 plan 表；
  真实数据 V2 训练 smoke 与 checkpoint 推理均跑通（§5.3）。
- [x] V2 推理适配器 `inference.py`：按 plan 注册表选任务（允许未见任务名）、
  SigLIP 预处理、16 步 action queue、可选 Progress Head 阶段切换；已验证
  从另一个工作目录加载训练 checkpoint 并输出有限动作块。
- [x] Qwen V2 规划器 `planner.py`：bimanual prompt + 严格 JSON 解析；在真实
  Qwen3.5-2B 上对 click_bell、handover_block、turn_switch 三条指令均得到
  合法且语义正确的计划（§5.3；仍需人工复核）。
- [x] **严格 3/1/3 mini-benchmark split 与独立归一化**：训练 `click_bell`、
  `handover_block`、`place_a2b_left`（148 episodes / 21,785 frames），验证
  `turn_switch`（48 / 3,280），盲测 `click_alarmclock`、`handover_mic`、
  `place_a2b_right`（149 / 19,832）。归一化 min–max 只在训练 split 上重算；
  盲测 3 计划均为 draft，真实 HDF5 审计见 `results/blind_task_audit.json`。
- [x] **训练期验证与离线评估链路**：`train_v2.py` 每 epoch 在完整验证集上评估并
  保存 `best.pt`、`metrics.jsonl`；`metrics.py` / `eval_v2.py` 支持独立复评
  val/train/blind；`summarize_mini_ablations.py` + `plot_mini_ablations.py`
  生成逐 run JSON、汇总表与 PNG 图表。
- [x] **完整三阶段训练（mini-benchmark 预算）**：`full_v2` 跑完 stage1（vision/
  text 冻结）→ stage2（vision 末 4 层）→ stage3（全部解冻），每阶段 1 epoch。
  V2.1 修复 resume-warmup 后**未中断重跑**：验证 action L1 0.26485 → 0.25998 →
  **0.25988**，按验证 action L1 选出最佳 **stage3** checkpoint（raw MAE 0.29851）。
- [x] **4 组同预算消融**：`no_jepa`、`no_next_action`、`no_language`、
  `frozen_backbones`；与 `full_v2` 使用相同 split、seed、3-epoch/三阶段预算；
  离线 val + 3 个盲测任务结果见 `results/mini_ablations/` 与
  [训练与消融报告](TRAINING_AND_ABLATIONS.md)。
- [x] **推理兼容性复验**：从 `/tmp` 工作目录加载 `full_v2/best.pt` + 真实验证帧，
  CPU 上输出有限 `[32,14]` chunk，`step` 后 queue 剩余 15（progress 未启用）。
- [x] **V2.1 P0 诊断与评测修正（2027-01-02）**：时间对齐 persistence 基线、
  task/episode 等权、exec16/prefix、分臂、夹爪事件 F1、语言反事实与注意力、
  JEPA scene/robot 拆分与动作条件、梯度余弦、HDF5 真实 qpos 审计、RoboTwin
  闭环环境调查。核心结论和全部数据见
  [V2.1 P0 诊断与评测修正](V21_P0_DIAGNOSTICS.md)。
- [x] **V2.1 P1 A1 历史动作输入（2027-01-02）**：`PreviousActionEncoder` 把上一
  时刻已执行命令（14D）编码后仅追加到 action/progress head 的 joint；JEPA world
  不变。匹配训练 `full_v2_prev_action`（val 0.2288 / blind 0.1335）与
  `full_v2_prev_action_no_language`（val 0.1849 / blind 0.1291），均优于 P0 锚点；
  因果探针确认历史被使用；仍落后 persistence 2.2–3.6×（exec16）。真实 qpos 可
  不渲染回放采集（14D，单条约 23–29 s），A2/A3 待做。详见
  [V2.1 P1 报告](V21_P1_ACTION_HISTORY.md) 与 [QPOS_PROBE.md](QPOS_PROBE.md)。
- [x] **V2.1 P1 A2 真实 qpos 采集与状态输入（2027-01-02）**：345/345 clean
  episodes（52,604 raw rows）不渲染回放采集实测 14D qpos，offset 0 对齐验证；
  retained cache 21,785/3,280/19,832×14；A2 每臂 15D / 总 30D state。两个匹配
  变体（no_language/full + history + qpos）val L1 分别 **+2.6% / +1.6% 变差**、
  blind **−3.1% / −4.2% 改善**；qpos 探针确认模型使用 qpos（mean_qpos 使 val
  变差 42–78%）。因 split 结果不一致且回放 qpos 有动态段误差（handover_block
  >5 mm 9.4%，max 51 mm），不宣称 qpos 有效、不启动 35 任务；A3 只做设计。
  详见 [V2.1 P1 qpos/A2 报告](V21_P1_QPOS_A2.md) 与
  [QPOS_COLLECTION.md](QPOS_COLLECTION.md)。
- [x] **V2.1 P1.5 因果时序审计 + A3 + Raster 协议验证（2027-01-02）**：确认 HDF5
  `joint_action/vector` 是 drive target、row t 观测在 `a_t` 之后；旧目标
  `a_t..` 首步已执行、A1 历史晚一步。构建 raw-frame caches 并实现
  `action_shift: 1` 的因果协议 `π(o_t,q_t,a_t)→a_{t+1..t+32}`（含 next/JEPA
  同步修正与 t=0 的 `a_0` 历史）；实现 A3.1 相对手臂增量（零残差初始化）+
  绝对夹爪 + 独立夹爪头/事件头 + 分组损失，训练 B0–B4。新增 Active-motion L1、
  Delta Action L1、整段 episode 拼接事件 F1 与 A1 自身历史分块 rollout 探针。
  A2 30D 在线推理接口（`state30`/14D qpos）已实现并用真实 A2 checkpoint 与
  raster 1-trial 验证。WSL raster 非参考渲染跑通 expert/16-step queue/A1/A2
  checkpoint 协议 smoke；参考 RT 仍阻塞，**无 RT 闭环成功率**。结果见
  [V2.1 P1.5 报告](V21_P15_CAUSAL_A3.md)、
  [Raster 协议验证](RASTER_CLOSED_LOOP.md) 与
  [独立时序审计](TIMING_AUDIT_INDEPENDENT.md)。
- [x] **V2.2 P0 行为诊断 + 夹爪头/损失解耦（2027-01-02）**：视觉反事实（B2/B3，
  V0–V5）显示自然错误图像使 blind Exec16 +14–21%、Active +27–35%、左右利手
  准确率降 6–10 点；灰图对 Exec16 影响有限（blind +2.9–7.9%、val −14.6–+4.0%）、
  固定初始帧 Exec16 −4–7% 但 B3 事件 F1 0.141→0.027；B3 val 无稳定正向接地
  （V1/V3/V4 更好，V2/V5 仅 +3.1%/+1.1%）。夹爪诊断：F1 对容差高度敏感
  （B3 blind self F1@1/4/8=0.084/0.226/0.369）、H16 teacher/self-history 下
  45–65% FP 集中在块边界（self-command 降至 21–28%，H4 为 85–86% vs 基线 75%）、
  B3 self 预测 682 事件（目标 298，中位间隔 5 vs 135），收益集中在
  `place_a2b_right`；Self-Command 使 B3 blind ExecAll +21.6%、B2 +7.4% 并反转
  B2/B3 blind 排序，预测事件 682→180。H4/H8/H16：B3 blind ExecAll
  0.0555→0.0333→**0.0197**、F1@1 0.084→0.130→**0.242**、F1@8
  0.369→0.455→**0.729**，块边界跳变 0.088→0.024。解耦：独立头在匹配 epoch/
  损失下无收益；同 epoch 2×2 显示分组损失与 e3 视觉解冻强交互（e1 动作更差、
  只改善 Event F1；e3 动作与 Event F1 均更好）；B2-G best-checkpoint（e3）
  汇总指标最强，但 click Exec16 一致退步、B2-G 的 click Event F1 也退步、
  相对 B2 的 blind Exec16 优势不显著；B2-G 暂列主候选（待 self-command/
  H4/多 seed/闭环验证），B2 是强动作基线，B3 仅在事件 F1 上有多 seed 优势。
  详见 §5.9 与 [V2.2 报告](V22_P0_P1.md)。

本轮**没有**执行 35/50 任务全量训练、24-epoch 生产配方、Progress Head 监督训练
或 RoboTwin 闭环 rollout。V2.1 已把 RoboTwin 2.0 环境、依赖与最小 clean 资产
装好（`/home/weiqi/RoboTwin`、`/home/weiqi/robotwin_env`），仓库 `check_env` 与
SAPIEN 软件渲染通过；但 WSL2 没有 NVIDIA Vulkan ICD，SAPIEN 光线追踪相机在
`take_picture()` 报 `Vulkan Device is not visible to CUDA`，参考闭环评测仍被硬
阻塞，详见 [SIM_SETUP_AUDIT.md](SIM_SETUP_AUDIT.md) 与 V2.1 报告 §8。因此
**没有任何闭环成功率**。mini-benchmark 只有 3 个训练任务、148 episodes、单 seed、
每阶段 1 epoch；盲测是在真实示范上的离线预测指标，不是闭环成功率。完整 50 任务
plan 表、progress 标签、全量 35 任务 archives（约 155.5 GiB）、多 seed 与
Benchmark A–D 仍待后续阶段。

## 2. 架构与用户方案的对应关系

```text
自然语言任务
   ↓ Qwen 3.5-2B（离线结构化规划，离散 JSON，不由动作损失反传）
Structured Task Plan（schema.py）
   ↓ 当前子任务（Progress Head / SubtaskManager）
SigLIP 2 Text Encoder → 角色短语 embeddings ─┐
                                             ├→ PlanSemanticEncoder（角色 + 技能/手臂/关系字段）
Head Camera RGB → SigLIP 2 Vision → patch tokens ┘
                                             ↓
                          TaskGuidedFusionAdapter（fusion.py）
                          ├─ source [B,384]
                          ├─ target [B,384]
                          ├─ scene  [B,384]  ← 独立、非任务条件路径
                          └─ task   [B,384]
双臂状态 [B,16] → BimanualStateEncoder → [B,256]
                                             ↓
joint latent [B,1792] ──→ BimanualActionHead → 32×14 action chunk
      │
      ├─→ ProgressHead → RUNNING / SUCCEEDED / FAILED
      └─ scene + robot_state = world [B,640] ─┐
                                              ├→ DynamicsPredictor
expert actions (normalized) → ActionGroupEncoder (4×8) ┘   → predicted future world [B,640]
                                                              ↑ stop-grad target
future observation (SigLIP scene + future state) ────────────┘
```

明确删除/移出 V2 主路径的旧模块：

- **Geometry Adapter**：不在 V2 中；几何/空间关系通过视觉表征与动作数据学习。
- **旧 Phase Machine**：不在 V2 中；由 `ProgressHead` + `SubtaskManager` 替代。
- **Low-rank Adapter**：不在 V2 中；动作 MLP 完整可训练。
- **Task ID embedding**：V2 主路径不使用；语言/结构化计划是唯一任务条件。V0
  对照仍可继续使用旧 task-ID 模型。

保留的三个 Roll-JEPA 思想：轻量动作映射、并行 action chunk、动作条件未来潜状态
预测。

## 3. 关键设计决定

### 3.1 语言与结构化字段

- `TaskPlan` 只有 `goal` + 有序 `steps`；第一步不支持并行/前置条件图，先用
  `left/right/both` 与 `handover` 的 `from_arm/to_arm` 表达协同。并行步骤是
  后续任务图扩展。
- 每个子任务生成三个 SigLIP 文本角色短语：`source object`、`target/relation/
  direction`、`skill/arm/goal`（handover 额外包含 from/to arm 与 gripper）。
- `PlanSemanticEncoder` 把角色短语投影到 384 维，加上 role embedding；relation/
  direction 只强化 target token，skill/arm/from_arm/to_arm 只强化 task token。
  这样 source/target/task 的字段归属可审计，而不是把所有字段压进一个向量。
- 角色短语与结构化字段都进入同一融合模块；独立 Task Projection 被移除。
- 真实 SigLIP 权重是固定分辨率 FixRes 格式；其文本 `pooler_output` 取最后一个
  padded 位置，直接用会让短角色短语的表示退化为 pad。V2 `encode_text` 改为
  按 `attention_mask` 手工取 EOS 位置 hidden（并在可用时过 `text_model.head`）。
- 文本编码器在 Stage 1/2 冻结，Stage 3 小学习率训练；冻结阶段可缓存角色短语
  特征，减少重复前向（缓存接口后续加入）。

### 3.2 任务引导融合

- SigLIP 2 ViT-B/16 输出 patch tokens。实际下载的
  `google/siglip2-base-patch16-224`（ModelScope 镜像）是**固定分辨率**权重：
  `config.model_type=siglip`，用 transformers 的 `SiglipModel` 加载，图像输入为
  `[B,3,224,224]`、输出 196 个 patch；`SigLIP2Backbone` 同时支持 NaFlex 的
  `Siglip2Model` 路径（patchified `[B,N,patch_dim]` + mask/spatial_shapes，
  可能 pad 到 256）。由 config 自动选择。
- 融合模块先由可学习 scene query 只看视觉 patch，得到 **task-independent
  scene token**；然后 source/target/task 三个角色 query 对 scene token + patch
  tokens 做 cross-attention，再做角色间 self-attention + FFN，重复 2 层。
- 因此切换 `pick→place` 只改变角色/task 路径，不改变 scene latent；JEPA 的
  scene 目标不会把语义变化误认为物理变化。
- 第一版用软注意力，不硬删除非目标 patch；注意力权重可通过
  `return_attention=True` 输出用于诊断（本版不把“attention 高”当作接地证据）。

### 3.3 双臂状态、动作与 JEPA

- 状态：left 8 / right 8 = 16；共享 MLP 编码到每臂 128，arm identity embedding
  区分左右；最终 `[B,256]`。后续灵巧手替换/扩展 state encoder 与动作输出头，
  共享视觉/语言/动作主干。
- 动作：32×14 联合左右臂关节位置目标，执行前 16 步（配置
  `inference.action_execution_horizon: 16`）；完整 Action MLP 训练，
  夹爪维度 6/13 在动作损失中权重 0.2（与原 RoboTwin 配方对齐）。
- JEPA：world latent = `[scene(384); robot_state(256)] = 640`；32 步动作分 4 组
  每组 8 步（112 维）→ ActionGroupEncoder → 384 维 token；DynamicsPredictor 用
  4 步递推产生 t+8/16/24/32 的预测。V2.0 默认 `horizons: [32]`，只用现有数据
  的 t+32 未来帧监督；多时域需要 t+8/16/24 中间帧（后续数据扩展），模块已支持。
- JEPA 目标默认 `stop_gradient`（对 future world detach）；EMA target encoder
  作为后续消融，不在第一版强行加入。
- 第一版不实现在线 MPC；JEPA 只做训练监督（V2.0），动作搜索留待 V2.1 验证
  非专家动作预测能力后再考虑。

### 3.4 Progress Head 与 SubtaskManager

- `ProgressHead` 输入与动作头相同的 joint latent（包含 scene/source/target/task
  与 robot state）→ 3 类 RUNNING/SUCCEEDED/FAILED + 1 个 completion logit。
- `SubtaskManager` 用概率/阈值 + patience 决定继续、推进、重试或重规划；任何推进、
  重试、完成或重规划都会**清空剩余 action chunk**，避免阶段已切换仍执行旧动作。
- V2.0 的 progress 头是**可训练但默认无监督**：`progress_labels_path: null`，
  `lambdas.progress` 只有在提供标签时才生效。标签需要从专家轨迹子任务边界 +
  失败轨迹/人工抽查得到；RoboTwin 原加载器不直接提供这些标签。

### 3.5 训练策略

- `configs/robotwin_v2.yaml` 给出三阶段起点：
  - Stage 1（epoch 1–3）：SigLIP vision/text 冻结；fusion/state/action/dynamics
    训练；lr 1e-4。
  - Stage 2（epoch 4–12）：vision 最后 4 层 + post-LN 1e-5（vision MAP head
    保持冻结，约 28.35M 可训练参数）；text 冻结；其余 1e-4。
  - Stage 3（epoch 13–24）：vision 全 5e-6、text 全 1e-6、其余 2e-5。
- 这是起点而非验证过的最优设置。`train_v2.py` 已实现按 epoch 阶段切换、分组
  AdamW、warmup+cosine、梯度累积、bf16 autocast、checkpoint/恢复（恢复时优化器
  与 scheduler 按当前 stage 重建，见脚本说明）。
- 第一版总损失默认 action + next_action + 0.5×JEPA；progress 仅在有标签时加入；
  grounding loss 不实现（`lambdas.grounding` 必须为 0，避免无标签强行加入）。

## 4. 文件

| 文件 | 作用 |
| --- | --- |
| [schema.py](schema.py) | 双臂 TaskPlan/Subtask schema、别名、严格校验、plan 表加载 |
| [text.py](text.py) | 角色短语、字段 ID、PlanSemanticEncoder、tokenizer/collate 工具 |
| [backbone.py](backbone.py) | SigLIP 2 双塔、NaFlex vision/text 编码、冻结/解冻 |
| [fusion.py](fusion.py) | 独立 scene query + 角色 cross/self-attention 融合 |
| [state.py](state.py) | 双臂状态编码器（共享权重 + arm identity） |
| [action.py](action.py) | 32×14 双臂 Action MLP |
| [dynamics.py](dynamics.py) | 动作分组编码与多 horizon JEPA 动力学 |
| [progress.py](progress.py) | Progress Head、SubtaskManager、progress 标签工具 |
| [losses.py](losses.py) | masked action loss、JEPA world loss |
| [policy.py](policy.py) | RollJEPAV2Policy、build_v2_policy、归一化与语义输入工具 |
| [checkpoint.py](checkpoint.py) | V2 checkpoint 保存/加载 |
| [data.py](data.py) | 把 RoboTwin frame dataset 包装成当前子任务条件数据集 |
| [image.py](image.py) | 原始 uint8 帧 → SigLIP 2 processor 输入的桥接 |
| [train_v2.py](train_v2.py) | 分阶段解冻训练入口、阶段调度/优化器/scheduler 工具 |
| [metrics.py](metrics.py) | 离线评估指标、任务过滤/eval split 配置工具 |
| [eval_v2.py](eval_v2.py) | 独立 checkpoint 离线评估入口（val/train/blind） |
| [summarize_mini_ablations.py](summarize_mini_ablations.py) | mini-benchmark 训练日志汇总、逐 checkpoint 重评与消融表 |
| [plot_mini_ablations.py](plot_mini_ablations.py) | 消融曲线/柱状图（PIL 生成 PNG） |
| [offline_baselines.py](offline_baselines.py) | 均值/零动作/persistence 离线动作 chunk 基线 |
| [smoke_v2.py](smoke_v2.py) | 随机 tiny SigLIP 的端到端前向/反传/checkpoint smoke |
| [probe_siglip.py](probe_siglip.py) | 真实 SigLIP 权重 + V2 policy 的延迟/显存/前向反传探针 |
| [stage_probe.py](stage_probe.py) | 真实 SigLIP 下 stage-1/2/3 单步显存/耗时探针 |
| [inference.py](inference.py) | plan 条件化的 RoboTwin V2 推理适配器（16 步 queue、可选 progress） |
| [planner.py](planner.py) | Qwen V2 bimanual planner prompt/JSON 解析/可选本地生成器 |
| [results/first_probe_siglip.json](results/first_probe_siglip.json) | 首次真实权重探针的可复现结果记录 |
| [results/real_subset_smoke.json](results/real_subset_smoke.json) | 4 任务真实子集、训练 smoke 与推理验证记录 |
| [results/qwen_planner_probe.json](results/qwen_planner_probe.json) | Qwen V2 planner 三条真实指令的输出与延迟 |
| [results/blind_task_audit.json](results/blind_task_audit.json) | 3 个盲测任务的真实 HDF5/臂/夹爪审计、计划依据与风险 |
| [results/mini_ablations/](results/mini_ablations/) | 消融训练曲线、逐 run 离线评估 JSON、汇总表与图表 |
| [configs/robotwin_v2.yaml](configs/robotwin_v2.yaml) | 第一版参考超参与阶段训练配置 |
| [configs/robotwin_v2_subset.yaml](configs/robotwin_v2_subset.yaml) | 4 任务真实开发子集配置（clean） |
| [configs/robotwin_v2_mini.yaml](configs/robotwin_v2_mini.yaml) | 3 训练 / 1 验证任务 mini-benchmark 配置 |
| [configs/ablations/](configs/ablations/) | full_v2 与 4 个同预算消融配置 |
| [configs/robotwin_v2_blind.yaml](configs/robotwin_v2_blind.yaml) | 3 盲测任务的数据准备配置（clean） |
| [robotwin_b_split.json](robotwin_b_split.json) | 未验证的 35/5/10 任务划分提案（待真实数据审计后冻结） |
| [plans/robotwin_task_plans_subset.json](plans/robotwin_task_plans_subset.json) | 4 任务子集的 draft/draft-reviewed 结构化计划 |
| [plans/robotwin_task_plans_train_mini.json](plans/robotwin_task_plans_train_mini.json) | mini-benchmark 的 3 个训练任务计划 |
| [plans/robotwin_task_plans_val.json](plans/robotwin_task_plans_val.json) | mini-benchmark 的验证任务 `turn_switch` 计划 |
| [plans/robotwin_task_plans_blind_draft.json](plans/robotwin_task_plans_blind_draft.json) | 3 个盲测任务的 draft/unreviewed 计划 |
| [plans/](plans/) | 结构化任务计划与标签协议（见 plans/README.md） |
| [tests/](tests/) | CPU 单测（tiny SigLIP，无预训练权重依赖；含推理/规划器测试） |
| [ROBOTWIN_AUDIT.md](ROBOTWIN_AUDIT.md) | 现有 RoboTwin 数据/训练/评测接口审计（由审计任务产出） |
| [SIGLIP_AUDIT.md](SIGLIP_AUDIT.md) | SigLIP 2 权重、API、延迟/显存审计（由审计任务产出） |
| [TRAINING_AND_ABLATIONS.md](TRAINING_AND_ABLATIONS.md) | mini-benchmark 训练、离线基线、消融与局限的完整报告 |

## 5. 审计摘要与未完成项

### 5.1 已验证事实

- 本机当前**没有** RoboTwin 数据（`data/robotwin`）、缓存、RoboTwin 仿真环境
  （SAPIEN/`ROBOTWIN_ROOT` 均无）或 RoboTwin 参考 checkpoint。已有原始结果
  （Clean 86.32%、Randomized 83.68%）来自旧 ResNet-18 + Task ID 策略，是
  **已见任务上的场景泛化**，不能当作语言零样本基线；其推理器还会忽略
  instruction 并在未见任务名上 `set_task` 报错。详见 `ROBOTWIN_AUDIT.md`。
- 真实 RoboTwin 训练 batch（`.venv` 中 synthetic HDF5 验证）：
  `pixel_values`/`future_pixel_values` uint8 `[B,1,3,240,320]`；
  `action_sequence`/`next_action_sequence` float32 `[B,32,14]`；
  `action_mask`/`next_action_mask` bool `[B,32]`；
  `future_observation_mask` bool `[B]`；`state`/`future_state`
  float32 `[B,1,16]`；`task_id` int64 `[B]`。`t+32` 指 **32 个 retained frames**
  （prepare 已去除静止段中间帧），不是原始仿真步。夹爪坐标 6/13 权重 0.2；
  原损失权重 action=1.0、next=1.0、future=MSE×0.5。动作/状态 min-max 来自
  整个 cache 的统计，35 任务子集必须重建自己的 bounds。
- 50 个 RoboTwin 任务名与 `archives.json` 已审计；全量 archives 约
  225.11 GiB（训练集约 155.5 GiB）。`robotwin_b_split.json` 给出一个
  **未验证的 35/5/10 任务划分提案**（训练/验证/盲测任务不相交，且每个留出
  任务有近邻训练任务），尚需用真实数据审查后才能冻结。
- 仓库目前**没有**结构化任务计划/指令、子任务 ID 或 progress 标签；需要新增
  `plans/` 资产并人工审查。`robots` 加载器已提供 t..t+32 的动作/状态；t+8/16/24
  的中间帧可从现有 cache 派生，但当前 batch 未返回，需要改 loader（解码量约
  2.5×）。
- `transformers 5.24.0` 已提供 `SiglipModel`（固定分辨率）和
  `Siglip2Model`（NaFlex）。实际 ModelScope 权重
  `google/siglip2-base-patch16-224` 的 `config.model_type` 是 `siglip`，是
  **FixRes（旧 SigLIP 格式）**，不是 NaFlex；`Siglip2Model.from_pretrained`
  会因 patch embedding 形状不匹配失败。正确离线路径为 `AutoModel`/`SiglipModel`
  + `AutoProcessor`/`SiglipProcessor`（408/408 权重可严格加载）。权重
  `/home/weiqi/models/SigLIP2-base`（1.5 GB，Apache-2.0）：
  `model.safetensors` SHA-256 `612923381c76ec5a9bed335d1c48827e3f2e506ac31b044b63b2031fadee6a0b`；
  **vision 92,884,224 + text 282,303,744 = 375,187,970 参数（fp32）**。
  固定分辨率预处理：`SiglipProcessor` 输出只有 `pixel_values [B,3,224,224]`
  （mean/std=0.5），320×240 默认直接缩放到 224×224，不保持宽高比；
  letterbox 224×168→224 是可选消融。NaFlex 路径（`Siglip2Model`）才需要
  patchified `[B,N,patch_dim]` + mask + `spatial_shapes`；V2 backbone 自动识别。
  文本编码必须手工 EOS 池化（见 §3.1）；视觉末 4 个 block + post_layernorm
  可训练参数 28,353,024（每 block 7,087,872）。延迟/显存审计见 `SIGLIP_AUDIT.md`。
- 现有 `RobotWinInference` 以 task ID 为条件，不能用 35 任务 checkpoint 评测
  未见任务；V2 需要自己的推理适配器（plan 注册表代替 task ID、SigLIP 预处理、
  Progress 阶段切换与 action chunk 清理、保持 16 步执行长度）。已有旧接口保持
  不动，避免破坏历史复现。

### 5.2 首次真实权重测量（lead 运行，2027-01-01）

命令：

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
.venv/bin/python -m experiments.robotwin_v2.probe_siglip \
  --siglip /home/weiqi/models/SigLIP2-base --device cuda --repeats 3
```

测量条件：加载已审计的 FixRes 权重（fp32 权重，未做 bf16 权重转换）；vision
B=1/4 纯前向与 text（3/12 条角色短语）纯前向，warmup 后取 3 次均值；V2 policy
用随机动作/状态/角色 token，batch=1，stage-1 冻结 vision/text，fp32 forward+
backward（不含 optimizer step）。结果（`results/first_probe_siglip.json`）：

| 项目 | 结果 |
| --- | --- |
| 权重加载 | 2.0 s（缓存后）；vision 92,884,224 + text 282,303,744 = 375,187,970 参数 |
| SigLIP vision 前向 | B=1 **5.54 ms**；B=4 **13.21 ms**；patch tokens `[B,196,768]` |
| SigLIP text 前向 | 3 条角色短语 **4.10 ms**；12 条 **5.60 ms**；输出 `[N,768]` |
| V2 policy 总参数 | **392,054,214**（参数占比最大的是 SigLIP text） |
| stage-1 可训练参数 | **16,866,246**（fusion+semantic+state+action+dynamics+progress） |
| stage-1 forward+backward（B=1, fp32） | **0.369 s**，峰值显存约 **1.56 GB** |
| 端到端 action 输出 | `[1,32,14]`，loss 有限 |

另用一个一次性 stage-step probe（bf16 autocast + AdamW，真实 SigLIP，合成 batch；
包含优化器状态，只测单步；`stage_probe.py`，结果同存于
`results/first_probe_siglip.json`）：

| 阶段 | 可训练参数 | batch | 单步峰值显存 | 单步耗时（warm） |
| --- | ---: | ---: | ---: | ---: |
| stage1（vision/text 冻结） | 16.9M | 8 | ~1.73 GB | ~0.10 s |
| stage2（vision 末 4 层 + post-LN） | 45.2M | 4 | ~2.19 GB | ~0.07 s |
| stage3（全部 392.1M） | 392.1M | 4 | **~5.81 GB** | ~0.14 s |

注意：这些是单步、同图 current/future、合成输入、warm-up 后的测量，不是持续吞吐、
多 worker 数据加载、真实图像预处理或长时稳定性测试；不能当作完整训练预算的最终
结论。但它们确认了：**375M 级 SigLIP + V2 头在 RTX 3080 20GB 上做 batch=4 的
stage-3 单步是可行的**，并且 stage-1/2 显存余量充足。完整 bench 脚本（包含 bf16/
fp32、CPU、vision 末 4 层训练的更长测量）仍在审计目录中，尚未完整运行。

### 5.3 真实 RoboTwin 子集、训练 smoke 与规划/推理验证

**数据与 plans（开发子集，不是正式 benchmark）**：下载并准备了
`click_bell`、`handover_block`、`place_a2b_left`、`turn_switch` 四个任务的 clean
场景（archives 约 13 GB，解压约 15 GB；cache 约 3 MB）：
**196 episodes / 25,065 retained frames**。从真实 HDF5 审计得到的臂使用：
`click_bell` 左 19 / 右 31；`place_a2b_left` 左 25 / 右 24；`turn_switch` 左 26 /
右 22；`handover_block` 为左抓→右接→右放（左右夹爪闭合区间重叠）。因此前三个
任务 plans 暂用 `arm: both`（表示任一臂可执行），handover 使用显式 left→right；
`plans/robotwin_task_plans_subset.json` 中 handover/click_bell/turn_switch 为
draft-reviewed，place_a2b_left 仍为 draft。`train_v2.py` 已实际读入该表并训练；
完整 50 任务 plan 表仍需人工审查。

**真实数据训练 smoke**（`configs/robotwin_v2_subset.yaml`，SigLIP FixRes 权重，
stage-1 冻结 vision/text，batch=2，bf16 autocast）：

```bash
.venv/bin/python -m experiments.robotwin_v2.train_v2 \
  --config experiments/robotwin_v2/configs/robotwin_v2_subset.yaml \
  --run_name robotwin_v2_subset_smoke --max_batches 4 --stop_epoch 1 \
  --batch_size 2 --num_workers 0
```

- 结果：step 1 loss **1.49669**（action 0.6059 / next_action 0.5654 / JEPA
  0.6507），4 批 epoch 均值 **1.35811**；stage-1 可训练参数 16.86M。
- 一次真实 batch=2 的 forward+backward 实测 **0.57 s**，峰值 **~1.57 GB**；
  单个 epoch 末保存 checkpoint 约 1.6 GB，短 smoke 的墙钟时间主要耗在
  checkpoint 写盘（4 批那次 stage 共 ~40 s，2 批 ~17 s）。
- 训练日志中初始 LR 显示为 5e-6，是 `warmup_steps=20` 在 step 0 的 warmup；
  后续会升到阶段配置的 1e-4。
- checkpoint 已把数据/归一化/计划/SigLIP 路径解析为**绝对路径**，以适配评测
  子进程 `chdir` 到 RoboTwin 根目录；验证从 `/tmp` 加载 checkpoint 成功。

**推理 smoke**：用真实训练得到的 checkpoint + `robotwin_task_plans_subset.json`
在 `/tmp` 工作目录下对 cache 中的真实 `click_bell` 帧执行 `V2Inference`：
输出动作块 **[32,14]、全部有限**，`step` 后 queue 剩余 15（execution horizon 16）。
当前 `progress_enabled=False`（progress 头无标签，未训练）；不会随机切换阶段。
命令/结果见 `results/real_subset_smoke.json` 与 `results/qwen_planner_probe.json`。

**Qwen V2 planner 实测**（真实 `/home/weiqi/models/Qwen3.5-2B`；离线，不反传）：

| 指令 | 解析结果 | 延迟 |
| --- | --- | ---: |
| Click the bell's top center on the table. | `press(both, bell, gripper=close)` | 3.43 s |
| Hand the red block … place it on the blue pad. | `pick(left)→handover→place(right)` | 4.93 s |
| Use the robotic arm to click the switch. | `press(both, switch, gripper=close)` | 1.80 s |

第二次 prompt 修订加入了“click/press 不额外加 pick/move”“handover 恰好三步”等
约束后，3 条指令均通过 schema 且语义符合任务页面；原始输出、token 数与延迟记录
在 `results/qwen_planner_probe.json`。仍需人工复核，且当前未安装
`causal-conv1d`/`flash-linear-attention`，Qwen 单次 2–5 s 只能离线规划。
本地生成器通过 `QwenPlanGenerator.generate()` 返回 `PlanGeneration`；解析器
`parse_plan_output()` 支持代码块/附带说明文字的 JSON 提取。

### 5.4 Mini-benchmark 训练、离线基线与消融结果（含 V2.1 P0 修正）

严格 3 训练 / 1 验证 / 3 盲测（148 / 48 / 149 episodes；21,785 / 3,280 / 19,832
retained frames）上，5 个变体各训练 3 个 epoch（stage1 vision/text frozen →
stage2 vision last-4 → stage3 all；每阶段 1 epoch），按验证 action L1 选
`best.pt`。V2.1 修复 resume-warmup 后对 `full_v2` 做了**未中断重跑**（旧 resumed
结果保留在 `results/mini_ablations/legacy_resumed_full_v2/`），下表 full 行为
clean full；其余 4 个变体 checkpoint 未变。完整数据、时间对齐基线、语言/JEPA
反事实、梯度与逐任务明细见
[V2.1 P0 诊断与评测修正](V21_P0_DIAGNOSTICS.md)。

| Variant | Best epoch | Val action L1 ↓ | Val raw MAE ↓ | Val next L1 ↓ | Val JEPA MSE ↓ | Blind action L1 ↓ | Blind raw MAE ↓ | Blind next L1 ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full V2 (clean) | 3 | 0.2599 | 0.2985 | 0.2622 | 0.1556 | 0.1541 | 0.1745 | 0.1794 |
| w/o JEPA | 3 | 0.2562 | 0.2941 | 0.2603 | - | 0.1518 | 0.1727 | 0.1778 |
| w/o next-action | 2 | 0.2677 | 0.3080 | - | 0.1162 | 0.1576 | 0.1781 | - |
| w/o language/plan | 3 | **0.2160** | **0.2490** | **0.2012** | 0.1540 | **0.1423** | **0.1560** | **0.1621** |
| Frozen SigLIP towers | 2 | 0.2579 | 0.2955 | 0.2601 | 0.1519 | 0.1564 | 0.1766 | 0.1809 |

![Validation curves](results/mini_ablations/val_curves.png)

关键结论（均为离线示范预测指标，**不是闭环成功率**；V2.1 修正后）：

- **`full_v2`（clean）**：验证曲线 0.26485 → 0.25998 → **0.25988**，最佳 stage3；
  独立复评 val action L1 0.2599 / raw MAE 0.2985 / next L1 0.2622 / JEPA MSE
  0.1556。盲测帧加权 action L1 0.1541（task-equal 0.1273 / episode-equal 0.1270）；
  分任务 `click_alarmclock` 0.0670、`place_a2b_right` 0.0747、`handover_mic`
  0.2402。exec16（实际执行 16 步）val 0.2234 / blind 0.1317。
- **离线 persistence 参照远强于所有模型**：重复当前专家动作 L1 为 val 0.09685
  （exec16 0.04975）、blind 0.07814（exec16 0.04489）；重复上一动作 0.10439 /
  0.08305。即使只看 exec16，所有模型仍差 2.6–4.9 倍（val 3.5–4.9×，blind
  2.6–3.1×）。旧“next-action 优于
  next-persistence”结论因时间不对齐已撤回；时间对齐 `a_{t+31}` 参考仅
  0.0600（val）/ 0.0631（blind），远优于模型 next-action 0.2622 / 0.1794。
- **当前语言/结构化 plan 条件没有通过消融与反事实检验**：`no_language` 验证
  action L1 0.2160（−16.9%），盲测帧加权 0.1423（−7.7%），但 task-equal 仅
  0.1212（−4.8%），改善几乎全部来自 `handover_mic`；`click_alarmclock` 上反而
  变差，前两任务均值 full 0.07083 优于 no_language 0.07543。反事实探针中，
  correct 语言 L1 0.2599，**空语言 0.1769**，错物体 0.2597、错技能 0.2587；
  语义 token 改变但融合注意力与 correct 的余弦 >0.9989、scene token/attention
  逐位不变。即正确语言没有优于错误语言，注意力几乎不随语言变化。仅单验证
  任务/单 seed，不能外推为“语言普遍无用”（`click_alarmclock` 上语言有正作用）。
- **夹爪时序基本没有学会**：连续 gripper MAE 虽低（blind 0.1248），但事件 F1
  在 val 上约 0（clean full TP=0/FP=785/FN=384），blind 仅 0.077–0.127
  （clean full 0.1265）；手臂右侧误差在 blind 上大于左侧（0.2151 vs 0.1390）。
- **JEPA 的 world MSE 优势主要来自 robot 自身状态**：clean full world MSE
  0.1556 优于恒等 0.1983，但拆分后 robot 0.4911→0.3658，scene 反而
  0.0030→0.0154（比恒等差 5.1 倍）；`no_jepa` 的 val/blind 动作略好（val
  −1.4%、blind frame −1.5%、task-equal −2.0%），`no_next_action` 的 JEPA 更低
  （0.1162）但 action 更差。动作扰动显示 dynamics 确实条件于动作（正确专家
  动作最好），但策略预测动作使误差大幅上升（world 0.1555→0.3299），尚不能
  用于在线规划。梯度余弦 overall action-vs-JEPA 为 +0.046（18.75% batch 为
  负），无强直接冲突；伤害更可能来自目标/表示不匹配。
- **next-action 辅助与渐进解冻**：去掉 next-action 后 val action +3.0%、blind
  +2.3%，但其 JEPA 指标更好，说明共享 future encoder 存在 trade-off；frozen
  与 clean full 相比 val −0.75%、blind +1.5%，基本中性。148 episodes / 单 seed /
  每阶段 1 epoch 下，解冻 28M–392M 参数未显示预期收益。
- **next-action/JEPA 不再是规划或闭环可用性的证据**：二者都不再支持“提前规划”
  或“世界模型已学会环境 dynamics”；需先修动作表示/历史、语言接地与 JEPA 目标
  （见 V2.1 报告 §9）。

### 5.5 尚未完成（下一阶段）

1. **完整 35 任务训练与正式评测**：当前完成的是 3 训练 / 1 验证 / 3 盲测的
   mini-benchmark（3 epochs、单 seed、148 训练 episodes）；24-epoch 生产配方
   需要 35 个训练任务（archives 约 155.5 GiB，另需 HDF5/cache/仿真器预算）、
   `data_mode: both` 与冻结的 35/5/10 划分。正式训练前应估清 checkpoint 存储
   （本 mini-benchmark：stage1 1.6 GB、stage2 1.8 GB、stage3 4.4 GB/个）与保存
   间隔。
2. **完整 50 任务 plan 表与人工审查**：当前有 4 任务子集 + mini train/val +
   3 个盲测 draft 计划；完整 `plans/robotwin_task_plans.json` 仍待编写、审查和
   覆盖校验。盲测 `handover_mic` 方向不固定（right→left 34 / left→right 16），
   `place_a2b_right` 的 A/B 物体逐集变化，说明 task-level plan 需要扩展为
   per-episode/direction-conditioned plan。Qwen V2 planner 已可用但输出仍需
   人工复核，且未接入场景图像/物体清单上下文。
3. **Progress 标签与训练**：需要专家轨迹的阶段边界、失败轨迹和人工抽查；
   目前只提供头、管理器与标签生成工具，尚未在 RoboTwin 上生成标签；
   `progress_enabled=False`，progress 头未训练。
4. **RoboTwin 闭环与 Benchmark A/B/C/D**：V2.1 已搭建 RoboTwin 2.0 冻结环境
   （commit `5fafb0e`、Python 3.10、SAPIEN 3.0.0b1、cuRobo/pytorch3d、clean
   资产），`check_env` 与软件渲染通过，`V2Inference` 在仿真环境内 CPU 实测可
   加载并输出 action chunk。但 WSL2 无 NVIDIA Vulkan ICD，参考 RT 路径
   `env.get_obs()` 报 `Vulkan Device is not visible to CUDA`；未运行闭环
   rollout，也没有任何成功率/语言改写/反事实/few-shot 结果。需在原生 Linux+
   NVIDIA Vulkan 主机复现（或先用 raster 回退仅验证协议），再给
   `eval_robotwin_roll_jepa.py` 接 V2 backend；详见
   [SIM_SETUP_AUDIT.md](SIM_SETUP_AUDIT.md)。
5. **SigLIP 完整基准与训练预算**：已完成权重/API/冻结审计、首批单步/短测与
   mini-benchmark 的三阶段真实训练（clean full stage3 epoch 782 s、阶段 827 s）；
   但
   `SIGLIP_AUDIT.md` §9 的完整 `bench.py`（fp32/bf16、CPU、末 4 层训练）尚未
   全跑；24-epoch 级别的长时稳定性、显存/checkpoint 预算仍未知。
6. **灵巧手**：本版只做 RoboTwin 双臂夹爪；未来按 §3.3 的共享主干 + 机器人专属
   输入/输出适配扩展，不提前构建未验证的多指控制。
7. **动作表示、历史输入与真实 qpos（P1）**：A1 已完成（§5.6）；A2 真实 qpos
   全量采集与状态输入已完成（§5.7）：345/345 episodes、52,604 raw rows、
   offset 0 对齐通过；A2 两个匹配变体 val 变差（+2.6%/+1.6%）、blind 改善
   （−3.1%/−4.2%），qpos 被模型显著使用但净收益随 split 不一致；回放 qpos
   动态段误差（handover_block >5 mm 9.4%、max 51 mm）是重要限制。P1.5 已确认
   旧监督的因果错位并实现 raw 因果协议与新基线；A3 相对手臂/夹爪分离已完成
   B0–B4 首轮对照（§5.8）。仍然不能把 `joint_action`（14D 命令）当作当前真实
   qpos。
8. **语言（P2）与 JEPA（P3）重设计、在线 MPC 暂缓**：语言需 episode 级计划、
   阶段可审计标签、更强视觉接地监督，并修复 next-action 的跨阶段条件；JEPA
   需先做 scene/robot 分项 loss、EMA target、λ 与 multi-horizon sweep 及表征
   探针。当前单 horizon、无 EMA target 的配方没有转化为动作收益，梯度诊断也未
   发现强直接冲突；在 scene 预测仍差于恒等时不应继续把 world MSE 当作世界模型
   证据，在线 MPC 与 35 任务训练继续暂缓。

### 5.6 V2.1 P1 A1：历史动作输入（2027-01-02）

A1 把上一时刻已执行命令（14D）编码为 128D 历史向量，只追加到 action/progress
head 的 joint 输入；JEPA world 仍为 `[scene(384); robot(256)]`，旧配置默认关闭、
旧 checkpoint 严格兼容。两个匹配 3-epoch 变体与 P0 锚点（L1，越低越好）：

| Variant | Val action L1 | Val exec16 | Blind action L1 | Blind task-eq | Blind exec16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `full_v2`（P0 锚点） | 0.2599 | 0.2234 | 0.1541 | 0.1273 | 0.1317 |
| `full_v2_prev_action` | **0.2288（−12.0%）** | **0.1774（−20.6%）** | **0.1335（−13.4%）** | **0.1114（−12.5%）** | **0.1058（−19.6%）** |
| `no_language`（P0 锚点） | 0.2160 | 0.1766 | 0.1423 | 0.1212 | 0.1159 |
| `full_v2_prev_action_no_language` | **0.1849（−14.4%）** | **0.1373（−22.2%）** | **0.1291（−9.2%）** | **0.1102（−9.1%）** | **0.1002（−13.5%）** |

- **因果探针**：full+history 的 val L1 在 teacher-forced / no-history /
  mismatched-history 下为 **0.2288 / 0.2604 / 0.2832**，blind 为
  **0.1335 / 0.1602 / 0.1728**；no_language+history 的 val 为
  **0.1849 / 0.2109 / 0.2552**，blind 为 **0.1291 / 0.1566 / 0.1662**。
  去掉历史后回到接近 P0 锚点的水平，错历史更差——正确历史确实被使用。
- **仍未跨过 persistence**：最好的 A1 变体 exec16 仍为 persistence 的
  2.76×（val）/2.23×（blind）；full-chunk L1 为 1.91×/1.65×。
- **代价**：val 上 gripper MAE/accuracy 变差（full：0.1233→0.1588，
  0.9135→0.8431）；blind 上 gripper 略好，事件 F1 full+history 0.1317（最高）、
  no_language+history 0.1038；val 事件 F1 仍为 0。
- **限制**：离线用专家上一动作（teacher forcing），部署用模型自己上一动作；
  本轮未测自历史/分块 rollout；retained-frame 历史是近似；无闭环结果；
  A1 不改变语言/JEPA 结论。

完整训练曲线、prefix/分臂/夹爪事件明细、因果探针与 qpos 审计见
[V2.1 P1 报告](V21_P1_ACTION_HISTORY.md) 与
[detailed_table.md](results/mini_ablations/v21/p1/detailed_table.md)。

### 5.7 V2.1 P1 A2：真实 qpos 采集与状态输入（2027-01-02）

真实 qpos 采集（详见 [QPOS_COLLECTION.md](QPOS_COLLECTION.md)）：

- 345/345 clean episodes、52,604 raw rows，全部 valid；3 worker 墙钟 11m24s。
- 对齐约定 row0=setup_demo 初始状态、row t=执行 HDF5 action row t 后状态 →
  HDF5 endpose row t（offset 0）；pilot 671 行 offset0 平均位置误差 1.89 mm
  vs −1/+1 的 6.70/7.58 mm；全量 left/right mean 0.511/1.033 mm；
- 动态段回放误差：retained 帧 handover_block >5 mm 占 9.43%、max 51 mm；
  val turn_switch 1.62%/max 32 mm；blind place_a2b_right 1.47%/max 26 mm；
  click_alarmclock 0.05%、handover_mic 0.14%。误差数组随 npz 保存。

A2 把每臂 state 从 8D 扩为 15D（`[endpose(7), gripper cmd(1), arm qpos(6),
gripper norm(1)]`，总 30D），action head/JEPA world 维度保持不变，A1 history
保留；旧 16D 配置/checkpoint 兼容。匹配结果（L1，越低越好）：

| Variant | Val L1 | Val exec16 | Blind L1 | Blind task-eq | Blind exec16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `full_v2_prev_action_no_language`（A1） | **0.1849** | **0.1373** | 0.1291 | 0.1102 | 0.1002 |
| `full_v2_prev_action_no_language_qpos`（A2） | 0.1897（+2.6%） | 0.1408（+2.6%） | **0.1251（−3.1%）** | **0.1074（−2.5%）** | **0.0967（−3.6%）** |
| `full_v2_prev_action`（A1） | **0.2288** | **0.1774** | 0.1335 | 0.1114 | 0.1058 |
| `full_v2_prev_action_qpos`（A2） | 0.2324（+1.6%） | 0.1884（+6.2%） | **0.1279（−4.2%）** | **0.1078（−3.2%）** | **0.0996（−5.9%）** |

- **一致的反向 split 结果**：两个 A2 变体 val 都变差、blind 都改善（量级
  2–4%）；blind 改善主要来自 handover_mic（−4.8%/−6.2%），place_a2b_right
  在两个变体都变差（+3.7%/+2.5%）。
- **qpos 确实被使用**：mean_qpos（训练中心）使 val L1 退化 78%/43%、blind
  退化 45%/34%；shuffled_qpos 也略退化（+1–3%）。模型不是忽略 qpos。
- **仍不能宣称 qpos 有效**：val 变差（尤其 full 变体 exec16 +6.2%、prefix1
  +16.7%），回放 qpos 有动态段噪声；下一步应做误差感知 mask/加权、独立
  encoder、夹爪分离或更高质量 qpos 采集。A3（相对 qpos 动作）已设计但未训练，
  见 [V2.1 P1 qpos/A2 报告](V21_P1_QPOS_A2.md) §5。

### 5.8 V2.1 P1.5：因果时序审计、A3 相对动作与夹爪分离、Raster 协议验证（2027-01-02）

**时序审计（详见 [V2.1 P1.5 报告](V21_P15_CAUSAL_A3.md) 与
[独立审计](TIMING_AUDIT_INDEPENDENT.md)）**：

- RoboTwin `get_obs` 中 `joint_action/vector` 来自 `joint.get_drive_target()`
  （当前命令），不是实测 qpos；RGB/endpose 与它在同一次捕获中读取。qpos 回放
  offset 0 对齐（1.89 mm）说明 row `t` 的状态在 `a_t` 施加之后。因此旧
  `a_t..a_{t+31}` 目标的首步是已执行命令，A1 的 `previous_action=a_{t-1}` 也晚于
  最近命令 `a_t`。RGB 逐像素行对齐因参考 RT 在 WSL 阻塞未能直接验证（代码顺序 +
  endpose/qpos + raster 单帧支持此推断）。
- retained cache 仅 44,897/52,604（85.35%）raw 行；32 retained 步实际跨 35–37 raw
  步（val 仅保留 69.5%，future `t+32` 实际约 +36 raw 步）。因此新协议采用
  **raw-frame cache**：target `a_{t+1..t+32}`、history `a_t`（t=0 的 `a_0` 有效）、
  future obs raw `t+32`、next target `a_{t+33..t+64}`、next history `a_{t+32}`；
  JEPA condition=`a_{t+1..t+32}`。`dataloader.robotwin_dataset.action_shift=1`
  实现，旧配置默认 0 兼容；`V2Inference` 对 causal checkpoint 在首帧从当前
  drive target seed history。
- 新增诊断基线（train action bounds，与模型评测一致；raw causal）：persistence
  Exec16 val **0.03994** / blind **0.04485**、Active-motion L1 **0.09144** /
  **0.07707**、Delta Action L1 **0.00469** / **0.00536**；copy-state+命令夹爪
  Exec16 0.04449/0.04659；copy-state+实测夹爪 norm 0.05021/0.05487。旧协议
  retained persistence Exec16 0.04975/0.04489（P0 锚点）。评审“grip match=1.0”
  已确认是 `endpose gripper == joint_action gripper` 的恒等；真实实测夹爪复制
  远差。raw 与 retained 数值不可跨协议比较。
- A1 自身历史分块 rollout 量化了 history 误差累积：A1 full blind Exec16 从
  teacher 0.1036 退化到 self 0.1387（+33.9%），no_language 0.0977→0.1226
  （+25.5%）；整段拼接事件 F1（teacher→self）full 0.115→0.113、
  no_language 0.070→0.037；val 两者事件 F1 均为 0。详见 §4 与
  `self_history_rollout_A1.json`。

**A3.1**：手臂 12 维预测相对 block 起始实测关节的归一化增量，头内解码
`normalize(q_t)+Δ`；夹爪保持绝对命令；零残差初始化；B3/B4 增加独立夹爪 MLP
（32×2）与分组损失 `L_arm+1.0·L_grip`，B4 再加 32×4 open/close 事件头与
`0.5·L_event`。B0–B4 均 raw causal、no_language、3 epochs、seed 8。

**B0–B4 结果**（raw causal、no_language、3 epochs、seed 8；frame-weighted；完整
表见 [V2.1 P1.5 报告](V21_P15_CAUSAL_A3.md) §3 与
[tables.md](results/mini_ablations/v21/p15/tables.md)）：

| Variant | Val Exec16 | Val Active | Val Delta | Val Prefix1 | Blind Exec16 | Blind task-eq | Blind Active | Blind Delta | Blind Prefix1 | Blind Event F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B0 A1 history (16D) | 0.1347 | 0.1472 | 0.0449 | 0.1119 | 0.0967 | 0.0843 | 0.1065 | 0.0228 | 0.0717 | 0.0995 |
| B1 A2 history+qpos (绝对) | 0.1336 | 0.1553 | 0.0443 | 0.1093 | 0.0942 | 0.0820 | 0.1013 | 0.0230 | 0.0684 | 0.1000 |
| B2 相对手臂（共享头） | **0.0667** | **0.1087** | 0.0120 | 0.0184 | **0.0488** | **0.0435** | **0.0576** | 0.0078 | 0.0104 | 0.0823 |
| B3 +独立夹爪头/分组损失 | 0.0705 | 0.1243 | **0.0109** | **0.0166** | 0.0500 | 0.0446 | 0.0600 | **0.0075** | **0.0095** | **0.1408** |
| B4 +事件 BCE（λ_e=0.5） | 0.0718 | 0.1191 | 0.0118 | 0.0185 | 0.0542 | 0.0477 | 0.0602 | 0.0083 | 0.0110 | 0.1033 |
| *raw causal persistence* | *0.0399* | *0.0914* | *0.0047* | *0.0049* | *0.0449* | – | *0.0771* | *0.0054* | *0.0056* | *0.0000* |

- **相对手臂（B2）是明确收益**：相对 B1，val/blind Exec16 −50.1%/−48.2%、
  Prefix1 −83%/−85%、Active −30%/−43%、Delta −73%/−66%；blind
  Active-motion 0.0576 已优于 raw causal persistence 0.0771。但 val Exec16
  仍为 persistence 的 1.67×，Delta 仍为 2.6×（blind 1.45×），Full32 val
  1.53×/blind 1.04×，尚未全面跨过 persistence。B2 的 best checkpoint 为
  epoch1（后续 unfreeze 未改善验证 L1）。
- **独立夹爪头（B3）改善夹爪/事件但略伤整体**：gripper16 MAE 较 B2 降
  27%/22%，blind detailed Event F1 0.0823→0.1408，整段 episode 拼接事件 F1
  （teacher history）0.1110→0.1975、self history 0.0436→0.0837；代价是
  Exec16 +5.8%/+2.4%、val Active +14.3%。B4 的事件 BCE 未改善事件 F1
  （detailed 0.1033、stitched teacher/self 0.1323/0.0502，均低于 B3），
  且 gripper MAE 与 Exec16 略差；当前超参下不推荐。
- **val 夹爪事件仍未学会**：B0–B4 的 val detailed Event F1 为 0–0.0014，
  整段拼接 val 也为 0；blind 在 teacher history 下最高为 B3 0.1975，但
  self history 仅 0.0837。
- **自身历史误差累积**：A1 full blind Exec16 teacher 0.1036→self 0.1387
  （+33.9%），no_language 0.0977→0.1226（+25.5%）；整段拼接 blind 事件 F1
  full 0.115→0.113、no_language 0.070→0.037。因果协议下 B0 blind +37.8%，
  B2/B3/B4 仅 +17.8%/+8.6%/+6.2%（B2/B4 best 为 epoch1，训练量较少需注意）；
  relative arm 的 arm MAE16 几乎不变而 gripper MAE16 约翻倍。
- **训练成本与稳定性**：3-epoch 训练计算时间（各 epoch 秒数之和，B0–B3 期间
  2–3 job 并发，含竞争）B0 59.5 / B1 62.0 / B2 72.2 / B3 60.6 / B4 49.2 min。
  B1 的 stage3 在 stage2 后遭遇一次 `CUDA error: unknown error`，从
  `checkpoint_epoch_2.pt` 恢复完成 stage3（val L1 0.17595，最佳 epoch3）；
  其余 run 正常结束。并发 3 个训练 job 出现过这一错误，后续正式实验应控制并发。
- **A2 30D 在线推理与 raster A3 路径**：真实 A2 checkpoint CPU 前向与 raster
  state30/qpos 两种输入均验证；A3 的 B3/B4（relative arm + 独立夹爪头）在
  raster 非参考渲染各 350 步、全部 finite、无异常，`history_at_start` 从 env
  drive targets 精确 seed、`current_qpos` 22/22 传入；两 trial 均未
  `eval_success`（仅协议验证）。详见 [RASTER_CLOSED_LOOP.md](RASTER_CLOSED_LOOP.md)
  §8–§9。
- **边界**：单 seed、3 训练任务、单验证任务、3 epochs；无参考 RT 闭环；所有
  结论为离线预测/协议验证，不是闭环成功率。下一轮先对 B2/B3 做多 seed 复验，
  再考虑 B5 误差感知 qpos、夹爪事件阈值/类别平衡与参考 RT 三任务闭环。

### 5.9 V2.2 P0 行为诊断与 P1 解耦/多 seed（2027-01-02）

完整报告见 [V22_P0_P1.md](V22_P0_P1.md) 与
[tables.md](results/mini_ablations/v22/p0/tables.md)。

**评审两个新发现的复核**：

- 夹爪事件阶段分布偏移：train 三个任务 344 次事件 **0 次在前 16 步**；val
  `turn_switch` 48 个 episode 的 48 次事件全部在 **step 8**，前 17 步闭合侧
  手臂夹爪命令轨迹 48 集完全一致（26 集左臂闭合、22 集右臂闭合；完整两臂
  命令向量共 2 种）。B0–B4 均为 no_language，且 plan 只条件于固定 step 0；
  val Event F1=0 不能只归因于夹爪头/类别不平衡。不应人为写“第 8 步闭合”规则
  或直接加大 Event BCE。
- B2/B3 自历史分任务 F1 与评审一致：B3 self blind 整体 0.0837，TP 34/41 来自
  `place_a2b_right`（0.2537）；`handover_mic` 0.0233、445 FP；
  `click_alarmclock` 0；B4 预测事件更多（857 vs 682）但 TP 更少（29 vs 41）。
- B2→B3 同时改变独立夹爪头与夹爪损失定义：B2 加权损失等误差名义夹爪份额
  3.23%（每维 gripper/arm 系数 0.2）；B3 分组损失按 12/2 维分别取均值，
  `L_arm_mean + 1.0·L_grip_mean` 的名义份额为 **50%**（每维系数 6× arm，
  相对 B2 为 30×；实际日志 action loss 中夹爪项 B2-G 58.3→52.1%、
  B3 69.6→65.9%）。**更正**：P1.5 报告“14.3%”是把均值损失误当 14 维求和；
  本轮已更正代码注释与报告。P1.2 用 B2-G/B3-L 拆开；实现 `gripper_loss_mode`
  （weighted/grouped/auto），B2-G=共享头+grouped，B3-L=独立头+weighted(0.2)；
  新增 `tests/test_v22_decoupling.py`（4 项）。

**P0.1 视觉反事实（V0–V5）**：

- 自然错误图像使 blind Exec16：B2 +20.6%（V2 同任务他集）/+16.9%（V4 跨任务），
  B3 +14.3%/+17.3%；Active +27–35%；左右利手准确率 B2 0.945→0.849/0.842、
  B3 0.957→0.888/0.903；B3 blind 事件 F1 0.141→0.114/0.061。
- 灰图（OOD）对 Exec16 影响有限且不一致：blind B2 +7.9%/B3 +2.9%，val
  B2 +4.0%/B3 −14.6%；固定初始帧（V5）使 blind Exec16 −4.0%（B3）/−6.8%
  （B2），却使 B3 事件 F1 0.141→0.027、gripper MAE 0.059→0.105；即粗粒度
  手臂轨迹有较强状态/历史捷径，动态视觉更新主要用于夹爪时机。
- B3 val 没有稳定正向视觉接地：V1/V3/V4 灰图/错时/跨任务下 Exec16 反而
  −14.6%/−13.0%/−3.3%，V2/V5 则小幅退化 +3.1%/+1.1%，臂选择准确率方向混合；
  结合 best epoch3 视觉塔已解冻与 val 单任务，需在 8–10 任务/多 seed/语言
  条件下重审。

**P0.2 夹爪逐轨迹诊断（H=16）**：

- 容差 F1：blind self B3 F1@1/2/4/8 = 0.084/0.145/0.227/0.369，B2 =
  0.044/0.076/0.167/0.320；teacher B3 0.198/0.294/0.395/0.556。主要问题是
  时机而非方向；side confusion B2 0–3、B3 self 11（集中在 handover_mic）。
- **块边界误报（H16 teacher/self-history 最明显）**：blind FP 落在块内
  offset 0/1/15 比例 B2 teacher 64.7%、B3 teacher 62.0%、B2 self 45.4%、
  B3 self 52.9%（均匀基线 18.8%）；预测事件本身也有 43.7–63.1% 落在边界。
  但 self-command（H16）降至 B2 27.6%/B3 21.5%，H8 为 56.4%/67.0%（基线
  37.5%），H4 为 85.3%/85.7%（基线 75%）；块边界不是所有模式的首要归因。
- **B3 抖动**：B3 self 预测事件 682（目标 298；左右 open/close 均过量），
  预测间隔中位 5 步、≤4 步 233/483；目标中位 135 步、0 个 ≤4；B2 self 252 事件、
  中位 2 步。B3 F1 提升集中在 place（0.2537），handover FP/ep 8.90、side
  confusion 11，click F1@1=0。
- **闭合后保持尚可**：匹配 close 后 4 步内预测保持闭合 B3 self 0.993（reopen
  ≤4 仅 1）、B2 self 1.000（0）；B2/B3 self-command reopen≤4 为 1/0。问题
  主要是额外开闭/边界误报/时机。
- 首次闭合误差 blind self B3 +6.19 步（中位 +7，绝对 9.12）、B2 +5.20（中位
  +3，绝对 11.31）；val 目标 step 8，B2/B3 self 首次闭合平均晚 +43.2/+21.8 步，
  ±8 内 F1 仍 0。

**P0.3 Self-Command**：把 30D state 的 gripper command 槽（索引 7/22）也换成
模型自己上一块执行命令。B2 val/blind ExecAll 0.0894/0.0595→0.0928/0.0639
（+3.9%/+7.4%）；B3 0.0855/0.0555→0.0923/0.0676（+7.9%/+21.6%），B3 blind
gripper MAE 0.0943→0.1806、预测事件 682→180、FP/ep 4.30→1.09、F1@1
0.0837→0.0711。**该效应大于 B2–B3 差异并反转排序**：blind ExecAll 在
self-history 下 B3 比 B2 低 6.7%，self-command 下 B2 反超 B3 5.5%；B2 的
F1@8 也从 0.320 降到 0.241（−24.6%），B3 的 gripper MAE 优势反转（B2 0.1614
< B3 0.1806），但 B3 的 F1 优势保留（F1@1 0.0711 vs 0.0383）。当前
self-history 对 B3 的 ExecAll/grip MAE 与 B2/B3 的 F1@8 都偏乐观；后续以
self-command 为准。

**P0.4 重规划频率（self-history，blind）**：

- B3 H16/H8/H4：ExecAll 0.0555/0.0333/**0.0197**，Active 0.0657/0.0368/
  **0.0212**，gripper MAE 0.0943/0.0640/**0.0403**，F1@1 0.0837/0.1296/
  **0.2422**，F1@8 0.3694/0.4546/**0.7292**；B2：0.0595/0.0387/0.0261、
  0.0722/0.0404/0.0260、F1@1 0.0436/0.0674/0.0819。
- 决策数/ep 约 10→19.5→38.6；offline batched GPU 前向约 4.0–4.2 ms/sample
  （blind；全部 H 为 3.95–4.32）；
  block-boundary 预测跳变 ~0.088→0.024（within-block ~0.007 不变）。val
  F1@1 仍为 0，但 F1@8 在 H4 达 0.111（B3）/0.133（B2）。
- **限制**：离线专家观测块 rollout，不是闭环；需参考 RT/raster 同条件验证。

**P1.2 夹爪头/损失解耦结果（B2-G、B3-L；raw causal，seed 8，3 epochs）**：

| Run | Head / 损失 | Val L1 e1/e2/e3 | 最佳 | 计算时间 | Val JEPA MSE |
| --- | --- | --- | ---: | ---: | --- |
| B2 | 共享 / 加权 | 0.11579 / 0.11686 / 0.11614 | e1 | 72.2 min* | 0.040/0.050/0.049 |
| B2-G | 共享 / 分组 λg=1 | 0.12232 / 0.11907 / **0.11901** | e3 | 43.5 min† | 0.253/0.198/0.184 |
| B3 | 独立 / 分组 λg=1 | 0.13081 / 0.12573 / **0.12428** | e3 | 60.6 min* | 0.567/0.515/0.503 |
| B3-L | 独立 / 加权 0.2 | **0.12216** / 0.12967 / 0.12543 | e1 | 32.4 min | 0.044/0.055/0.054 |

| Run | Split | Exec16 | Active | Delta | Prefix1 | Full32 | Grip16 | Event F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B2 | val | 0.06665 | 0.10875 | 0.01203 | 0.01839 | 0.11462 | 0.11108 | 0.0014 |
| **B2-G** | val | **0.06239** | **0.10492** | **0.00903** | **0.01375** | 0.11779 | **0.05236** | 0.0000 |
| B3 | val | 0.07054 | 0.12435 | 0.01089 | 0.01661 | 0.12302 | 0.08113 | 0.0000 |
| B3-L | val | 0.07273 | 0.12580 | 0.01121 | 0.01845 | 0.12094 | 0.10673 | 0.0000 |
| B2 | blind | 0.04881 | 0.05761 | 0.00778 | 0.01041 | 0.07744 | 0.07510 | 0.0823 |
| **B2-G** | blind | **0.04632** | **0.05859** | **0.00662** | **0.00965** | **0.07251** | **0.05238** | **0.1663** |
| B3 | blind | 0.04998 | 0.06004 | 0.00745 | 0.00953 | 0.07966 | 0.05872 | 0.1408 |
| B3-L | blind | 0.05114 | 0.05758 | 0.00780 | 0.01036 | 0.07821 | 0.07448 | 0.0863 |

- **Best-checkpoint：B2-G 多数 frame-weighted 指标最强，但并非全面占优**。
  相对 B2：val/blind Exec16 −6.4%/−5.1%、Delta −25.0%/−14.9%、grip16
  −52.9%/−30.3%、blind Event F1 0.0823→**0.1663**；但 blind task-equal
  Exec16 仅 −2.1%（0.04263 vs 0.04355），click Exec16 **+23.4% 变差**（place
  −13.7%、handover −6.7%），val Full32 +2.8%、blind Active +1.7% 变差，
  val Event F1 0（B2 有 3 TP）；blind Event F1 增量集中在 place/handover，
  click 从 0.0593 降到 0。相对 B3：val 各项与 blind Exec16（−7.3%，task-equal
  −4.3%）、grip16、Event F1 更好，但 blind Prefix1 **差 1.2%**（0.00965 vs
  0.00953）、click/place Exec16 差 4.9%/5.8%、click Event F1 0 vs 0.0243。
  blind 帧的 49% 来自 handover，frame-weighted 优势带任务构成依赖；B2-G 的
  部署候选优势还需 self-command/H4/视觉反证与闭环验证。
- **独立头在匹配 epoch/损失下无收益**：weighted 损失 e1 的 B3-L vs B2
  val/blind Exec16 +9.1%/+4.8%；grouped 损失 e3 的 B3 vs B2-G +13.1%/+7.9%、
  grip16 val +55.0%/blind +12.1%、blind Event F1 0.1408 vs 0.1663。B3-L 的
  blind Event F1（0.0863）略高于 B2（0.0823）、grip16 略好，但动作没有收益。
- **损失权重的因果受最佳 epoch/视觉状态混杂**：B2/B3-L 的最佳都是 e1（视觉
  冻结），B2-G/B3 的最佳都是 e3（视觉解冻）；训练 val L1 上 B2 在三个 epoch
  都优于 B2-G。best-checkpoint 的 B2-G−B2 / B3−B3L 差异不能直接归因于损失
  函数；同 epoch 2×2 对照见下方。
- **JEPA MSE**：weighted 组 B2/B3-L 为 0.040–0.055；grouped 组 B2-G
  0.184–0.253、B3 0.503–0.567（同损失下独立头进一步抬高）。动作/夹爪指标
  在 B2-G 反而更好，不能把 JEPA MSE 当世界模型收益。
- **配对 bootstrap（task-equal、episode 配对、RNG seed 0、B=2000）**：
  B2G vs B3L blind Exec16 diff −0.00306（95% CI −0.00418..−0.00201，P=1.0）、
  Event F1 diff +0.0656（CI +0.0522..+0.0783，P=1.0）、val Exec16 diff
  −0.01035（CI −0.01246..−0.00827）。注意这些是 task-equal 配对估计，与
  frame-weighted 表差（−0.00482 / +0.0800）不是同一个数。
- \* B2/B3 计时含 P1.5 期间并发；† B2-G stage2 曾因与视觉评估并发触发 CUDA
  error（在 stage2 step 6260 崩溃，距结束约 20 步）并从 epoch1 恢复；按恢复后
  速度估计丢失约 14 min，表中 43.5 min 仅为完成日志 epoch_seconds 之和，实际
  约 57.5 min。后续应避免训练/评估并发；B2-G/B3-L 与 seeds 17/42 之间无训练
  并发，seeds 17/42 串行。

**P1.2 同 epoch 2×2 对照（B2/B3L 取 e1，B2-G/B3 取 e3；4 个缺失 epoch checkpoint 重评）**：

完整 TS1/TS2 见 [same_epoch_tables.md](results/mini_ablations/v22/same_epoch_tables.md)。

- **独立头无动作收益**：weighted e1 的 B3L−B2 val/blind Exec16 +0.0061/+0.0021
  （CI 不含 0）；e3 val +0.0053、blind 持平（+0.0002，CI 含 0）。grouped
  e1/e3 的 B3−B2G val +0.0061/+0.0082、blind e3 +0.0019（CI 不含 0），
  Event F1 −0.0193/−0.0134；weighted e3 的 B3L−B2 Event F1 也低 0.0202
  （CI 不含 0）。独立头在相同 epoch×损失下无收益，且多数对照下降低事件 F1。
- **分组损失与 epoch/视觉状态强交互**：e1（视觉冻结）grouped 动作更差——
  shared val +0.0054、blind task-eq +0.0031（CI 不含 0），split val +0.0055、
  blind 持平；但 Event F1 +0.042/+0.028、Grip16 更好。e3（视觉解冻）grouped
  动作更好——shared val −0.0027、blind −0.0034，split blind −0.0017、val
  持平；Event F1 +0.024/+0.031。weighted 组最佳 e1、grouped 组最佳 e3；
  **B2-G 的 best-checkpoint 领先是“分组损失 + 训练到 e3/视觉解冻”的组合，
  不是只改损失就更好；e1 冻结阶段 B2 的动作更好。**
- **任务代价**：分组损失在 e1/e3 都降低 click Exec16（shared B2G−B2
  +0.0148/+0.0024；split B3−B3L +0.0019/+0.0026）。place/handover 方向随
  epoch 变化：e3 时两头都改善 place（−0.0030/−0.0048）与 handover
  （−0.0096/−0.0028）；e1 时 shared 仅 handover 改善（place +0.0022 略差），
  split 仅 place 改善（handover +0.0028 更差）。click Event F1 退步只出现
  在 B2-G（e1 0.0268 vs B2 0.0593；e3 0 vs 0.0375）；split 下 B3 的 click
  Event F1 反而高于 B3-L（0.0280 vs 0.0168；0.0243 vs 0.0065）。
- **部署判断**：按 best.pt 选模型，B2-G（e3）在汇总指标上仍是四项最强，且
  e3 同 epoch 汇总指标优于 B3（val −0.0082、blind task-eq −0.0019、Event F1
  +0.0134）和 B2（val −0.0027、blind −0.0034、Event F1 +0.0244）；B2-G
  优先于 B3。但 B2-G 只有 seed 8，未做 self-command/H4/视觉/闭环，click
  Exec16 一致退步、B2-G 的 click Event F1 也退步，因此仍是“下一阶段主候选
  （共享头+分组损失并训练到 e3）”，非最终部署结论；B2 是强动作基线，B3
  只在事件 F1 上有多 seed 优势。

**P1.1 seeds 17/42 多 seed 复验**：

完整 T6–T8 见 [seed_tables.md](results/mini_ablations/v22/seed_tables.md)，
由 `seed_analysis.json` 生成（paired bootstrap：task-equal、RNG seed 0、B=2000）。

| Model | Best epoch (8/17/42) | Best val L1 mean±std | Epoch3 val L1 mean±std | Blind task-eq Exec16 | Blind task-eq Event F1 |
| --- | --- | ---: | ---: | ---: | ---: |
| B1 | 3/3/3 | 0.17383±0.00610 | 0.17383±0.00610 | 0.08049±0.00113 | 0.11190±0.00767 |
| B2 | 1/2/1 | 0.11803±0.00196 | 0.12017±0.00379 | 0.04509±0.00202 | 0.08500±0.00686 |
| B3 | 3/3/1 | 0.12376±0.00263 | 0.12651±0.00247 | 0.04516±0.00204 | 0.11872±0.01645 |

- **Relative arm 动作收益多 seed 稳健**：blind task-eq Exec16 相对 B1 −44.0%
  （B2）/−43.9%（B3），val −47.5%/−45.1%；paired bootstrap 的 B1 vs B2/B3
  Exec16 CI 全部远离 0。
- **B2 vs B3**：blind Exec16 统计持平（0.04509 vs 0.04516；per-seed paired
  diff 的 95% CI 均含 0）；val B2 更好（0.06845 vs 0.07150，−4.3%；seed8/17
  CI 不含 0，seed42 持平）。**B3 没有动作精度优势。**
- **事件 F1**：B2（0.0850）低于 B1（0.1119）；B3（0.1187）高于 B2，且 3 个
  seed 的 paired CI 均不含 0，但 seed 方差更大（0.100–0.132）。分任务：
  place B3 0.2206 vs B2 0.1087；click B1 0.1389 > B2 0.0590 > B3 0.0272；
  handover B3 0.1084 > B1 0.0948 > B2 0.0873。**B3 的 F1 优势集中在 place。**
- **Best epoch 随 seed 变化**：B2 1/2/1、B3 3/3/1；只报固定 e3 或只报 best
  都会改变部分结论（B3 seed42 best e1 0.12091 vs e3 0.12916）。
- **结论**：B3 作为主候选只在“事件 F1”维度得到多 seed 支持，动作精度上
  blind 与 B2 持平、val 更差；B1 的 click 事件 F1 最高，不能被当作单纯的
  夹爪事件基线。val Event F1 仍 ≈0。最终候选排序需结合 self-command、H4、
  同 epoch 与参考 RT 闭环。

注：上表 T7 的 task-eq Exec16 为“各任务内 episode-mean Exec16 的等权平均”；
§6.2/§6.4 的 task-eq 为“各任务 frame-weighted 的等权平均”，两者差异
<0.3%（如 B2 seed8 blind 0.04345 vs 0.04355），不改变结论。

## 6. 快速验证

```bash
cd /home/weiqi/Roll-JEPA
# CPU 单测（随机 tiny SigLIP，不加载 375M 权重）
.venv/bin/python -m pytest experiments/robotwin_v2/tests -q
# V2 + 旧 Qwen/legacy/robotwin 测试（当前 231 passed；裸 pytest 会因可选
# benchmarks/metaworld 缺少 metaworld 包在收集阶段中断）
.venv/bin/python -m pytest experiments/robotwin_v2/tests experiments/qwen35_fusion benchmarks/robotwin -q
# 端到端前向/反传/checkpoint smoke（tiny SigLIP；CPU 或 GPU）
.venv/bin/python -m experiments.robotwin_v2.smoke_v2 --steps 3 --batch-size 2
# 真实 SigLIP 权重 + V2 policy 探针（需要本地权重；不同时跑其他 GPU 任务）
.venv/bin/python -m experiments.robotwin_v2.probe_siglip \
  --siglip /home/weiqi/models/SigLIP2-base --device cuda
```

真实数据开发子集（4 任务 clean；已下载并构建）：先准备 cache / plan，再训练：

```bash
# 已完成的步骤（重跑会重新校验/重建；archives 约 13 GB）
.venv/bin/python -m benchmarks.robotwin.download \
  --config experiments/robotwin_v2/configs/robotwin_v2_subset.yaml \
  --archives data/robotwin_v2_archives \
  --tasks click_bell handover_block place_a2b_left turn_switch
.venv/bin/python -m benchmarks.robotwin.prepare \
  --config experiments/robotwin_v2/configs/robotwin_v2_subset.yaml

# 真实数据 stage-1 训练 smoke（batch=2，4 批，stage-1 冻结 vision/text）
.venv/bin/python -m experiments.robotwin_v2.train_v2 \
  --config experiments/robotwin_v2/configs/robotwin_v2_subset.yaml \
  --run_name robotwin_v2_subset_smoke --max_batches 4 --stop_epoch 1 \
  --batch_size 2 --num_workers 0
```

Mini-benchmark 训练与消融（本轮已完成；严格 3 训练 / 1 验证 / 3 盲测）：

```bash
# 只重建 cache（数据 archives 需先按脚本头部注释下载）
bash scripts/prepare_robotwin_v2_mini_data.sh
# 训练 5 个变体（full_v2 + 4 组消融，各 3 epochs）；已有完成 checkpoint 会跳过，
# 失败时最多自动从最新 epoch checkpoint 恢复 3 次
bash scripts/run_robotwin_v2_mini_ablations.sh
# 重新加载每个 best.pt 做 val + blind 独立复评；生成 suite/table/基线/JEPA 诊断/图
bash scripts/collect_robotwin_v2_mini_results.sh
# V2.1：约 30 min 的未中断 full_v2 重跑（已修复 stage-boundary resume warmup）
.venv/bin/python -m experiments.robotwin_v2.train_v2 \
  --config experiments/robotwin_v2/configs/ablations/full_v2.yaml \
  --run_name full_v2 --save_dir checkpoints/robotwin_v2/mini_ablations
# V2.1：全部 P0 诊断（时间对齐基线、detailed、语言反事实、JEPA 动作/拆分、梯度）
bash scripts/run_v21_p0_diagnostics.sh
# V2.1 P1：A1 历史动作两个变体训练（约 30 min/个）
bash scripts/run_v21_p1_history.sh
# V2.1 P1：A1 val/blind、detailed 与历史因果探针
bash scripts/collect_v21_p1_history.sh
# V2.1 P1 A2：构建 retained-frame qpos cache 与 30D stats（需先按 QPOS_COLLECTION.md 采集 qpos）
.venv/bin/python -m experiments.robotwin_v2.build_qpos_cache --splits train val blind
# A2 两个 qpos-state 变体训练（约 30 min/个）
bash scripts/run_v22_qpos.sh
# A2 val/blind、detailed 与 qpos 因果探针
bash scripts/collect_v22_qpos.sh
# V2.1 P1.5：raw caches 与因果/诊断基线（数据构建见 V2.1 P1.5 报告 §7）
.venv/bin/python -m experiments.robotwin_v2.build_qpos_cache --splits train val blind --cache-prefix robotwin_v2_raw_cache_
.venv/bin/python -m experiments.robotwin_v2.action_timing_audit
.venv/bin/python -m experiments.robotwin_v2.protocol_metric_baselines
# B0–B4 因果协议训练（各 3 epochs；同一时间只跑 1–3 个会互相拖慢）
bash scripts/run_v23_causal.sh
# B0–B4 detailed、诊断指标、摘要与 B0 self-history
bash scripts/collect_v23_causal.sh

# 单独离线评估一个 checkpoint
.venv/bin/python -m experiments.robotwin_v2.eval_v2 \
  --checkpoint checkpoints/robotwin_v2/mini_ablations/full_v2/best.pt --split val
```

本轮结果与解释见 [V2.1 P0 诊断与评测修正](V21_P0_DIAGNOSTICS.md)、
[V2.1 P1 历史动作报告](V21_P1_ACTION_HISTORY.md)、
[V2.1 P1 qpos/A2 报告](V21_P1_QPOS_A2.md)、
[V2.1 P1.5 因果/A3 报告](V21_P15_CAUSAL_A3.md)、
[Raster 协议验证](RASTER_CLOSED_LOOP.md) 与
[独立时序审计](TIMING_AUDIT_INDEPENDENT.md) 以及
[TRAINING_AND_ABLATIONS.md](TRAINING_AND_ABLATIONS.md)（后者为 V2.0 历史记录，
顶部有更正声明），原始指标/图表在 `results/mini_ablations/` 与
`results/mini_ablations/v21/`（P1 在 `v21/p1/`）。核心结论：当前 task-level
step-0 语言条件未被验证有效、JEPA 的 world 优势主要来自 robot 状态、渐进解冻
未被验证；P1 的历史动作输入带来首个一致离线动作收益（但旧协议存在因果错位，
已在 P1.5 重审）；A2 的 qpos state 呈现 val 变差/blind 改善的混合结果；P1.5
确认旧监督首步泄漏并切换到 raw 因果协议，B0–B4 结果见 §5.8；WSL raster 仅为
非参考协议验证，参考 RT 闭环仍阻塞；详见 §5.4、§5.6–§5.8 与各 V2.1 报告。

完整 50 任务训练（后续，需要先准备 35 任务 cache、完整 plan 表与数据预算）：

```bash
.venv/bin/python -m experiments.robotwin_v2.train_v2 \
  --config experiments/robotwin_v2/configs/robotwin_v2.yaml \
  --run_name robotwin_v2 --batch_size 4 --max_batches 2 --stop_epoch 1   # smoke 示例
```

闭环评测（下一阶段）：环境审计与接入清单见 [SIM_SETUP_AUDIT.md](SIM_SETUP_AUDIT.md)。
参考 RT 评测在 WSL 上被 `Vulkan Device is not visible to CUDA` 阻塞，目前没有
运行任何闭环 rollout，也不声称任何闭环结果；协议验证与接入步骤见 V2.1 报告 §8。
