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
- [x] CPU 单测（**54 个 V2 测试**，随机 tiny SigLIP，不依赖预训练权重；覆盖任务
  过滤、离线指标、语义/损失消融开关、推理与规划器）与完整 V2 smoke；全仓测试
  （旧 LIBERO/Qwen + V2）**195 passed**。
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
  text 冻结）→ stage2（vision 末 4 层）→ stage3（全部解冻），每阶段 1 epoch；
  按验证 action L1 选出最佳 stage2 checkpoint（**0.2606** raw MAE **0.2995**）。
- [x] **4 组同预算消融**：`no_jepa`、`no_next_action`、`no_language`、
  `frozen_backbones`；与 `full_v2` 使用相同 split、seed、3-epoch/三阶段预算；
  离线 val + 3 个盲测任务结果见 `results/mini_ablations/` 与
  [训练与消融报告](TRAINING_AND_ABLATIONS.md)。
- [x] **推理兼容性复验**：从 `/tmp` 工作目录加载 `full_v2/best.pt` + 真实验证帧，
  CPU 上输出有限 `[32,14]` chunk，`step` 后 queue 剩余 15（progress 未启用）。

本轮**没有**执行 35/50 任务全量训练、24-epoch 生产配方、Progress Head 监督训练
或 RoboTwin 闭环评测：本机仍没有 SAPIEN/RoboTwin 仿真器。mini-benchmark 只有
3 个训练任务、148 episodes、单 seed、每阶段 1 epoch；盲测是在真实示范上的离线
预测指标，不是闭环成功率。完整 50 任务 plan 表、progress 标签、全量 35 任务
archives（约 155.5 GiB）、多 seed 与 Benchmark A–D 仍待后续阶段。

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

### 5.4 Mini-benchmark 训练、离线基线与消融结果

严格 3 训练 / 1 验证 / 3 盲测（148 / 48 / 149 episodes；21,785 / 3,280 / 19,832
retained frames）上，5 个变体各训练 3 个 epoch（stage1 vision/text frozen →
stage2 vision last-4 → stage3 all；每阶段 1 epoch），按验证 action L1 选
`best.pt`。完整数据、训练成本、逐任务盲测、离线基线与 JEPA 诊断见
[训练与消融报告](TRAINING_AND_ABLATIONS.md) 及
`results/mini_ablations/`。

| Variant | Best epoch | Val action L1 ↓ | Val raw MAE ↓ | Val next L1 ↓ | Val JEPA MSE ↓ | Blind action L1 ↓ | Blind raw MAE ↓ | Blind next L1 ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full V2 | 2 | 0.2606 | 0.2994 | 0.2629 | 0.1583 | 0.1549 | 0.1755 | 0.1793 |
| w/o JEPA | 3 | 0.2562 | 0.2941 | 0.2603 | - | 0.1518 | 0.1727 | 0.1778 |
| w/o next-action | 2 | 0.2677 | 0.3080 | - | 0.1162 | 0.1576 | 0.1781 | - |
| w/o language/plan | 3 | **0.2160** | **0.2490** | **0.2012** | 0.1540 | **0.1423** | **0.1560** | **0.1621** |
| Frozen SigLIP towers | 2 | 0.2579 | 0.2955 | 0.2601 | 0.1519 | 0.1564 | 0.1766 | 0.1809 |

![Validation curves](results/mini_ablations/val_curves.png)

关键结论（均为离线示范预测指标，**不是闭环成功率**）：

- **`full_v2`**：验证曲线 0.2648 → 0.2606 → 0.2607，最佳为 stage2；
  独立复评 val action L1 **0.2606** / raw MAE 0.2994 / next L1 0.2629 /
  JEPA MSE 0.1583。盲测聚合 action L1 0.1549；分任务为
  `click_alarmclock` 0.0698、`place_a2b_right` 0.0758、`handover_mic` 0.2401。
- **语言/结构化 plan 条件没有通过本轮消融检验**：`no_language` 验证
  action L1 0.2160（相对 full −17.1%），盲测聚合 0.1423（−8.2%），
  next-action L1 也明显更好。但分任务并不一致：`handover_mic` 从 0.2401
  降到 0.2127、`place_a2b_right` 0.0758→0.0736，而 `click_alarmclock` 反而
  0.0698→0.0773（更差）。这主要说明当前“3 个训练任务 + 冻结文本 + step-0
  task-level phrase”的条件方式不稳，而不是语言在 V2 中普遍无用；盲测多步
  计划也只按 step 0 条件。
- **JEPA 学到了非平凡动力学，但没有转化为动作收益**：`full_v2` 在 1,744 个
  有效验证 future 帧上 MSE 0.1583 / cos 0.9178，优于恒等预测的 0.1994 /
  0.8978；但 `no_jepa` 的 val/盲测 action 均略好（val −1.7%、blind −2.0%）。
  `no_next_action` 取得最低 JEPA MSE 0.1162 / cos 0.9394，但动作变差。当前
  单 horizon、无 EMA target 的 JEPA 目标与动作目标存在落差，需继续改进。
- **next-action 辅助对动作有帮助**：去掉后 val action L1 +2.7%、blind +1.8%；
  但其 JEPA 指标更好，说明两者共享 future encoder 时存在 trade-off。
- **渐进解冻收益不明确**：`frozen_backbones` 与 `full_v2` stage1 指标逐项完全
  一致（受控复现检查）；frozen 在 val 上略好（0.2579 vs 0.2606）、blind 上
  略差（0.1564 vs 0.1549），基本中性。在 148 episodes / 每阶段 1 epoch 的
  预算下，解冻 28M–392M 参数未显示预期收益。
- **离线基线警示**：persistence（重复 ground-truth 当前动作）在 val 上 action
  L1 0.0968、盲测 0.0781，优于所有模型；但各模型对 t+32 next-action 的 L1
  明显优于 next-persistence（val 0.3583 / blind 0.2027）。因此不能仅凭当前
  chunk 的 L1 判断策略可用性；当前输入不含上一动作/指令，后续可测试
  previous-action/residual 输入。
- `no_language` 与 `no_jepa` 的优势在单 seed、3 epochs、单验证任务下仍需多
  seed/完整 5 任务验证集复核；`full_v2` 首次 stage2 有一次瞬态 CUDA 失败并从
  stage1 checkpoint 恢复，严格对比可优先看未中断的 stage1（该阶段
  `no_language` 0.2271、`no_jepa` 0.2630 均已优于 full 0.2648）。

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
4. **RoboTwin 闭环与 Benchmark A/B/C/D**：`V2Inference` 已实现并做过 checkpoint
   推理 smoke，但还没有把 `eval_robotwin_roll_jepa.py` 的评测循环接到 V2
   （需要仿真器/任务指令/plan 注册表）；本机无 SAPIEN/RoboTwin，因此没有
   任何闭环成功率、语言改写/反事实或 few-shot 结果。
5. **SigLIP 完整基准与训练预算**：已完成权重/API/冻结审计、首批单步/短测与
   mini-benchmark 的三阶段真实训练（stage3 一个 epoch 953 s）；但
   `SIGLIP_AUDIT.md` §9 的完整 `bench.py`（fp32/bf16、CPU、末 4 层训练）尚未
   全跑；24-epoch 级别的长时稳定性、显存/checkpoint 预算仍未知。
6. **灵巧手**：本版只做 RoboTwin 双臂夹爪；未来按 §3.3 的共享主干 + 机器人专属
   输入/输出适配扩展，不提前构建未验证的多指控制。
7. **多时域 JEPA、EMA target encoder、在线 MPC**：模块支持多 horizon，但本轮
   `no_jepa` 消融反而略优于 `full_v2`（见 §5.4 / 报告），说明当前单 horizon、
   无 EMA target 的 JEPA 配方没有转化为动作收益；需优先做 EMA/multi-horizon/
   λ/表征探针消融，再考虑在线 MPC。

## 6. 快速验证

```bash
cd /home/weiqi/Roll-JEPA
# CPU 单测（随机 tiny SigLIP，不加载 375M 权重）
.venv/bin/python -m pytest experiments/robotwin_v2/tests -q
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

# 单独离线评估一个 checkpoint
.venv/bin/python -m experiments.robotwin_v2.eval_v2 \
  --checkpoint checkpoints/robotwin_v2/mini_ablations/full_v2/best.pt --split val
```

本轮结果与解释见 [TRAINING_AND_ABLATIONS.md](TRAINING_AND_ABLATIONS.md)，
原始指标/图表在 `results/mini_ablations/`。核心负结果：当前 task-level
step-0 语言条件与 JEPA 目标没有带来动作收益、渐进解冻也未被验证；详见 §5.4。

完整 50 任务训练（后续，需要先准备 35 任务 cache、完整 plan 表与数据预算）：

```bash
.venv/bin/python -m experiments.robotwin_v2.train_v2 \
  --config experiments/robotwin_v2/configs/robotwin_v2.yaml \
  --run_name robotwin_v2 --batch_size 4 --max_batches 2 --stop_epoch 1   # smoke 示例
```

闭环评测（下一阶段）：把现有 `eval_robotwin_roll_jepa.py` 的评测循环接到
`V2Inference`（plan 注册表替代 task ID、SigLIP 预处理、Progress Head 阶段切换与
action chunk 清理）；当前本机没有 RoboTwin 仿真器，因此没有运行，也不声称任何
闭环结果。
