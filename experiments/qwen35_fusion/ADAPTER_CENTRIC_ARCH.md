# 模块职责驱动的架构改进：Adapter 主导迁移 + 低秩动作适配器

日期：2026-12-31。基线提交：`fa46e00`（复杂任务架构实验）。

> 第二轮消融补全见 [ADAPTER_CENTRIC_ABLATIONS.md](ADAPTER_CENTRIC_ABLATIONS.md)：
> CVA 组件、低秩 rank/lr、动作 hidden/output、k=1/3/5 数据预算与三种动作模块的零样本
> 对照。关键补充：k=5 的 10-trial 中低秩方案 **46/50（92%）vs 旧配方 38/50（76%）**，
> 配对 McNemar `p≈0.022`（+9/−1）。

这份报告按一个明确的职责划分来改造策略架构：

```text
Frozen Visual Backbone  →  Visual Adapter  →  Action MLP  →  Robot Action Chunk
提供通用视觉表征            主要迁移模块        稳定增益模块      输出连续动作块
```

核心不是再增加一个条件通路，而是用**结构、初始化与学习率**把职责固定下来：

1. **ResNet-18 视觉主干始终冻结**，只提供通用视觉特征。
2. **Visual Adapter 承担主要迁移**：保留原 1-query adapter，给它更高的学习率
   （1e-4，旧强基线是 2e-5），并在其上探索了任务条件化 + 2D 位置的扩展。
3. **Action MLP 只做稳定增益**：冻结原动作头（action_mlp + output_norm + output，
   共 3.02M），在它的 hidden / output 上
   加约 10 万参数的低秩适配器；**只有这个低秩分支和 adapter / interface 被训练**。
   另测了并行小残差（`stable_residual`）、完整动作头微调、冻结动作头，
   以及“先 adapter 后动作头校准”的两阶段方案。

## 0. 结论先行

在 5 个复杂未见 LIBERO-90 任务（3 条示范，每任务 10 trials，共 50 episodes）上：

| 方法 | C1 | C2 | C3 | C4 | C5 | 合计 | 成功率 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 旧强基线配方（adapter 2e-5, full head 2e-5） | 10/10 | 9/10 | 8/10 | 6/10 | 3/10 | **36/50** | **72%** |
| **低秩动作适配器（`lowrank_low`）** | 10/10 | 8/10 | 9/10 | 6/10 | 7/10 | **40/50** | **80%** |
| 旁路稳定残差（`stable_residual`） | 10/10 | 8/10 | 6/10 | 7/10 | 9/10 | **40/50** | **80%** |

- **职责对齐后，3-shot 复验从 36/50 提升到 40/50（+8pp）**；5-trial 筛查中
  `lowrank_low` 与 `stable_residual` 均为 19/25（旧配方 18/25）。
- **低秩动作适配器是更均衡的默认方案**：C3（相对位置）保持 9/10（旧配方 8/10），
  C5（3 步 / OOV）从 3/10 提升到 7/10；可训练参数从 8.73M 降到 5.82M，新增仅
  103k 参数。它冻结原动作 MLP，只通过低秩 hidden / output 分支做稳定增益。
- **旁路残差是 C5 优先的替代方案**：C5 达到 9/10，但 C3 降到 6/10；参数 389k，
  同样冻结原动作 MLP。
- **单看 adapter 学习率没有用**：把 adapter 从 2e-5 提到 1e-4、其余不变，5-trial
  从 18/25 变 17/25。本轮证据下，单独提高 adapter LR 不足以带来收益；需要与动作模块
  的受控适配配合，才观察到改进。
- **纯冻结动作头（不做任何动作增益）也不够**：C5 达到 5/5，但 C3 只有 1/5；
  本轮观测下，纯冻结动作头不足以兼顾 C3 与 C5，需要受控的动作增益。
- **条件化视觉 adapter（FiLM + query offset + 2D 位置）没有带来净收益**：
  `cva_stable` 16/25、`cva_full` 18/25；组件拆解中 PE-only 19/25、FiLM-only
  17/25、query-only 18/25、三项全开 20/25，但全开 10-trial 复验为 **39/50**
  （C5 9/10、C3 6/10），低于 `lowrank_low` 的 40/50。本轮不纳入默认架构。
- **零样本没有突破**：40 任务 ×3 示范训练的 `control_orig`、`stable_residual`、
  `lowrank_low` 在 5 个复杂任务上均为 **0/10**；与之前各架构的 0 结果一致。
- **数据预算与低秩超参**：k=1/3/5 下 `lowrank_low` 分别为 18/19/25，旧配方
  17/18/20；k=5 的 10-trial 为 **46/50（92%）vs 38/50（76%）**，配对
  McNemar `p≈0.022`。低秩 rank 16/32/64 为 15/19/16；lr 1e-5–5e-5 均为 19/25。
- **统计边界**：整体 +4 episodes 的配对 McNemar 检验 `p≈0.29`（`lowrank_low`
  vs 对照）、`p≈0.34`（`stable_residual` vs 对照），50 episodes 下不显著；
  C5 的 3/10→7/10 或 9/10 是更强的方向性信号。C4 仍是 6/10，是待解决的感知/新场景瓶颈。
- **第二训练 seed（seed 9，5-trial）**：`lowrank_low` 18/25 vs 旧配方 16/25，
  方向一致；C5 2→4、C4 2→3，但 C3 2→1，说明 C3 种子方差仍大。

## 1. 为什么这样改

已有证据给出的约束：

- [FEWSHOT_ABLATION.md](FEWSHOT_ABLATION.md)：在旧 5 个未见任务上，只训 adapter
  已有 96–100%，再训完整 action MLP 没有稳定收益甚至略降；也就是说，迁移主要
  发生在视觉 adapter，动作头不是跨场景迁移的主要来源。
- [COMPLEX_TASKS_ARCH.md](COMPLEX_TASKS_ARCH.md)：在复杂任务上，3-shot 强基线
  （`interface_adapter_action`）18/25；纯条件/多视角/时序/flow 改动没有解决
  长程与相对位置任务的权衡。复杂任务的瓶颈更偏向视觉上下文和动作模块的适配方式。
- 本轮 5-trial 对照进一步暴露了动作模块的**权衡**：完整动作头微调能保住 C3，
  但 C5 只有 2/5；冻结动作头能保住 C5（5/5），但 C3 只有 1/5。因此需要一个
  “既不是完整重训、也不是完全冻结”的中间态——这正是图中 Action MLP 的
  稳定增益职责。

## 2. 架构实现

代码在 [`arch/adapter_centric.py`](arch/adapter_centric.py)，训练 entry point 为
[`arch/train_adapter_centric.py`](arch/train_adapter_centric.py)。

### 2.1 Frozen visual backbone

ResNet-18 所有卷积/BatchNorm 权重保持冻结，训练时 `backbone.eval()`，不更新
running stats。原始 `CNNBPTTPolicy` 的 task-ID 推理路径保持不变；新策略通过
`AdapterCentricPolicy` 包装，Qwen 条件由离线蒸馏的 MLP interface 提供。

### 2.2 Visual Adapter：主要迁移模块

默认方案保留原始 1-query transformer adapter（5.52M 参数），用 **1e-4** 学习率训练，
是旧强基线（2e-5）的 5 倍；interface 同为 1e-4。

另外实现并测试了 **ConditionedVisualAdapter（CVA）**，作为“让 adapter 显式适配当前
任务”的探索（详见 [`arch/adapter_centric.py`](arch/adapter_centric.py)）：

- 在投影后的 49 个 layer4 token 上加可学习网格位置嵌入（7×7 的 49-token table，
  非因子化 x/y；初始化为 0）；
- 用 Qwen 条件嵌入生成 FiLM 的 scale/shift：`T ← T·(1+s(c)) + b(c)`，
  FiLM 最后一层零初始化；
- 给可学习 query 加条件偏移：`q ← q_base + W_q LN(c)`，`W_q` 零初始化；
- 其余 transformer 模块、输入/输出维度（384-d）与顺序完全沿用原 adapter。

因此 CVA 在初始化时**精确等于原 adapter**；只增加 463,360 参数。该扩展在本轮
没有转化为净收益（见第 3 节），保留为代码与后续研究选项，不是默认架构。

### 2.3 Action MLP：稳定增益模块

默认实现是 **`StableActionAdapter`（低秩 hidden / output 适配器）**：

- 冻结原动作头（action_mlp + action_output_norm + action_output，共 3,016,318 参数；
  其中 action_mlp 为 2,899,470）；
- 对归一化 hidden `h = action_output_norm(action_mlp(x))`（1024-d）：
  - `Δh = B_h · GELU(A_h · h)`，`h' = h + g·Δh`；
  - 通过冻结的 `action_output` 计算基座动作：`W_o h'`；
  - 再加低秩输出残差：`Δa = B_a · GELU(A_a · h')`，`a = W_o h' + g·Δa`；
- `A_h/A_a` 为 1024→32 下投影，`B_h/B_a` 为 32→1024 / 32→112 上投影；
  **上投影零初始化**，标量 gate `g` 初始化为 1；因此初始策略精确等于旧动作 MLP；
- 低秩分支共 **103,089 参数**（rank=32）；动作侧只更新它（2e-5），adapter 与
  interface 仍按各自学习率训练。

另外保留两个对照/备选：

- **`stable_residual`**：冻结动作头，旁路加一个 775→256→512→112 的小 MLP
  （总计 389,247 参数，含 input LayerNorm 与 gate；最后一层零初始化，gate=1），
  从同一个 775-d 上下文预测归一化动作增量；训练时 base action head 的 dropout
  关闭，保证“稳定基座”。
- **`full` / `frozen`**：完整动作头 2e-5 学习率训练 / 动作头完全冻结。

### 2.4 职责对齐的训练协议

- 基座：epoch-45 Roll-JEPA（`checkpoints/llm_qwen35_fusion/roll_jepa_epoch_45.pt`）
  + 40 任务蒸馏 interface（`fusion_interface.pt`）。
- 数据：5 个复杂未见任务，每任务前 3 条示范（视图与
  [COMPLEX_TASKS_ARCH.md](COMPLEX_TASKS_ARCH.md) 相同），224×224 wrist RGB + proprio。
- 损失：当前动作 + 下一动作（L1）+ future-feature（MSE，权重 1.0）；future 分支冻结，
  梯度可回传到 adapter。
- 默认超参：10 epochs，batch 8，seed 8，AdamW，weight decay 0.01，cosine 学习率、
  0.4 floor；adapter 1e-4，interface 1e-4，动作模块 2e-5。
- 显式模块分组：`interface` / `adapter` / `action` 或 `lowrank` 或 `residual`；
  backbone、task embedding、task_projection、future 分支始终冻结。
- 对照 `control_orig` 使用旧配方（adapter 2e-5，full head 2e-5，interface 1e-4）。
  该对照的训练损失曲线与上一轮强基线**逐 step 完全一致**
  （例如 c1 的 0.262900 → 0.075092），说明新数据/训练管线与旧结果对齐。

### 2.5 两阶段方案（探索，未采纳）

[`arch/train_action_stage2.py`](arch/train_action_stage2.py) 支持：

1. 先训练 interface + adapter，动作头冻结（`adapter_high_frozen`，10 epochs）；
2. 冻结 adapter / interface，再对完整动作头校准 3 epochs（`two_stage_full_3ep`）；
   stage 2 只优化动作头，future-feature loss 权重设为 0（当前/下一动作 loss 仍为 L1）。

结果 17/25，C3 仍只有 1/5、C5 4/5；放开完整动作头没有恢复相对位置性能，
反而丢失了部分 C5 优势。低秩动作适配器是更有效的中间态。

## 3. 实验与结果

### 3.1 5-trial 筛查矩阵（每任务 5 trials，共 25 episodes）

| run | 描述 | C1 | C2 | C3 | C4 | C5 | 合计 |
|---|---|---:|---:|---:|---:|---:|---:|
| `control_orig` | 旧配方：adapter 2e-5 + full head 2e-5 | 5 | 5 | 4 | 2 | 2 | 18/25 |
| `adapter_high_full` | adapter 1e-4 + full head 2e-5 | 5 | 4 | 4 | 2 | 2 | 17/25 |
| `adapter_high_frozen` | adapter 1e-4 + 动作头冻结 | 5 | 4 | 1 | 2 | 5 | 17/25 |
| `stable_residual` | adapter 1e-4 + 冻结动作 MLP + 残差 2e-5 | 5 | 5 | 2 | 2 | 5 | 19/25 |
| `cva_stable` | 条件化空间 adapter + 残差 | 5 | 5 | 3 | 2 | 1 | 16/25 |
| `cva_full` | 条件化空间 adapter + full head | 5 | 4 | 3 | 2 | 4 | 18/25 |
| `lowrank_high` | adapter 1e-4 + 低秩动作适配器 1e-4 | 5 | 5 | 3 | 2 | 3 | 18/25 |
| `lowrank_low` | adapter 1e-4 + 低秩动作适配器 2e-5 | 5 | 4 | 4 | 2 | 4 | 19/25 |
| `two_stage_full_3ep` | adapter-first + full head 校准 3 epochs | 5 | 5 | 1 | 2 | 4 | 17/25 |
| 参考：`baseline_strong_k3` | 上一轮旧训练管线强基线 | 5 | 5 | 4 | 2 | 2 | 18/25 |
| 参考：`multiview_k3` | 上一轮 wrist+agentview | 5 | 5 | 2 | 2 | 5 | 19/25 |

### 3.2 10-trial 复验（每任务 10 trials，共 50 episodes）

| 方法 | C1 | C2 | C3 | C4 | C5 | 合计 | 成功率 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 旧配方 `control_orig` | 10/10 | 9/10 | 8/10 | 6/10 | 3/10 | 36/50 | 72% |
| `stable_residual` | 10/10 | 8/10 | 6/10 | 7/10 | 9/10 | 40/50 | 80% |
| **`lowrank_low`** | 10/10 | 8/10 | 9/10 | 6/10 | 7/10 | **40/50** | **80%** |

- 与旧配方相比，`lowrank_low` 有 +6 个新成功、−2 个丢失，配对 McNemar 精确检验
  `p≈0.29`；按任务净变化为 C5 +4、C3 +1、C2 −1。`stable_residual` 有 +7 / −3
  （按任务净变化 C5 +6、C4 +1、C2 −1、C3 −2），`p≈0.34`。**整体差异不显著**，
  不能声称“稳定超过基线”。
- 10-trial 复验复用同一批 5-trial checkpoint；前 5 个 episode 与筛查完全重合，因此
  复验不是独立样本，不能把 50 episodes 当作 50 个独立新试验；这是本筛选/复验协议的
  共同限制。
- 任务层面，两种方案都明显优于旧配方的地方是 **C5（3 步开炉灶 + 放煎锅）**：
  `lowrank_low` 7/10，`stable_residual` 9/10，旧配方 3/10。C5 是本轮唯一
  同时包含 3 步执行与 OOV 物体的长程任务。
- `lowrank_low` 保住了 C3（相对位置 9/10）并把 C2 保持在 8/10；`stable_residual`
  把 C5 推到 9/10，但 C3 只有 6/10。**两者是同一 80% 总分下的不同任务画像**。
- C4（新场景 milk → basket）仍只有 6/10；旧配方也是 6/10。三维未见场景的物体关系
  识别仍是下一步最明确的瓶颈。
- 平均单步规划延迟（10-trial 的每任务均值）：旧配方约 17.8ms，`lowrank_low`
  约 19.7ms，`stable_residual` 约 17.8ms；低秩分支的额外开销很小。

### 3.3 第二训练 seed（seed 9，5-trial 筛查）

| 方法 | C1 | C2 | C3 | C4 | C5 | 合计 |
|---|---:|---:|---:|---:|---:|---:|
| 旧配方 `control_orig` | 5/5 | 5/5 | 2/5 | 2/5 | 2/5 | 16/25 |
| `lowrank_low` | 5/5 | 5/5 | 1/5 | 3/5 | 4/5 | 18/25 |

- seed 9 同样支持低秩方案：净增 2 个 episode。变化是 C5 2→4、C4 2→3、C3 2→1；
  C5 提升与 seed 8 一致，C4 在 seed 9 略升（seed 8 的 5-trial C4 持平），但 C3 有
  种子间波动。
- 两个 seed 的 5-trial 合计：旧配方 34/50（68%），`lowrank_low` 37/50（74%）；
  seed 8 的 10-trial 复验为 36/50 vs 40/50。`stable_residual` 未做第二 seed。

### 3.4 零样本

对 `control_orig`、`stable_residual`、`lowrank_low` 分别在 40 任务 ×3 示范上训练
5 epochs（batch 64，seed 8），然后在 5 个复杂未见任务上零样本闭环评测（每任务
2 trials，共 10 episodes）：三者均为 **0/10**。与之前基线/各架构（0/25、0/10）
一致：**本轮在 40 任务 ×3 示范下没有观察到任何动作模块变体的零样本提升**。
这说明零样本瓶颈不是某一个动作模块结构；但仍只是 5 个任务、每任务 2 trials，
不能外推为“零样本不可能”。补测详见
[ADAPTER_CENTRIC_ABLATIONS.md](ADAPTER_CENTRIC_ABLATIONS.md) 第 5 节。

### 3.5 任务级观察

- **C1（bowl → top drawer）**：所有方法 5/5 或 10/10，已饱和。
- **C2（right moka pot → stove）**：旧配方 9/10，两个新技术方案均 8/10；相差 1 个
  episode，不构成结论。
- **C3（red mug → caddy 右侧）**：相对位置任务。完整动作头能到 8/10；低秩适配器
  9/10；旁路残差 6/10。在 seed 8 的 10-trial 复验中，低秩适配器是唯一同时保住 C3
  与提升 C5 的方案；seed 9 的 C3 波动见第 7 节。
- **C4（milk → basket）**：其余方法 6/10（旁路残差 7/10），是待解决的感知/新场景瓶颈。
- **C5（turn on stove + frying pan）**：旧配方 3/10；低秩 7/10、旁路残差 9/10。
  一种可能的解释是：冻结动作头的稳定基座对长程/OOV 任务很重要，完整动作头训练
  可能破坏预训练动作先验，而低秩/旁路适配只做受控修正；本轮未做机制验证。

### 3.6 消融归因

| 因素 | 对照 | 结果 | 解读 |
|---|---|---|---|
| Adapter LR | `control_orig` 18 vs `adapter_high_full` 17（5-trial） | 无增益，C2 −1 | 本轮中单独提高 adapter LR 无增益；需与动作模块的受控适配配合 |
| 动作头处理 | `adapter_high_frozen` 17 vs `adapter_high_full` 17 | 冻结头 C5 5/5、C3 1/5；完整头 C3 4/5、C5 2/5 | 动作模块存在清楚的 C3/C5 权衡；需要中间态 |
| 稳定残差 | `adapter_high_frozen` 17 → `stable_residual` 19 | +C2 +C3；10-trial 40/50 | 小容量旁路残差能在保留 C5 的同时补回部分 C2/C3 |
| 低秩动作适配器 | `stable_residual` 19 vs `lowrank_low` 19 | 10-trial 同为 40/50；低秩 C3 9/10、旁路 C5 9/10 | 低秩 hidden/output 适配器更均衡，参数更少（103k vs 389k） |
| 低秩学习率 | `lowrank_high` 18 vs `lowrank_low` 19（5-trial） | 低 LR 高 1 个 episode（不显著）；high 未单独 10-trial 复验 | 与“低 LR 稳定增益”的假设一致，但证据有限 |
| 条件化 adapter | `stable_residual` 19 vs `cva_stable` 16；`cva_full` 18 vs `adapter_high_full` 17 | `cva_stable` C5 5/5→1/5；`cva_full` 无净收益 | FiLM/query/2D 位置在这一数据规模下可能过拟合；本轮不采纳 |
| 两阶段校准 | `adapter_high_frozen` 17 → `two_stage_full_3ep` 17 | C3 仍 1；C5 4 | 放开完整动作头没有补回 C3；不如低秩适配器 |
| 零样本 | 40-task `control_orig` / `stable_residual` / `lowrank_low` 均 0/10 | 三种动作模块均无零样本提升 | 不足以把瓶颈归因到某一模块；本轮只观察到少样本适配收益 |

### 3.7 第二轮消融概览

第二轮补测（详见 [ADAPTER_CENTRIC_ABLATIONS.md](ADAPTER_CENTRIC_ABLATIONS.md)）给出
三点最强补充：

1. **CVA 组件拆解**：PE-only 19/25、FiLM-only 17/25、query-only 18/25、全开 20/25；
   全开的 10-trial 为 39/50，没有超过 `lowrank_low` 的 40/50。FiLM/query 单独使用
   都损伤 C3（2/5、3/5 vs 基座 4/5），query 还把 C5 从 4/5 降到 3/5；组合后的
   5-trial 20/25 有乐观偏差。
2. **归因更清晰**：rank=32 优于 16/64；lr 1e-5–5e-5 均为 19/25；output-only 仅
   36k 参数就有 19/25（C5 5/5），但 10-trial 为 39/50，低于 hidden+output 的
   40/50；把 adapter lr 降回 2e-5 后总分 19→16、C5 4→1，说明 adapter 高学习率
   不能被动作适配器替代。
3. **数据预算**：k=1/3/5 下旧配方 17/18/20、低秩方案 18/19/25；k=5 的 10-trial
   低秩方案 **46/50（92%）vs 38/50（76%）**，配对 McNemar `p≈0.022`，C4 5→9、
   C5 7→10。k=5 的 5-trial 25/25 在扩展后为 46/50，100% 有乐观偏差但 92% 仍显著
   优于旧配方。

## 4. 结论与建议

1. **默认推荐 `lowrank_low`**：冻结视觉主干与动作 MLP，视觉 adapter 1e-4 主导迁移，
   interface 1e-4，低秩动作适配器 rank=32、2e-5 做稳定增益。seed 8 的 k=3 10-trial
   40/50（80%）vs 旧配方 36/50（72%），k=5 10-trial 为 **46/50（92%）vs 38/50
   （76%）**（配对 `p≈0.022`）；seed 9 的 k=3 5-trial 方向一致（18/25 vs 16/25），
   但 C3 有种子波动；可训练参数从 8.73M 降至 5.82M。
2. **如果任务以长程 / OOV 为主且能接受相对位置退化**，可用 `stable_residual`
   （k=3 的 C5 9/10，C3 6/10，40/50）；`cva_all_low` 也呈现类似画像（C5 9/10、
   C3 6/10、39/50）。
3. **如果必须保住 C3 且不要求 C5 提升**，旧完整动作头配方（C3 8/10、C5 3/10、
   36/50）仍是一个保守选择；低秩方案在 10-trial 上为 40/50 vs 36/50，但差异不显著。
4. **不要把 adapter LR 单独提高当作收益**：`adapter_high_full` 说明它本身不足以
   改进；关键是 adapter 主导迁移 + 动作 MLP 低秩稳定增益的组合。
5. **条件化视觉 adapter / 两阶段校准目前不推荐**：`cva_stable` 的 C5 退化、
   `cva_full` 无净收益、两阶段的 C3 未恢复，都说明需要更多数据和更细的组件消融；
   不应把 `cva_full` 的 18/25 当作可靠收益。
6. **零样本仍是未解问题**：当前 40 任务 ×3 示范规模下，control、stable-residual、
   lowrank 三种动作模块均为 0/10。

## 5. 复现

代码：

- [`arch/adapter_centric.py`](arch/adapter_centric.py)：`ConditionedVisualAdapter`、
  `StableActionResidual`、`StableActionAdapter`、`AdapterCentricPolicy`、
  checkpoint I/O。
- [`arch/train_adapter_centric.py`](arch/train_adapter_centric.py)：单阶段训练。
- [`arch/train_action_stage2.py`](arch/train_action_stage2.py)：两阶段动作头校准。
- [`arch/run_adapter_centric.py`](arch/run_adapter_centric.py)：5-trial/10-trial
  变体执行器（当前默认 5-trial；10-trial 用 `run_arch_eval.py`）。
- [`arch/run_adapter_centric_staged.py`](arch/run_adapter_centric_staged.py)：
  两阶段执行器。
- [`arch/run_adapter_centric_zeroshot.py`](arch/run_adapter_centric_zeroshot.py)：
  40 任务训练 + 零样本评测。
- [`arch/summarize_adapter_centric.py`](arch/summarize_adapter_centric.py)：
  汇总 JSON 与 Markdown 表。

```bash
# 5-trial 筛查：低秩 / 稳定残差及对照
.venv/bin/python experiments/qwen35_fusion/arch/run_adapter_centric.py \
  --variants control_orig adapter_high_full adapter_high_frozen stable_residual \
             cva_stable cva_full lowrank_high lowrank_low \
  --k 3 --epochs 10 --trials 5 --max-steps 500
.venv/bin/python experiments/qwen35_fusion/arch/run_adapter_centric_staged.py \
  --variants two_stage_full_3ep --trials 5

# 10-trial 复验
.venv/bin/python experiments/qwen35_fusion/arch/run_arch_eval.py \
  --checkpoint-template 'checkpoints/arch_complex/adapter_centric/lowrank_low_k3/{short}/fusion_ac.pt' \
  --name ac_lowrank_low_k3_t10 --trials 10 --max-steps 500

# 第二训练 seed（seed 9，5-trial）
.venv/bin/python experiments/qwen35_fusion/arch/run_adapter_centric.py \
  --variants control_orig lowrank_low --k 3 --epochs 10 --trials 5 --seed 9

# 零样本：40 任务 x3 示范 -> 5 个复杂任务
.venv/bin/python experiments/qwen35_fusion/arch/run_adapter_centric_zeroshot.py \
  --variants lowrank_low --epochs 5 --batch-size 64 --trials 2

# 汇总
.venv/bin/python experiments/qwen35_fusion/arch/summarize_adapter_centric.py
```

实现要点：

- 训练/评测数据：`experiments/qwen35_fusion/runs/arch_complex/views/k3/<task>/config.yaml`
  与 `runs/libero90_qwen_labels_v2.json`；5 任务定义见 [`arch/tasks.py`](arch/tasks.py)。
- 基座：`checkpoints/llm_qwen35_fusion/roll_jepa_epoch_45.pt` 与
  `fusion_interface.pt`；Qwen 不在训练图中。
- 日志：`runs/arch_complex/adapter_centric/logs/`；checkpoint：
  `checkpoints/arch_complex/adapter_centric/`；评测：
  `runs/arch_complex/eval/ac_*`（均在 git 忽略目录）。
- 机器可读汇总：[results/adapter_centric_summary.json](results/adapter_centric_summary.json)。

测试：

```bash
.venv/bin/python -m pytest experiments/qwen35_fusion/tests experiments/qwen35_fusion/arch/tests -q
```

新增 [`arch/tests/test_adapter_centric.py`](arch/tests/test_adapter_centric.py) 覆盖：
CVA / 低秩适配器 / 旁路残差的精确初始化等价、条件与位置生效、训练/梯度流、
模块分组、输入布局、checkpoint 往返与可训练性。全套为 **122 passed**
（原 49 + 旧 arch 57 + 新增 16）。

## 6. 局限与下一步

1. **规模与显著性**：5 个复杂任务、主结果 seed 8、10-trial 共 50 episodes；
   整体 +4 episodes 在配对检验下不显著。测试集同时用于变体筛选，存在选择性偏差；
   需要新的任务族/场景族复验。第二训练 seed 的 5-trial 结果见第 7 节。
2. **任务画像取舍**：低秩方案 C5 7/10、C3 9/10；旁路残差 C5 9/10、C3 6/10。
   “8 步/相对位置/长程”三类能力尚未统一；C4 仍 6/10。
3. **CVA 已做组件拆解，但仍不推荐**：见 [ADAPTER_CENTRIC_ABLATIONS.md](ADAPTER_CENTRIC_ABLATIONS.md)
   第 1 节；PE-only 与基座持平、FiLM/query 单独更差、全开 10-trial 为 39/50。
   只测了当前 adapter lr=1e-4 与当前动作模块组合，未测更低/更高 lr 或与
   stable_residual 的所有组合，不能据此否定所有条件化视觉 adapter。
4. **低秩超参**：已做 rank=16/32/64 与 lr=1e-5/2e-5/5e-5/1e-4 的 5-trial 扫描
   （rank 32 最优、lr 1e-5–5e-5 持平）；未做最优点的多 seed 10-trial 网格，
   也未测试低秩适配器与多视角/时序/多尺度的组合。output-only 的 10-trial 复验
   为 39/50，低于 hidden+output 的 40/50，默认保留 hidden+output。
5. **两阶段方案**只试了“10 epoch frozen + 3 epoch full head”一种配置；不排除更短
   校准或更低 LR 能更好保留 C5，但当前证据不支持把它作为默认。
6. **零样本未改善**：40 任务 ×3 示范的 control / stable-residual / lowrank 均为
   0/10；没有做 40 任务上的完整动作原生联合预训练或解冻 backbone。
7. **未测**：更多复杂任务族、原始 5 个简单任务的回归检查、多视角 + 低秩动作
   适配器组合、CVA 与 stable_residual 的完整组合，以及完整 LIBERO-90 评测。
   k=1/k=5 数据预算、CVA 组件、rank/lr、动作 hidden/output 已在本轮补测。

## 7. seed 9 复验（5-trial）

seed 9 采用与 seed 8 相同的 5-trial 协议；runner 把 `--seed 9` 同时传给训练与评测。
评测初始状态固定且流程确定，因此结果仍可与 seed 8 比较，但严格说训练和评测的 seed
字段都不同。结果：

| 方法 | C1 | C2 | C3 | C4 | C5 | 合计 |
|---|---:|---:|---:|---:|---:|---:|
| 旧配方 `control_orig` | 5/5 | 5/5 | 2/5 | 2/5 | 2/5 | 16/25 |
| `lowrank_low` | 5/5 | 5/5 | 1/5 | 3/5 | 4/5 | 18/25 |

- 配对结果：共同成功 14，仅旧配方成功 2，仅低秩成功 4（McNemar 精确检验
  `p≈0.69`）；+2 个 episode 仍属小样本方向性证据。
- 与 seed 8 一致的是 C5 提升（2→4）与整体方向；不一致的是 C3（seed 8 低秩 4/5、
  seed 9 低秩 1/5），说明相对位置任务的方差很大，不能把单 seed 的 C3 9/10
  当作稳定结论。
- 零样本只在 seed 8 上测了 control / stable-residual / lowrank（均 0/10，见第 3.4 节）；
  未做第二 seed 或 5-trial 零样本。
