# Adapter-Centric 架构消融补全

日期：2026-12-31（第二轮消融；主架构报告见 [ADAPTER_CENTRIC_ARCH.md](ADAPTER_CENTRIC_ARCH.md)）。
基线提交：`147c968`。

主报告留下了几项明确的“未测”：CVA 只做了组合消融、低秩动作适配器未做 rank/lr
敏感性、动作适配器内部 hidden/output 贡献未拆、k=1/k=5 数据预算未测、零样本只测了
`lowrank_low`。本轮把这些实验补齐。除特别说明外，协议与主报告一致：

- 5 个复杂未见 LIBERO-90 任务（C1–C5），224×224 wrist RGB + proprio；
- 基座 epoch-45 + 40 任务蒸馏 interface；
- k=3 条示范，10 epochs，batch 8，seed 8；5-trial 筛查（每任务 5 trials，共 25
  episodes）；
- 评测 `execution_horizon=9`、`max_steps=500`、OSMesa 环境同主报告；
- 10-trial 复验为 50 episodes；k=5 的 10-trial 对照见第 4.1 节；
- 测试集同时用于变体筛选，以下任何 1–3 个 episode 差异都只能作为方向性证据。
  未做新的任务族或额外训练 seed（seed 9 的 5-trial 已在主报告第 7 节）。

## 0. 结论摘要

1. **没有比 `lowrank_low` 更可靠的默认方案**。`lowrank_low` 的 10-trial 仍为
   40/50（80%）；CVA 全组件在 5-trial 达到 20/25，但 10-trial 回落到 39/50
   （78%），C3 6/10、C5 9/10；它更像 C5 优先的变体，不足以替代默认。
2. **CVA 各组件不是简单叠加**：位置-only 19/25（与基座 adapter 相同），
   FiLM-only 17/25、query-only 18/25，三项全开 20/25；但 10-trial 全开只有
   39/50。FiLM/query 单独使用都损伤 C3（2/5、3/5 vs 基座 4/5）；query 还把 C5
   从 4/5 降到 3/5；组合后的短期 20/25 有乐观偏差。
3. **低秩动作适配器 rank=32 是明显甜点**：rank 16 → 15/25、rank 32 → 19/25、
   rank 64 → 16/25；学习率在 1e-5、2e-5、5e-5 时均为 19/25，1e-4 略降至 18/25。
   2e-5 是安全默认，不是唯一最优。
4. **动作适配器内部**：hidden-only 18/25（C3 1/5、C5 5/5）、output-only 19/25
   （C3 3/5、C5 5/5）、hidden+output 19/25（C3 4/5、C5 4/5）；output-only 用
   36k 参数就达到同样 5-trial 总分。10-trial 复验 output-only 为 39/50（C3 6/10、
   C5 9/10），略低于 hidden+output 的 40/50（C3 9/10、C5 7/10）；5-trial 的
   output-only 优势未保持。**把 adapter 学习率降回 2e-5 后总分从 19 降到 16，
   C5 从 4/5 降到 1/5**，说明 adapter 的较高学习率是主要迁移预算，不能由动作
   适配器替代。
5. **数据预算**：k=1/3/5（5-trial）下旧配方为 17/18/20，`lowrank_low` 为
   18/19/25；5 条示范时 `lowrank_low` 的 5-trial 达到 25/25，10-trial 复验为
   **46/50（92%）vs 旧配方 38/50（76%）**，配对 McNemar `p≈0.022`（+9/−1）。
   k 越大低秩方案增益越明显，这是本轮统计上最强的证据。
6. **零样本补测**：`control_orig`、`stable_residual`、`lowrank_low` 三个 40 任务
   checkpoint 在复杂任务上均为 **0/10**；这不是某一个动作模块的孤立现象。

## 1. CVA 组件消融

CVA 的三个新路径（[adapter_centric.py](arch/adapter_centric.py) 的
`ConditionedVisualAdapter`）现在可以独立开关：7×7 网格位置嵌入、条件 FiLM、
条件 query offset。各路径的最终输出投影（位置表、FiLM 最后一层、query 投影）
零初始化，初始化时精确退化为原 adapter。
改动：`use_position/use_film/use_query` 写入 checkpoint 配置，旧 CVA checkpoint
默认三项全开，保持兼容。

### 1.1 5-trial 组件拆解（k=3，25 episodes）

| 变体 | 位置 | FiLM | query | 新增参数 | C1 | C2 | C3 | C4 | C5 | 合计 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `lowrank_low`（基座 adapter） | - | - | - | 0 | 5 | 4 | 4 | 2 | 4 | 19/25 |
| `cva_pe_low` | ✓ | - | - | 18,816 | 5 | 4 | 4 | 2 | 4 | 19/25 |
| `cva_film_low` | - | ✓ | - | 296,704 | 5 | 4 | 2 | 2 | 4 | 17/25 |
| `cva_query_low` | - | - | ✓ | 148,608 | 5 | 5 | 3 | 2 | 3 | 18/25 |
| `cva_all_low` | ✓ | ✓ | ✓ | 463,360 | 5 | 5 | 3 | 2 | 5 | **20/25** |

动作模块统一为 `lowrank_low` 的配置（冻结动作头 + rank-32 hidden/output 适配器，
lr=2e-5）；adapter/interface lr=1e-4。

### 1.2 `cva_all_low` 的 10-trial 复验

| 方法 | C1 | C2 | C3 | C4 | C5 | 合计 | 成功率 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 旧配方 `control_orig` | 10/10 | 9/10 | 8/10 | 6/10 | 3/10 | 36/50 | 72% |
| `lowrank_low` | 10/10 | 8/10 | 9/10 | 6/10 | 7/10 | **40/50** | **80%** |
| `cva_all_low` | 10/10 | 8/10 | 6/10 | 6/10 | 9/10 | 39/50 | 78% |

- 5-trial 的 20/25 正式复验后为 39/50，**没有保持 80% 以上**；C3 与 5-trial 持平
  （3/5 = 6/10，60%），C5 从 5/5 回落到 9/10（90%）；总分的 1 个 episode 回落正
  对应 C5 的这 1 个失败。合计低于 `lowrank_low` 1 个 episode。
- 这说明 CVA 的主要作用是**把长程/OOV 的 C5 推高**（7/10→9/10），代价是相对位置
  C3 下降（9/10→6/10）；它与 `stable_residual` 的任务画像相似，但没有超过后者，
  且多出 0.46M adapter 参数。**本轮仍不把 CVA 作为默认架构。**
- 5-trial 的 20/25 是典型的 25-episode 乐观偏差：仅 1 个 episode 的差异，复验后
  方向反转。这也是主报告坚持用 10-trial 复验的原因。

## 2. 低秩动作适配器 rank / lr 敏感性

### 2.1 结果（k=3，5-trial，25 episodes）

| 变体 | rank | 动作适配器参数 | C1 | C2 | C3 | C4 | C5 | 合计 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `lowrank_r16` | 16 | 52,113 | 5 | 4 | 1 | 1 | 4 | 15/25 |
| `lowrank_low` | 32 | 103,089 | 5 | 4 | 4 | 2 | 4 | **19/25** |
| `lowrank_r64` | 64 | 205,041 | 5 | 5 | 3 | 0 | 3 | 16/25 |
| `lowrank_lr1e5` | 32 | 103,089 | 5 | 5 | 4 | 2 | 3 | 19/25 |
| `lowrank_lr5e5` | 32 | 103,089 | 5 | 5 | 3 | 2 | 4 | 19/25 |
| `lowrank_high` | 32 | 103,089 | 5 | 5 | 3 | 2 | 3 | 18/25 |

所有变体 adapter lr=1e-4、interface lr=1e-4、冻结动作头、10 epochs；只有动作适配器
的 rank 或 lr 改变（`lowrank_high` 的 lr=1e-4，其余 lr=2e-5，除非名字注明）。

### 2.2 观察

- **rank=32 是甜点**：rank 16 的 C3/C4 明显欠拟合（C3 1/5、C4 1/5），rank 64
  的 C4 掉到 0/5，且 C5 也从 4 降到 3；只有 rank 32 同时保持 C3=4/5、C4=2/5。
- **lr 在 1e-5–5e-5 很稳**：三个学习率总分均为 19/25；lr=1e-4 为 18/25。
  这说明 2e-5 不是脆弱的最优点，而是一个较宽的平台；也说明动作适配器的容量
  比学习率更关键。
- 这些结论仍来自 5-trial；rank 16/64 与 lr=1e-4 未做 10-trial 复验。默认保留
  rank=32、lr=2e-5。

## 3. 动作适配器内部：hidden / output 与 adapter LR

### 3.1 结果（k=3，5-trial，25 episodes）

| 变体 | hidden 残差 | output 残差 | adapter lr | 动作适配器参数 | C1 | C2 | C3 | C4 | C5 | 合计 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `lowrank_hidden_only` | ✓ | - | 1e-4 | 66,593 | 5 | 5 | 1 | 2 | 5 | 18/25 |
| `lowrank_output_only` | - | ✓ | 1e-4 | 36,497 | 5 | 5 | 3 | 1 | 5 | 19/25 |
| `lowrank_low` | ✓ | ✓ | 1e-4 | 103,089 | 5 | 4 | 4 | 2 | 4 | 19/25 |
| `lowrank_adapter_low` | ✓ | ✓ | 2e-5 | 103,089 | 5 | 4 | 4 | 2 | 1 | 16/25 |

### 3.2 观察

- **hidden 残差主要保 C5、损伤 C3**：hidden-only 的 C3 只有 1/5，但 C5 为 5/5；
  这可能是因为它直接改动经 frozen `action_output` 传播的表征，改变了预训练动作
  先验但保留了当前帧动作映射。
- **output 残差是 C3 的关键**：output-only 的 C3 为 3/5；hidden+output 的 C3 为
  4/5。两者总分同为 19/25，但任务画像不同。
- **output-only 用 36k 参数就达到与 103k 全量适配器相同的 5-trial 总分**，且
  C5 5/5 优于全量的 4/5；但 10-trial 复验为 39/50（C1 10、C2 9、C3 6、C4 5、
  C5 9），低于 hidden+output 的 40/50（C3 9/10、C4 6/10、C5 7/10）。它更轻、
  更偏 C5，但不足以替换默认的 hidden+output。
- **adapter 学习率不能被动作适配器替代**：把 adapter lr 从 1e-4 降到 2e-5 后，
  总分 19→16，C5 从 4/5 掉到 1/5（C3 不变）。这直接支持主报告“adapter 是主要
  迁移模块”的职责划分；也呼应主报告 `adapter_high_full` 单独提高 adapter lr
  没有收益——必须同时把动作模块约束为低秩稳定增益，adapter 的预算才转化为收益。

## 4. 数据预算：k=1 / k=3 / k=5

5-trial 筛查（每任务 5 trials，共 25 episodes）；k=1/3/5 是同一批 5 条示范的前缀，
评测初始状态一致。旧配方与 `lowrank_low` 均用同样的 k、10 epochs、batch 8、seed 8。

| k | 方法 | C1 | C2 | C3 | C4 | C5 | 合计 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | 旧配方 `control_orig` | 5 | 5 | 3 | 3 | 1 | 17/25 |
| 1 | `lowrank_low` | 5 | 4 | 2 | 4 | 3 | 18/25 |
| 3 | 旧配方 `control_orig` | 5 | 5 | 4 | 2 | 2 | 18/25 |
| 3 | `lowrank_low` | 5 | 4 | 4 | 2 | 4 | 19/25 |
| 5 | 旧配方 `control_orig` | 5 | 4 | 5 | 2 | 4 | 20/25 |
| 5 | `lowrank_low` | 5 | 5 | 5 | 5 | 5 | **25/25** |

- k=1：低秩方案 +1，主要来自 C4（3→4）和 C5（1→3），代价是 C2/C3 各 -1；
  只有 1 条示范时 C3 仍很弱。
- k=3：低秩方案 +1（5-trial）；10-trial 为 40/50 vs 36/50（见主报告）。
- k=5：低秩方案 **25/25（100%）**，旧配方 20/25；C2/C4/C5 分别 +1/+3/+1。
  这是本轮最强的结果，说明低秩动作适配器在示范数增加时能真正消除旧配方的
  C4/C5 失败；25/25 的 5-trial 经 10-trial 复验为 46/50（第 4.1 节）。
- 注意 k=5 的 5 条示范与 k=3 的前 3 条完全重合，k 之间不是独立任务；这是数据预算
  消融，不是新任务泛化。

### 4.1 k=5 的 10-trial 复验

| 方法 | C1 | C2 | C3 | C4 | C5 | 合计 | 成功率 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 旧配方 `control_orig` | 10/10 | 6/10 | 10/10 | 5/10 | 7/10 | 38/50 | 76% |
| **`lowrank_low`** | 10/10 | 8/10 | 9/10 | 9/10 | 10/10 | **46/50** | **92%** |

- 配对结果：共同成功 37，仅旧配方成功 1（C3），仅低秩成功 9（C2 +2、C4 +4、
  C5 +3）；C3 的净变化 −1 即来自旧配方-only 的那 1 个 episode。McNemar 精确检验
  **`p≈0.022`**，是在 50 episodes 下本轮唯一达到常规 0.05 阈值的整体差异。
- 与 k=3 的 10-trial（40/50 vs 36/50，`p≈0.29`）相比，k=5 时低秩动作适配器把
  C4 从 5/10 提到 9/10、C5 从 7/10 提到 10/10，C2 也从 6/10 提到 8/10；只有
  C3 略降 1 个 episode。**示范数增加后，低秩动作适配器真正消除了旧配方在
  C4/C5 上的主要失败。**
- 与前 5 个 episode（即 5-trial 的 25 episodes）完全重合，因此 10-trial 不是
  独立新样本；5-trial 的 25/25 在扩展后变为 46/50（92%），说明 100% 有乐观偏差，
  但 92% vs 76% 的提升仍然成立。5-trial 前 5 个 episode 全部成功，扩展后 4 个失败
  全部出现在后 5 个 episode。

## 5. 零样本补测：不同动作模块

40 任务 ×3 示范，5 epochs，batch 64，seed 8；5 个复杂任务 ×2 trials（10 episodes）。

| 方法 | 动作模块 | 零样本 |
|---|---|---:|
| `control_orig` | 完整动作头微调 | 0/10 |
| `stable_residual` | 冻结动作 MLP + 旁路残差 | 0/10 |
| `lowrank_low` | 冻结动作 MLP + 低秩适配器 | 0/10 |

- 三个动作模块变体均为 0/10；加上主报告里此前的 TCA / 多视角 / 时序 / flow / VQ
  也均为 0，零样本瓶颈不是某一个动作模块结构。
- 这仍只是 5 个任务、每任务 2 trials；不能把 0/10 外推为“零样本不可能”，但它
  说明当前 40 任务 ×3 示范规模下，本轮动作模块改动没有带来零样本突破。

## 6. 更新后的结论与仍未测

1. **默认仍是 `lowrank_low`**：seed 8 的 k=3 10-trial 40/50，k=5 10-trial
   **46/50（92%）vs 旧配方 38/50（76%）**，配对 `p≈0.022`；CVA 全组件 5-trial
   20/25 未通过 10-trial 复验（39/50）。
2. **职责划分得到更强归因**：adapter lr 2e-5 → 1e-4 在低秩动作模块下把总分从
   16/25 提到 19/25（C5 1→4）；动作侧仅需 103k 低秩分支，且 output-only 用 36k
   就达到同样 5-trial 总分。adapter 是主要迁移预算、动作模块是稳定增益。
3. **低秩超参安全区间**：rank=32 明显优于 16/64；lr 1e-5–5e-5 都能到 19/25。
4. **数据预算**：低秩方案在 k=1/3/5 均不弱于旧配方；k=5 的 10-trial 达到
   46/50（92%）vs 38/50（76%），配对 `p≈0.022`，是本轮最强的正向结果。
5. **零样本仍未解决**：三个动作模块变体都是 0/10；需要更大规模动作原生预训练、
   多任务/多场景数据或解冻视觉主干，而不是继续调动作适配器。
6. **仍未测**：CVA 在其他 adapter lr / 其他动作模块下的复验；多视角 + 低秩动作
   适配器组合；长时序；更多复杂任务族与训练 seed；新任务上的零样本数据规模扫描。
   当前 5 任务、单 seed、5-trial 主筛查的方向性结论仍不能替代更大规模验证。

## 7. 复现

```bash
# CVA 组件拆解 + low-rank rank/lr 敏感性（5-trial）
.venv/bin/python experiments/qwen35_fusion/arch/run_adapter_centric.py \
  --variants cva_pe_low cva_film_low cva_query_low cva_all_low \
             lowrank_r16 lowrank_r64 lowrank_lr5e5 lowrank_lr1e5 \
  --k 3 --epochs 10 --trials 5 --max-steps 500

# CVA 全组件 10-trial 复验
.venv/bin/python experiments/qwen35_fusion/arch/run_arch_eval.py \
  --checkpoint-template 'checkpoints/arch_complex/adapter_centric/cva_all_low_k3/{short}/fusion_ac.pt' \
  --name ac_cva_all_low_k3_t10 --trials 10 --max-steps 500

# 动作适配器 hidden/output + adapter lr 归因
.venv/bin/python experiments/qwen35_fusion/arch/run_adapter_centric.py \
  --variants lowrank_hidden_only lowrank_output_only lowrank_adapter_low \
  --k 3 --epochs 10 --trials 5 --max-steps 500

# k=1 / k=5 数据预算（k=3 复用主报告）
.venv/bin/python experiments/qwen35_fusion/arch/run_adapter_centric.py \
  --variants control_orig lowrank_low --k 1 --epochs 10 --trials 5 --max-steps 500
.venv/bin/python experiments/qwen35_fusion/arch/run_adapter_centric.py \
  --variants control_orig lowrank_low --k 5 --epochs 10 --trials 5 --max-steps 500

# 零样本补测
.venv/bin/python experiments/qwen35_fusion/arch/run_adapter_centric_zeroshot.py \
  --variants control_orig stable_residual --epochs 5 --batch-size 64 --trials 2

# 汇总
.venv/bin/python experiments/qwen35_fusion/arch/summarize_adapter_centric.py
```

- 机器可读汇总：[results/adapter_centric_summary.json](results/adapter_centric_summary.json)
  （包含 `cva_components_5_trial`、`lowrank_sweep_5_trial`、
  `action_components_5_trial`、`budget_k_5_trial`、`zero_shot` 等分节）。
- 实现：新增可开关的 CVA 组件与动作适配器 hidden/output 组件；各路径最终输出投影
  保持零初始化，初始时精确退化（见第 1 节）；`arch/tests/test_adapter_centric.py`
  目前 16 项，全套 **122 passed**。
