# 少样本泛化消融：k=1 / 3 / 5 下哪些因素真正有效

日期：2026-12-31。基线提交：`95fb3f2`（本报告与消融代码在后续提交中）。

这份报告回答两个问题：

1. **只给 1 / 3 / 5 条示范，哪些模块、条件表示/初始化、训练预算和正则真正提高
   未见 LIBERO-90 任务上的闭环成功率？**
2. **能不能用很少的示范就达到较高成功率？需要什么配置？**

## 结论摘要

实验是 5 个未见 LIBERO-90 任务、单训练 seed（8）、每配置每任务 5 trials（共 25
episodes）的筛查，外加对头部配置的 10 trials/task（50 episodes）复验：

1. **3 条示范已经达到上限**：`interface_adapter`（条件接口 + 视觉 adapter）在
   k=3 为 **25/25（100%）**，10-trial 复验为 **50/50（100%）**；k=5 筛查 25/25，
   10-trial 复验为 **48/50（96%）**（KS2 9/10、LR6 9/10）。只训 `adapter` 为
   24/25（96%）；`interface_adapter_action` 与 `interface_heads` 为 24–25/25。
2. **1 条示范可以做到很高，但还不是 100%**：最佳配置 **22/25（88%）** 有两条路线：
   - Qwen 条件 + `interface_adapter_action` + 10 epochs + `interface_lr=1e-4`
     （KS10/KS2/KS3/KS5 均 5/5，LR6 2/5）；
   - **最近邻训练任务原型初始化 + 只训 `adapter` + 10 epochs**
     （KS10 4/5、KS2/KS3/KS5 5/5、LR6 3/5）。
   前者 10-trial 复验为 **43/50（86%）**（KS10/KS2/KS3 10/10、KS5 9/10、
   LR6 4/10）；后者为 **45/50（90%）**（KS10 9/10、KS2/KS3/KS5 10/10、
   LR6 6/10）。**后者是本轮 k=1 的最高复验成绩。**
3. **k=1 最大的杠杆是适配预算（epochs / interface_lr）**：3 epochs、默认 lr 下
   `adapter` 只有 6/25（24%）；10-trial 下，均值原型 + adapter 从 3 epochs 的
   32%（旧基线）升到 10 epochs 的 78%。10 epochs 时，Qwen 条件 + adapter-only 为
   41/50（82%），Qwen 条件 + interface_adapter_action + `interface_lr=1e-4` 为
   43/50（86%），最近邻原型 + adapter-only 为 **45/50（90%）**。固定 3 epochs 时
   把条件接口加入训练可升到 60–68%，说明接口训练加速了收敛；但预算放大后，
   简单 adapter 也能追平大部分收益。
4. **k≥3 时视觉 adapter 不可或缺，条件接口训练是锦上添花**：没有 adapter 的模式
   （`interface`、`interface_action`、`action`）在 k=5 只有 48–76%；而
   `interface_adapter` 为 100%。再训练 action head、future 分支、task_projection
   没有增益：k=5 的 `interface_adapter_action`/`interface_heads` 均为 92%，
   低于 `interface_adapter` 的 100%。
5. **条件初始化本身就能带来增益**：同样 adapter-only + 10 epochs，10-trial 下
   均值原型 39/50（78%）→ Qwen 条件 41/50（82%）→ 最近邻原型 45/50（90%）。
   用 Qwen 语义把未见任务路由到最近的训练任务 embedding，尤其救回了 LR6
   （6/10 vs 均值原型 0/10、Qwen 条件 1/10）；而 3-epoch 的均值原型 + adapter
   只有 32%（旧 pipeline，10 trials）。
6. **回放正则（40 训练任务 × 1 demo）没有帮助**：k=1、iaa、3 epochs 下从 68%
   降到 64%，而且训练/评测时间从 258s 增至 646s；未采用。
7. 结论的适用边界见文末：只有 5 个偏简单的未见任务、1 个训练 seed；绝对值不能
   外推到 LIBERO-90 全部 90 个任务。

## 1. 实验设计

### 1.1 任务与数据

5 个未见任务（与 [LIBERO90_EVAL.md](LIBERO90_EVAL.md) 一致）：

| 简称 | LIBERO-90 任务 |
| --- | --- |
| KS10 | `KITCHEN_SCENE10_close_the_top_drawer_of_the_cabinet` |
| KS2 | `KITCHEN_SCENE2_open_the_top_drawer_of_the_cabinet` |
| KS3 | `KITCHEN_SCENE3_turn_on_the_stove` |
| KS5 | `KITCHEN_SCENE5_close_the_top_drawer_of_the_cabinet` |
| LR6 | `LIVING_ROOM_SCENE6_put_the_chocolate_pudding_to_the_right_of_the_plate` |

每条示范是已渲染的 224×224 腕部相机 JPEG-HDF5。每个 k∈{1,3,5} 的视图取前 k 条
示范（同一批 5 条示范的前缀），由
[build_fewshot_views.py](build_fewshot_views.py) 生成软链接视图。回放套件由 40 个
训练任务各取第 1 条示范组成（共 40 任务、7,162 帧）。

### 1.2 基座与条件

- Roll-JEPA 基座：`checkpoints/llm_qwen35_fusion/roll_jepa_epoch_45.pt`（40 任务，
  epoch 45），ResNet-18 backbone 在所有模式下冻结。
- 条件接口：`checkpoints/llm_qwen35_fusion/fusion_interface.pt`（MLP，193,824 参数），
  由 Qwen3.5-2B 在 40 个训练任务上的结构化标签蒸馏而来。
- 条件的标签：LIBERO-90 v2 标签（`runs/libero90_qwen_labels_v2.json`）；训练/评测
  都不再运行 Qwen 推理，Qwen 不在优化图里。
- `task_projection` 参数（147,840）在 `interface_heads` 模式中解冻，其余模式冻结。

### 1.3 训练与评测协议

- 默认训练：3 epochs，batch 8，AdamW lr 2e-5（`interface_lr` 未指定时与 lr 相同），
  seed 8，loss 为当前动作 + 下一动作 + future-feature 三项（与原仓库一致）。
- 模块消融时：用 `--trainable` 选择唯一可训练组；`adapter`/`action`/
  `adapter_action` 会冻结条件接口，`interface*` 前缀的模式会同时训练条件接口。
- 评测：`eval_libero90_fusion.py` 闭环 LIBERO-90，OSMesa 渲染，`execution_horizon=9`，
  `max_steps=500`，eval seed 8，每个任务用同一组初始状态（episode 0..T-1）。
- **筛查**：每任务 5 trials（每配置 25 episodes）；**复验**：头部配置每任务
  10 trials（50 episodes）。5-trial 的前 5 个 episode 与 10-trial 的前 5 个一致。
- 指标：总成功数 / 总 trials。由于任务数只有 5 个，25 episodes 的结果噪声很大
  （22/25 的 Wilson 95% CI 约 70–96%）；所以结论主要看相对排序，并尽量用
  10-trial 复验头部配置。

### 1.4 参数规模

| 模块 | 参数量 |
| --- | ---: |
| 条件接口 `StructuredConditionEncoder` | 193,824 |
| 视觉 adapter `online_encoder.adapter` | 5,522,560 |
| 动作头 `action_mlp/action_output*` | 3,016,318 |
| future-feature 分支 | 3,299,072 |
| `task_projection` | 147,840 |
| ResNet-18 backbone（始终冻结） | 11,186,132 |

因此 `interface_adapter` 共 5.72M 可训练参数，`interface_heads` 为 12.18M，
`interface_adapter_action` 为 8.73M。

### 1.5 历史对照：旧 pipeline 的均值原型 + adapter-only k-scan

在引入 Qwen 条件之前，同一批 5 个未见任务上已有“第 41 行 task embedding = 40 行
均值、只训 adapter”的 k-scan（10 trials/task，见
[RESULT_ADAPTER.md](../unseen_fewshot/RESULT_ADAPTER.md)）：

| k | KS10 | KS2 | KS3 | KS5 | LR6 | 合计 /50 | 成功率 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 0 | 10 | 6 | 0 | 16 | 32% |
| 3 | 10 | 9 | 10 | 10 | 6 | 45 | 90% |
| 5 | 10 | 10 | 10 | 10 | 10 | 50 | 100% |
| 10 | 10 | 10 | 10 | 10 | 9 | 49 | 98% |

旧结果说明：即使没有 Qwen 条件，视觉 adapter 在 k=3 已能到 90%，k=5 到 100%；
因此本报告的重点是 **k=1 与 k=3 上能否更快、更稳**，以及各模块的真实贡献。

## 2. k=5 模块消融

所有 8 个模式：k=5、3 epochs、batch 8、lr 2e-5、5 trials/task、`max_steps=500`。

| 模式（`--trainable`） | 可训练模块 | 参数量 | KS10 | KS2 | KS3 | KS5 | LR6 | 合计 /25 | 成功率 |
| --- | --- | ---:|---:|---:|---:|---:|---:|---:|---:|
| `interface_adapter` | 接口 + adapter | 5.72M | 5 | 5 | 5 | 5 | 5 | **25** | **100%** |
| `adapter` | 仅 adapter（接口冻结） | 5.52M | 5 | 5 | 5 | 5 | 4 | 24 | 96% |
| `interface_adapter_action` | 接口 + adapter + 动作头 | 8.73M | 5 | 4 | 5 | 5 | 4 | 23 | 92% |
| `interface_heads` | 接口 + adapter + 动作头 + future + projection | 12.18M | 5 | 4 | 5 | 5 | 4 | 23 | 92% |
| `adapter_action` | adapter + 动作头（接口冻结） | 8.54M | 5 | 3 | 5 | 5 | 3 | 21 | 84% |
| `interface_action` | 接口 + 动作头（adapter 冻结） | 3.21M | 4 | 4 | 5 | 4 | 2 | 19 | 76% |
| `action` | 仅动作头（接口冻结） | 3.02M | 2 | 2 | 5 | 5 | 1 | 15 | 60% |
| `interface` | 仅接口（adapter 冻结） | 0.19M | 0 | 3 | 5 | 0 | 4 | 12 | 48% |

**观察**：

- 只训 adapter（接口冻结）就有 96%；加上条件接口训练到 100%。接口单独训练只有
  48%，说明 **adapter 是主导**，接口训练负责补足 `LR6` 等需要任务语义的样本。
- 去掉 adapter 的模式最好也只有 76%（`interface_action`），再次确认 adapter 的
  必要性。
- 在已经训练接口 + adapter 的基础上，再训练动作头（92%）、future/projection
  （92%），或 adapter + 动作头而不训练接口（84%），都没有收益；反而略低于只训练
  接口 + adapter 的 100%。在 5 条示范、单 seed、25 episodes 下 92% vs 100% 只是
  1–2 个 episode 的差距，但至少没有出现“多训模块更好”的证据。
- 10-trial 复验：`interface_adapter` 为 48/50（96%），两个失败分别在 KS2 和
  LR6；其余三任务 10/10。

## 3. k=3 模块消融

k=3、3 epochs、batch 8、lr 2e-5、5 trials/task。

| 模式 | KS10 | KS2 | KS3 | KS5 | LR6 | 合计 /25 | 成功率 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `interface_adapter` | 5 | 5 | 5 | 5 | 5 | **25** | **100%** |
| `interface_heads` | 5 | 5 | 5 | 5 | 5 | **25** | **100%** |
| `adapter` | 5 | 5 | 5 | 5 | 4 | 24 | 96% |
| `interface_adapter_action` | 5 | 4 | 5 | 5 | 5 | 24 | 96% |
| `interface` | 0 | 0 | 5 | 4 | 1 | 10 | 40% |

**观察**：

- k=3 时 `interface_adapter` 与 `interface_heads` 都到 100%；只训 adapter 为
  24/25（LR6 4/5）。比旧 pipeline 的均值原型 + adapter（45/50 = 90%）更好，说明
  **Qwen 语义条件 + 条件接口训练在 3 条示范时已经能带来净收益**。
- 10-trial 复验：`interface_adapter` 为 **50/50（100%）**，5 个任务全部 10/10。
- 仅训接口（adapter 冻结）只有 40%，adapter 仍是必要条件。
- 加上 action head 的 `interface_adapter_action` 为 24/25（KS2 4/5），没有超过
  `interface_adapter`；更多模块同样没有收益。

## 4. k=1：模块 × 训练预算 × 学习率

k=1 是“少样本”最有价值也最困难的情形。以下全部为 5 trials/task、max_steps=500。

### 4.1 固定 3 epochs 的模块选择

| 模式 | epochs | interface_lr | KS10 | KS2 | KS3 | KS5 | LR6 | 合计 /25 | 成功率 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `adapter` | 3 | — | 1 | 0 | 5 | 0 | 0 | 6 | 24% |
| `interface_adapter` | 3 | — | 1 | 4 | 5 | 4 | 1 | 15 | 60% |
| `interface_adapter_action` | 3 | — | 2 | 5 | 5 | 4 | 1 | 17 | 68% |
| `interface_heads` | 3 | — | 2 | 5 | 5 | 5 | 0 | 17 | 68% |

固定 3 epochs 时，训练条件接口（`interface*`）把成功率从 24% 提高到 60–68%：
在只给 1 条示范、优化步数只有 20 余步的情况下，任务接口能更快把未见条件映射到
一个可执行的任务向量。注意这一比较混入了“不同模块的优化步数/收敛速度”，下面
用训练预算实验拆开。

### 4.2 训练预算与 interface_lr

| 配置 | epochs | interface_lr | KS10 | KS2 | KS3 | KS5 | LR6 | 合计 /25 | 成功率 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `interface_adapter_action` | 10 | — | 5 | 5 | 5 | 5 | 1 | 21 | 84% |
| `interface_adapter` | 10 | — | 5 | 5 | 5 | 5 | 1 | 21 | 84% |
| `interface_heads` | 10 | — | 5 | 5 | 5 | 5 | 1 | 21 | 84% |
| `interface_adapter_action` | 10 | 1e-4 | 5 | 5 | 5 | 5 | 2 | **22** | **88%** |
| `interface_adapter_action` | 3 | 1e-4 | 2 | 5 | 5 | 5 | 2 | 19 | 76% |
| `interface_adapter_action` | 3 | 2e-4 | 1 | 5 | 5 | 4 | 3 | 18 | 72% |
| `interface_adapter` | 3 | 1e-4 | 1 | 4 | 5 | 4 | 1 | 15 | 60% |
| `interface_adapter_action` | 20 | — | 5 | 4 | 5 | 5 | 1 | 20 | 80% |

**观察**：

- 从 3 epochs 到 10 epochs，三种含 `interface*` 的模式都从 60–68% 提升到 84%；
  再配合 `interface_lr=1e-4` 达到 88%。`interface_lr=2e-4` 虽然把 LR6 提升到 3/5，
  但 KS10/KS5 变差，整体 72%，说明接口学习率并非越大越好。
- 继续加到 20 epochs 没有进一步提升（20/25，80%），所以 k=1 的甜点大致在
  10 epochs 或 3 epochs + 较高 interface lr。
- 只训练 adapter 时，10 epochs + Qwen 条件达到 41/50（82%），均值原型 39/50
  （78%），最近邻原型 45/50（90%）（10-trial 复验，见下节与第 6 节）；因此
  **k=1 的短板很大程度上是适配步数/收敛速度**，而条件初始化进一步决定 LR6 等
  难任务的上限。
- 由于 25 episodes 的置信区间很宽（84% 对应约 66–94%），3–4 个点的差异不能
  视为稳定排序；10-trial 复验结果见第 7 节。

### 4.3 条件初始化：Qwen 条件 vs 均值/最近邻原型（10 epochs，adapter-only）

为了单独观察“未见任务 embedding 的初始化”，用
[make_prototype_interface.py](make_prototype_interface.py) 把接口最后一层线性层
置零（weight=0、bias=原型向量），使条件编码器恒等输出一个原型向量；配合
`--trainable adapter`（接口冻结）使用。这样三个配置的唯一区别就是条件向量。

| 条件初始化 | epochs | KS10 | KS2 | KS3 | KS5 | LR6 | 合计 /25 | 成功率 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen 接口输出（未再训练） | 10 | 5 | 5 | 5 | 5 | 0 | 20 | 80% |
| 40 行均值原型 | 10 | 4 | 5 | 5 | 5 | 0 | 19 | 76% |
| 最近邻原型（Qwen 语义路由） | 10 | 4 | 5 | 5 | 5 | 3 | **22** | **88%** |

原型路由（每步字段 IDF 加权 Jaccard 匹配）：

| 未见任务 | 最近训练任务 | 相似度 |
| --- | --- | ---: |
| KS10 | [31] `KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet_and_close_it` | 0.751 |
| KS2 | [1] `open_the_top_drawer_and_put_the_bowl_inside` | 1.000 |
| KS3 | [9] `turn_on_the_stove` | 1.000 |
| KS5 | [31] `KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet_and_close_it` | 0.751 |
| LR6 | [38] `LIVING_ROOM_SCENE6_put_the_white_mug_on_the_plate_and_put_the_chocolate_pudding_to_the_right_of_the_plate` | 1.000 |

**观察**：

- 同样 adapter-only + 10 epochs，10-trial 下最近邻原型 45/50（90%）高于
  均值原型 39/50（78%）和 Qwen 条件 41/50（82%），尤其 LR6 从 0/10、1/10
  变成 6/10：LR6 与训练任务 38 的第二步完全相同，最近邻原型把正确的相对位置
  先验带给了动作策略。
- Qwen 条件接口的零样本输出（不再训练接口）在 10 epochs 下为 20/25（80%）；
  它并不比最近邻原型好。要让 Qwen 条件发挥作用，需要训练接口（第 4.2 节）或
  用其语义做原型检索（本节）。这与“语义记忆/原型读出头”（P0-C）方向一致。
- 最近邻映射完全由 Qwen 标签 + 训练标签按字段相似度计算，没有使用任何评测
  反馈调参。

### 4.4 回放正则

在 k=1 的 iaa 配置上加入 40 个训练任务 × 1 demo 的回放（batch 16，3 epochs，
回放帧占每批约 99%）；作为对照，不回放的 iaa 3 epochs 为 17/25。

| 配置 | KS10 | KS2 | KS3 | KS5 | LR6 | 合计 /25 | 成功率 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `k1_iaa_replay`（回放 40 任务） | 3 | 4 | 5 | 4 | 0 | 16 | 64% |
| `k1_interface_adapter_action`（无回放） | 2 | 5 | 5 | 4 | 1 | 17 | 68% |

回放没有提升，反而略降（1 个 episode 的差别），并且评测耗时从 258s 增至 646s。
可能原因是回放任务主导了更新，未见任务只占极小比例；本实现下不推荐把回放作为
k=1 的增益项，至少需要先调回放比例/采样权重。

## 5. 条件 embedding 漂移诊断

对同一未见条件，比较微调后条件接口输出与基座接口输出的余弦和 L2 偏移
（原始特征范数约 11–17，均值 13.1）：

| 配置 | cos 到基座（5 任务均值） | L2 偏移 |
| --- | ---: | ---: |
| `k1_adapter`（接口冻结） | 1.0000 | 0.00 |
| `k1_interface_adapter`（3 epochs） | 0.9882 | 2.11 |
| `k1_interface_heads`（3 epochs） | 0.9927 | 1.62 |
| `k1_interface_adapter_action`（3 epochs） | 0.9921 | 1.69 |
| `k3_adapter` | 1.0000 | 0.00 |
| `k3_interface_adapter` | 0.9679 | 3.35 |
| `k5_interface_adapter` | 0.9576 | 3.82 |

即使 k=1 只有 20 余步，接口仍把任务向量移动了约 12–16% 的范数；示范越多，
移动越大。这与“条件接口不是纯静态语义查表，而是会被动作损失重新塑造”一致。

## 6. 最终 10-trial 复验

配置在 `runs/fewshot_ablation/eval10/` 中，每任务 10 trials（50 episodes），
seed 8，max_steps 500。

| 配置 | k | KS10 | KS2 | KS3 | KS5 | LR6 | 合计 /50 | 成功率 | Wilson 95% CI |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `k1_adapter_nearest_e10`（最近邻原型，adapter，10 ep） | 1 | 9 | 10 | 10 | 10 | 6 | **45** | **90%** | 78.6–95.7% |
| `k1_iaa_e10_ilr1e-4`（Qwen，iaa，10 ep，ilr 1e-4） | 1 | 10 | 10 | 10 | 9 | 4 | 43 | 86% | 73.8–93.0% |
| `k1_adapter_mean_e10`（均值原型，adapter，10 ep） | 1 | 9 | 10 | 10 | 10 | 0 | 39 | 78% | 64.8–87.2% |
| `k1_adapter_e10`（Qwen 条件，adapter-only，10 ep） | 1 | 10 | 10 | 10 | 10 | 1 | 41 | 82% | 69.2–90.2% |
| `k3_interface_adapter` | 3 | 10 | 10 | 10 | 10 | 10 | **50** | **100%** | 92.9–100% |
| `k5_interface_adapter` | 5 | 10 | 9 | 10 | 10 | 9 | **48** | **96%** | 86.5–98.9% |

与旧均值原型 + adapter-only 基线（10 trials）对比：k=1 32%、k=3 90%、k=5 100%。
**结论**：

- **k=1**：3-epoch 均值原型基线 16/50（32%）→ 10-epoch 均值原型 39/50（78%）
  → Qwen 条件 + adapter-only 41/50（82%）→ Qwen 接口 + 动作头 + 10 epochs
  43/50（86%）→ 10-epoch 最近邻原型 45/50（90%）。训练预算（3→10 epochs）贡献
  约 +46 个点；在 10 epochs 下，条件表示/初始化把均值原型的 78% 进一步提升到
  82%（Qwen 条件）→ 86%（Qwen 接口 + 动作头）→ 90%（最近邻原型），相对均值
  原型最多 +12 个点。所有新配方都远高于旧基线。
- **k=3**：旧 45/50（90%）→ 新 50/50（100%），Qwen 条件 + 接口训练补上了
  旧基线缺的最后 2 个 LR6 episode。
- **k=5**：旧 50/50（100%） vs 新 48/50（96%），差异只有 2 个 episode，属于
  25→50 episodes 采样波动；k=5 已经饱和，改进空间很小。

## 7. 哪些因素帮助最大？

按本实验的证据强度排序：

1. **足够但不过量的适配步数（k=1 第一因素）**：10-trial 下，均值原型 +
   adapter-only 从 3 epochs 的 16/50（旧基线 32%）提到 10 epochs 的 39/50（78%），
   是最大的单项提升；Qwen 条件 adapter-only 10 epochs 为 41/50（82%），接口 +
   动作头 + 10 epochs 为 43/50（86%）。训练太短是 k=1 失败的主要原因。
2. **视觉 adapter**：k≥3 时去掉 adapter 会从 100% 掉到 40–76%（k=3/5）；k=1
   只训 adapter（Qwen 条件）在 10 epochs 为 41/50（82%）。它是“能不能执行”的必要条件。
3. **条件接口可训练 / 条件初始化**：固定 3 epochs 时，接口训练把 24% 提到
   60–68%；10 epochs 下，Qwen 条件 adapter-only 41/50（82%）、Qwen 接口 +
   动作头 43/50（86%）。初始化方面，10 trials 下最近邻原型 45/50（90%）>
   Qwen 接口 + 动作头 43/50（86%）> Qwen 条件 adapter-only 41/50（82%）>
   均值原型 39/50（78%），且 3-epoch 均值原型只有 32%。最近邻原型主要靠
   LR6 提升（6/10 vs 0–1/10），说明“用 Qwen 语义检索训练任务原型”本身有效。
4. **不要多训模块**：action head、future 分支、task_projection 在 k=3/5 没有
   增益（k=5 92% vs 100%；k=3 96–100% vs 100%），k=1 的 10 epochs 下加不加
   action head 都是 84%。保留 `interface_adapter` 或 `interface_adapter_action` 即可。
5. **回放（此实现）没有帮助**：k=1 64% vs 68%，且更慢；需要改比例/权重后重测。

## 8. 推荐配方

- **k≥3（目标：高成功率）**：`--trainable interface_adapter`，3 epochs、batch 8、
  lr 2e-5，Qwen v2 标签。5 任务筛查 25/25（100%），10-trial 复验见上。
  若更看重训练成本，`adapter` 也有 24/25（96%）。
- **k=1（目标：尽量高）**：
  - **首推（已复验最高）**：先用 Qwen 语义检索最近训练任务原型，再用该 training
    task embedding 作为条件、只训 `adapter` **10 epochs**（筛查 22/25，10-trial
    **45/50 = 90%**，5.52M 参数；LR6 6/10）。适合“新任务与某个训练任务技能相近”
    的情形（本实验 5 个任务均能找到相似原型）。
  - **更通用（不依赖近邻原型）**：`interface_adapter_action`（或
    `interface_heads`）+ **10 epochs** + `interface_lr=1e-4`（筛查 22/25，
    10-trial **43/50 = 86%**）；最简单的是只训 adapter + Qwen 条件 +
    10 epochs（筛查 20/25，10-trial **41/50 = 82%**，但 LR6 只有 1/10）。
  - 不建议：3 epochs + 默认 lr 的 adapter-only（24%）；回放（64%）；`interface_lr≥2e-4`。
- **评测注意**：max_steps 要设为 500；k=1 的成功轨迹有些超过 300 步（本实验中
  观察到 359 步成功），用 300 步会漏计。

10-trial 复验后，k=1 的推荐是“最近邻原型 + adapter 10 epochs”（90%）；若没有
可靠原型路由，则用 Qwen 条件 + `interface_adapter_action` 10 epochs /
`interface_lr=1e-4`（86%）。k=3 用 `interface_adapter`（100%），k=5 也可用
`interface_adapter`（96%）。

## 9. 复现

本报告所有脚本都在本目录，原始运行配置、日志、结果在 git 忽略的
`experiments/qwen35_fusion/runs/fewshot_ablation/` 与
`checkpoints/fewshot_ablation/`。

```bash
# 0) 渲染数据（已有则跳过）
#    40 训练任务 × 3 demos:  datasets/roll-jepa/libero_40_hdf5_224
#    5 未见任务  × 5 demos:  datasets/roll-jepa/libero90_5tasks_rendered/libero_90_hdf5_224

# 1) k=1/3/5 视图、回放套件、合并标签
.venv/bin/python experiments/qwen35_fusion/build_fewshot_views.py \
  --rendered-90 /home/weiqi/datasets/roll-jepa/libero90_5tasks_rendered/libero_90_hdf5_224 \
  --rendered-40 /home/weiqi/datasets/roll-jepa/libero_40_hdf5_224 \
  --labels-40 experiments/qwen35_fusion/runs/condition_labels.json \
  --labels-90 experiments/qwen35_fusion/runs/libero90_qwen_labels_v2.json

# 2) mean / nearest 原型条件编码器
.venv/bin/python experiments/qwen35_fusion/make_prototype_interface.py

# 3) 训练 + 5-trial 评测（矩阵 JSON 与 10-trial spec JSON 为脚本输入；所有 run
#    的完整配置也写入 results/fewshot_ablation_summary.json 的 runs[].config）
.venv/bin/python experiments/qwen35_fusion/run_fewshot_ablation.py <matrix.json>

# 4) 10-trial 复验
.venv/bin/python experiments/qwen35_fusion/eval_fewshot_checkpoints.py <spec.json> \
  --trials 10 --max_steps 500 --seed 8

# 5) 汇总
.venv/bin/python experiments/qwen35_fusion/summarize_fewshot_results.py
```

机器可读汇总：`results/fewshot_ablation_summary.json`（包含每个 run 的完整
配置、逐任务成功数、10-trial 复验、原型映射与 embedding 漂移）。

## 10. 局限与未尝试

1. **只有 5 个未见任务、单训练 seed**：每配置 25 episodes（筛查）或 50
   （复验），Wilson 区间很宽；这些任务在旧 25 任务实验中属于偏简单的一组
   （旧 heads 在 5 任务 k=5 为 94%，在 25 任务只有 85.2%），绝对成功率不能
   外推到 90 个任务或真实机器人。
2. **训练预算比较不完全对称**：旧均值原型 k-scan 是 3 epochs / 10 trials；
   新配置大多是 5 trials 筛查。我们用 10 epochs 的均值/最近邻原型和 Qwen
   adapter-only 做了补充对照，但仍不是所有模块在相同 epoch/lr 网格下的完整
   因子实验。
3. **k=1 仍未解决 LR6**：10-trial 下最佳 LR6 只有 6/10（最近邻原型）或
   4/10（Qwen + 接口），相对位置任务在单示范下不可靠；k=3 才稳定到 10/10。
   `interface`-only 在 k=1 未完成（k=3/5 筛查为 40%/48%）。
4. **只测了一种回放**（40 任务 × 1 demo、batch 16、3 epochs）；没有扫回放比例、
   采样权重或只回放子集，不能据此否定所有 replay 方案。
5. **π1 启发模块只测了已有实现**：additive/field-dropout 在
   [ZERO_SHOT_PI1.md](ZERO_SHOT_PI1.md) 的零样本实验中无可靠收益，本轮没有
   重新做少样本消融；token-level cross-attention、多视角/时序输入、
   flow-matching 动作专家、V/Q 价值重排都尚未实现/未测。见
   [ARCHITECTURE_REVIEW.md](ARCHITECTURE_REVIEW.md)。
6. **OSMesa 软件渲染**、单机并行多个评测进程；不同配置的绝对耗时和个别
   成功步数会受负载影响，但不影响动作结果判定（物理/随机种子固定）。
7. `k5_action` 的 KS5 评测曾因 cuBLAS 并发报错失败，已重跑并写入最终结果；
   所有引用数字以 `results/` 与 `eval10/` 中的 summary 为准。
