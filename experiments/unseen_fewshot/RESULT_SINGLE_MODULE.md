# 单模块消融结果（libero_90，5 个未见任务，k=5，seed 8）

## 设计

在「已冻结的 epoch-44 基座 + 新增第 41 行 embedding（row 40 = 旧 40 行均值）」之上，
**只训练一个模块**，其余全部冻结（旧 40 行 bit-exact，row 40 也不训——每个 run 都校验过
`task_embedding.weight` 与基座完全一致，只改变了下面列出的模块）。训练设置同前：
5 条示范，3 epoch，batch 8，lr 2e-5，seed 8；评估每任务 10 trials（`--fixed_task_id 40`）。

| 组 | 唯一可训练模块 | KS10 | KS2 | KS3 | KS5 | LR6 | **合计 (50)** |
|---|---|---:|---:|---:|---:|---:|---:|
| `only_adapter` | `online_encoder.adapter` | 10 | 10 | 10 | 10 | 10 | **50 (100%)** |
| `only_action` | `action_mlp` + `action_output_norm` + `action_output` | 8 | 9 | 10 | 8 | 0 | **35 (70%)** |
| `only_task_projection` | `task_projection` | 0 | 0 | 6 | 3 | 0 | **9 (18%)** |
| `only_future` | future 分支（future MLP + future_action_projection） | 0 | 0 | 4 | 6 | 0 | **10 (20%)** |

对照（之前 A–E 消融，同样 5 任务、seed 8）：

| 组 | 可训练模块 | 合计 |
|---|---|---:|
| A `embedding` | 仅新 Task Embedding（row 40） | 11 (22%) |
| B | A + action MLP | 37 (74%) |
| C | B + adapter | 46 (92%) |
| D | C + future | 45 (90%) |
| E `heads` | D + task_projection | 47 (94%) |

## 结论：单独训练哪个模块作用最大？

**`online_encoder.adapter`（视觉适配器）单独训练就达到 50/50 = 100%，作用最大**。

- Adapter 单独可训练：5/5 个任务全部 10/10。说明对未见任务来说，基座的动作头 + 新
  embedding 均值已经提供了「可执行」的动作输出，缺的是把新任务的视觉输入映射到基座
  已有特征空间——adapter 正是做这件事，所以它贡献最大且足够。
- 动作头单独训练（35/50 = 70%）：对大部分任务有效，但 LR6（巧克力布丁放盘子右侧）
  仍 0/10——说明在视觉特征没适配的情况下，仅改动作头不足以处理新物体/新目标位置。
- 只训 `task_projection`（18%）或只训 future 分支（20%）几乎没有作用（与 A 的 22%
  同一水平甚至更低）：单靠它们无法把新任务视觉特征映射到基座特征空间。
- 与 A–E 的增量消融一致：A→B（+action）与 B→C（+adapter）都带来大幅提升；但**单独
  加 adapter 就能拿满**，说明在本框架下 adapter 是「更强的那个」——它能同时调和
  新任务特征与已有动作映射；动作头只在 adapter 之后做微调才有意义（B→C→E 已经饱和）。

注意：
- 单模块结果里 `only_adapter` 100% 比完整 `heads` 94% 更高，差异在 5 任务 × 10 trials
  的噪声之外也只有 3 个成功（47 → 50）；并不能说去掉 action MLP 更好，而是说
  adapter 单独就足以达到上限。
- 1 个 seed、5 个任务、每任务 10 trials，且这 5 个任务偏简单。应在 25 任务上复验
  `only_adapter` vs `heads`。

## 与之前结论的关系

- 「Few-shot 适配能力有初步证据」：更强了（adapter 单模块 5 任务 100%）。
- 「是否必须重训视觉 Backbone」：**不需要**——adapter 单独可训练就够，backbone 完全冻结。
- 「只调 Task Embedding 是否够」：不够（22%）；「只调 action head」也不够（70%）；
  **最关键的模块是 vision adapter**。
- 「Future feature 分支 / 任务投影」：单独训练几乎无效（18–20%），在 A–E 里也没有
  增量收益；对「迁移到新任务」不是必需。
