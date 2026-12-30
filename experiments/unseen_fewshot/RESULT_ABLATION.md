# 模块消融结果（libero_90，5 个未见任务，k=5，1 seed）

> 基座 `checkpoint_epoch_44.pt` 不动；`task_embedding` 扩到 41 行（row 40 = 旧 40 行均值）；
> 旧 40 行严格冻结（`old_embedding_rows_frozen=true`，见每个 run 的 `finetune_meta.json`）。
> 训练：3 epoch，batch 8，lr 2e-5，seed 8。评估：每任务 10 trials（`--fixed_task_id 40`）。

| 组 | 可训练模块 | KS10 | KS2 | KS3 | KS5 | LR6 | **合计 (50)** |
|---|---|---:|---:|---:|---:|---:|---:|
| A `embedding` | 仅新 Task Embedding | 0 | 0 | 4 | 7 | 0 | **11 (22%)** |
| B `embedding_action` | A + Action MLP/head | 8 | 9 | 10 | 10 | 0 | **37 (74%)** |
| C `embedding_action_adapter` | B + Vision Adapter | 9 | 9 | 10 | 10 | 8 | **46 (92%)** |
| D `embedding_action_adapter_future` | C + Future feature 分支 | 9 | 9 | 10 | 10 | 7 | **45 (90%)** |
| E `heads` | D + `task_projection`（= 完整 Heads） | 9 | 8 | 10 | 10 | 10 | **47 (94%)** |

（KS10 close top drawer；KS2 open top drawer；KS3 turn on stove；KS5 close top drawer scene5；
LR6 chocolate pudding right of plate。）

## 观察

1. **A → B 带来最大跳跃（22% → 74%，+26/50）**：只调任务 embedding 远远不够；必须
   训练动作映射（action MLP / head）。A 的 KS5 关抽屉 7/10，但 LR6（物体相对位置）0/10。
2. **B → C 再加 9 个成功（74% → 92%）**：Vision Adapter 是第二个关键模块——LR6 从
   0/10 到 8/10。说明 adapter 提供的视觉特征适配（而非重训 ResNet-18）对未见任务很重要。
3. **C → D 没有增益（92% → 90%，-1）**：在只有 5 条示范时，Future Feature 预测分支
   （future MLP + future_action_projection）没有带来可测的迁移收益；纯粹是额外参数。
4. **D → E（+task_projection，92%→ 94%）与 C 基本持平（差距 1 个成功）**：`task_projection`
   的贡献在噪声范围内。
5. 单 seed、5 个任务、每任务 10 trials → 1 个成功 = 2pp；A→B、B→C 的差距（26 和 9 个
   成功）远超噪声，C/D/E 之间 1–2 个成功的差异不能区分。

## 初步结论

- 在 5 条示范的未见任务微调中，**主要的迁移来源是「训练动作头 + 训练 vision adapter」**，
  其中 action MLP 是最大贡献（A→B +26/50），adapter 次之（B→C +9/50）。
- **Future feature 分支（JEPA 未来预测）在 5-shot 上没有显示出对任务迁移的额外帮助**
  （D ≤ C）。这不能说明它在全量训练中的表征作用，但说明「迁移到新任务」的收益不来自它。
- `task_projection` 作用可忽略（C ≈ E）。
- 因此若只追求新任务少样本适配，**C（新 embedding + action MLP + adapter，backbone 冻结）**
  就足够，可省去 future 分支；若未来分支有研究价值，需要更大 k / 更多数据用 D vs C 单独
  检验。

## 局限

- 1 个 seed、5 个任务、每任务 10 trials（成功数 0–10）。
- 选的是 HF 上最小的 5 个 libero_90 文件，任务分布不具代表性；LR6 是相对位置任务，
  A/B 0/10 但 C 8/10，可能任务难度差异明显。
- 未做 k=1/3/5/10 扫描，也未做多 seed。下一步按 §2（`run_ablation.sh` 用 `SEEDS="8 16 32"`）
  在 25 任务上复验。
