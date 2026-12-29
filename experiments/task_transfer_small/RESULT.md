# 小数据集任务迁移结果（v2，严格冻结 backbone）

> 基座：`checkpoints/roll_jepa_40tasks/checkpoint_epoch_44.pt`（未修改）
> 微调数据：`libero_object` 套件 10 任务 × 5 条示范 = 50 条**随机**示范（seed 8，7377 个样本）
> 微调：3 epoch，batch 32，lr 2e-5，seed 8，`--train_mode heads`（backbone 参数 + BN 统计量均冻结）
> 评估：每套件 10 任务 × 10 trials = 100 trials，共 400 trials，`--no_video`，seed 8

## v2 结果

| 套件 | epoch44 基线 | v2 严格冻结 heads | Δ |
|---|---:|---:|---:|
| libero_goal | 95.0% (95/100) | 97.0% (97/100) | +2 |
| libero_spatial | 97.0% (97/100) | 97.0% (97/100) | 0 |
| libero_object（微调套件） | 99.0% (99/100) | 99.0% (99/100) | 0 |
| libero_10 | 92.0% (92/100) | 89.0% (89/100) | -3 |
| **总体 (400)** | **95.75% (383/400)** | **95.50% (382/400)** | **-1** |

## 冻结验证（`backbone_compare.json`）

| checkpoint | backbone 参数变化 | BN buffer 变化 |
|---|---:|---:|
| 旧 `tt_obj_k5_heads` | 0 / 60 | 60 / 60 |
| 新 `tt_obj_k5_heads_v2` | 0 / 60 | 0 / 60 |

旧代码在 `backbone.eval()` 之后调用 `model.train()`，ResNet-18 的 BN 统计量被更新。
修复后 `model.train()` 之后再 `backbone.eval()`（embedding 模式则 `model.eval()`）。

## 旧 run（`tt_obj_k5_heads`，作废对比）

> 非随机（文件名前 5 条）+ BN 统计量被更新，不代表严格冻结。

| 套件 | epoch44 基线 | 微调后 | Δ |
|---|---:|---:|---:|
| libero_goal | 95.0% (95/100) | 92.0% (92/100) | -3 |
| libero_spatial | 97.0% (97/100) | 98.0% (98/100) | +1 |
| libero_object（微调套件） | 99.0% (99/100) | 98.0% (98/100) | -1 |
| libero_10 | 92.0% (92/100) | 90.0% (90/100) | -2 |
| **总体 (400)** | **95.75% (383/400)** | **94.50% (378/400)** | **-5** |

所有 4 个套件评估 `complete=true`，`total_skipped_episodes=0`。

## 微调 loss

| epoch | v2 train loss | 旧 run train loss |
|---:|---:|---:|
| 1 | 0.058051 | 0.078183 |
| 2 | 0.053769 | 0.066570 |
| 3 | 0.051635 | 0.062893 |

## 结论（v2）

- 严格冻结 backbone 后，50 条随机示范微调 object 套件，4 套件总分
  383/400 → 382/400（95.75% → 95.50%），各套件变化 -3 到 +2。
- 结论：**少量数据微调一个套件不会明显破坏其他套件，也没有明显正向迁移**；
  变化都在 100 trials 的噪声范围内。
- v2 微调套件本身 object 99% = 基线 99%。
- 该实验是**已见任务的跨套件迁移 / 遗忘**：映射到原有 40 行 embedding，不新增
  新任务 embedding，因此不是「新任务少样本学习」。真正未见任务零样本见
  `experiments/unseen_task_eval/RESULT.md`（0/13）。

## 文件说明

- `eval/tt_obj_k5_heads_v2/<suite>/success_rates.json` — v2 评估原始输出
- `eval_transfer_v2.log` — v2 四次套件评估日志
- `eval/tt_obj_k5_heads/<suite>/success_rates.json` — 旧 run 评估输出（作废对比）
- `backbone_compare.json` — backbone 参数 / BN buffer 对比
- `data/obj_k5_seed8/selected_demos_seed8.json` — v2 实际抽中的示范文件清单
- 基线：`log/eval_epoch44_quick/<suite>/success_rates.json`
- 微调 meta：`runs/tt_obj_k5_heads_v2/finetune_meta.json`

## 未做的对比（可继续）

同一小数据集上还有两种 `--train_mode` 未跑：

- `embedding`：只训任务 embedding；
- `all`：连 ResNet-18 backbone 一起微调。
