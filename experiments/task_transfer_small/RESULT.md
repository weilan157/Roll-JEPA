# 小数据集任务迁移结果

> 基座：`checkpoints/roll_jepa_40tasks/checkpoint_epoch_44.pt`（未修改）
> 微调数据：`libero_object` 套件 10 任务 × 5 条示范 = 50 条示范（7526 个样本）
> 微调：3 epoch，batch 32，lr 2e-5，seed 8，`--train_mode heads`（冻结 backbone）
> 评估：每套件 10 任务 × 10 trials = 100 trials，共 400 trials，`--no_video`，seed 8

## 逐套件结果

| 套件 | epoch44 基线 | 微调后 | Δ |
|---|---:|---:|---:|
| libero_goal | 95.0% (95/100) | 92.0% (92/100) | -3 |
| libero_spatial | 97.0% (97/100) | 98.0% (98/100) | +1 |
| libero_object（微调套件） | 99.0% (99/100) | 98.0% (98/100) | -1 |
| libero_10 | 92.0% (92/100) | 90.0% (90/100) | -2 |
| **总体 (400)** | **95.75% (383/400)** | **94.50% (378/400)** | **-5** |

所有 4 个套件评估 `complete=true`，`total_skipped_episodes=0`。

## 微调 loss

| epoch | train loss |
|---:|---:|
| 1 | 0.078183 |
| 2 | 0.066570 |
| 3 | 0.062893 |

## 结论

- 仅用 50 条示范微调一个套件，对 4 套件整体成功率的改变为 -1.25pp
  （383/400 → 378/400，5 次成功之差），各套件单项变化在 -3 到 +1 之间。
- 在 100 trials / 套件的二项噪声下（标准差约 ±1.5pp），这些差异无法区分真实
  涨跌；结论是 **少量数据微调一个套件不会明显破坏其他套件的性能，也未观察到
  明显的正向迁移**。
- 微调套件本身（object 98% vs 99%）基本持平，与微调更新量很小（loss 0.078 →
  0.063，50 条示范 × 3 epoch）一致。
- 该实验测的是同一基座上的跨套件迁移 / 遗忘；基座已见过全部 40 个任务。
  真正未见任务的零样本结果见 `experiments/unseen_task_eval/RESULT.md`（0/13）。

## 文件说明

- `eval/tt_obj_k5_heads/<suite>/success_rates.json` — 评估原始输出
- `eval_transfer.log` — 四次套件评估日志
- 基线：`log/eval_epoch44_quick/<suite>/success_rates.json`
- 微调 meta：`runs/tt_obj_k5_heads/finetune_meta.json`

## 未做的对比（可继续）

同一小数据集上还有两种 `--train_mode` 未跑：

- `embedding`：只训任务 embedding；
- `all`：连 ResNet-18 backbone 一起微调。
