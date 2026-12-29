# Finetune data-amount experiment (LIBERO, epoch-44 base)

独立的微调数据量实验，**不修改仓库原有训练代码、配置或 checkpoint**。
全部产物都在 `experiments/finetune_data_amount/` 下。

## 结论

基于本地从零训练的 LIBERO 40 任务策略 `checkpoint_epoch_44.pt`（seed 8），
按任务取前 k 条示范做 3 epoch 微调（lr 2e-5，batch 64），每个任务 10 trials 评估：

| 每任务示范数 | 总示范数 | Goal | Spatial | Object | Long | **总体 (400)** |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 40 | 95.0% | 100.0% | 100.0% | 90.0% | **96.25%** |
| 3 | 120 | 96.0% | 100.0% | 99.0% | 91.0% | **96.50%** |
| 5 | 200 | 92.0% | 100.0% | 99.0% | 91.0% | **95.50%** |
| 10 | 400 | 94.0% | 98.0% | 98.0% | 91.0% | **95.25%** |
| 基线 epoch44（不微调） | 2000 | 95.0% | 97.0% | 99.0% | 92.0% | 95.75% |
| 官方全量参考 | 2000 | 97.6% | 98.6% | 98.6% | 92.0% | 96.70% |

**要点**

- 每任务 **1–3 条示范（共 40–120 条）**即可达到 96.25–96.50%，追平官方全量结果
  （96.70%，差在 ±1.2pp 评测噪声内），也高于未微调基线。
- 不是数据越多越好：在 3 epoch / lr 2e-5 的固定微调预算下，k=5/10 反而略降，
  更像「数据量增加 → 更新步数成倍增加」与微调预算不匹配。
- Spatial 普遍 97–100%；**Long 套件是最短板**（90–92%），少量数据微调难以超过基座。

## 流程

```bash
# 1. 生成每任务前 k 条示范的 symlink 子集（不改原数据）
python experiments/finetune_data_amount/subset_dataset.py \
  --src /home/weiqi/datasets/roll-jepa/libero_dataset_hdf5_224 \
  --out experiments/finetune_data_amount/data/subset_k3 --k 3

# 2. 从 epoch44 微调（独立 run 目录）
python experiments/finetune_data_amount/finetune_from_epoch44.py \
  --subset_root experiments/finetune_data_amount/data/subset_k3 \
  --run_name ft_k3 --epochs 3 --batch_size 64 --num_workers 2

# 3. 评估（包装 eval_parallel_roll_jepa.py）
python experiments/finetune_data_amount/eval_finetune.py \
  --run_dir experiments/finetune_data_amount/runs/ft_k3 \
  --checkpoint experiments/finetune_data_amount/runs/ft_k3/checkpoint_finetune_epoch_3.pt \
  --task_suite libero_goal --num_trials 10 --num_workers 4
```

## 文件

- `subset_dataset.py` — 生成 per-task 子集（symlink）
- `finetune_from_epoch44.py` — 从 epoch44 出发的独立微调入口
- `eval_finetune.py` — 单套件评估包装
- `run_all_ft.sh` — 依次跑 k=1/3/5/10
- `eval_all.log` — 16 组全量评估日志
- `report/summary.txt` — 原始汇总表

注意：`runs/`、`data/` 内的权重和 symlink 数据集不纳入 git（见根目录 `.gitignore`）。
