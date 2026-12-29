# Small-dataset task-transfer experiment (LIBERO, epoch-44 base)

用一个**套件的少量示范**微调 epoch-44 策略，再在 **4 个套件的全套 40 任务**上评估，
观察跨套件迁移与遗忘。**不修改仓库原有训练代码、配置或 epoch-44 checkpoint**，
全部产物都在 `experiments/task_transfer_small/` 下。

## 设计

- 小数据集：`libero_object` 套件（10 个任务）× 每任务 5 条示范 = **50 条**示范
  （7526 个训练样本），symlink 指向原始数据（不复制、不改原数据）。
- 基座：`checkpoints/roll_jepa_40tasks/checkpoint_epoch_44.pt`（40 任务训练，未改）。
- 微调：3 epoch，batch 32，lr 2e-5，seed 8；`--train_mode heads`
  （冻结 ResNet-18 backbone，训练 adapter / task embedding / action MLP /
  future feature MLP）。
- 关键细节：epoch-44 的 `task_embedding` 是按 40 任务顺序的 40 行，而小数据集
  的 `task_id` 是套件内 0..9。`transfer_config.py` 的 `TaskIdRemapDataset` 会把
  样本 `task_id` 映射回原始全局 id（如 libero_object 首任务 → 20），否则 embedding
  行会错位。
- 评估：每个套件 10 任务 × 10 trials = 100 trials，共 400 trials（`--no_video`）。

> 注意：基座已经见过全部 40 个任务，所以本实验测的是**在同一基座上的跨套件迁移 /
> 遗忘**（少量数据微调一个套件后，其他套件是否保持），而不是「真正未见任务」的
> 泛化。真正未见任务见 `experiments/unseen_task_eval/`。

## 结果（v2：严格冻结 backbone，object 套件 50 条随机示范微调 3 epoch）

| 套件 | epoch44 基线 | v2 严格冻结 heads | Δ |
|---|---:|---:|---:|
| libero_goal | 95.0% (95/100) | 97.0% (97/100) | +2 |
| libero_spatial | 97.0% (97/100) | 97.0% (97/100) | 0 |
| libero_object（微调套件） | 99.0% (99/100) | 99.0% (99/100) | 0 |
| libero_10 | 92.0% (92/100) | 89.0% (89/100) | -3 |
| **总体 (400)** | **95.75% (383/400)** | **95.50% (382/400)** | **-1** |

**要点**

- 只用 50 条随机抽样示范微调 object 套件，4 套件总分 383/400 → 382/400
  （-1.25pp），各套件变化在 -3 到 +2 之间，均在 100 trials 的噪声范围内。
- 结论不变：**少量数据微调一个套件不会明显破坏其他套件，也没有明显正向迁移**。
  该实验是已见任务上的跨套件迁移/遗忘，不涉及新任务 embedding。
- **冻结修复**：旧代码 `model.train()` 在 `backbone.eval()` 之后调用，导致 ResNet-18
  BatchNorm 的 `running_mean/running_var/num_batches_tracked` 被更新（60 个 BN buffer
  全部变化，参数未变）。修复后 backbone 的 60 个参数和 60 个 BN buffer 均保持不变
  （见 `backbone_compare.json`）。
- 旧 run `tt_obj_k5_heads`（文件名前 5 条 + BN 统计量被更新）结果：goal 92,
  spatial 98, object 98, libero_10 90（总 94.50%），仅保留作对比，不代表严格冻结。
- v2 训练 loss：0.058051 → 0.053769 → 0.051635（epoch 1→2→3，随机子集重抽）。

## 流程

```bash
export LIBERO_HOME=/home/weiqi/datasets/roll-jepa/LIBERO-master
export LIBERO_CONFIG_PATH=/home/weiqi/datasets/roll-jepa/libero_dataset_hdf5_224/libero_config
export PYTHONPATH=/home/weiqi/Roll-JEPA:$LIBERO_HOME
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

# 1. 生成一个套件 × k 条示范的 symlink 子集
python experiments/task_transfer_small/build_small_suite_dataset.py \
  --suite libero_object --k 5 \
  --out experiments/task_transfer_small/data/obj_k5

# 2. 从 epoch44 微调（不覆盖基座）
python experiments/task_transfer_small/finetune_small_suite.py \
  --small_root experiments/task_transfer_small/data/obj_k5 \
  --suite libero_object --run_name tt_obj_k5_heads --train_mode heads \
  --epochs 3 --batch_size 32 --lr 2e-5

# 3. 在 4 个套件上评估迁移（包装 eval_parallel_roll_jepa.py）
python experiments/task_transfer_small/eval_transfer.py \
  --run_dir experiments/task_transfer_small/runs/tt_obj_k5_heads \
  --checkpoint experiments/task_transfer_small/runs/tt_obj_k5_heads/checkpoint_finetune_epoch_3.pt \
  --num_trials 10 --num_workers 4 --seed 8
```

## 文件

- `build_small_suite_dataset.py` — 生成单套件 k 条示范的 symlink 子集
- `transfer_config.py` — 全局 task id 重映射（`TaskIdRemapDataset`）
- `finetune_small_suite.py` — 从 epoch44 微调；`--train_mode {all, heads, embedding}`
  （heads 严格冻结 backbone 参数与 BN 统计量）
- `eval_transfer.py` — 4 套件迁移评估包装（生成 `config_eval_all.yaml`）
- `compare_backbone_buffers.py` — 对比 checkpoint 的 backbone 参数与 BN buffer
- `RESULT.md` — 原始结果与逐套件表
- `backbone_compare.json` — 旧 run 与 v2 的 backbone 冻结验证
- `runs/tt_obj_k5_heads_v2/` — v2 微调权重、`config_finetune.yaml`、`finetune_meta.json`
  （不入库，`.gitignore`）
- `data/` — symlink 数据集（不入库，`.gitignore`）

注意：`runs/`、`data/` 内的权重和 symlink 数据集不纳入 git（见 `.gitignore`）。
评估输出 `eval/` 保留为原始记录。
