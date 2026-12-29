# Unseen-task few-shot experiment (libero_90, new embedding row)

用少量 `libero_90` 未见任务的示范，给 epoch-44 策略**新增一行 task embedding**
（40 → 41 行）后微调，测「未见任务少样本学习」。**不改原训练代码、配置或基座
checkpoint**。

## 实验设计

- 数据：从 HF `yifengzhu-hf/LIBERO-datasets` 下载 5 个最小的 `libero_90` 任务
  hdf5（每个约 0.38–0.46 GB，共 ~2.0 GB），每个任务对前 5 条示范重新渲染 224
  JPEG-HDF5（腕部相机，与 40 任务训练数据格式一致）。
- 这 5 个任务全部不在原 40 任务训练集里（libero_90 共有 90 个任务）：
  | 短名 | 任务名 | libero_90 索引 |
  |---|---|---:|
  | KS10 | KITCHEN_SCENE10_close_the_top_drawer_of_the_cabinet | 0 |
  | KS2 | KITCHEN_SCENE2_open_the_top_drawer_of_the_cabinet | 11 |
  | KS3 | KITCHEN_SCENE3_turn_on_the_stove | 20 |
  | KS5 | KITCHEN_SCENE5_close_the_top_drawer_of_the_cabinet | 28 |
  | LR6 | LIVING_ROOM_SCENE6_put_the_chocolate_pudding_to_the_right_of_the_plate | 70 |
- 新 embedding 行：行 40，初始化为原 40 行的均值；旧 40 行保持冻结。
- 两种微调模式（各任务 5 条示范，3 epoch，batch 8，lr 2e-5，seed 8）：
  - `embedding`：只训第 41 行 embedding；旧 40 行梯度被 mask 为 0，其余参数冻结。
  - `heads`：训第 41 行 + adapter + action MLP + future MLP；ResNet-18 backbone
    （参数与 BN 统计量）冻结。
- 评估：每个任务 10 trials（`eval_one_task.py` 复用 `eval_unseen.py` 的 worker，
  用 `--fixed_task_id 40`），写逐 episode `episode_results.jsonl` 与
  `success_rates.json`。

## 结果（每任务 5 条示范，10 trials）

| 任务 | 描述 | embedding | heads |
|---|---|---:|---:|
| KS10 | close top drawer of cabinet | 1/10 | **9/10** |
| KS2 | open top drawer of cabinet | 0/10 | **8/10** |
| KS3 | turn on the stove | 3/10 | **10/10** |
| KS5 | close top drawer of cabinet (scene5) | 9/10 | **10/10** |
| LR6 | put chocolate pudding right of plate | 0/10 | **10/10** |
| **合计** | | **13/50 (26%)** | **47/50 (94%)** |

**要点**

- 只训新 task embedding（`embedding`）时表现不稳定：简单任务（KS5 关抽屉）能到
  9/10，但需要操作物体/场景的任务只有 0–3/10，平均 26%。
- 训练新的 embedding + adapter + 动作头（`heads`，backbone 冻结）后，5 个从未
  见过的任务平均 **47/50 = 94%**，接近已见任务的 95.75%。
- 对比零样本（用已有 embedding 代替新任务）：之前在 `libero_90` 上是 **0/13**。
  说明「新任务需要新增任务表示」，5 条示范的 heads 微调即可让新任务达到约 94%。
- 注意：测试任务只有 5 个（且是随机选的最小文件），每任务 10 trials，结论需更大
  样本验证。

## 流程

```bash
export LIBERO_HOME=/home/weiqi/datasets/roll-jepa/LIBERO-master
export LIBERO_CONFIG_PATH=/home/weiqi/datasets/roll-jepa/libero_dataset_hdf5_224/libero_config
export PYTHONPATH=/home/weiqi/Roll-JEPA:$LIBERO_HOME:/home/weiqi/datasets/roll-jepa/libero_dataset_hdf5_224
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

# 1. 渲染 5 个未见任务各 5 条示范（输入为 HF 下载的 raw hdf5）
python experiments/unseen_fewshot/render_libero90_fewshot.py \
  --raw_dir /home/weiqi/datasets/roll-jepa/libero_dataset_original/_hf_download/libero_90 \
  --out experiments/unseen_fewshot/data/libero90_5tasks --demos 5 --workers 4

# 2. 微调一个新任务（embedding 或 heads）
python experiments/unseen_fewshot/finetune_unseen_task.py \
  --small_root experiments/unseen_fewshot/data/libero90_5tasks \
  --task_name KITCHEN_SCENE10_close_the_top_drawer_of_the_cabinet \
  --run_name k5_heads__KS10 --train_mode heads --epochs 3 --batch_size 8 --lr 2e-5

# 3. 评估（fixed_task_id 40 = 新 embedding 行）
python experiments/unseen_fewshot/eval_one_task.py \
  --config experiments/unseen_fewshot/runs/k5_heads__KS10/config_finetune.yaml \
  --checkpoint experiments/unseen_fewshot/runs/k5_heads__KS10/checkpoint_finetune_epoch_3.pt \
  --task_name KITCHEN_SCENE10_close_the_top_drawer_of_the_cabinet \
  --fixed_task_id 40 --num_trials 10 --num_workers 4 --seed 8 \
  --output_dir experiments/unseen_fewshot/eval/k5_heads__KS10

# 或一键跑全部 5 任务 × 2 模式
bash experiments/unseen_fewshot/run_fewshot.sh
```

## 文件

- `render_libero90_fewshot.py` — 从 raw hdf5 渲染 k 条 224 JPEG 示范
- `transfer_config.py` — 基座配置与 `NEW_TASK_ID=40`
- `finetune_unseen_task.py` — 新 embedding 行（40→41）+ 微调，支持
  `--train_mode {embedding, heads, all}`
- `eval_one_task.py` — 单任务评估（`--fixed_task_id 40`）
- `run_fewshot.sh` — 批量跑 5 任务 × 2 模式
- `eval/<run>/` — 逐 episode 记录与汇总（已入库）
- `runs/`、`data/` — 权重与渲染数据（不入库，`.gitignore`）

## 注意事项

- `embedding` 模式下旧 40 行理论上冻结；由于 AdamW 在融合 kernel 上对全参数做了
  预 update 再应用 hook 后的梯度，旧行有 ~1e-5 级别的数值漂移（远小于更新量）。
- 结果汇总最初有 `_summarize` 对非 0 起始 `task_index` 的 bug（显示 0/0）；
  已用逐 episode `episode_results.jsonl` 重建为正确值。
