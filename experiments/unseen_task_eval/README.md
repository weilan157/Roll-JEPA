# 未见任务泛化评估（Stage-1 后续验证）

问题：已训练好的 LIBERO 40 任务策略（epoch44，只在 `libero_goal/spatial/object/10`
上训练），能否直接迁移到 **完全没见过的新任务**（`libero_90` 的 90 个任务）？
在未见任务上做少样本微调需要多少条数据？

## 设计

1. **零样本迁移**：epoch44 权重，不使用新任务 ID（`--fixed_task_id` 固定为一个
   已有 task embedding，默认 0），直接在 libero_90 上评估。
2. **少样本未见任务微调**（下一步）：对一个未见任务取 k 条示范微调，新增
   task_embedding 行，并区分三种训练范围：
   - 只训新 embedding；
   - 新 embedding + action head/predictor；
   - 再连视觉 backbone 一起微调。

## 不修改原始训练主线

- 不修改 `checkpoints/roll_jepa_40tasks/`、`configs/`、`train_roll_jepa.py`、
  `eval_parallel_roll_jepa.py` 和 `models/`。
- 所有输出写到 `experiments/unseen_task_eval/`。
- 复用 `LiberoJEPA5BPTTEvaluator`，只替换评估套件与 task_id 处理。

## 运行

```bash
export LIBERO_HOME=/home/weiqi/datasets/roll-jepa/LIBERO-master
export LIBERO_CONFIG_PATH=/home/weiqi/datasets/roll-jepa/libero_dataset_hdf5_224/libero_config
export PYTHONPATH=/home/weiqi/Roll-JEPA:/home/weiqi/datasets/roll-jepa/LIBERO-master
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

python experiments/unseen_task_eval/eval_unseen.py \
  --config checkpoints/roll_jepa_40tasks/config_roll_jepa.yaml \
  --checkpoint checkpoints/roll_jepa_40tasks/checkpoint_epoch_44.pt \
  --task_suite libero_90 --num_trials 10 --num_workers 4 --seed 8
```

每次运行在自己的输出目录里生成：

```
results/libero_90/seed_<S>/
├── config_snapshot.yaml
├── episode_results.jsonl     # 逐 episode：task_index/name, task_id, seed, initial_state_index, success
├── run_meta.json             # 超参 + checkpoint sha256
└── success_rates.json        # 汇总 + 严格 complete
```

`complete` 只有在每个任务都恰好完成 `num_trials` 个 episode 且没有失败 job 时才为 true。

## 关键约束

- `--fixed_task_id` 必须在 `[0, len(task_names)-1]` 内，越界会直接报错，不会悄悄取模。
- 结果见 [RESULT.md](RESULT.md)。
