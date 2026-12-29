# 未见任务泛化评估（Stage-1 后续验证）

问题：已训练好的 LIBERO 40 任务策略（epoch44，只在 `libero_goal/spatial/object/10` 上训练），
能否直接迁移到 **完全没见过的新任务**（`libero_90` 的 90 个任务）？在未见任务上做少数据微调需要多少条？

## 设计

1. **零样本迁移**：epoch44 不使用任务 ID（固定 task_id=0 或它在训练集 40 个任务的 embedding），
   直接在 libero_90 的 90 个任务上评估，每任务 10 trials → 900 次。
   若成功率接近随机，说明策略只能靠 task-ID 条件，没有跨任务泛化能力。
2. **少数据未见任务微调**（可选、慢）：对每个未见任务取 k 条示范微调（k 覆盖 1/3/5/10），
   观察需要多少条来学会一个新任务。
   此步需要渲染未见任务示范（约 45GB），默认**不运行**。

## 关键约束

- **不修改** 原 checkpoint（`checkpoints/roll_jepa_40tasks/`）、原 config（`configs/roll_jepa_local*.yaml`）和原训练脚本。
- 所有输出写到 `experiments/unseen_task_eval/`。
- 每个评估复用现有 `eval_parallel_roll_jepa.py` 的评估器（`LiberoJEPA5BPTTEvaluator`）+ 一个独立脚本
  `eval_unseen.py`，只改 `task_suite` 为 `libero_90` 和 `task_id` 的取值方式。

## 运行

```bash
# 零样本迁移评估（每任务 10 trials）
python experiments/unseen_task_eval/eval_unseen.py \
  --config checkpoints/roll_jepa_40tasks/config_roll_jepa.yaml \
  --checkpoint checkpoints/roll_jepa_40tasks/checkpoint_epoch_44.pt \
  --task_suite libero_90 --num_trials 10 --num_workers 4 --seed 8 \
  --output_dir experiments/unseen_task_eval/results_zero_shot
```
