# 未见任务泛化评估结果（修订版）

> 权重：`checkpoints/roll_jepa_40tasks/checkpoint_epoch_44.pt`（sha256
> `e5806f86...d427ea71`），只在 40 个标准 LIBERO 任务上训练，**未修改任何
> 权重或训练代码**。评估套件：`libero_90`（90 个训练时未见的任务）。

## 术语

- **零样本（zero-shot）**：把训练好的策略直接用到未见任务上。
  未见任务没有 task embedding，评估时用已有 40 个 embedding 中的某一个
  （`--fixed_task_id`）代替缺失的任务条件。

## 结果（去重、逐 episode 可复核）

所有结果都写入 `results/libero_90/<run>/`，包含：

- `episode_results.jsonl`：逐 episode 记录（task index/name、task_id、seed、
  initial_state_index、success）
- `success_rates.json`：汇总（含严格 `complete` 与 `incomplete_tasks`）
- `config_snapshot.yaml`、`run_meta.json`（含 checkpoint sha256）

| 运行 | fixed_task_id | 任务数 | 每任务 trials | 成功/总 | 备注 |
|---|---:|---:|---:|---:|---|
| `seed_8` | 0 | 3 | 1 | 0/3 | 规范输出，含逐 episode 记录 |
| 早期 `zs_sweep`（详见 `.gitignore`，不入库） | 0 | 13 | 1 | 0/13 | 与 `seed_8` 前 3 个任务有重叠 |
| 早期 `zs_sweep` | 0 | 1（=t0） | 1 | 0/1 | 与上面重复，不计入去重总数 |
| 早期 `smoke_tid0` / `smoke_tid5` | 0 / 5 | 1 | 2 | 0/2、0/2 | 仅诊断用，不属正式运行 |

**去重后的正式零样本结果：`seed_8` 0/3、扩展扫描 0/13（两者前 3 个任务重叠），
合计 13 个互不相同的（任务 × 初始状态）评估，0 次成功。**

> 之前的 `RESULT.md` 把 0/3、0/13、0/1、0/2、0/2 直接相加写成 0/23，
> 存在重复计数。本次修订改为：只统计去重后的正式运行，并保留逐 episode 记录，
> 由 `episode_results.jsonl` 可直接核对每个 (task_index, episode_index, seed)。

## 结论（修订）

- 在当前 epoch44 策略上，用任意已有 task embedding 替代未见任务的任务条件，
  在抽样的未见任务上**未观察到有效的零样本执行能力**（0/13，包含 13 个不同任务，
  fixed_task_id=0；另有 1 个任务的 2 次 trials 用 task_id=0 和 5 也均失败）。
- 更准确的表述：**当前策略通过闭集 task embedding 提供任务条件。对于训练时
  未见的任务，用已有 task embedding 代替缺失的任务条件，未观察到有效的零样本
  任务执行能力；这说明当前架构缺少直接表达新任务语义的机制。**
- 注意：固定 `task_id` 后，模型的动作**仍然依赖视觉特征 z_t 和机器人状态 s_t**
  （只是任务条件不变），并不是执行一个固定的动作序列。
- 固定 `task_id=0/5` 失败不能证明 40 个 embedding 都无效。若要做严谨诊断，
  可以先在一个未见任务上遍历 40 个已有 embedding（作为诊断，不计入零样本成绩）。

## 下一步（需要额外数据）

要在**未见任务**上测「需要几条数据才能学会一个新任务」，还需要：

1. 未见任务的示范数据：`libero_90` 的原始示范在 HF
   `yifengzhu-hf/LIBERO-datasets/libero_90`，90 个 hdf5 约 66.7GB，
   另需渲染为 224 训练格式（约 45GB 磁盘）。
2. 新增 task embedding 行（`nn.Embedding(40, 384)` 扩成 41 行），
   区分三种微调：只训新 embedding / +头 / +视觉 backbone
   （`--train_mode {embedding, heads, all}`），对应
   「只训新 embedding 就能学会」「需要训 action head」「需要连 backbone 一起微调」。
