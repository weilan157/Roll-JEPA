# 第一阶段：未见任务泛化实验（不改动已训练权重）

## 已完成

### 零样本（zero-shot）评估
- 用 `checkpoint_epoch_44.pt`（只训练过 4 个标准套件共 40 个任务），
  在 `libero_90`（90 个训练时未见的任务）上做零样本评估。
- 未见任务没有 task embedding，故固定 `--fixed_task_id`（默认 0）。
- 小规模验证（3 任务 × 1 tri）：0/3；单任务 × 2 tri，tid=0 与 tid=5 均 0/2。
- 单任务单次约 57s，4 workers 下 900 次（90 任务 × 10 tri）约需 4-5 小时。

### 结论（初步）
零样本迁移成功率 ≈ 0%：现有策略的输出强依赖 40 个已训练任务 ID 对应的
task embedding，对完全未见任务基本不可用。这与论文/Issue #4 的观察一致：
- 去掉 task_id 时 LIBERO-Goal 掉到 ~10%（只剩固定执行一个任务）
- 未见任务没有对应 ID，策略退化为一个固定的行为模式，无法完成新任务。

要评估「需要多少条数据才能学会一个未见任务」，需要给未见任务做少数据微调，
这需要两条额外资源（见下）。

## 资源限制（未能继续的两步）

### 1) !=90 套件的示范数据不在本地
本地只有标准 4 套件（goal/spatial/object/10）的原始 hdf5 与渲染后的 hdf5。
`libero_90` 的原始示范在 HF `yifengzhu-hf/LIBERO-datasets/libero_90`，
共 90 个 hdf5、约 **66.7 GB**（另需渲成 224 需再留 ~45GB 磁盘）。
磁盘当前：总 1007G，已用 469G，剩 488G，理论上够，但下载+渲染约需 2 小时+。

### 2) 新任务的 task embedding
模型 `task_embedding = nn.Embedding(40, 384)` 只有 40 行（对应训练集 40 任务）。
给未见任务微调时需要新增一行 embedding（例如用已有 40 行的均值初始化，
或先穷举 40 个已有 ID 的 zero-shot 成功率选最优），
冻结其它已学参数或全部微调（对应原分析中的 Heads / All 对照）。

## 建议的下一步（预留脚本）
- `download_libero90.sh`：从 HF 下载 `libero_90`（66.7GB）并复用现有渲染脚本
  `render_jpeg.py` 的 90 个任务部分（可改成只渲 90 条/任务）。
- `finetune_unseen_task.py`：从 epoch44 出发，对一个未见任务（或一组）做 k 条示范微调，
  扩展 task_embedding 到 41 行，支持 `--train_mode {all,heads}`。
- `eval_unseen.py`：已有，复用即可。
