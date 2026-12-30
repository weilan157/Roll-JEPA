# 下一步实验设计（未见任务 Few-shot 适配）

> 当前证据：Zero-shot `0/13`（`experiments/unseen_task_eval`）；5 条示范、新 embedding 行
> 的 Few-shot `47/50 = 94%`（`experiments/unseen_fewshot/README.md`）。
> 已确认：有 Few-shot 适配能力；当前实验不需要重训视觉 backbone；只调 task embedding
> 通常不够。尚未证明：通用操作能力、通用世界模型、跨机器人/灵巧手迁移。

## 0. 先修一个已发现的问题：旧 40 行 embedding 被 weight decay 改

`AdamW` 对 `task_embedding.weight`（41×384）整张矩阵应用 decoupled weight decay，
旧 40 行的梯度被 mask 为 0（exp_avg = 0），但 decay 仍按 `-lr*wd*W` 更新旧行：

- `heads` / `embedding` 下 KS10 的旧 40 行全部有变化，最大 `5.5e-5`，
  相对权重幅度（mean 0.69）约 `1e-5` 量级；方向与 weight 负相关（corr ≈ -0.9999），
  即纯 decay 而非梯度。

这对当前结论影响很小（相对 `1e-5`），但严格来说「旧行冻结」不成立。

**修复方案（建议）**：把旧 40 行和新行拆成两个参数，或使用自定义 optimizer 只对
`weight[40:]` 做 decay / 用 hook 在 `optimizer.step()` 后把旧行复制回基线值；
同时加测试：训练后 `task_embedding.weight[:40] == base[:40]`（bit-exact）。

## 1. 模块消融：到底是谁带来 94%

在同一批任务/示范上，从 epoch-44 出发，新 embedding 行（40→41），只改
`requires_grad`（旧 40 行严格冻结、backbone 冻结、其余按组），对所有其他设置
（k=5、3 epoch、batch 8、lr 2e-5、seed 8）保持一致：

| 组 | 可训练模块 | 说明 |
|---|---|---|
| A | 新 Task Embedding | 只 row 40；`task_projection` 冻结 |
| B | A + Action MLP | 含 `action_mlp` / `action_output_norm` / `action_output` |
| C | B + Vision Adapter | 含 `online_encoder.adapter`（池化 + 自注意力 adapter） |
| D | C + Future Feature MLP | 含 `future_feature_mlp` / `future_feature_output*` 与 `future_action_projection` |
| E | 当前完整 Heads | C + D + `task_projection`（= 已经跑过的 `heads`） |

**判读标准（预注册）**：

- 若 **C ≈ E（差距 < 3pp）且 D 增益 < 3pp** → 视觉适配器 + 动作头是主要贡献；
  future feature 分支可去掉，推理/训练更省。
- 若 **D 明显 > C**（≥ +5pp，且跨任务一致）→ 未来特征预测（世界模型分支）对迁移有
  贡献，值得作为论文主张。
- 若 **A 远低于 B** → 只调任务表示不够，必须改动作映射（与 embedding 模式
  13/50 一致）；若 A ≈ B → 任务表示是关键。
- 需要同时在 3 个随机种子上跑（见 §2），并报告逐任务结果，避免平均掩盖差异。

**实现**：在 `finetune_unseen_task.py` 增加 `--train_mode`：
`embedding | embedding_action | embedding_adapter_action | embedding_adapter_action_future | heads`
（或独立 `--freeze <list>`）。旧 40 行通过 §0 的方式严格冻结。
以「参数属于哪个模块前缀」选择性 `requires_grad=True`，不需要改模型代码。

**预期成本**：5 任务 × 5 组 × 3 个 seed = 75 次微调；每次约 1–2 min（5 条示范、
3 epoch），评估 10 trials 约 8–12 min × 75 ≈ 10–15 GPU 小时。可先只跑 5 任务 × 5 组
× 1 seed 看趋势，再补 seed。

## 2. 扩大任务数和随机种子

目前只有 5 个任务、1 个 seed、每任务 10 trials。**结论不足以代表 LIBERO-90。**

- 扩展到 **20–30 个未见任务**：从 HF `yifengzhu-hf/LIBERO-datasets/libero_90`
  选 25 个中/小尺寸任务（约 13–16 GB raw，渲染 5 条/任务约 2 GB），分层覆盖：
  - 简单单步/抽屉（close/open drawer）
  - 物体抓放（basket / tray / plate）
  - 工具/电器（stove）
  - 多步组合（long-horizon）
  - 同类不同位置/物体（用于 §3 迁移一致性）
- **每任务 ≥ 3 个随机种子**（示范抽样 seed 8 / 16 / 32），每任务 20–50 trials。
- 固定同一套评测初始状态（`libero_90` 的 50 个 init states 取前 N 个）。
- 报告：均值 ± 标准差、按类别分层的成功率、逐任务表格；不用单点数字下结论。
- 对「同任务、不同 seed」也要检查方差（25 个任务 × 3 seed 可给稳健的置信区间）。

**建议规模**：先用 25 任务 × 3 seed × heads，10 trials ≈ 750 episodes；
再在最优模式上做 50 trials 的复核。

## 3. 可迁移任务表示实验（比平均成功率更有研究价值）

目标：区分「记住这个任务的动作分布」与「学到可迁移的技能表示」。

1. **同技能、不同位置/实例**（in-domain shift）
   - 训练：close top drawer (SCENE10)；
   - 测试：close bottom drawer / 不同 scene 的关闭抽屉（KS5、KS10、KS4）。
   - 预测：若学到「关抽屉」技能，跨场景成功率应明显高于随机/零样本。
2. **同技能、相反目标**（倒置测试）
   - 训练：open top drawer；测试：close top drawer（及反向）。
   - 检查是否真正编码了方向性任务语义，而不是只做「伸向抽屉」的固定动作。
3. **同技能、新物体**（物体泛化）
   - 训练：把 soup / milk 放进 tray；测试：不同物体（salad dressing、butter、ketchup）
     放进同一容器。
4. **相对位置/目标迁移**
   - 训练：pudding 放到 plate 右边；测试：pudding 放到 plate 左边 /
     `butter on the left`；检查是否学到「relative placement」而非固定坐标。
5. **跨任务组合（可选）**
   - 用多个未见任务的示范联合训练新 embedding（task 40, 41, 42...），观察共享 adapter / 动作头
     在多个新任务之间是否互相帮助（多任务 few-shot）。

判读：同一 embedding 行用同一组任务测试，比较「训练过的组」与「未训练的
相似组」，用同分布难度基线（zero-shot / 随机）扣除难度；每组 20+ trials。

## 4. 顺带需要修正的记录

- `eval_one_task.py` 之前对非 0 起始 `task_index` 的 `_summarize` 输出 0/0（已修复，
  现有 `success_rates.json` 已从 `episode_results.jsonl` 重建）；以后新 run 直接使用修复后的脚本。
- 建议在 `finetune_unseen_task.py` 的 `finetune_meta.json` 里增加
  `old_embedding_rows_max_diff`，每个 run 自动验证旧行是否 bit-exact 冻结。

## 推荐执行顺序

1. 修 §0 的旧行 weight decay 问题 + 增加 `old_embedding_rows_max_diff` 检查。
2. 跑 §1 模块消融（5 任务 × 5 组，先 1 seed）→ 找出真正的关键模块。
3. 用最好模块扩到 25 任务 × 3 seed（§2）。
4. 再做 §3 的迁移/倒置/新物体测试。
