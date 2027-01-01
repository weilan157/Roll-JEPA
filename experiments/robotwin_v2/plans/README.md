# Roll-JEPA V2 结构化任务计划与标签

本目录存放 RoboTwin 任务的 **Bimanual Task Plan** 与（后续）子任务进度标签。
V2 策略不接收 task ID；训练/推理时每个样本必须关联一个当前子任务的
`(role phrases, structured field IDs)`。因此这里不是可选的元数据，而是任务条件
的一部分。

## 1. 计划格式

一个任务一个 `TaskPlan`，顶层字段只有 `version`（可选）、`goal`、`steps`：

```json
{
  "version": "roll_jepa.v2.task_plan.v1",
  "goal": "hand the red block from the left arm to the right arm and place it on the blue target",
  "steps": [
    {"skill": "pick", "arm": "left", "source": "red block", "gripper": "close"},
    {"skill": "handover", "arm": "both", "source": "red block", "from_arm": "left", "to_arm": "right"},
    {"skill": "place", "arm": "right", "source": "red block", "target": "blue target", "relation": "on", "gripper": "open"}
  ]
}
```

- 基础技能闭集（`schema.SKILLS`）：`pick, place, move, open, close, push, press,
  rotate, insert, pour, handover, lift, hold, release`。别名（`pick_up`→`pick`、
  `put`→`place`、`hand_over`→`handover` 等）在解析时归一化。
- `arm`：`left / right / both`。`handover` 必须给出不同的 `from_arm` 与
  `to_arm`，`arm` 固定为 `both`。
- `source / target`：**开放文本短语**，保留对象/位置的自然语言，不再压缩成固定
  object ID。建议使用该场景可辨识的名词短语（如 `red block`、`top drawer of the
  cabinet`），避免仅写 `object1`。
- `relation`：`on, in, left_of, right_of, front_of, behind, above, below, between,
  next_to, near`；`direction`：`left, right, forward, backward, up, down,
  clockwise, counterclockwise, horizontal, vertical`。不适用时为 `none`。
- `gripper`：`none / open / close`；`speed`：`null` 或 `[0,1]`。这两个字段当前
  主要供语义编码与后续速度/夹爪条件消融使用。
- 最多 8 步；当前执行器按有序步骤执行；双臂并行、前置条件、完整任务图属于后续
  扩展，不要用自由文本绕过 schema。

## 2. 当前状态（重要）

- **尚未冻结 RoboTwin 50 任务的正式 plan 表。** RoboTwin 数据/任务语义审计是
  训练前的必要步骤；`robotwin_task_plans.json` 必须经过逐任务人工审查后再提交。
- 已提交 **4 任务开发子集**的 `robotwin_task_plans_subset.json`：
  - `click_bell`、`turn_switch`：单步 `press`，`arm: both`（真实 clean 示范中
    任一只手臂都可能执行，见 `results/real_subset_smoke.json` 的臂分布）；
  - `place_a2b_left`：`pick → place(left_of)`，`arm: both`（`appropriate arm`
    随场景变化；object A/B 为开放占位短语，需后续按场景审计）；
  - `handover_block`：`pick(left) → handover → place(right)`，与官方任务页面和
    策略对应的夹爪事件一致。
  - 其中 handover/click_bell/turn_switch 标记为 `draft-reviewed`，
    place_a2b_left 仍为 `draft`；它们只用于打通真实数据训练链路，不能当作
    正式 benchmark 标签。
- `example_handover_plan.json`：用户方案中 handover 示例的可解析样例。
- 在完整 `plans/robotwin_task_plans.json` 存在并通过 `schema.load_plan_table`
  校验之前，全量训练脚本会报错而不是静默使用不完整标签；子集训练显式指向
  `robotwin_task_plans_subset.json`。

### Mini-benchmark 划分与盲测计划（2027-01-01）

为冻结训练/消融协议，当前从 4 任务开发子集构造了任务级严格不相交的
mini-benchmark：

- **训练**（`robotwin_task_plans_train_mini.json`）：`click_bell`、
  `handover_block`、`place_a2b_left`，clean 共 148 episodes / 21,785 frames；
- **验证**（`robotwin_task_plans_val.json`）：`turn_switch`，clean 48 episodes /
  3,280 frames；仅用于模型/checkpoint 选择，不参与训练；
- **盲测**（`robotwin_task_plans_blind_draft.json`）：`click_alarmclock`、
  `handover_mic`、`place_a2b_right`，clean 共 149 episodes / 19,832 frames；
  三个计划均为 `draft` / `unreviewed`，只用于离线泛化诊断。

盲测计划的真实 HDF5 依据（完整逐 episode 事实见
`results/blind_task_audit.json`）：

- `click_alarmclock`（50 episodes / 3,811 retained frames）：活动臂各 close 一次且
  保持到结束，left-only 22 / right-only 28；计划
  `press(arm=both, source="alarm clock", gripper=close)`。
- `handover_mic`（50 episodes / 9,691 retained frames）：50/50 为
  `handover_then_hold`——giver close → receiver close → giver open，receiver
  从不打开且结束仍闭合，**没有 place-down**；方向 right→left 34 / left→right 16。
  计划按证据写为 2 步 `pick(arm=both, microphone, close) → handover(arm=both,
  microphone, from_arm=right, to_arm=left)`；没有虚构 `place` 或额外 `hold`。
  主要风险：16/50 反向 episode 在结构化 token 层面会被错误表示；单条 task-level
  plan 无法同时表达两个方向（后续需按场景/方向拆 plan）。
- `place_a2b_right`（49 episodes / 6,330 retained frames；pinned archive 缺
  clean `episode46`，因此不是 50 集）：每集活动臂一次 close 再一次 open，
  left-only 19 / right-only 30；object A/B 跨 episode 变化（A 30 个实例/11 类，
  B 27 个实例/12 类）。计划为 `pick(arm=both, object A, close) → place(arm=both,
  object A → object B, right_of, open)`，保留开放角色短语而非写死物体名。

### V2.0 的单步条件限制（重要）

训练与离线评估当前把每个采样帧都关联到 `dataset.plan_step_index`（默认 0）；
`PlanConditionedDataset` 会校验所有计划的第 0 步，但**不会根据时间/夹爪事件
自动切换到第 1、2 步**。也就是说，多步 plan 的后续步骤目前只用于计划完整性、
SubtaskManager/未来 progress 标签，不参与逐帧条件。因此：

- 当前消融中的语言条件实际上是“任务级首步条件”，不能声称已经验证了完整的
  分阶段计划条件；
- 盲测里的 `handover_mic`/`place_a2b_right` 离线指标也是在 step 0 条件下测得，
  不能解读为完整计划执行能力；
- 下一步应结合夹爪事件/人工边界生成 progress 标签，再用学习式 Progress Head
  或 oracle step 消融来验证分阶段计划条件的收益。

### `arm: both` 的语义

V2 schema 第一版只有 `left/right/both`，其中 `both` 有两种含义：**任一臂均可**
（如 click_bell、turn_switch、place_a2b_left）或**双臂协同**（如 handover、
lift）。这两种情况目前共用 token，后续需要增加显式 `arm_mode`/`either|cooperative`
字段或由计划标注约定区分。真实示范审计显示 click_bell、turn_switch、
place_a2b_left 的臂选择在 episode 间变化，因此不能凭任务名写死单臂。

## 3. 建议的标注流程

1. 从 RoboTwin 任务清单、官方任务说明与专家轨迹中确认任务目标、对象、场景与
   双臂分工。
2. 先写 **goal**，再把专家轨迹按技能边界切分为有序步骤；每步填写 `skill/arm/
   source/target/relation/direction`。对不确定的步骤标记 `metadata.review:
   "unreviewed"` 并人工复核后才能进入训练。
3. 至少对每个任务抽查 2–3 条 clean + 2–3 条 randomized 轨迹，确认：
   - 步骤顺序与实际轨迹一致；
   - `left/right` 与执行动作一致（不要仅凭任务名猜）；
   - 交接类任务使用 `handover` 而不是两个独立 `place`；
   - 多目标任务不要把并列步骤错写成因果顺序。
4. 完成任务划分（见 Agent 审计报告中的 35/5/10 候选），再冻结 plan 表。
5. 对当前单步 vs 整条计划条件做消融时，只改变送入策略的 step index，不改变
   plan 表本身。

## 4. Progress 标签

`ProgressHead` 监督需要每个采样帧的进度标签（RUNNING/SUCCEEDED/FAILED）。现有
RoboTwin 加载器不直接提供；推荐流程：

- 从专家轨迹动作事件/人工分段得到每个子任务的结束帧 `segment_ends`；
- 用 `progress.progress_targets_from_segments(..., success_window=1)` 生成
  RUNNING/SUCCEEDED 标签；
- 失败轨迹需单独采集/标注，并在失败开始帧之后标 FAILED；不能仅用成功示范
  假设失败类别有监督；
- 标签文件格式建议按 episode 保存 `segment_ends`、`failure_at`、`labeler`、
  `reviewed`；在首次训练 progress 头之前先做人工抽查和类别分布统计。
- 仿真器真值谓词/阶段只可用于生成训练标签，**不能作为部署时策略输入**。

## 5. 与任务划分的关系

Benchmark B 的 35/5/10 任务划分、Benchmark A 的 50 任务回归、Benchmark C 的
语言改写/反事实和 Benchmark D 的 few-shot 都应在 plan 表冻结后建立；划分名单
必须按技能/对象/场景覆盖审查，而不是随机切分。具体候选见
`../ROBOTWIN_AUDIT.md`。
