# Roll-JEPA V2.1 P1.5：动作-观测因果时序审计、A3 相对动作与夹爪分离、Raster 闭环协议验证

> 日期：2027-01-02（Australia/Perth）  
> 分支：`experiment/rolljepa-v2`；起点 commit `19b11ed`（A2）  
> 前序：[V2.1 P0](V21_P0_DIAGNOSTICS.md)、[P1 A1](V21_P1_ACTION_HISTORY.md)、
> [P1 A2](V21_P1_QPOS_A2.md)  
> 范围：P1.5 时间因果审计与修正；A3 相对关节动作 + 独立夹爪/事件头小规模对照
> （B0–B4）；A2 30D 在线推理接口；WSL **raster 非参考**闭环开发验证；
> A1 自身历史分块 rollout 探针。**未启动 35 任务训练，未扩大 SigLIP，未增加 JEPA
> 复杂度。**

## 0. 摘要

- **因果审计确认旧监督存在首步“已执行命令”泄漏。** RoboTwin HDF5 的
  `joint_action/vector` 是 capture 时机器人当前 **drive target（命令）**，不是实测
  qpos；RGB、endpose、qpos 在同一次 `get_obs` 中捕获，且 qpos 回放证明 row `t` 是
  `a_t` 已施加后的状态（offset 0）。因此旧协议
  `π(o_t, q_t, a_{t-1}) → [a_t, …, a_{t+31}]` 的首步目标是已经执行/保持的命令，
  而 `a_t..` 中第一步与当前实测关节几乎重合（首步臂 MAE ~0.001–0.002 rad）；A1
  历史 `a_{t-1}` 也晚于真实最近命令 `a_t`。这解释了复制状态/持久性基线的部分
  强势，也说明旧 A1/A2 数值不能直接当作因果预测能力。
- **采用 raw 因果协议并重训。** 精确定义：
  `π(o_t, q_t, a_t) → [a_{t+1}, …, a_{t+32}]`，raw 行 `t`；history=`a_t`（含
  `t=0` 的 home drive target `a_0`，双 gripper=1）；future obs=`t+32`；next 目标
  `a_{t+33}..a_{t+64}`、next history=`a_{t+32}`；JEPA 条件=`a_{t+1}..a_{t+32}`。
  新建 raw-frame caches（52,604 行，全部 raw 步）并实现 `action_shift: 1`；
  `next`/JEPA 时间窗同步修正。保留 cache 的 raw 跨度实为 32 retained≈35–37 raw
  步（val 丢帧 30.5%），因此本轮选择 raw 协议，并把 retained 自洽 shift 作为
  备选方案记录。
- **新增诊断基线**：在当前因果协议下，raw causal 的专家持久性基线
  Exec16 L1 为 val **0.03994** / blind **0.04485**；Active-motion L1
  **0.09144 / 0.07707**；Delta Action L1 **0.00469 / 0.00537**。旧 retained
  legacy 持久性 Exec16 为 0.04975 / 0.04489（与 P0 一致）；raw 采样含更多静止
  帧，两者只能在各自协议内比较。
- **A3.1 已实现**：手臂 12 维预测相对块起始实测关节的归一化增量
  `Δ = normalize(a_arm) − normalize(q_t^measured)`，在头内解码
  `normalize(q_t) + Δ`；夹爪保持绝对命令；可选独立夹爪 MLP 与 32×4 开合事件
  头；B3/B4 使用分组损失 `L_arm + 1.0·L_grip (+ 0.5·L_event)`。B0–B4 统一
  raw causal、no_language、3 epochs、seed 8。结果见 §3。
- **A2 30D 在线接口已补齐并验证**：`V2Inference.robot_state_and_qpos` 支持
  `observation["state30"]` 与 `observation["qpos"]`（14D）两种输入；真实 A2
  checkpoint CPU 前向通过；raster harness 用两种输入各跑 1 trial，动作全部
  finite、轨迹逐值一致。
- **Raster 非参考闭环开发验证跑通**：shader `default` + Mesa lavapipe CPU Vulkan
  可真实渲染 240×320；expert 回放、16-step queue、`eval_success`/step-limit
  读取、A1/A2 checkpoint 推理均跑通。**全部为 raster 非参考协议证据，不是 RT
  benchmark，也不能作为 V2 策略质量/可用性结论**；参考 RT 在 WSL 仍被
  `Vulkan Device is not visible to CUDA` 阻塞，正式评测需原生 Linux + NVIDIA
  Vulkan。
- **A3 在线路径也在 raster 非参考 1-trial 中走通**：B3/B4（relative arm +
  independent gripper head，raw causal）各执行 350 步、全部动作 finite、无异常；
  `history_at_start=True` 使首决策 `previous_action` 从 env 当前 drive targets
  精确 seed（mask=True、差值 0.0），之后使用自己 `step` 的动作；`current_qpos`
  22/22 次传入，relative arm 输出还原为绝对命令。两 trial 在 350 步内均未
  `eval_success`；**仅验证接口/协议，不构成成功率或 B3/B4 优劣结论**。
- **自身历史 rollout 探针**：见 §4。A1 在旧 retained 协议下、B0/B2/B3/B4 在
  causal 协议下量化 teacher/self history 误差累积与整段 episode 拼接事件 F1。
  相对手臂把 blind Exec16 自历史退化从 B0 的 +37.8% 降到 +17.8%/+8.6%/+6.2%，
  但夹爪 MAE16 仍约翻倍；B3 的 blind 拼接事件 F1 从 teacher 0.1975 降到 self
  0.0837。**离线探针不能替代闭环成功率。**

- **A3 首轮结果（raw causal，no_language，单 seed，3 epochs）**：相对手臂参数化
  **大幅改善离线动作预测**。B2（A2 history+qpos + relative arm，共享头）相对
  绝对动作 B1：val Exec16 **0.1336→0.0667（−50.1%）**、blind
  **0.0942→0.0488（−48.2%）**，Prefix1 0.1093→0.0184 / 0.0684→0.0104，
  Active-motion 0.1553→0.1088 / 0.1013→0.0576，Delta 0.0443→0.0120 /
  0.0230→0.0078。B2 的 blind Active-motion（0.0576）已优于 raw causal 持久性
  基线（0.0771），但 val Exec16/Prefix1 与 Delta 仍不及 persistence；因此是
  “显著缩小差距、在运动区域有真实收益”，**尚未全面跨过 persistence**。
  独立夹爪头 + 分组损失（B3）在此之上进一步把 gripper16 MAE 从
  B2 的 0.1111→0.0811（val）/0.0751→0.0587（blind），blind detailed
  event F1 0.0823→0.1408，整段拼接事件 F1（teacher history）0.1110→0.1975；
  代价是 Exec16 略差（+5.8%/+2.4%）与 val 事件 F1 仍≈0。B4 的事件 BCE
  辅助损失（λ_e=0.5）**没有**改善事件 F1（blind detailed 0.1033、stitched
  self 0.0502，均低于 B3），且略伤 Exec16/gripper MAE。初步排序：
  **整体 Exec16/Active/Delta 首选 B2；夹爪与事件时序首选 B3；B4 不占优**。
  均为单 seed/3 训练任务/单验证任务，不能宣称泛化或闭环收益。

## 1. P1.5 时间因果审计

### 1.1 采样时点：`joint_action/vector` 是 drive target，不是实测 qpos

RoboTwin `envs/_base_task.py` / `envs/robot/robot.py` 的实际顺序：

- `_take_picture()` 调用 `get_obs()`；`get_obs()` 依次 `_update_render` →
  `cameras.update_picture` → 读取各相机 RGB → 读取 endpose → 读取 `joint_action`。
  因此同一行 HDF5 的 **RGB、endpose、joint_action 来自同一次捕获**。
- `get_obs()` 的 `joint_action` 调用 `robot.get_left_arm_jointState()`，其实现是
  `joint.get_drive_target()`，即 **关节驱动目标（命令）**；实测位置在
  `get_left_arm_real_jointState()`（`entity.get_qpos()`）中，并不写入 HDF5。
- `endpose` 的末端位置/姿态来自实际机械臂 pose，而 `endpose/*_gripper` 是
  `get_left/right_gripper_val()`（夹爪命令目标）。
- 采集循环 `collect_qpos_replay.py` 的约定（[QPOS_COLLECTION.md](QPOS_COLLECTION.md)）：
  row 0 = `setup_demo` 后 home 状态；row `t` = 执行 `joint_action/vector[t]` 后读取的
  实测状态。pilot 验证 row `t` 实测 qpos/endpose 与 HDF5 endpose **row t** 对齐
  （offset 0 平均位置误差 1.89 mm；offset −1/+1 为 6.70/7.58 mm），全量
  left/right mean 0.511/1.033 mm，row0 误差 0。由此推断 row `t` 的 RGB/endpose
  也是 **`a_t` 已施加后** 的观测；`joint_action/vector[t]` 则是该时刻正在保持的
  drive target `a_t`。
- **未能直接像素级验证的点**：WSL 参考 RT 渲染被 Vulkan 阻塞，无法在参考 RT 上对
  同一 row 捕获 RGB 并逐像素复核；独立审计与我们的结论基于代码顺序 + endpose/qpos
  回放对齐 + raster 单帧接口验证（非参考渲染），不能声称做过参考 RT 的 RGB 逐帧
  对齐实验。

**因此**：旧协议把 row `t` 的状态与 `a_t..a_{t+31}` 配对，首步 `a_t` 是已经执行的
命令；旧 A1 的 `previous_action=a_{t-1}` 也晚于“最近已执行命令” `a_t`。复制当前
状态的高基线主要来自 `q_t ≈ a_t`（命令驱动目标与实测状态几乎重合），**不能**据此
说全部 32 步标签泄漏，也不能据此断言原始 RoboTwin 行为克隆协议一定错误；但对
因果预测、A3 相对动作，必须修正时间定义。

### 1.2 raw HDF5 行与 retained cache 帧

| Split | raw rows | retained | 保留率 | retained gap mean / max | 当前 32 retained 步的 raw 跨度 mean（p50） | future obs t+32 的 raw gap mean（p50） | 恰为 32 raw 步比例 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| train | 25,123 | 21,785 | 86.71% | 1.154 / 8 | 35.64（35） | 36.79（36） | 2.86% |
| val | 4,722 | 3,280 | 69.46% | 1.446 / 24 | 35.06（34） | 36.17（35） | 15.88% |
| blind | 22,759 | 19,832 | 87.14% | 1.149 / 8 | 35.76（35） | 36.90（36） | 1.43% |
| 合计 | 52,604 | 44,897 | 85.35% | — | — | — | — |

- retained 帧总计丢弃 7,707 行（14.65%）；独立审计确认被丢弃帧都位于**命令恒定段
  内部**（与前后帧命令最大差 0.0，无违例；首尾均保留）。因此 retained 保留了命令
  内容，却压缩了物理时间：旧 32 retained 步 ≈ 35–37 raw 步，`t+32` future obs
  实际约是 +36–37 raw 步；val 尤其只有 69.5% 保留率，max gap=24。
- 当前 retained 的 `next` 完整窗口终点约 +73 raw 步，而旧定义仍把它当作“t+32”。
  这不是简单的行号移动，会影响 JEPA 目标时距与 next-action 目标时间。
- 独立审计比较了 retained 因果标签（`a_{r_{t+1}}..`）与 raw 因果标签：k=0 完全
  相同；k=15 臂 MAE 0.0063/0.0146/0.0080 rad（train/val/blind）；k=31 为
  0.0190/0.0510/0.0187 rad；32 步平均加权 L1 为 0.0070/0.0176/0.0084。
- 因此本轮实现两条可选定义：
  1. **raw 因果（采用，B0–B4 使用）**：精确 1 raw 步时间，见 §1.4；raw cache 已构建。
  2. **retained 自洽 shift（备选，未训练）**：保持 retained cache，仅把 action
     `steps` 改为 `1 + arange(2h)`：current=`a_{r_{t+1}}..a_{r_{t+32}}`，
     current prev=`a_{r_t}`（t=0 的 `a_0` valid）；next=`a_{r_{t+33}}..a_{r_{t+64}}`，
     next prev=`a_{r_{t+32}}`；future obs 仍 `r_{t+32}`；JEPA 条件=新 current chunk。
     其物理时距仍是 ~36 raw 步，不能当固定 32-step physics。

### 1.3 复制/持久性基线与口径核对

**评审的复制实验已复现**（retained cache，train action bounds，完整 16 步有效窗口
`t+16<end`；gripper 用状态中的 endpose 命令列）：

| 口径（retained, strict16） | Train | Val | Blind |
| --- | ---: | ---: | ---: |
| 复制状态 arm MAE（全部首步有效窗口） | 0.001256 rad | 0.002225 rad | 0.002453 rad |
| copy-state cmd-gripper 首步 L1（legacy `a_t`） | 0.001258 | 0.000964 | 0.002417 |
| copy-state cmd-gripper 首步 L1（causal `a_{t+1}`） | 0.008377 | 0.009288 | 0.009029 |
| copy-state cmd-gripper mean16（legacy） | 0.053223 | 0.062913 | 0.050283 |
| copy-state cmd-gripper mean16（causal） | 0.059824 | 0.071102 | 0.056343 |
| 夹爪命令匹配率 | 100% | 100% | 100% |

需要明确的口径修正：

- **`grip match=1.0` 是恒等，不是预测能力**：HDF5 `endpose/*_gripper` 与
  `joint_action/vector` 的 gripper 列（6/13）逐位相等（max diff=0，100%）。把
  `qpos_state` 的夹爪槽替换为状态里的 endpose 命令后再和动作 gripper 比较，必然
  100% 匹配；真实**实测夹爪 norm** 与命令完全不同（命令 0 时实测可停在
  norm=0.1818）。用真实实测 gripper norm 的 `copy_measured_state` 首步 L1
  （legacy → causal，retained）为：train 0.015944→0.022941、val
  0.005918→0.014228、blind 0.011774→0.018282；16 步 mean16 为 0.0662→0.0725、
  0.0678→0.0760、0.0585→0.0644（均远差于命令夹爪复制）。
- **strict16 首步与“全部首步有效窗口”不同**：评审代码与上表首步为 strict16 子集；
  全首步有效窗口中 copy-state cmd-gripper legacy→causal 为：train
  0.001193→0.007792、val 0.002309→0.009064、blind 0.002324→0.008587。val 的
  0.000964 低估了尾部窗口（约 2.4×）。arm MAE 也是“全部首步有效窗口”的首步值，
  不是 16 步臂误差（16 步 strict 臂 MAE 为 0.0594/0.0683/0.0559 rad）。
- **Exec16 口径**：模型 detailed_eval 与本文基线均为 **masked frame-weighted**
  （含尾部掩码窗口），train action bounds；P0 的专家持久性 exec16 val/blind =
  0.04975/0.04489 与此一致。strict16 子集（`t+16<end`）持久性 legacy 为
  train 0.052003 / val 0.061197 / blind 0.048489；完整 32 步 strict 比已有 Full32
  高 +22%/+54%/+21%。表中不同口径不能直接混比。
- **raw causal 持久性基线**（train bounds，全部 raw 帧、masked frame-weighted）：
  Exec16 train **0.04721** / val **0.03994** / blind **0.04485**；首步 L1
  0.00582/0.00485/0.00563；strict16 0.05120/0.04722/0.04771。raw 采样包含更多
  静止帧（motion 低），因此 val/blind 的 Exec16 比 retained legacy 看起来低；
  **raw 与 retained 数值不能跨协议比较**，必须同时看 Active-motion / Delta 诊断
  和协议内基线。
- 独立审计的 raw 早期结果与我们的差异来自 **action bounds**（其用 train
  bounds、我们最初误用各 split 自己 stats）；已统一为 train bounds（与模型训练/
  评测一致），双方复算一致：raw causal val Exec16 0.03994，blind 0.04485，
  train 0.04721。

### 1.4 采用的因果协议（raw）与实现

对 raw HDF5 行 `t`（`L` 为该 episode raw 行数）：

- **观测/状态**：raw RGB `t`、endpose/state `t`、实测 qpos `t`（14D；A2 30D
  = 每臂 `[endpose7, gripper_cmd1, arm_qpos6, measured_gripper_norm1]`）。
- **current target**：`a_{t+1..t+32}`，mask `t+k < L`（k=0..31）。
- **current history**：`a_t`，`previous_mask=True`（**包括 t=0**：`a_0` 是
  setup 后的 home drive target，双夹爪命令为 1.0；实测消融中 `a_0` 在三 split
  全部 row0 相同 `[0,0,0,0,0,0,1,0,0,0,0,0,0,1]`）。此前实现曾沿用 `t>0`
  规则在 t=0 mask history，已按独立审计修正并重训 B0–B4。
- **future / next 分支**：future obs=raw `t+32`（valid 当 `t+32<L`）；future
  state endpose/qpos=`t+32`；next target=`a_{t+33..t+64}`，mask `t+32+k<L`；
  next history=`a_{t+32}`，mask=`t+32<L`。next history 索引为
  `t+h+shift−1`，不是旧的 `a_{t+31}`。
- **JEPA**：条件=GT normalized current chunk `a_{t+1..t+32}`；目标=raw `t+32`
  的 future world latent（解码 future state/图像）；horizon=32 表示恰好 32 个
  raw 动作步。t=0 的 `a_0` 在离线数据中可用；仅当部署环境不提供首帧 drive
  target 时在线回退 mask=False（只影响首个 chunk）。
- **代码**：`dataloader/robotwin_dataset.py` 新增 `dataset.action_shift`（默认 0
  兼容旧配置；1 为 raw causal）；`train_v2.prepare_batch` 透传
  `current_qpos`/`future_qpos`；raw caches 见 §7。
- **在线推理对齐**：`V2Inference` 对 causal checkpoint（`dataset.action_shift=1`）
  在每 episode 首决策从观测当前 drive target（`joint_action.vector` 或
  `previous_action`）seed history，mask=True；之后使用自己 `step` 最后弹出的
  动作（=已执行命令）。旧 A1 checkpoint 仍保持首步 mask=False。这样离线
  `a_0` history 与在线首帧行为一致；若运行环境不提供 drive target，则回退
  mask=False（与旧行为一致，仅影响首个 chunk）。

### 1.5 对旧 A1/A2 的重新解释

- A1/A2 均在旧协议（target `a_t..`，history `a_{t-1}`）下训练/评估；其首步目标
  已执行、历史晚一步，因此旧表中的 Exec16/Prefix1 **包含首步泄漏与陈旧历史**，
  不能直接与因果协议数值比较。旧结果仍证明：(a) 历史输入在 teacher-forced 旧协议
  下有稳定离线收益；(b) 模型显著使用 qpos 但 A2 净效应 mixed；(c) 夹爪事件 F1
  很弱。这些结论保留，但需要因果协议下的 B0–B4 重新检验。
- 旧 retained 的 reference 行（P0/A1/A2 锚点）仅作为历史记录；本报告的因果对比
  以 raw causal 基线 + B0–B4 为准。

## 2. 新增诊断指标：Active-motion L1 与 Delta Action L1

Persistence 是诊断基线而非唯一门槛。除既有 Exec16 / Prefix1 / 事件 F1 外，本轮在
`detailed_eval.py` 与 `protocol_metric_baselines.py` 中加入：

- **Active-motion L1**：对执行步 `k=0..15`，专家目标运动
  `m_k = weighted_L1(A_k, A_{k-1})`（A 为 train-bounds 归一化动作；
  `A_{-1}`=最近已执行命令 `a_t`；无历史时 k=0 排除；权重 12 臂=1、2 夹爪=0.2，
  除以 12.4）。当 `m_k > 0.01` 记为 active-motion 步（该阈值下 train/val/blind
  分别约 20.7%/22.5%/21.5% 执行步为 active；若取 0.005 约 31–36%，0.02 约 2–6%）。
  Active-motion L1 = 仅在这些 active 步上计算的 Exec16 误差（frame-weighted mean
  于至少 1 个 active 步的窗口）；同时报告 active16_fraction 与窗口占比。
- **Delta Action L1**：预测一阶差分与目标一阶差分之差
  `weighted_L1((P_k−P_{k-1})−(A_k−A_{k-1}))`，k=0 以最近命令为参考，无历史时
  排除；取 Exec16 范围内 motion-valid 步的均值（frame-weighted）。Persistence
  的预测差分为 0，故其 Delta L1 ≈ 目标运动量；捕捉动作变化的模型应低于该基线。

**Raw causal（B0–B4 使用；train bounds）基线诊断（val / blind）**：

| Baseline（raw causal） | Exec16 L1 | Active-motion L1 | Delta Action L1 | active 步占比 | 目标 motion 均值 |
| --- | ---: | ---: | ---: | ---: | ---: |
| persistence（重复 `a_t`） | 0.03994 / 0.04485 | 0.09144 / 0.07707 | 0.00469 / 0.00536 | 0.225 / 0.215 | 0.0047 / 0.0054 |
| copy-state + endpose 命令夹爪 | 0.04449 / 0.04659 | 0.09236 / 0.07747 | 0.00531 / 0.00553 | 0.225 / 0.215 | 0.0047 / 0.0054 |
| copy-state + 实测夹爪 norm | 0.05021 / 0.05487 | 0.09820 / 0.08656 | 0.00584 / 0.00623 | 0.225 / 0.215 | 0.0047 / 0.0054 |

**Old retained legacy（A1/A2 历史锚点，train bounds）**：

| Baseline（legacy retained） | Exec16 L1 | Active-motion L1 | Delta Action L1 |
| --- | ---: | ---: | ---: |
| persistence | 0.04975 / 0.04489 | 0.08245 / 0.06961 | 0.00640 / 0.00573 |
| copy-state + 命令夹爪 | 0.05188 / 0.04641 | 0.08344 / 0.07019 | 0.00700 / 0.00591 |
| copy-state + 实测夹爪 norm | 0.05715 / 0.05437 | 0.08895 / 0.07903 | 0.00757 / 0.00662 |

（均为 val / blind；完整 train/val/blind 数值见
[protocol_metric_baselines.json](results/mini_ablations/v21/p15/protocol_metric_baselines.json)。）
Persistence 在 active 步上的误差显著高于总体（如 raw val 0.0914 vs 0.0399），说明
“保持不动”在静止帧占多数时的平均误差会掩盖运动控制不足；因此 A3/B0–B4 的结论
必须同时检查这些指标。

## 3. A3：相对关节动作、独立夹爪头与事件监督

### 3.1 设计（A3.1）

- **手臂相对增量（12D）**：对动作块起始的实测关节 `q_t^measured`
  （14D 实测 `[left_arm6, left_gripper_norm, right_arm6, right_gripper_norm]`），
  在 train action bounds 归一化空间定义
  `Δ = normalize(a_arm) − normalize(q_t^arm)`（仅 12 个手臂坐标）；head 输出
  归一化增量，解码 `normalize(â_arm) = normalize(q_t^arm) + Δ̂`，再与夹爪绝对
  通道拼回 14D、denormalize 得到绝对动作。**不做逐步积分**，所有未来步都相对
  同一块起始 `q_t`；delta 用 action bounds 缩放（等价于固定线性缩放后的 raw
  delta，与现有归一化损失口径一致，不引入独立 delta 统计）。
- **零残差初始化**：相对手臂输出行/层初始化为 0，使初始预测的手臂动作=当前实测
  关节（保持姿态），gripper 行正常初始化；B2/B3/B4 默认 `arm_zero_init: true`。
- **夹爪保持绝对命令**：不对 gripper 做 delta；夹爪存在机械限位/接触滞后
  （命令 0 时实测可停在 norm=0.1818），且状态 30D 同时含命令与实测 norm。
- **B3/B4 独立夹爪头**：`GripperHead` 为独立 MLP（默认 hidden `[512,512]`，
  输入 joint），输出 32×2 绝对夹爪命令；与手臂 trunk 参数/梯度分离。事件头
  共享夹爪 trunk，输出 32×4 logits `[left_open, left_close, right_open, right_close]`。
- **分组损失**：B3/B4 使用
  `L_action = L_arm_mean(12 维均值) + λ_g·L_grip_mean(2 维均值)`，`λ_g=1.0`
  （等误差名义夹爪份额从共享加权头的 3.23% 提高到 50%；每维系数为 arm 的
  6×，相对 B2 的 0.2 为 30×。**更正**：P1.5 原文曾误写为 `2/(12+2)=14.3%`，
  把按 12/2 维分别取均值的损失当成了 14 维求和；实际实现以代码和
  `losses.py` 为准，V2.2 已更正）；B4 另加
  `λ_e·L_event`（λ_e=0.5，BCEWithLogits，pos_weight=20，因为 gripper 事件约
  3.4 次/1000 步，正类极稀疏）。B2 使用原共享 32×14 头 + 原 gripper weight=0.2，
  以隔离“相对手臂参数化”效应；B3 再加独立夹爪头与分组损失；B4 再加事件监督。
- **事件目标**：命令 raw ≥0.5 视为 open（与 detailed_eval 一致）；chunk 内
  step k 的前一状态为 k=0 的 history 命令、k>0 的上一目标步；事件=prev→target
  的开/关跳变；无 history 时 step0 事件 mask 掉。t=0 的 history=a_0 现在有效，
  因此 B4 的 step0 事件也被监督。事件损失用于 current 与 next 两个分支（与
  action/next 损失一致），仅作辅助监督；**推理仍用夹爪命令头的 32×2 输出**，
  detailed_eval 的事件 F1 基于预测夹爪命令阈值跳变（±1 步匹配），不是事件头
  logits 直接评估。
- **JEPA 条件不变**：仍以 GT normalized 绝对动作块 `a_{t+1..t+32}` 条件化
  dynamics；不把 delta 当世界模型条件，保持与 B0/B1 可比。
- **B0–B4 对照**（全部 raw causal、no_language、3 epochs、seed 8、同预算）：

| 实验 | 状态 | 手臂动作表示 | 夹爪头 | 事件损失 | 配置 |
| --- | --- | --- | --- | --- | --- |
| B0 | A1 History（16D，无 qpos） | 绝对（原共享头） | 原共享（w=0.2） | 无 | `B0_causal_no_language.yaml` |
| B1 | A2 History+Qpos（30D） | 绝对 | 原共享（w=0.2） | 无 | `B1_causal_qpos_no_language.yaml` |
| B2 | A2 History+Qpos | 相对（零残差，共享 32×14 头） | 原共享（w=0.2） | 无 | `B2_causal_relarm_no_language.yaml` |
| B3 | A2 History+Qpos | 相对 | 独立 32×2 头 | 无 | `B3_causal_split_no_language.yaml` |
| B4 | A2 History+Qpos | 相对 | 独立 32×2 头 | 有（λ_e=0.5） | `B4_causal_event_no_language.yaml` |

（B5 误差感知 qpos 未在本轮启动；A2 回放 qpos 误差 mask/加权是 P2 选项，见 §8。）

### 3.2 训练与离线结果

**训练概况**（全部 raw causal、no_language、3 epochs、seed 8；训练计算时间 =
各 epoch `epoch_seconds` 之和，B0–B3 期间同时跑 2–3 个 job，故含资源竞争；
B1 的 stage3 在 stage2 后因一次 `CUDA error: unknown error` 从
`checkpoint_epoch_2.pt` 恢复，实际 stage3 用时 1418 s，`metrics.jsonl` 已含
stage1–3）：

| Run | State / 动作表示 / 夹爪 / 事件 | 3-epoch 训练计算时间 | 最佳 epoch | 最佳 val action L1 | 最后 epoch val action L1 |
| --- | --- | ---: | ---: | ---: | ---: |
| B0 | 16D A1 history / 绝对 / 共享头 w=0.2 / 无 | 59.5 min | stage3/e3 | 0.17407 | 0.17407 |
| B1 | 30D A2 history+qpos / 绝对 / 共享头 w=0.2 / 无 | 62.0 min | stage3/e3 | 0.17595 | 0.17595 |
| B2 | 30D / 相对手臂（共享 32×14 头，零残差） / 共享 w=0.2 / 无 | 72.2 min | **stage1/e1** | **0.11579** | 0.11614 |
| B3 | 30D / 相对手臂 / 独立 32×2 头（λ_g=1） / 无 | 60.6 min | stage3/e3 | 0.12428 | 0.12428 |
| B4 | 30D / 相对手臂 / 独立 32×2 头（λ_g=1） / 事件 BCE λ_e=0.5 | 49.2 min | **stage1/e1** | 0.12046 | 0.12436 |

其中 B2、B4 按验证 action L1 选出的最佳 checkpoint 是 **epoch 1**（后续
stage2/3 微调未改善验证 L1）；B0/B1/B3 最佳为 stage3。B2/B4 的“早期即达最佳”
与相对残差零初始化有关：大部分收益在 stage1 已获得，后续全量解冻未带来额外
收益。

**Val（turn_switch，4,722 frames；frame-weighted；越低越好）**

| Variant | Exec16 L1 | Active-motion L1 | Delta Action L1 | Prefix1 L1 | Full32 L1 | raw16 MAE | Gripper16 MAE | Event F1 (P/R) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| B0 A1 history (16D) | 0.1347 | 0.1472 | 0.0449 | 0.1119 | 0.1723 | 0.1414 | 0.1213 | 0.0000 (0.000/0.000) |
| B1 A2 history+qpos (absolute) | 0.1336 | 0.1553 | 0.0443 | 0.1093 | 0.1742 | 0.1440 | 0.1301 | 0.0009 (0.001/0.003) |
| B2 relative arm (shared head) | **0.0667** | **0.1087** | 0.0120 | 0.0184 | **0.1146** | **0.0756** | 0.1111 | 0.0014 (0.001/0.009) |
| B3 relative arm + split gripper | 0.0705 | 0.1243 | **0.0109** | **0.0166** | 0.1230 | 0.0782 | **0.0811** | 0.0000 |
| B4 B3 + event loss | 0.0718 | 0.1191 | 0.0118 | 0.0185 | 0.1192 | 0.0801 | 0.0930 | 0.0011 (0.001/0.006) |
| *ref: raw causal persistence* | *0.0399* | *0.0914* | *0.0047* | *0.0049* | *0.0747* | – | – | *0.0000* |
| *ref: raw causal copy-state + cmd gripper* | *0.0445* | *0.0924* | *0.0053* | *0.0095* | – | – | – | – |

**Blind（click_alarmclock / place_a2b_right / handover_mic，22,759 frames；
frame-weighted）**

| Variant | Exec16 L1 | Active-motion L1 | Delta Action L1 | Prefix1 L1 | Full32 L1 | raw16 MAE | Gripper16 MAE | Event F1 (P/R) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| B0 A1 history (16D) | 0.0967 | 0.1065 | 0.0228 | 0.0717 | 0.1218 | 0.1019 | 0.0809 | 0.0995 (0.106/0.094) |
| B1 A2 history+qpos (absolute) | 0.0942 | 0.1013 | 0.0230 | 0.0684 | 0.1198 | 0.0983 | 0.0845 | 0.1000 (0.107/0.094) |
| B2 relative arm (shared head) | **0.0488** | **0.0576** | 0.0078 | 0.0104 | **0.0774** | **0.0540** | 0.0751 | 0.0823 (0.080/0.084) |
| B3 relative arm + split gripper | 0.0500 | 0.0600 | **0.0075** | **0.0095** | 0.0797 | 0.0543 | **0.0587** | **0.1408** (0.140/0.141) |
| B4 B3 + event loss | 0.0542 | 0.0602 | 0.0083 | 0.0110 | 0.0819 | 0.0589 | 0.0687 | 0.1033 (0.095/0.113) |
| *ref: raw causal persistence* | *0.0449* | *0.0771* | *0.0054* | *0.0056* | *0.0742* | – | – | *0.0000* |
| *ref: raw causal copy-state + cmd gripper* | *0.0466* | *0.0775* | *0.0055* | *0.0080* | – | – | – | – |

（`gripper` 为 Exec16 的 raw MAE；Event F1 为 detailed_eval 的重叠窗口统计，
整段 episode 拼接口径见 §4。
参考基线均由 `protocol_metric_baselines.py` / `timing_audit.json` 在 train
action bounds 下计算；prefix1 对 persistence/copy-state 取 raw causal
first-step masked L1。）

### 3.3 分任务、夹爪事件与扩展诊断

**任务均衡与分任务 Exec16（blind）**：

| Variant | Exec16 task-eq | click_alarmclock | place_a2b_right | handover_mic | 最大/最小任务比 |
| --- | ---: | ---: | ---: | ---: | ---: |
| B0 | 0.0843 | 0.0603 | 0.0542 | 0.1384 | 2.55× |
| B1 | 0.0820 | 0.0549 | 0.0582 | 0.1329 | 2.42× |
| B2 | **0.0435** | **0.0289** | 0.0385 | 0.0632 | 2.19× |
| B3 | 0.0446 | 0.0340 | **0.0314** | 0.0683 | 2.18× |
| B4 | 0.0477 | 0.0339 | 0.0344 | 0.0749 | 2.21× |

- **相对手臂（B2）在两个 split 上都把误差约减半**：val Exec16 −50.1%、blind
  −48.2%（相对 B1）；Prefix1 降 83–85%。分任务上，B2 把最难的
  `handover_mic` 从 B1 的 0.1329 降到 0.0632，把 `click_alarmclock` 从
  0.0549 降到 0.0289；`place_a2b_right` 0.0385（B3 进一步 0.0314）。所有任务
  task-equal 0.0435，较 B1 0.0820 约减半。这不是单一任务拉动的平均值。
- **相对手臂对运动段也有收益，但尚未完全超过持久性**：B2 的 Active-motion
  L1 val 0.1087（B1 0.1553、persistence 0.0914）、blind 0.0576（B1 0.1013、
  persistence 0.0771）——blind 上已优于 persistence，val 上仍略差；Delta
  Action L1 val 0.0120 / blind 0.0078 比 B1 的 0.0443 / 0.0230 改善
  66–73%，但仍高于 persistence 的 0.0047 / 0.0054。因此 B2 并非“完全复现
  保持不动”，但在动作变化量的预测上仍不如零变化参考。B2 的 Exec16 仍为
  persistence 的 1.67×（val）/1.09×（blind），Full32 为 1.53×/1.04×。
- **独立夹爪头 + 分组损失（B3）是夹爪方向的明确收益，但有整体代价**：
  gripper16 MAE 从 B2 的 0.1111→0.0811（val，−27%）、0.0751→0.0587
  （blind，−22%）；blind detailed 事件 F1 0.0823→0.1408，整段 episode
  拼接事件 F1（teacher history）0.1110→0.1975、self history 0.0436→0.0837。
  `place_a2b_right` 事件 F1 0.0905→0.2429；`handover_mic` 0.0845→0.1062；
  但 `click_alarmclock` 事件 F1 0.0593→0.0243 变差。代价是 val Exec16
  +5.8%、Active +14.3%、Full32 +7.3%；blind Exec16 +2.4%、Active +4.2%。
  另外 B3 训练/验证 JEPA MSE（val 0.50–0.57，stage1–3）显著高于 B0/B1/B2
  （0.04–0.12），说明分组损失/独立夹爪头改变了共享表示的目标动力学；本报告
  不以 JEPA MSE 作为 A3 优劣依据。
- **事件 BCE 辅助损失（B4）没有转化为事件收益**：B4 blind detailed 事件 F1
  0.1033、整段拼接（teacher/self）0.1323/0.0502，均低于 B3 的
  0.1408/0.1975/0.0837；gripper16 MAE 0.0930/0.0687 也差于 B3 的
  0.0811/0.0587；Exec16 0.0718/0.0542 略差于 B3 的 0.0705/0.0500。事件头
  在推理中并未使用（仅作辅助损失），λ_e=0.5、pos_weight=20 的设置下未带来
  表征层面的时序收益。B4 的自身历史 Exec16 退化幅度最小（+6.2%/+6.2%，但
  其 best 为 epoch1、训练量较少，不能单独归因于事件损失）。
- **所有模型的 val 事件 F1 仍≈0**：B0–B4 在 `turn_switch` 上 detailed 事件 F1
  为 0–0.0014；整段 episode 拼接后 val 事件 F1 也全为 0（48 target events，
  teacher/self 均有 48–161 个预测事件）；blind 拼接事件 F1 在 teacher history
  下最高为 B3 0.1975，self history 下仅 0.0837。**夹爪开合时机仍是明显瓶颈**，
  且 self history 下显著退化（gripper MAE16 约翻倍，arm MAE16 基本不变）。

### 3.4 结论与限制

- **A3.1 相对手臂动作是可复现的有效改动（在本协议下）**：B2 相对 B1 的
  Exec16 约减半、Prefix1 降 83–85%、Delta 降 66–73%；blind Active-motion
  0.0576 已优于 persistence 0.0771。关键是参考点是**块起始实测 qpos `q_t`**
  （因果 protocol 下 `q_t≈a_t` 是上一状态而非已执行目标），因此不是旧协议
  `a_t−q_t≈0` 的近零残差泄漏；但零残差初始化仍使模型接近“保持当前姿态”的
  persistence 归纳偏置，必须结合 Active/Delta/自身历史一起看。即使如此，B2
  仍落后 persistence 的 val Exec16（1.67×）、Delta（2.6×）与 Full32（1.53×），
  尚不能宣称跨过 persistence。
- **独立夹爪头是夹爪/事件方向的首选，B2 是整体动作指标的首选**：B3 的
  gripper MAE 改善 22–27%、blind 拼接事件 F1（teacher）0.1975 为 B0–B4 最高，
  代价是 Exec16 +2–6%；若目标是最小化整体 Exec16/Active，B2 更优。B4 的
  事件损失目前未显示收益，且略伤 gripper/Exec16；不推荐按当前超参继续。
- **自身历史稳定性**：B0/B2/B3/B4 的 blind Exec16 在 self-history 下分别
  退化 +37.8% / +17.8% / +8.6% / +6.2%；相对手臂与独立夹爪头显著减缓了误差
  累积（gripper MAE16 仍约翻倍）。B3 在 teacher history 下的拼接事件 F1
  0.1975 降到 self 0.0837，说明**用专家历史评估夹爪时机会高估部署能力**。
- **结论强度与限制**：单 seed、3 个训练任务、3 epochs、一个验证任务
  （turn_switch）；B2/B4 的最佳 checkpoint 是 epoch1；未做多 seed 复验
  （按计划应先初筛后复验）；B3/B4 的 JEPA MSE 异常高但动作指标仍改进，说明
  辅助损失与共享表示存在 trade-off；所有结果均为离线示范预测，**不是闭环
  成功率**。下一步可优先对 B2/B3 做多 seed 复验、误差感知 qpos（B5）与
  full-episode 事件 F1 的阈值/类别平衡调整，再进入参考 RT 闭环。
- **没有把旧协议的“首步近零残差”带入 A3**：旧协议下 `a_t−q_t≈0`（同帧同命令）；
  新 causal 协议参考 `q_t` 是 `a_t` 的响应、目标第一步是 `a_{t+1}`，raw causal
  persistence 首步误差 val 0.00485 / blind 0.00563，说明首步有真实运动。
  B2 的 Prefix1 0.0184/0.0104 并非由零残差伪装出的“完美首步”（其仍高于
  persistence 首步 0.00485/0.00563），且 blind Active-motion L1 优于
  persistence，支持相对手臂在运动段有真实收益；但 Delta 仍落后 persistence，
  说明其预测动作变化量尚不够准确。

## 4. A1 自身历史离线分块 rollout 探针

`experiments/robotwin_v2/self_history_rollout_probe.py` 对每个 episode 以 16 步为
块 rollout（不回放环境，仅在示范观测上前向）：

- block 0 使用 cache 中的初始 history（旧 retained A1 在 t=0 mask=False；causal
  raw 在 t=0 使用 `a_0`，mask=True）；
- 后续 block 的观测为 retained/raw `t+16k`；`self_history` 模式用上一块第 16 个
  执行动作（预测 raw `chunk[15]`）作为自身历史，`teacher_history` 用数据集中的
  专家最近命令；每块只评估实际执行的 16 步（Exec16），记录首步 L1、Full32 L1、
  arm/gripper MAE 与按块/任务的误差累积。
- 需要强调：这是**离线、示范观测**上的误差累积测量，不是环境闭环；旧 retained
  协议的 16 帧≈16.6–18 raw 步（val 丢帧更多），与真实 16 步部署仍有差别；causal
  raw 协议的 16 帧正好 16 raw 步。部署时每 16 步才重新规划，teacher-forced
  离线逐帧评估不等价于自历史。

**A1（旧 retained 协议）结果**（`self_history_rollout_A1.json`；16 步执行块；val 48
episodes / blind 149 episodes；离线示范观测）：

| Variant | Split | Mode | blocks | Exec16 L1 | First-step L1 | Full32 L1 | Arm MAE16 | Gripper MAE16 | 整段 episode 事件 F1 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `full_v2_prev_action` | val | teacher | 48×5 | 0.16728 | 0.12512 | 0.22393 | 0.1982 | 0.1310 | 0.000 |
| `full_v2_prev_action` | val | self | 48×5 | 0.20642（+23.4%） | 0.15762 | 0.26501 | 0.2419 | 0.1843 | 0.000 |
| `full_v2_prev_action` | blind | teacher | 149×13 | 0.10363 | 0.08098 | 0.13190 | 0.1162 | 0.0947 | 0.1153 |
| `full_v2_prev_action` | blind | self | 149×13 | 0.13872（+33.9%） | 0.12000 | 0.16230 | 0.1591 | 0.1272 | 0.1127 |
| `full_v2_prev_action_no_language` | val | teacher | 48×5 | 0.13266 | 0.11092 | 0.18620 | 0.1457 | 0.1299 | 0.000 |
| `full_v2_prev_action_no_language` | val | self | 48×5 | 0.16963（+27.9%） | 0.13334 | 0.22936 | 0.1882 | 0.2137 | 0.000 |
| `full_v2_prev_action_no_language` | blind | teacher | 149×13 | 0.09770 | 0.07307 | 0.12676 | 0.1070 | 0.0817 | 0.0701 |
| `full_v2_prev_action_no_language` | blind | self | 149×13 | 0.12261（+25.5%） | 0.09947 | 0.14811 | 0.1365 | 0.1115 | 0.0370 |

按 block 的 Exec16 L1（teacher → self；block 0 两者相同）：

- `full_v2_prev_action` val：b0 0.0907 → b1 0.1396→0.1772 → b2 0.2035→0.2646 →
  b3 0.2128→0.2662 → b4 0.1956→0.2404。
- `full_v2_prev_action` blind：b0 0.0508；b1 0.0510→0.0635；b4 0.0650→0.0713；
  b8 0.2138→0.2865；b9 0.2207→0.3490；b12 0.2079→0.3527（self 为 teacher 的
  1.70×，block0 的 6.9×）。
- `full_v2_prev_action_no_language` val：b0 0.0807 → b1 0.1316→0.1635 → b2
  0.1737→0.2303 → b4 0.1345→0.1729。
- `full_v2_prev_action_no_language` blind：b0 0.0509；b1 0.0558→0.0693；b8
  0.1835→0.2651；b9 0.1830→0.2920；b12 0.1635→0.1920（self 为 teacher 的 1.17×，
  block0 的 3.77×）。

**因果 raw B0–B4 的同类结果**（`self_history_rollout_B0.json` / 后续文件）：

| Variant | Split | teacher Exec16 | self Exec16 | Δ(self/teacher) | Arm MAE16 T→S | Gripper MAE16 T→S | 整段事件 F1 T→S |
| --- | --- | ---: | ---: | ---: | --- | --- | --- |
| B0（causal A1） | val | 0.12893 | 0.17566 | +36.2% | 0.1405→0.1993 | 0.1243→0.1946 | 0→0 |
| B0（causal A1） | blind | 0.09288 | 0.12797 | +37.8% | 0.1024→0.1435 | 0.0792→0.1276 | 0.0711→0.0711 |
| B2（relative arm） | val | 0.07042 | 0.08358 | +18.7% | 0.0749→0.0794 | 0.1143→0.2688 | 0→0 |
| B2（relative arm） | blind | 0.04924 | 0.05801 | +17.8% | 0.0522→0.0560 | 0.0724→0.1529 | 0.1110→0.0436 |
| B3（+split gripper） | val | 0.07228 | 0.07986 | +10.5% | 0.0813→0.0865 | 0.0802→0.1377 | 0→0 |
| B3（+split gripper） | blind | 0.04931 | 0.05357 | +8.6% | 0.0538→0.0556 | 0.0545→0.0925 | 0.1975→0.0837 |
| B4（+event loss） | val | 0.07497 | 0.07962 | +6.2% | 0.0827→0.0848 | 0.0986→0.1465 | 0→0 |
| B4（+event loss） | blind | 0.05363 | 0.05697 | +6.2% | 0.0578→0.0585 | 0.0654→0.1023 | 0.1323→0.0502 |

- **自身历史下，相对手臂很稳定、夹爪很脆弱**：B2/B3/B4 的 blind arm MAE16 在
  teacher→self 下几乎不变（+1–7%），gripper MAE16 却约翻倍（0.0724→0.1529、
  0.0545→0.0925、0.0654→0.1023）；A1 绝对模型则是 arm 与 gripper 都明显变差
  （arm 0.1162→0.1591、gripper 0.0947→0.1272）。因此 B2–B4 的 Exec16 自历史
  退化仅 +6–19%，而 A1/B0 为 +25–38%。
- **blind 后半段（block 10–14）的 Exec16 teacher→self**：B0
  0.162→0.299、0.146→0.262、0.148→0.213、0.159→0.189、0.082→0.114；
  B2 0.089→0.113、0.034→0.069、0.029→0.067、0.065→0.105、0.013→0.052；
  B3 0.081→0.136、0.036→0.071、0.029→0.049、0.062→0.069、0.019→0.019；
  B4 0.125→0.145、0.045→0.082、0.034→0.066、0.076→0.083、0.012→0.014。
  block14 只有 13 个短 episode 样本，数值波动大；但 B0 在 block10–12 的自身
  历史误差明显放大，而 B2–B4 除个别 block 外保持在接近 teacher 的水平。
- **整段事件 F1（blind）在 teacher history 下 B3 最高（0.1975，tp/fp/fn =
  80/432/218），但 self history 下降到 0.0837（41/641/257）**；B2 从 0.1110
  降到 0.0436，B4 从 0.1323 降到 0.0502，B0 维持 0.0711。val 全部为 0
  （48 target events）。夹爪时机在自身历史下仍是主要瓶颈。

### 4.1 解释

1. **自身历史误差确实累积，且夹爪/事件对自身历史更敏感**：A1 full 的 blind
   Exec16 从 teacher 0.1036 增至 self 0.1387（+33.9%），val 0.1673→0.2064
   （+23.4%）；no_language blind 0.0977→0.1226（+25.5%）。到后半段（block 8–12），
   self 的误差为 teacher 的 1.2–1.7×，相对 block 0 达 3.8–6.9×。这解释了为何
   teacher-forced 离线逐帧指标会高估部署稳定性，也说明 A1 的“离线收益”必须在
   自历史条件下重新验证；本轮因果 B0–B4 的 self-history 结果见上表，不能只报
   teacher 指标。因果协议下，B0（绝对 A1）blind Exec16 同样 +37.8%
   （0.0929→0.1280），而 relative arm 的 B2/B3/B4 仅 +17.8%/+8.6%/+6.2%；
   相对手臂显著抑制了自身历史误差累积。但**夹爪**没有同步受益：B2–B4 的
   gripper MAE16 在 self history 下约翻倍，导致 blind 整段事件 F1 从
   B3 teacher 的 0.1975 降到 self 的 0.0837。
2. **整段拼接事件 F1 揭示了重叠窗口统计看不到的问题**：A1 full blind 的事件 F1
   在 teacher/self 下为 0.115/0.113（tp 47→31，fp 470→221，fn 251→267）：自身
   历史使预测更保守、误报减少，但漏报增加；no_language 从 0.0701 降至 0.0370
   （tp 27→12）。val 两个变体在两种模式下事件 F1 均为 0（tp=0），与旧
   detailed_eval 的 val 事件 F1=0 一致。整段拼接口径只对每个 episode 的每个执行
   步统计一次，不会因重叠窗口放大 FP/FN，后续 G0–G3 夹爪比较以此为主。
3. **限制**：离线探针仍使用示范观测（不执行动作、不改变场景）、每 16 步只取一个
   观测；retained 旧协议的 16 帧≈16.6–18 raw 步（val 更多），所以旧 A1 的
   by-block 误差曲线不能直接与 causal raw 对齐；self-history 只是用自己上一块
   第 16 个动作作为历史，并未模拟动作执行误差对后续观测的影响。它能量化历史
   误差累积与事件拼接，不能替代环境闭环。
4. **B2/B4 的 best checkpoint 是 epoch1**，它们的 self-history 退化较小可能部分
   反映训练阶段较早（更接近零残差初值），不一定全是结构优势；B3（best stage3）
   在 Exec16 退化和 gripper 事件上仍显示相对优势。需多 seed/相同最佳 epoch
   规则复验后再下强结论。

## 5. A2 30D 在线观测推理接口

- `V2Inference` 新增 `robot_state_and_qpos(observation)`：
  - 旧 16D 策略（`per_arm_dim=8`）：用 `observation_pose(observation["endpose"])`，
    不要求 qpos，行为不变。
  - A2/A3 策略（`per_arm_dim=15`，30D）：优先读 `observation["state30"]`（per-arm
    `[endpose7, gripper_cmd1, arm_qpos6, measured_gripper_norm1]` ×2，与训练 cache
    布局一致；qpos14 从槽位 8:15 与 23:30 提取）；否则读
    `observation["qpos"]`（14D 实测或 mapping，键 `left_arm`/`right_arm`/
    `left_gripper_norm`/`right_gripper_norm`），用 endpose16 拼成
    `[state16[:8], qpos[:7], state16[8:], qpos[7:]]`；两者都缺失时给出明确
    `ValueError`，不再出现 16D vs 30D 的隐式形状错误。
  - 将 `current_qpos` 传入 `policy.predict`，供 A3 相对手臂解码使用；`predict`
    接受并忽略 `future_qpos`。
- `inference.py` 的 causal 首帧 history seeding 见 §1.4；A2 旧 checkpoint
  (`action_shift=0`) 保持首帧 mask=False。
- 真实验证（CPU）：
  - 直接加载 `full_v2_prev_action_qpos/best.pt`，构造含 `state30` 的 observation，
    `V2Inference.predict_chunk` 输出 `(32,14)`、全 finite；去除 state30/qpos 后
    得到明确报错（`This checkpoint expects a 30D A2/A3 state...`）。
  - raster harness 1-trial（非参考、A2 旧时序 checkpoint，click_bell clean
    seed0，limit=350，horizon=16）：`full_v2_prev_action_qpos` state30 模式 48 步
    `eval_success=True`；`full_v2_prev_action_no_language_qpos` 350 步达到 limit、
    `eval_success=False`；同一 primary checkpoint 的 `state30` 与 `qpos` 两种输入
    产生相同的 48 步轨迹与动作范围（动作均 finite）。详见
    [RASTER_CLOSED_LOOP.md](RASTER_CLOSED_LOOP.md) §8 与
    `results/raster_eval/raster_closed_loop_v2_a2*.json`。
  - **边界**：这些是 raster 非参考渲染 + 旧时序 checkpoint 的单 trial 接口/协议
    验证，不是 RT benchmark，也不是策略质量或成功率结论。
- A3 路径验证（同一 raster harness）：`B3_causal_split_no_language/best.pt` 与
  `B4_causal_event_no_language/best.pt`（B4 best=epoch1，与最终 best 一致）各跑
  350 步，全部 finite、无异常；`V2Inference` 的 `history_at_start` 首决策从
  `joint_action.vector` 精确 seed（差值 0.0、mask=True），后续使用自己执行的
  动作；`current_qpos`（14D）每次刷新均传入，relative arm 解码回绝对命令后
  范围正常；独立夹爪头输出正常。两 trial 均未触发 `eval_success`（350 步
  limit）；事件头在推理中未使用（仅辅助损失）。仍为非参考协议验证，不能推断
  RT 成功率或模型优劣。
- 单测覆盖：A2/A3 30D 推理的 `state30`、`qpos` 两种构造、缺失报错、相对手臂
  零残差解码、causal 首帧 history seeding 与 legacy 行为。

## 6. WSL Raster 闭环开发验证（非参考 RT）

完整报告见 [RASTER_CLOSED_LOOP.md](RASTER_CLOSED_LOOP.md)，快照自独立子任务
（task-11）的 `/home/weiqi/robotwin_work/RASTER_CLOSED_LOOP.md`；harness 副本在
`experiments/robotwin_v2/raster/`，机器可读结果在
`experiments/robotwin_v2/results/raster_eval/`。

**声明**：全部结果来自 `/home/weiqi/RoboTwin-raster`（shader 从 `rt` 改为
`default`、Mesa lavapipe CPU Vulkan），是**非参考渲染**。任何 `eval_success`/
步数/动作值只用于开发与协议验证，**不是 RT benchmark 成绩，也不能推断 V2 策略
在参考 RT 模拟器上的成功率/可用性**。

已验证要点：

- raster 真实渲染 head/front/left/right 四相机 240×320×3 uint8 RGB，非空白、
  场景结构正确；静态场景两次 `get_obs` 的 head MAE=0.0；与参考 RT HDF5 row0
  帧相比光照/阴影域差明显（head mean ≈230 vs RT ≈243–246，像素 MAE ≈14.8/255），
  因此 raster 成功不能外推为 RT 成功。
- reset = `env.close_env()` + `env.setup_demo`（RoboTwin 无可用 gym reset/step）；
  同对象二次 setup 0.152 s；两次 trial 的 step0/16/32 帧 md5 完全一致。
- 16 步 queue 仅在 queue 空时刷新观测（`take_action_cnt=0,16,32,48`）；obs 调用
  数=loop refresh+成功分支内部 1 次；expert 回放 limit=40 精确停在 40 无 success，
  limit=350 在第 63 步触发 `eval_success=True` 并停止（与参考物理回放一致，仅
  成功判定/物理，不是策略）；`eval_success`、`take_action_cnt`、`plan_success`、
  `stage_success_tag`、`check_success()`、`env.step_lim` 读取均正确。
- A1 checkpoint `full_v2_prev_action_no_language/best.pt`（CPU）1-trial：49 步后
  `eval_success=True`，动作全部 finite；A2 30D 两种输入见 §5。**全部仅为协议
  smoke**；单 seed0、单 trial、click_bell clean。
- A3 causal/relative 路径：B3 与 B4（relative arms + independent gripper head，
  B4 推理不用事件头）各 350 步、无异常、全部 finite；`history_at_start` 精确
  seed、`current_qpos` 22/22 传入、relative 解码回绝对命令范围正常；两 trial
  均未 `eval_success`。详细数据见 [RASTER_CLOSED_LOOP.md](RASTER_CLOSED_LOOP.md) §9
  与 `results/raster_eval/raster_closed_loop_v2_b3.json`、
  `..._b4.json`。**不是 RT benchmark，也不是 B3/B4 优劣/可用性结论**。
- 参考 RT 在 WSL 仍被 `Vulkan Device is not visible to CUDA` 阻塞；正式 RT
  Clean/Randomized/已见/未见评测需原生 Linux + NVIDIA Vulkan，本轮未完成。
- 本轮没有把 raster 结果写入任何 RT benchmark 主表；后续 A3/B3/B4 checkpoint
  可复用 `experiments/robotwin_v2/raster/raster_closed_loop.py`（换 checkpoint 与
  `--state-mode state30`）继续做协议/行为观察，但仍只作 raster 开发证据。

## 7. 测试、复现与文件

- 测试：V2 单测最终 **82 passed**（71 原有 + 1 causal timing + 1 inference seeding
  ... 以提交前实跑为准）；V2 + 旧 Qwen/legacy/robotwin **227 passed**（2 个既有
  multiprocessing fork DeprecationWarning）。裸 `pytest` 仍因可选
  `benchmarks/metaworld` 缺包中断（历史问题）。
- 关键复现命令：
  ```bash
  cd /home/weiqi/Roll-JEPA
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
  # 因果审计 / 基线与诊断
  .venv/bin/python -m experiments.robotwin_v2.action_timing_audit
  .venv/bin/python -m experiments.robotwin_v2.protocol_metric_baselines
  # B0–B4 训练（按序）
  bash scripts/run_v23_causal.sh
  # detailed eval + 摘要 + B0 self-history
  bash scripts/collect_v23_causal.sh
  # A1 legacy self-history
  .venv/bin/python -u -m experiments.robotwin_v2.self_history_rollout_probe \
    --variants full_v2_prev_action full_v2_prev_action_no_language \
    --output experiments/robotwin_v2/results/mini_ablations/v21/p15/self_history_rollout_A1.json
  # V2 单测
  .venv/bin/python -m pytest experiments/robotwin_v2/tests -q
  ```
- 数据（gitignored，可重建）：
  - raw caches `data/robotwin_v2_raw_cache_{train,val,blind}`（25,123 / 4,722 /
    22,759 raw 帧；`episodes.json`、`frames.i32`、`action_state.f32`、
    `qpos_state.f32`、`robotwin_stats*.json`；由 `benchmarks.robotwin.prepare`
    以 `already_cleaned=True` 准备后，运行
    `build_qpos_cache --cache-prefix robotwin_v2_raw_cache_` 生成 qpos）；
  - retained caches `data/robotwin_v2_cache_*` 与 qpos raw
    `data/robotwin_v2_qpos/raw/`（见 [QPOS_COLLECTION.md](QPOS_COLLECTION.md)）。
- 新增/修改代码：`dataloader/robotwin_dataset.py`、`experiments/robotwin_v2/
  action.py`、`losses.py`、`policy.py`、`inference.py`、`detailed_eval.py`、
  `action_timing_audit.py`、`protocol_metric_baselines.py`、
  `self_history_rollout_probe.py`、`build_qpos_cache.py`（`--cache-prefix`）、
  `configs/ablations/B0..B4_*.yaml`、`scripts/run_v23_causal.sh`、
  `scripts/collect_v23_causal.sh`、`raster/` 与测试。
- 报告/结果：本文件、[RASTER_CLOSED_LOOP.md](RASTER_CLOSED_LOOP.md)、
  [TIMING_AUDIT_INDEPENDENT.md](TIMING_AUDIT_INDEPENDENT.md)（独立审计快照）、
  `results/mini_ablations/v21/p15/`（timing_audit.json、
  protocol_metric_baselines.json、self_history_rollout_A1.json、
  self_history_rollout_B0_B2.json、self_history_rollout_B3.json、
  self_history_rollout_B4.json、detailed/、detailed_table.md、
  detailed_summary.json、tables.md 等）、
  `results/raster_eval/`、`results/mini_ablations/train_logs/B*_causal*.txt` 与
  `training_metrics/B*_causal*.jsonl`。

## 8. 下一步（按优先级）

1. **先看因果协议下 B0–B4 的结果**：若 relative arm（B2）或独立夹爪/事件
   （B3/B4）在 Exec16 + Active-motion + Delta Action + 事件 F1 上相对 B0/B1 有
   一致收益，再在多 seed 复验；若没有，不应扩大训练。
2. **夹爪**：若 B3/B4 事件 F1 仍低，下一步做按真实执行块拼接的完整 episode 事件
   F1、开合阶段类别平衡/阈值调优，并把事件头用于推理（例如与命令合并的显式
   开合调度），再评估对闭环成功的影响。当前事件头只是辅助损失。
3. **B5 误差感知 qpos**：按 `endpose_*_pos_err` 做 mask/加权或只对高置信帧训练；
   A2 已显示 qpos 信号被使用但 mixed，需在因果协议下验证。
4. **闭环**：先用原生 Linux + NVIDIA Vulkan 跑参考 RT；三个已见任务
   `click_bell`（按压）、`place_a2b_left`（抓放）、`handover_block`（双臂交接）
   各 10 次配对初始场景；用固定动作队列/协议评估 B0/B2/B3/B4。WSL raster 只继续
   做接口/行为开发验证，不混入 RT 结果。每任务 10 次前先确认自历史 rollout 的
   误差累积是否可接受。
5. **暂缓**：35 任务训练、SigLIP/Qwen 扩容、JEPA 复杂度、语言/技能分解与
   progress head 训练，待基础动作与闭环稳定后再启动；P0 的语言/JEPA 结论不变。
