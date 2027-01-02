# P1.5 独立数据时间因果审计（Roll-JEPA V2 / RoboTwin）

- 日期：2027-01-02（Australia/Perth）
- 审计任务：共享任务 `task-10`（独立审计员 `timing-auditor`）
- 审计对象：`/home/weiqi/Roll-JEPA` @ `19b11edcc3fe0647244c57fb3c4286d4b6577c41`，分支 `experiment/rolljepa-v2`
- 数据：`data/robotwin_v2_cache_{train,val,blind}`、`data/robotwin_v2_qpos`、`data/robotwin_v2_archives`；RoboTwin 代码 `/home/weiqi/RoboTwin`（P0 记录 pinned `5fafb0e`）
- **只读声明**：本审计没有修改 Roll-JEPA 仓库、数据、cache、checkpoint 或 RoboTwin 源码；只新增了 `/home/weiqi/robotwin_work/` 下的审计脚本、中间 JSON 与本报告。`experiments/robotwin_v2/action_timing_audit.py` 与 `results/.../v21/p15/` 是 lead 在本次审计开始前已放置的未跟踪文件，我未修改它们。
- 产物：本报告、`/home/weiqi/robotwin_work/timing_audit_independent.py`、`timing_audit_independent.json`、`timing_audit_independent.log`、`key_numbers.txt`、`timing_audit_summary.txt`。
- **范围限制**：全部数字都是离线数据/基线/诊断；**没有任何策略闭环结果**；copy-state 与 persistence 基线使用专家状态/专家动作，是特权诊断下界，不是可部署策略。qpos 是**回放测量的重构值**，不是原始 episode 内部 bit-exact qpos。
- **并发修改说明**：审计开始时（约 08:56）`git status --short` 仅有 lead 的 `action_timing_audit.py` 与 `results/.../v21/p15/` 未跟踪；审计结束（约 09:12）复查发现工作树另有并发协作者改动：10 个 tracked 文件（`dataloader/robotwin_dataset.py`、`experiments/robotwin_v2/{action,action_history_probe,build_qpos_cache,detailed_eval,inference,losses,policy,qpos_state_probe,train_v2}.py`）及新文件 `configs/ablations/B0_causal_no_language.yaml`…`B4_causal_event_no_language.yaml`、`tests/test_v23_causal_timing.py`、`tests/test_v23_a3_actions.py`、`scripts/run_v23_causal.sh`、`self_history_rollout_probe.py` 等。**这些改动不是本审计所写，也未在本报告中审阅**；本报告所有“当前 V2 代码”结论（A1/A2/next/JEPA）均指 commit `19b11ed` 的已提交内容及审计开始时读取到的版本。若这些并发改动已实现/改变了 §5 的建议，需要按新 diff 另做一次代码复核，不能把本报告对 19b11ed 的代码结论当作对新实现的确认。

---

## 0. 结论摘要（TL;DR）

1. **候选因果定义正确，但只对 raw 协议是精确的**：RoboTwin/HDF5 的 raw row `t` 是“执行当前命令 `a_t` 之后”的同帧观测（row0=setup 初始状态；qpos 回放 offset 0 平均 1.892 mm，显著优于 ±1 的 6.700/7.578 mm）。因此从 row `t` 出发的下一步命令是 `a_{t+1}`，应使用 **π(o_t,q_t,a_t)→a_{t+1..t+32}**（`a_t` 是已执行/当前保持的命令，作为输入合法且可由 drive target 读取）。当前 V2 的 `a_t..a_{t+31}` 目标让模型拟合已经执行的 `a_t`，存在时间泄漏；`a_t` 在首步几乎等于当前测量状态（copy-state 首步臂误差仅 0.00126 rad）。
2. **RGB 与 endpose/qpos 在同一个 `get_obs()` 调用中捕获**：代码顺序为 `_update_render()` → `cameras.update_picture()` → 读 RGB → 读 endpose → 读 drive target（`joint_action`）；`_take_picture()` 在这些捕获点调用。因此由 offset-0 证据 + 代码可**强推断 RGB 也是执行 `a_t` 后的同帧图像**。但本次审计**没有做像素级 RGB 行对齐验证**：WSL 参考 RT 相机被 Vulkan 阻塞；并发 raster 回退探针只验证了单帧 `get_obs` 可渲染（llvmpipe，非参考渲染），尚不能作为 row-aligned RGB 因果证据。
3. **raw→retained 的实际关系**：52,604 raw rows → 44,897 retained（85.35%，丢弃 7,707 = 14.65%）。只丢弃**命令完全静止段（|Δa|<1e-6）的内部帧**，段两端保留；每集首尾帧全部保留；丢弃帧与其前后命令完全相等（本审计复算 0 违例）。但 retained 的“+32”**不是 raw +32**：当前 `future obs at retained t+32` 对应 raw `f_{t+32}`，raw gap 均值/中位/p90 为 **36.79/36/41（train）、36.17/35/38（val）、36.90/36/41（blind）**，只有 2.86%/15.88%/1.43% 恰为 32。当前 32 步 retained action 窗口在 raw 时间上跨度约 **35.64/35.06/35.76**（均为 `f_{t+31}-f_t`，无丢帧时应为 31）。retained 保留率 val 只有 69.46%，最长 gap=24，是三者中最特殊的。
4. **对 lead 复制状态实验的核查**：
   - 复核得到与 lead 一致的 `copy_cmd_gripper` 首步 L1：Train **0.001258→0.008377**、Val **0.000964→0.009288**、Blind **0.002417→0.009029**；但这是 **lead 的 `t+16<end` 严格子集**上的首步 L1，并非全部首步有效窗口。全部首步有效窗口为 Train 0.001193→0.007792、Val **0.002309**→0.009064、Blind 0.002324→0.008587；Val 的 0.000964 低估了尾部窗口（2.40×）。
   - lead 报的 arm MAE **0.001256/0.002225/0.002453 rad** 精确对应**全部首步有效窗口**的 copy-state 首步臂 MAE（不是 lead 的 strict16 子集，也不是 16 步平均）；16 步 strict 窗口的臂 MAE 实际为 **0.0594/0.0683/0.0559 rad**。因此“arm MAE + L1”来自不同 frame 子集，16 步 copy-state 远没有 0.001 rad 那么准。
   - **“grip match=1.0”是恒等关系**：所有 raw/retained 行上 `endpose/left_gripper,right_gripper`（state 列 7/15）与 `joint_action/vector` 的 gripper 列（action 列 6/13）**逐位完全相等（max abs diff = 0.0，100%）**；把 endpose gripper 填进 qpos gripper 后，当前窗首步目标恰好就是这一列，所以 exact match 必为 1.0。用实测 gripper norm 时首步 exact match 只有 **15.9%/0.0%/8.7%（T/V/B）**，MAE 0.2155/0.0820/0.1451；**实测夹爪 norm 与命令夹爪不是一回事**（命令 0 时物理停在 norm≈0.1818）。所以该 1.0 不能证明“当前状态≈动作目标”，只是列相同。
   - 真正有信息量的是**下一步**：copy 当前状态对 `a_{t+1}` 首步 L1（retained，命令夹爪）为 0.007792/0.009064/0.008587；使用实测 gripper 时为 0.021461/0.014322/0.017767。当前动作 `a_t` 是已执行命令，把当前窗首步 L1 做到 0.000964 主要是“重复刚执行的命令”，不是预测能力。
5. **口径警告**：已有报告中的 `Exec16`（val 0.04975、blind 0.04489 for persistence `a_t`）是 **逐帧 valid-step 平均后再按 frame 等权的 masked 指标**，不是“所有 16 步都有效的窗口”指标，也不是 micro 指标。本审计复算：保留该 masked frame-weighted 口径时，旧 current persistence 为 0.047473/0.049754/0.044888（T/V/B，与报告 val/blind 精确一致）；**完整 16 步窗口**为 0.052003/0.061197/0.048489；**micro** 为 0.049757/0.055165/0.046939。完整 32 步窗口 vs 已有 full-chunk 指标差异更大（val 0.148850 vs 0.096848）。lead 脚本中的 `strict = t+16<end` 对 offset=0 还额外排除了每集最后一个完整 16 步窗口（应为 `t+15<end`）；其 `exec16_l1_masked` 是 micro，不是报告的 Exec16。后续所有比较必须先固定口径。
6. **A1/A2 现状**：
   - `dataloader/robotwin_dataset.py` 当前 A1 的 `previous_action` 是 retained `a_{t-1}`（t=0 为 mask=False 的零向量），`next_previous_action` 是 `a_{t+31}`；按 row-post 语义，观测 retained row `t` 时**最近已执行命令是 `a_t`**，未来观测 row `t+32` 时最近已执行是 `a_{t+32}`。当前两个 history 都**晚了一步**。`a_{t-1}` 与 `a_t` 的差异不可忽略：均值 0.00750/0.00760/0.00722 rad（T/V/B），29.6%/36.4%/30.1% 的帧逐帧平均臂差 >0.01 rad，最大 0.139/0.124/0.278 rad。t=0 的 `a_0` 并非零向量：所有 345 集的 `a_0 = [0,0,0,0,0,0,1,0,0,0,0,0,0,1]`（双臂 home target，双夹爪 open=1.0）；当前 mask 把初始 gripper open 命令丢掉了。
   - 在线 `V2Inference`（inference.py:182-192, 269）在每次 `step()` 把最后弹出的动作存为 `_previous_action`；执行后新观测处它恰好是**当前 row 的已执行命令**，与 A1 **离线训练的 `a_{t-1}` 语义不一致**。修复为 `previous_action=a_t` 后离线/在线才一致。
   - A2 的 30D 状态与 qpos_state 对齐正确（qpos 本身是 row t 后验实测，不是未来泄漏）；但 A2 是在旧目标上训练的，且 `inference.py:176` 目前只构造 16D `observation_pose(endpose)`，**在线 30D A2 状态未接线**；需要扩展状态构造并匹配重训。
7. **协议建议**：严格物理时间语义应采用 **raw 协议**（需要按 raw 行重建 cache/索引，或至少为 JEPA/next 补齐 raw future 帧）；若短期保留 retained cache，则采用**自洽的 retained 协议**：当前 chunk=`a_{r_{t+1}}..a_{r_{t+32}}`、A1 prev=`a_{r_t}`、next chunk=`a_{r_{t+33}}..a_{r_{t+64}}`、next prev=`a_{r_{t+32}}`、future obs 仍为 `r_{t+32}`、JEPA action condition=当前（新的）action chunk；并在报告中明确 32 retained 步≈36–37 raw 步。retained 丢帧对**动作标签值**的近似误差不大（首步标签与 raw `a_{t+1}` 100% 相同；32 步平均臂 MAE 0.0069/0.0204/0.0081 rad，平均加权 L1 0.0070/0.0176/0.0084），但对**物理时间跨度/JEPA horizon** 影响实质（~+4.8 raw 步）。混合协议（retained 观测 + raw 目标）只适合作诊断；正式训练 JEPA/next 还需 raw future 观测，否则不自洽。
8. **所有已有 A1/A2/A0 模型结果都是 legacy 协议下的结果**，不能直接与新因果 persistence 比较；需要匹配重训基线、A1、A2、消融。已有 A1 的“历史有用”探针仍说明 stale history 携带信息，但不能支撑“提供了正确最近已执行命令”的因果解释；A2 的 val 变差/blind 改善也需在修正目标后重评。**本审计不主张任何闭环结论。**

---

## 1. 方法与可复现命令

### 1.1 独立实现

本审计没有调用 lead 的 `action_timing_audit.py` 来产出数字，而是独立实现：

- 读 `episodes.json`、`frames.i32`、`action_state.f32`、`qpos_state.f32`；读每集原始 HDF5 的 `joint_action/vector` 与 `endpose`（16D，`[left_pose7,left_gripper,right_pose7,right_gripper]`）；读 `robotwin_v2_qpos/raw/<task>/demo_clean/<stem>.npz`。
- 校验：重算 `retained_frames` 与 cache `frames.i32` 是否逐位一致；检查每集首尾帧、丢弃帧是否命令静止、cache→HDF5 与 qpos→npz 一致性、endpose gripper 与 action gripper 恒等、row0 对齐、pilot offset、全量 endpose 误差。
- 结构：保留间隔分布、raw-time gap、三套空间（retained / raw / retained-obs+raw-target 诊断）的标签漂移与条件窗口漂移。
- 基线：三套空间 × offset 0（legacy）/ offset 1（causal）/ offset 32（旧 next 对照）× horizon 16/32 × 多种 predictor；同时给 strict full-window、lead strict、masked frame-weighted、masked micro 四种口径。
- A1 history 与当前 a_t 的差异、在线 inference 代码核对、A2 状态布局核对。

### 1.2 复现命令

```bash
# 在 WSL 中（或 wsl.exe -e bash -lc '...'）
cd /home/weiqi/robotwin_work
/home/weiqi/Roll-JEPA/.venv/bin/python timing_audit_independent.py
# 输出：timing_audit_independent.json（约 0.5 MB）
/home/weiqi/Roll-JEPA/.venv/bin/python extract_key_numbers.py > key_numbers.txt
/home/weiqi/Roll-JEPA/.venv/bin/python summarize_independent.py > timing_audit_summary.txt
```

lead 的预备脚本（未跟踪；本审计只读取其结果用于对照，没有修改或依赖它产出本报告数字）：

```bash
cd /home/weiqi/Roll-JEPA
.venv/bin/python -m experiments.robotwin_v2.action_timing_audit --splits train val blind
# 输出：experiments/robotwin_v2/results/mini_ablations/v21/p15/timing_audit.json
```

代码核对用的关键位置：`/home/weiqi/RoboTwin/envs/_base_task.py`（437–500, 508–525, 840–882, 1407–1477）、`script/collect_data.py`（205–229）、`envs/utils/pkl2hdf5.py`（78–109）、`envs/robot/robot.py`（493–524, 619–659）；`/home/weiqi/Roll-JEPA/dataloader/robotwin_dataset.py`（91–153）、`experiments/robotwin_v2/inference.py`（169–213, 256–270）、`experiments/robotwin_v2/policy.py`（405–593）、`experiments/robotwin_v2/build_qpos_cache.py`、`utils/robotwin_inputs.py`。

---

## 2. RoboTwin 采集顺序与 HDF5 row 语义

### 2.1 代码证据（采样时点）

`envs/_base_task.py`：

- `get_obs()`（437–500）：`self._update_render(); self.cameras.update_picture()`（438–439）之后，才取 `observation`（447–452）、`endpose`（472–483）、`joint_action`（484–494）；其中 `joint_action` 来自 `get_left/right_arm_jointState()`。
- `robot.py:493–506`：`get_*_arm_jointState()` 返回每个 arm joint 的 **`get_drive_target()`**，末尾追加 `get_*_gripper_val()`（命令值）；`get_*_arm_real_jointState()`（508–524）才读 entity qpos（实测）。因此 HDF5 的 `joint_action/vector` 是 **drive target 命令**，不是实测 qpos；`endpose` 的 gripper 也是 `get_*_gripper_val()` 命令。`get_normal_real_gripper_val()`（619–626）证明命令归一化与物理限位不同。
- `_take_picture()`（508–525）：调用 `get_obs()` 后把整个 pkl 存为 `FRAME_IDX.pkl`，`FRAME_IDX += 1`；无任何 offset/对齐后处理。
- `take_dense_action()`（1407–1477）：进入函数先 `_take_picture()`（1420–1421）；循环中先设置 arm/gripper target（1434–1463），再 `scene.step()`（1464）；每 `control_idx % save_freq == 0` 且步进后 `_take_picture()`（1470–1472）；循环结束再 `_take_picture()`（1474–1475）。`move()` 同构：入口 840–841，步进后 876–878，结束 881–882。
- `collect_data.py:205–229`：`setup_demo` → `load_tran_data` → `play_once` → `close_env` → `merge_pkl_to_hdf5_video` → `remove_data_cache`。`pkl2hdf5.py:78–109` 按 `0,1,2,...` pkl 顺序追加成 HDF5 row；行号就是捕获顺序，没有把动作移到下一行。
- archive/README：`README.md:72–84` 只说明 `collect_data.sh` 采集流程，无 row 时序规范；`robotwin_v2_archives/click_bell.zip` 含 2,215 项、`demo_clean`/`demo_randomized` 的 `data/*.hdf5`、`_traj_data/*.pkl`、`seed.txt`、`scene_info.json`；`scene_info.json` 只有 episode 级 `cluttered_table_info/texture_info/info`，`seed.txt` 是 episode→seed 列表（非连续），均**不含逐帧时间对齐字段**。`robotwin_v2_qpos/manifest.json` 明确记录 `alignment_convention`（row0=setup 后；row t=take_action(row t) 后；offset 0）。

### 2.2 独立 qpos 回放对齐验证

用 `data/robotwin_v2_qpos/raw` 的 `endpose_env`（env 实测）对比 HDF5 `endpose`：

| 指标 | 本审计复算 | QPOS_COLLECTION 报告 |
| --- | ---: | ---: |
| pilot 5 集、666 行 offset 0 平均位置误差 | **1.8922 mm** | 1.892 mm |
| offset −1 mean（666 行） | **6.6996 mm** | 6.70 mm |
| offset +1 mean（661 行） | **7.5780 mm** | 7.578 mm |
| best-offset counts (−1/0/+1) | **45 / 387 / 234** | 45 / 387 / 234 |
| 5 个 pilot row0 误差 | **0.000 mm** | 0.000 mm |
| 全量 52,604 行：left mean / max；right mean / max | **0.5109 / 34.49 mm；1.0326 / 51.11 mm** | 0.511 / 34.49；1.033 / 51.11 |
| 全量 >5 mm 行数（left / right） | **254 (0.48%) / 1,639 (3.12%)** | 254 / 1,639 |
| 全量 >20 mm 行数（left / right） | **27 / 679** | 27 / 679 |
| row0（全部 345 集）位置/四元数命令误差 | **pos max 0.000 mm；quat ≤7.2e-8；gripper cmd 0** | 0 |
| 初始 drive target vs HDF5 row0 `a_0` | **max abs diff 0.0** | — |
| 回放 target vs HDF5 action（max，T/V/B） | **3.1e-4 / 3.57e-3 / 2.45e-3 rad** | — |

**结论（时点）**：row0 是 `setup_demo` 后的初始状态，HDF5 row0 的 `joint_action` 是初始 home target；row `t≥1` 是执行 `joint_action/vector[t]` 后的状态，与 HDF5 `endpose` row t 对齐（offset 0），而不是 row t±1。因此 **HDF5 row `t` 的观测/测量状态与 `a_t` 同帧，且状态在 `a_t` 执行之后**；从 row `t` 出发下一条要执行的命令是 `a_{t+1}`。`a_t` 不是“当前观测之后才要执行的动作标签”。

**一个重要的语义区分**：`joint_action/vector` 这个键名容易误导。它保存的是**捕获瞬间机器人当前 drive target**。在采集循环中，图片是在设置 target 并 `scene.step()` 之后（或入口处保持上一 target 时）拍的，因此 row `t` 的 `a_t` 是“已经施加/保持在该帧”的命令；row `t+1` 的 `a_{t+1}` 才是下一段要施加的命令。HDF5 row t 同时包含该帧的图像、endpose、gripper 命令、当前 arm target。

### 2.3 RGB 时点：可推断什么、验证了什么、还缺什么

- **可由代码与 offset-0 证据强推断**：RGB 与 endpose/qpos 在同一个 `get_obs()` 中捕获，顺序是 `_update_render()` → `cameras.update_picture()` → 读 RGB → 读 endpose/action；`_take_picture()` 在动作步进后的同一点保存整包。如果 endpose/qpos 在 row t 是 post-`a_t`，那么同一调用中读出的 RGB 也应该来自 post-`a_t` 的场景状态。即 **RGB 与 qpos 同帧，不是通过动作后才渲染的下一帧**。
- **本次审计没有直接验证的**：像素级 RGB 的行对齐/时序。具体缺口：
  1. qpos 采集人为 `env.get_obs = no-op`，完全跳过渲染；它验证的是 qpos/endpose 的 offset 0，不是 RGB 像素。
  2. WSL 参考 RT 相机被 Vulkan 阻塞（P0 §8.2：`Vulkan Device is not visible to CUDA`）；本审计期间并发的 raster 回退探针（`/home/weiqi/RoboTwin-raster`，`raster_probe_first.log`）仅成功取得单帧 240×320 `get_obs`（llvmpipe，`Render Well`，get_obs 32.93 s），**不是逐行回放—渲染对比，且属非参考渲染**，不能当作 RGB 因果验证或 benchmark 结果。
  3. 要严格证明像素级因果，需要（参考或明确标注的 raster）回放 episode：对每个 row t 执行到 `a_t` 后渲染，比较 HDF5 RGB row t vs 回放渲染 row t / t±1，或至少做 stage/末端位置的图像差异检验。这仍未完成。
- 另：原 episode 的 qpos 不是直接记录的；`joint_action` 是命令，`endpose` 是实测位姿。qpos offset-0 是回放重构验证，少量动态段残差较大（right max 51 mm），但不构成行号偏移（±1 明显更差）。所以“状态在动作后”的结论是稳健的；qpos 数值本身有回放误差。

---

## 3. raw HDF5 行与 cache retained 帧

### 3.1 覆盖、retention 规则与数据完整性校验

`benchmarks/robotwin/prepare.py:20–25` 的 `retained_frames(actions)` 只保留动作静止段两端：`still = max_j |Δa_j| < 1e-6`，`keep[1:-1] = ~(still[:-1] & still[1:])`，首尾永远保留。

本审计独立复算全部 345 集：

| split | episodes | raw rows | retained | dropped | retained% | gap mean | gap max | future obs raw gap mean (p50 / p90 / max) | exact raw +32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| train | 148 | 25,123 | 21,785 | 3,338 | 86.71% | 1.154 | 8 | **36.79 (36 / 41 / 47)** | 2.86% |
| val | 48 | 4,722 | 3,280 | 1,442 | 69.46% | 1.446 | 24 | **36.17 (35 / 38 / 58)** | 15.88% |
| blind | 149 | 22,759 | 19,832 | 2,927 | 87.14% | 1.149 | 8 | **36.90 (36 / 41 / 47)** | 1.43% |
| **total** | **345** | **52,604** | **44,897** | **7,707** | **85.35%** | 1.173 | 24 | **36.81** (n=33,857) | 2.90% |

（future obs raw gap = `f_{t+32} - f_t`，仅统计 retained `t+32<L`；保留间隔 = 相邻 retained 帧的 raw index 差。）

校验结果（三 split 均通过）：

- `frames.i32` 与按 HDF5 actions 重算的 `retained_frames` **逐位一致**（0 个 mismatch episode）。
- 每集 `frames[0]=0`、`frames[-1]=raw_len-1`（0 个首/尾丢失）；所有 7,707 个丢弃帧与其前一帧、后一帧的命令**完全相等**（max abs diff = 0.0；阈值违例 0）。即丢弃的确实是命令恒定的静止段内部帧，首尾段端点均保留。
- `action_state.f32[:, :14]` 与 HDF5 `joint_action/vector[frames]` max diff **0.0**；`action_state[:,14:]` 与 HDF5 16D endpose max diff **0.0**；`qpos_state.f32` 与 npz 选定 raw rows max diff **0.0**。
- 所有 raw/retained 行：`action gripper (cols 6,13) == endpose gripper (state cols 7,15)`，max abs diff **0.0**，exact match **100%**。
- `qpos_state` 顺序 `[left_arm6, left_gripper_norm, right_arm6, right_gripper_norm]` 与 npz 一致（0 diff）；gripper norm ∈ [0.1818, 1.0]，命令 gripper ∈ [0,1]，物理下限不同。

**gap 分布（逐 split）**：

- train：`{1: 20,446, 2: 433, 3: 354, 4: 58, 5: 2, 6: 98, 7: 197, 8: 49}`；gap=1 占 94.50%，>1 占 5.50%，>4 占 1.60%。
- val：`{1: 3,088, 3: 32, 4: 16, 7: 48, 22: 15, 23: 32, 24: 1}`；gap=1 占 95.54%，>4 占 2.97%；长 gap 22–24 集中在少数 holds。
- blind：`{1: 18,673, 2: 348, 3: 305, 4: 56, 5: 3, 6: 49, 7: 199, 8: 50}`；gap=1 占 94.87%，>1 占 5.13%。
- 全体 gap=1 占 **94.74%**（42,207/44,552），>1 占 5.26%。

**按任务（raw / retained / retained% / future obs raw gap mean, p50, max）**：

| split | task | eps | raw | retained | retained% | future +32 mean / p50 / max |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| train | click_bell | 50 | 3,908 | 3,418 | 87.46% | 38.26 / 39 / 42 |
| train | handover_block | 49 | 13,830 | 11,954 | 86.44% | 36.77 / 35 / 47 |
| train | place_a2b_left | 49 | 7,385 | 6,413 | 86.84% | 36.29 / 36 / 43 |
| val | turn_switch | 48 | 4,722 | 3,280 | 69.46% | 36.17 / 35 / 58 |
| blind | click_alarmclock | 50 | 4,317 | 3,811 | 88.28% | 38.19 / 39 / 43 |
| blind | handover_mic | 50 | 11,162 | 9,691 | 86.82% | 36.90 / 35 / 47 |
| blind | place_a2b_right | 49 | 7,280 | 6,330 | 86.95% | 36.29 / 35 / 43 |

### 3.2 retained 空间“+1/+16/+32”与 raw 空间“+1/+16/+32”的差异

- **+1**：raw +1 永远是 raw 行 `t+1`；retained +1 是下一个 retained 帧 `r_{t+1}`，其 raw index 差分布为：
  - mean **1.154 / 1.446 / 1.149**（T/V/B）；p50=1；p90=1；max **8 / 24 / 8**；
  - exact raw+1 占 **94.50% / 95.54% / 94.87%**；其余 4.5–5.5% 会跳过多行静止命令。
  - 由于被跳过的行命令与相邻行相等，**+1 的命令值仍等于 raw `a_{t+1}`**（见下）；但被跳过的**状态演化样本/物理时间**没有出现在 retained 观测中。
- **+16**：retained `r_{t+16}` 相对 `r_t` 的 raw gap 均值 **18.28 / 18.86 / 18.37**（p50 18；p90 22；max 29/41/29）。
- **+32**：均值 **36.79 / 36.17 / 36.90**，见上表；只有 2.86%/15.88%/1.43% 恰为 raw+32；97.14%/84.12%/98.57% 大于 raw+32。也就是说，“JEPA/next 看 t+32”在 raw 物理时间上平均是 **t+36.8**（T/V/B 分别 36.8/36.2/36.9），最坏 val 到 raw+58。
- 因此：**retained 的 +1 是 raw +1.15~+1.45（可变），+32 是 raw +36~+37（可变）**；raw 协议仍以固定 +1/+32 为真实物理步数。

### 3.3 当前 V2 窗口在 raw 时间上到底是什么

当前 `dataloader/robotwin_dataset.py`（第 98–110 行）：`steps=np.arange(64)`，`action_sequence=a_t..a_{t+31}`，`next_action_sequence=a_{t+32}..a_{t+63}`，`future obs at t+32`（retained 索引）。

| 当前窗口 | raw 时间含义（T/V/B） |
| --- | --- |
| `action_sequence` 32 步 `a_t..a_{t+31}` | retained raw span `f_{t+31}-f_t`：mean **35.64 / 35.06 / 35.76**；p50 35/34/35；p90 40/37/40；max 46/57/46。无丢帧完整窗口 span 应为 **31**（仅 3.49%/18.14%/1.81% 的完整窗口无丢帧；11.61%/0%/10.99% 的 span=32 实际上恰有 1 个丢弃帧）。即当前 action chunk 覆盖了约 **35–36 个 raw 转移**，且包含已执行的 `a_t`，漏掉真正到 future obs 的 `a_{t+32}`。 |
| `next_action_sequence` `a_{t+32}..a_{t+63}` | 起始帧 raw 偏移 = future obs raw gap 均值 **36.79/36.17/36.90**；完整 32 步 next 窗口（`t+63<retained_len`）从 `f_t` 到 `f_{t+63}` 的 raw span mean **72.87/74.90/72.07**（p50 73/72/73；p90 79/93/75；max 81/95/80；n=12,461/258/10,445）。即“next t+32”实际是 raw 约 **+37..+73**，不是 raw +32..+63；且首步目标 `a_{r_{t+32}}` 是 future obs row 上**已经执行**的命令。 |
| JEPA future obs/state | `r_{t+32}` 对应 raw `f_{t+32}`，即 raw gap 均值 **36.79/36.17/36.90**，不是 32 步。 |
| JEPA action conditioning | 当前是 `action_sequence`（`a_t..a_{t+31}`）。从 obs `r_t` 到 obs `r_{t+32}` 实际必须施加的是 `a_{r_{t+1}}..a_{r_{t+32}}`（raw 意义上 `a_{f_t+1}..a_{f_{t+32}}`）；当前窗口把起点提前到已执行的 `a_t`、终点落在 `a_{r_{t+31}}`，**漏掉最后一条推进到 future obs 的命令**。实测（retained）：当前 conditioning vs 所需 retained next chunk 的逐帧 mean arm 差约 **0.0075/0.0076/0.0072 rad**，加权 L1 0.0067/0.0070/0.0065；若按 raw 真值比较（当前 retained cond vs raw `a_{f_t+1..f_t+32}`），32 步平均 arm 差 **0.00795/0.0210/0.00886 rad**、加权 L1 **0.00752/0.01825/0.00851**（val 因长 holds 最大）。 |

**由此直接可见**：不仅 current action 目标错位，next-action 目标的起点也恰好落在 future obs row 自身（已执行命令）；next-action 的 previous_action 用 `a_{t+31}` 也早了一步（实际 future obs 行是 `a_{t+32}`）。JEPA 的 conditioning window 同样包含 stale `a_t`、漏掉 `a_{t+32}`；`future obs t+32` 的索引本身反而无需移动（它对应 raw ~36.8 步，是一个变量）。

### 3.4 retained 丢帧导致的标签近似误差（关键量化）

将 retained 因果目标与 raw 因果目标按标签位置 `k` 对齐（`a_{r_{t+1+k}}` vs `a_{f_t+1+k}`；仅两者都存在时统计）：

| k | train eq_frac / arm MAE (rad) / wl1 | val eq_frac / arm MAE / wl1 | blind eq_frac / arm MAE / wl1 |
| ---: | ---: | ---: | ---: |
| 0 | **1.0000** / 0.00000 / 0.00000 | **1.0000** / 0.00000 / 0.00000 | **1.0000** / 0.00000 / 0.00000 |
| 1 | 0.9491 / 0.00006 / 0.00010 | 0.9698 / 0.00003 / 0.00003 | 0.9508 / 0.00011 / 0.00014 |
| 4 | 0.8081 / 0.00047 / 0.00067 | 0.8737 / 0.00034 / 0.00031 | 0.8117 / 0.00063 / 0.00084 |
| 8 | 0.6145 / 0.00241 / 0.00262 | 0.7303 / 0.00287 / 0.00251 | 0.6189 / 0.00287 / 0.00322 |
| 15 | 0.2844 / 0.00631 / 0.00650 | 0.4682 / 0.01463 / 0.01270 | 0.2753 / 0.00800 / 0.00841 |
| 24 | 0.1390 / 0.01047 / 0.01074 | 0.3178 / 0.03941 / 0.03405 | 0.1222 / 0.01293 / 0.01318 |
| 31 | 0.0460 / 0.01899 / 0.01840 | 0.1864 / 0.05096 / 0.04380 | 0.0289 / 0.01866 / 0.01847 |
| **32 步平均** | **0.3931** / **0.00690** / **0.00702** | **0.5304** / **0.02040** / **0.01762** | **0.3862** / **0.00812** / **0.00836** |

（加权 L1 使用与训练/eval 相同的 train-split 归一化，gripper 权重 0.2；grip MAE 32 步平均：train 0.02144、val 0.0、blind 0.02143。）

解读：

- **首步标签完全一致（100%）**：因为被丢弃的帧都在恒定命令段内部，`a_{r_{t+1}}` 的最后一段保持在 raw `a_{f_t+1}` 上；所以 `a_{r_{t+1}}` 的值等于 raw `a_{t+1}`。这解释了为什么 lead 的“当前 vs 下一首步”对比不因丢帧而改变。
- 从 k≥1 起，retained 标签“追着”下一个非静止命令前进，开始领先于 raw 时间；到 k=31，retained 32 步实际覆盖约 35–36 个 raw 命令，标签与 raw 同位置差异平均 **T 0.019 rad / V 0.051 rad / B 0.019 rad**，加权 L1 **0.0184/0.0438/0.0185**。
- 相对于模型 L1（~0.13–0.26），标签值误差不算巨大，但**不是可忽略**；尤其 val（长 holds、保留率仅 69.5%）达到 0.02 rad 平均、0.044 加权 L1。并且这还没有计入“物理时间跨度”误差（+4.8 raw 步）与 JEPA conditioning 错位。因此：
  - 若采用 **retained 协议**，必须把它定义为“32 retained 步”的自洽协议，报告中标注物理时间约 35–37 raw 步；不能把它当作 raw-32-step 动力学。
  - 若要严格的 raw-32-step 语义（尤其 JEPA/闭环时序/跨数据集对比），应采用 **raw 协议**，或按 raw 目标重新取数（见 §5.3）。

---

## 4. Copy / persistence 基线

### 4.1 对 lead 复制状态实验的逐项复核

lead 背景给的数字是（retained 协议，首步）：

> 用 endpose gripper 命令填 qpos gripper：Train arm MAE 0.001256 rad、Val 0.002225、Blind 0.002453；grip match 1.0；copy L1 当前 vs 下一 retained action 首步 Train 0.001258→0.008377、Val 0.000964→0.009288、Blind 0.002417→0.009029。

本审计复算（retained；`copy_state_cmd_gripper` = qpos arm + endpose gripper command）：

| split | 首步 L1，lead strict16 子集（`t+16<end`）current→causal | 首步 L1，**全部** first-valid 窗口 current→causal | 首步 arm MAE，全部 first-valid（current） | 首步 arm MAE，lead strict16（current） | 16 步 strict arm MAE（current） |
| --- | ---: | ---: | ---: | ---: | ---: |
| train | **0.001258 → 0.008377** | 0.001193 → 0.007792 | **0.001256** | 0.001322 | **0.059418** |
| val | **0.000964 → 0.009288** | **0.002309** → 0.009064 | **0.002225** | 0.000961 | **0.068314** |
| blind | **0.002417 → 0.009029** | 0.002324 → 0.008587 | **0.002453** | 0.002541 | **0.055931** |

结论：

1. **lead 的 L1 数字可复现**，定义是 lead 脚本的 `first_step_l1_strict16`：只取 `t+16<end` 的窗口、取首步 normalized weighted L1（gripper 权重 0.2）。causal 首步数字同样可复现（0.008377/0.009288/0.009029）。
2. **lead 的 arm MAE 数字也可复现**，但它是**全部 first-valid 窗口首步**的臂 MAE（0.001256/0.002225/0.002453），不是 lead strict16 子集（0.001322/0.000961/0.002541），更不是 16 步误差（0.059/0.068/0.056 rad）。因此“arm MAE 0.001256 + L1 0.001258”虽然看起来自洽，实际来自不同 frame 子集；Val 差异最大：strict16 L1 0.000964 比全部首步 0.002309 低 2.4×，因为被排除的尾部 768 个窗口（每集最后 16 个 retained 帧）动作更动态。
3. **“grip match=1.0”是恒等构造**：`copy_state_cmd_gripper` 的 gripper 两个通道取 `endpose` gripper；而 `endpose` gripper 在所有 raw/retained 行与 action target 的 gripper 列**逐位相等**（max diff=0，见 §3.1 校验）。当前窗（offset 0）首步 target 就是当前行 `a_t` 的 gripper 列，所以预测必然完全相等。causal 首步 exact match 降到 **0.8887/0.8960/0.8940（T/V/B，全部 first-valid）**；用实测 gripper norm 时 current 首步 exact match 只有 **0.1590/0.0/0.0871**，grip MAE **0.2155/0.0820/0.1451**。实测 gripper vs command 的差异还被物理下限放大（命令 0 停在 norm 0.1818）。
4. 用**实测 gripper** 的 copy-state（`qpos_state` 原样，含实测 norm）首步 L1 为 current/causal：T **0.015095→0.021461**、V **0.007603→0.014322**、B **0.011682→0.017767**；这是因为 target gripper 是命令、copy 的是物理实测。臂部分两种 copy 相同（首步臂误差约 0.001–0.002 rad，16 步约 0.06–0.07 rad）。所以不能用“填命令 gripper 后 grip match=1.0”来论证“实测状态几乎等于动作目标”；它只证明两列命令相同。
5. Lead 脚本还有四个口径细节（不影响其趋势结论，但影响精确解释）：
   - `strict = observation_index + EXEC < episode_end` 对所有 offset 都要求 `t+16<end`；对 offset=0 的完整 16 步窗口应为 `t+15<end`，因此 lead 的 strict 子集**每集少 1 个完整窗口**（train 19,417 vs 正确 19,565；val 2,512 vs 2,560；blind 17,448 vs 17,597）。对 offset=1 两者一致。
   - lead 的 `exec16_l1_masked` 是 **micro**（按有效 frame-step 加权），现有报告 `Exec16` 是 **frame-weighted**（先每 frame 对有效步平均，再按 frame 平均）；两者不同（见 §4.5）。
   - lead 的 `target_vs_hdf5_action_max_abs_diff`（0.00031/0.00357/0.00245）比较的是回放 npz 的 drive target 与 HDF5 命令；cache 本身与 HDF5 是 0 差异。不要把该数误读为 cache action 不对齐。
   - lead 的 `old32 raw gap` 用 `f_{t+31}-f_t` 与 32 比较；无丢帧完整 32 动作窗口的 raw span 是 **31**（因为 32 个动作有 31 个相邻间隔），所以 `eq32_fraction` 实际是“恰有一个丢帧”的比例。本报告已按 `f_{t+31}-f_t` 的 31/32 分解重述。

### 4.2 retained 协议：legacy（当前窗）vs causal（下一窗）基线

所有数值为同 split train bounds 归一化、gripper 权重 0.2；`Exec16` 为 masked frame-weighted（已有报告口径），`Full32` 为 masked frame-weighted；`first` 是全部 first-valid 首步；`strict16` 是全部 16 步有效的窗口（正确条件）。

**注意**：以下“当前窗”`offset0` 目标 `a_t..a_{t+H-1}` 是当前 V2 训练目标；“下一窗”`offset1` 目标 `a_{t+1}..a_{t+H}` 是候选 causal 目标。offset1 的 first-valid 帧数比 offset0 少（尾部 1 帧/集；T/V/B 21,637/3,232/19,683 vs 21,785/3,280/19,832）。

| 方法（retained） | Train first | Val first | Blind first | Train Exec16 | Val Exec16 | Blind Exec16 | Train Full32 | Val Full32 | Blind Full32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| copy 实测状态（实测 gripper），legacy | 0.015095 | 0.007603 | 0.011682 | 0.059966 | 0.057151 | 0.054374 | 0.096670 | 0.104238 | 0.086156 |
| copy 实测状态，causal | 0.021461 | 0.014322 | 0.017767 | 0.066063 | 0.064295 | 0.060129 | 0.101900 | 0.111568 | 0.090835 |
| copy current command gripper，legacy | 0.001193 | 0.002309 | 0.002324 | 0.048343 | **0.051879** | 0.046414 | 0.087033 | 0.098967 | 0.079312 |
| copy current command gripper，causal | 0.007792 | 0.009064 | 0.008587 | 0.054690 | 0.059050 | 0.052343 | 0.092527 | 0.106323 | 0.084168 |
| persistence current `a_t`，legacy | **0.000000** | **0.000000** | **0.000000** | 0.047473 | 0.049754 | 0.044888 | 0.086302 | 0.096848 | 0.078136 |
| **persistence current `a_t`，causal** | **0.006719** | **0.007013** | **0.006468** | **0.053852** | **0.057112** | **0.050908** | **0.091814** | **0.104388** | **0.083055** |
| persistence prev `a_{t-1}`，legacy | 0.006719 | 0.007013 | 0.006468 | 0.053852 | 0.057112 | 0.050908 | 0.091814 | 0.104388 | 0.083055 |
| persistence prev `a_{t-1}`，causal | 0.013518 | 0.014227 | 0.013018 | 0.060196 | 0.064637 | 0.056875 | 0.097286 | 0.112053 | 0.087910 |
| persistence next `a_{t+1}`（预测 legacy 当前窗，特权） | 0.006719 | 0.007013 | 0.006468 | 0.042142 | 0.044559 | 0.039883 | 0.081136 | 0.092053 | 0.073429 |



**causal retained 参考（建议用于下一轮最小修复的 persistence 对照）**：

| causal retained（offset1） | first | strict16 | Exec16（frame） | Exec16（micro） | strict32 | Full32（frame） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| persistence `a_t` T | 0.006719 | 0.058925 | 0.053852 | 0.056393 | 0.111948 | 0.091814 |
| persistence `a_t` V | 0.007013 | 0.070297 | 0.057112 | 0.063260 | 0.158750 | 0.104388 |
| persistence `a_t` B | 0.006468 | 0.054820 | 0.050908 | 0.053096 | 0.100390 | 0.083055 |
| persistence `a_{t-1}` T/V/B first | 0.013518 / 0.014227 / 0.013018 | — | 0.060196 / 0.064637 / 0.056875 | 0.062984 / 0.071536 / 0.059171 | — | 0.097286 / 0.112053 / 0.087910 |

legacy→causal 的变化（同方法、同 frame 集的变化）：persistence `a_t` 首步 L1 从 0 变为 0.00672/0.00701/0.00647；Exec16 +13.4%/+14.8%/+13.4%；Full32 +6.4%/+7.8%/+6.3%。copy 实测状态首步 +42%/+88%/+52%，Exec16 +10.2%/+12.5%/+10.6%；copy cmd 首步是 0.00119→0.00779（6.5×）/0.00231→0.00906（3.9×）/0.00232→0.00859（3.7×），Exec16 +13.1%/+13.8%/+12.8%。**legacy 首步（尤其 copy-state）被“复制已执行命令”显著美化，但整 chunk 差异约 6–15%。**

### 4.3 raw 协议与 retained-obs/raw-target 诊断协议

**raw 协议**：观测为每个 raw row（T/V/B: 25,123 / 4,722 / 22,759 个观测），目标与 future 均在 raw 索引空间；这是物理时间严格正确的定义。注意 raw 全行包含大量静止 hold 行，因此 frame 加权平均会与 retained（对静止段去重后的）数值不同。**本表 raw 数值统一使用 train-split action bounds（与已有 V2 模型评估/P0 retained 基线一致）；若改用每个 split 自己的 raw cache `robotwin_stats.json`，val/blind 数值略高，见 §9。**

| 方法（raw，causal offset1） | first T/V/B | strict16 T/V/B | Exec16 T/V/B | Full32 T/V/B |
| --- | ---: | ---: | ---: | ---: |
| persistence current `a_t` | **0.005821 / 0.004850 / 0.005631** | **0.051197 / 0.047215 / 0.047705** | **0.047209 / 0.039942 / 0.044846** | **0.081395 / 0.074693 / 0.074171** |
| copy 实测状态（含实测 gripper） | **0.020905 / 0.015232 / 0.017539** | **0.065112 / 0.055553 / 0.058065** | **0.060050 / 0.050209 / 0.054871** | **0.092110 / 0.084938 / 0.082676** |
| copy current command gripper | **0.006871 / 0.009503 / 0.007994** | **0.052098 / 0.050071 / 0.049559** | **0.048050 / 0.044488 / 0.046586** | **0.082095 / 0.079217 / 0.075518** |
| copy cmd `a_{t-1}`（causal） | 0.011700 / 0.009792 / 0.011322 | 0.057166 / 0.053266 / 0.053155 | 0.052753 / 0.044975 / 0.050091 | 0.086194 / 0.079838 / 0.078477 |

**retained-obs + raw-target 混合协议**（观测仍是 retained 行 `f_t`，目标/未来取 raw `f_t+1..`；仅作“固定观测集、只看窗口定义差异”的诊断；注意正式 JEPA/next 需要 raw future 帧，见 §5.3）：

| 方法（hybrid，causal offset1） | first T/V/B | Exec16 T/V/B | Full32 T/V/B |
| --- | ---: | ---: | ---: |
| persistence current `a_t` | 0.006719 / 0.007013 / 0.006468 | **0.051698 / 0.054712 / 0.048194** | **0.087561 / 0.095372 / 0.078257** |
| copy 实测状态 | 0.021461 / 0.014322 / 0.017767 | 0.064512 / 0.061911 / 0.058135 | 0.098320 / 0.102539 / 0.086684 |
| copy current command gripper | 0.007792 / 0.009064 / 0.008587 | 0.052629 / 0.056666 / 0.049978 | 0.088346 / 0.097294 / 0.079646 |

对照 hybrid vs retained causal（同 retained 观测集、同 offset1）：persistence Exec16 T 0.051698 vs 0.053852、V 0.054712 vs 0.057112、B 0.048194 vs 0.050908；Full32 T 0.087561 vs 0.091814、V 0.095372 vs 0.104388、B 0.078257 vs 0.083055。即保留 retained 丢帧使 causal 基线在 Exec16 上偏难 ~2–4%、Full32 上偏难 ~5–9%（val 最大）；raw 全行数值与 hybrid/retained 的差异还包含观测采样（hold 行权重）效应：例如 persistence Exec16 val：raw 0.039942 vs hybrid 0.054712，不能把 raw 数值直接当作“raw 目标让任务更容易”，它主要是 raw 全行包含更多容易的静止观测。

### 4.4 对已有 P0 报告数字的复算交叉核对（证明口径一致）

复算 `time_aligned_baselines` 的 retained offset0/offset32 口径后与 P0 报告精确一致：

| 基线（retained；full32 / Exec16） | P0 报告 Val | 本审计复算 Val | P0 报告 Blind | 本审计复算 Blind |
| --- | ---: | ---: | ---: | ---: |
| current persistence `a_t` | 0.09685 / 0.04975 | **0.096848 / 0.049754** | 0.07814 / 0.04489 | **0.078136 / 0.044888** |
| previous persistence `a_{t-1}` | 0.10439 / 0.05711 | **0.104388 / 0.057112** | 0.08305 / 0.05091 | **0.083055 / 0.050908** |
| old next persistence `a_t`→`a_{t+32..}` | 0.35831 / 0.34721 | **0.358313 / 0.347211** | 0.20272 / 0.18342 | **0.202724 / 0.183424** |
| next ref `a_{t+31}`→`a_{t+32..}` | 0.06002 / 0.04858 | **0.060019 / 0.048580** | 0.06311 / 0.03667 | **0.063106 / 0.036667** |
| target-start oracle `a_{t+32}` | 0.05209 / 0.04055 | **0.052085 / 0.040554** | 0.05906 / 0.03226 | **0.059056 / 0.032261** |

训练 split 的新数值（报告未给，本审计提供）：current `a_t` full/Exec16 = 0.086302/0.047473；prev = 0.091814/0.053852；old next = 0.249709/0.220024；`a_{t+31}` ref = 0.076459/0.042348；`a_{t+32}` oracle = 0.071667/0.037309。

**结论**：P0 报告中的完整 chunk L1 与 Exec16 都是 **masked frame-weighted**（含尾部部分有效帧）口径；且 P0 的 next 参照确实使用旧 next 目标起点 `a_{t+32}`（future obs row 自身的已执行命令）。这两点在下一轮必须显式区分或随 causal 协议一起移动。

### 4.5 Exec16 / full32 口径对照（明确哪些与已有报告不同）

以 retained offset0 的 persistence `a_t`（旧 current 基线）为例：

| 口径 | Train | Val | Blind | 说明 |
| --- | ---: | ---: | ---: | --- |
| **strict16**（所有 16 步目标有效，`t+15<end`） | **0.052003** | **0.061197** | **0.048489** | 本审计的正确“完整 16 步有效窗口”定义；窗口数 19,565 / 2,560 / 17,597 |
| lead strict16（`t+16<end`） | 0.052289 | 0.062096 | 0.048670 | 每集比正确 strict 少 1 个完整窗口（counts 19,417 / 2,512 / 17,448）；`first_step_l1_strict16` 使用此子集 |
| **已有报告 Exec16（masked frame-weighted）** | **0.047473** | **0.049754** | **0.044888** | 对每个有 ≥1 个有效步的 frame 先求 valid-step 平均，再对 frame 等权；包含尾部只 1–15 步的帧。**与 P0 报告一致** |
| masked micro（lead `exec16_l1_masked`） | 0.049757 | 0.055165 | 0.046939 | 按全部有效 frame-step 加权；不是已有报告 Exec16 |
| **strict32**（完整 32 步，`t+31<end`） | **0.105350** | **0.148850** | **0.094652** | 完整 32 步窗口（17,197 / 1,792 / 15,213 个） |
| 已有报告 Full32（masked frame-weighted） | **0.086302** | **0.096848** | **0.078136** | 与 P0 报告 full L1 一致 |
| masked micro full32 | 0.095288 | 0.120528 | 0.086007 | — |

相对差异：strict16 比已有 Exec16 高 **+9.5% / +23.0% / +8.0%**（T/V/B）；micro 比 frame-weighted 高 **+4.8% / +10.9% / +4.6%**；strict32 比已有 Full32 高 **+22.1% / +53.7% / +21.1%**。对 causal offset1 persistence `a_t`，strict16 为 0.058925/0.070297/0.054820，已有口径 Exec16 为 0.053852/0.057112/0.050908；full32 为 0.111948/0.158750/0.100390 vs 0.091814/0.104388/0.083055。**因此：**

- 已有报告的 Exec16 与 Full32 都**不是“完整窗口”误差**，而是含尾部 mask 的 frame-weighted 指标；`Exec16` 也不同于 lead 脚本的 micro `exec16_l1_masked`。报告与后续对比必须标注使用的是哪一种。
- 建议下一轮同时报告（a）与历史可比的 masked frame-weighted Exec16/Full32，（b）完整 16/32 步 strict 误差；两者相差可达 8–54%，不能混用。lead 方案中的 `strict` 子集（`t+16<end`）对 offset0 有 off-by-one；correct strict 条件应按 `t + offset + H - 1 < end`。

---

## 5. 因果协议建议

### 5.1 确认方案

**是，如果目标是“用当前观测/状态预测下一段动作”，应采用 π(o_t, q_t, a_t)→a_{t+1..t+32}（raw 协议），或等价的自洽 retained 协议（目标 = retained 下一条命令起的 32 个 retained 命令）。** 理由是 row `t` 的观测/状态是 post-`a_t`，`a_t` 是已执行/当前保持命令；旧目标 `a_t..a_{t+31}` 的 `a_t` 已经可由当前状态几乎复制（copy-state 首步臂误差 0.0013 rad、命令 gripper exact match 1.0），构成时间泄漏；旧 next/JEPA 窗口同样起点/历史错位一步。

**注意**：`a_t` 作为输入并不泄漏未来。在线可从 `observation["joint_action"]` 或 `env.robot.get_*_arm_jointState()` 读当前 drive target，`q_t` 从实测 qpos 读；二者与 `o_t` 同一物理时刻（post 上一段执行）。应把“当前已执行命令 `a_t`”与“更早的历史”区分；若模型只有一个 history 槽，填入 `a_t` 并在 t=0 也 mask=True（`a_0` 已知为 home target + 双 gripper open=1）。

### 5.2 正确索引、边界与 mask

记 raw episode 长度 `N`（行 0..N−1），retained 长度 `M`（retained 位置 0..M−1，raw `f_r`）；`H=32`（执行 horizon 16 是 eval/control 的 prefix，不改变训练索引）：

| 量 | raw 协议（严格物理时间） | retained 协议（若保留当前 cache） | 当前 V2 代码 | 应改 |
| --- | --- | --- | --- | --- |
| 当前 action target chunk | `a_{t+1}..a_{t+H}`；mask 第 k 步 iff `t+1+k < N`；首步有效 iff `t+1<N`；完整 H 步 iff `t+H<N` | `a_{r_{t+1}}..a_{r_{t+H}}`；mask iff `t+1+k<M`；完整 iff `t+H<M` | `a_t..a_{t+H-1}`；`indices=t+arange(H); mask idx<L` | start +1；`steps=np.arange(1,2H+1)`（current 取前 H、next 取后 H） |
| A1 `previous_action` | `a_t`（当前已执行/保持命令）；mask=True 全部 t（t=0 的 `a_0` 已知） | `a_{r_t}`；mask=True 全部 t | `a_{t-1}`；t=0 mask=False | 改为当前行 `a_t`；t=0 用 `a_0`（`[0...0,1,0...0,1]`），mask=True（或另设 pre-episode history 槽仅该槽 mask=False） |
| 当前 `previous_action`（命名） | 可理解为“last applied/current command”，历史语义在 policy 文档中改称 current/previous-applied | 同左 | 名为 previous，实为 previous-retained（晚一步） | 改注释/命名，避免“上一动作”歧义 |
| next-action target chunk | 对未来 obs `j=t+H`：`a_{j+1}..a_{j+H}`=`a_{t+H+1}..a_{t+2H}`；mask 第 k 步 iff `j+1+k<N` | `a_{r_{j+1}}..a_{r_{j+H}}`；mask iff `j+1+k<M` | `a_{t+H}..a_{t+2H-1}`；`indices=t+H+arange(H)` | 整体 +1：start `t+33`（retained 同上） |
| next `previous_action` | `a_j`=`a_{t+H}`；mask=True iff `j<N`（即 `t+H<N`，future obs 有效） | `a_{r_j}`；mask=True iff `j<M` | `a_{t+H-1}`；mask iff `t+H<L` | 改为 `a_j`；mask 条件保持 `j<N`/`j<M` |
| JEPA future obs/state | `s_{t+H}`（raw row `t+H`）；mask `t+H<N` | `s_{r_{t+H}}`（retained row `t+H`）；mask `t+H<M` | future at `t+H`；mask `t+H<L` | **索引不变**；但物理语义是 raw +32（retained 时约 raw +36.8） |
| JEPA action conditioning window | `a_{t+1}..a_{t+H}`（即新的 current chunk；从 `s_t` 到 `s_{t+H}` 实际施加的命令）；future obs 有效时必完整 H 步 | `a_{r_{t+1}}..a_{r_{t+H}}` | `a_t..a_{t+H-1}`（`action_sequence`） | 改为新 current chunk；`policy.py:573` 用 `normalized_action`（即 `action_sequence`），所以 dataset 改 action_sequence 即同步修好 JEPA conditioning |
| JEPA future mask | `t+H<N` | `t+H<M` | `future_observation_mask=t+H<L` | 不变；此时新 conditioning 自动完整（无需额外 action mask） |
| 下一分支 `next_action_mask` | 第 k 步 iff `j+1+k<N` | iff `j+1+k<M` | `mask[H:]`（对应 `t+H+k<N`） | 改为 `t+H+1+k<N`/`M`；当前有 2H=64 步，新需要 `t+1..t+2H` 的 64 步（`steps=1+arange(64)`） |
| t=0 | current target `a_1..a_H`（`a_0` 是输入）；prev=`a_0` valid；JEPA cond=`a_1..a_H` | current target `a_{r_1}..a_{r_H}`；prev=`a_{r_0}=a_0` valid；JEPA cond=`a_{r_1}..a_{r_H}` | current target 从 `a_0` 起；prev mask=False；next target 从 `a_H` 起 | 按上表；**t=0 的 `a_0` 不是零动作**（gripper=1），不能零化 |
| near-end（raw） | current 首步 valid 到 `t=N-2`，完整 H 到 `t=N-H-1`；next 首步 valid 到 `t=N-H-2`（`j=N-2`），next previous valid 到 `t=N-H-1`；JEPA future valid 到 `t=N-H-1` | 将 N 换为 M，同样按 retained 索引 | clamp+mask; `future_obs` 与旧 current 均要求 `t+H<L` | 保留 gather clamp 但 mask 必须按新索引；完整 current 窗口数每集少 1；next 目标在 `t=N-H-1`（旧 future 有效最后一帧）时已无有效 target，next 分支只训练到 `t=N-H-2`；JEPA 仍训练到 `t=N-H-1`（cond 完整） |
| `next_previous_action_mask` | `t+H<N`（与 future obs 相同） | `t+H<M` | `t+H<L` | 条件不变，值改为 `a_j` |
| `previous_action_mask` | 全 True（若保留 pre-episode history 独立槽，仅该槽 t=0 False） | 全 True | `t>0` | 全 True（a_0 已知）；t=0 的 gripper=1 不应丢 |

补充：

- 当前 `steps=np.arange(2h)`、`actions=vectors[start+min(indices,L-1),:14]`。改为 `steps=np.arange(1,2*h+1)` 后，current=`actions[:h]` 为 `t+1..t+h`，next=`actions[h:]` 为 `t+h+1..t+2h`；future obs 仍 `start+min(t+h,L-1)`；`action_mask=mask[:h]` 与 `next_action_mask=mask[h:]` 自动对应新索引。这样 current target、JEPA conditioning、next target 三者一次改齐，且 future obs 不必移动。
- 如果保留 `previous_action` 作为“history before current row”的严格语义，也可以让它 `=a_{t-1}` 并把 current `a_t` 单独送入；但当前只有这样一个 14D 槽，而 π(o_t,q_t,a_t) 明确要求 `a_t`。所以至少把该槽改为 `a_t`；若要同时保留更早历史，需扩展槽位/独立命名，不能在同一个 `previous_action` 上混用。
- `previous_action` 的 `a_0` 在 t=0 虽然 arms=0，但 gripper 命令为 1.0（open）；若实现者坚持“t=0 无历史”，应只对 pre-episode history mask，而不能把 `a_0` 当不存在。实际影响：gripper 两个通道差 1.0（闭合 vs 打开命令的语义差）。
- `t=0` 的 next target：current code 在 t=0 时 next target 从 `a_H` 开始（future obs row `t+H` 的已执行命令）；修正后从 `a_{H+1}` 开始；`future_observation_mask=t+H<L` 不改。

### 5.3 retained 丢帧/协议选择与实现路径

三种可行实现，按严格性排序：

1. **raw 协议（推荐用于最终严格实验/报告）**：按 raw HDF5 行重新生成 cache（图像索引、actions、state、future obs 全在 raw 行；`frames.i32` 即 0..N-1），或至少为目标/未来帧提供 raw-index 访问。Action/obs/state 全部 raw；JEPA `H=32` 是精确 32 个 raw 转移；future obs `t+32` 精确；A1 previous=`a_t`；next target=`a_{t+33}..a_{t+64}`、next prev=`a_{t+32}`。代价：raw 图像帧数 +17.2%（52,604 vs 44,897），且 raw 观测包含更多静止帧（采样分布变化）；需要重建/重验 cache 与重训。
2. **retained 协议（最小改动，可在现有 cache 上直接修索引）**：保留 retained 观测/目标/future 全在 retained 空间，按 §5.2 的 retained 列 shift：current target `a_{r_{t+1}}..a_{r_{t+32}}`、A1 prev=`a_{r_t}`、next target `a_{r_{t+33}}..a_{r_{t+64}}`、next prev=`a_{r_{t+32}}`、future obs 仍 `r_{t+32}`、JEPA cond=新 current target。优点：自洽（future obs 与所需 action 序列在 retained 索引下完全对齐；future obs 有效时 cond 必完整），无需新图像，首 step target 与 raw `a_{t+1}` 100% 同值。缺点：物理 horizon 可变（32 retained≈36–37 raw；future obs raw gap 均值 36.8/36.2/36.9，max 58）；标签值有 §3.4 的平均漂移（T/V/B 平均臂 MAE 0.0069/0.0204/0.0081 rad）；JEPA 学的是“retained 32 步”的变量物理时长，不能解释成固定 32-step physics；在线执行 32 条预测命令（无重复 hold）对应的物理时间与训练 label 不一致，闭环时序需另行验证。
3. **retained 观测 + raw 目标（诊断/可选折中）**：观测 retained `r_t`，目标 raw `f_t+1..f_t+32`，future 需要 raw `f_t+32` 的观测。当前 cache 没有非 retained raw 行的图像/state，而且 future obs 若仍用 retained `r_{t+32}` 会与 raw 目标不对齐（缺少 raw `t+33..f_{t+32}` 的 hold 命令）。因此混合协议**只适合作为本报告的窗口定义诊断**；若要用它训练，必须补 future raw 帧（或重建 raw cache），并明确观测采样仍是 retained 的偏置分布。不要只把 labels 换成 raw 而继续用 `r_{t+32}` 图像：那会把 32 retained 步的观测跨度与 32 raw 步的目标混在一起，语义不自洽。

**对 retained 丢帧近似误差的总结**：

- 丢帧本身是确定性的、只丢**恒定命令段内部帧**：命令值没有丢失，首步 causal target 与 raw 完全一致（100%）；丢弃比例 T/V/B=13.3%/30.5%/12.9%，最长 gap 8/24/8（val 有大段 hold）。
- 随 k 增大，retained 标签相对 raw 时间“压缩/前移”，k=31 臂 MAE 0.019/0.051/0.019 rad，32 步平均 0.0069/0.0204/0.0081 rad；加权 L1 平均 0.0070/0.0176/0.0084。相对模型误差（~0.13–0.26）是次级但非零，val 最明显。
- 最大的误差不是动作值，而是**物理时间跨度**：retained +32 ≈ raw +36.2~36.9（均值），+32 精确匹配仅 2.9%–15.9%；当前 next 窗口终点 raw +72–75；这对 JEPA 的 32-step dynamics 语义、多 horizon、闭环执行时序都重要。
- 另注意 raw 全行包含更多静止帧（权重），所以 raw 协议与 retained 协议的数值差异同时包含“时间定义”和“采样分布”两部分；本报告用 hybrid 诊断分离出目标定义效应：Exec16 差 ~2–4%，Full32 差 ~5–9%（均 retained 略难），其余 raw-vs-retained 差异主要来自 hold 行采样。

### 5.4 对 A1/A2/现有结果的影响与重训清单

| 现有产物 | 问题 | 需要的匹配重训/评估 |
| --- | --- | --- |
| P0 锚点 `full_v2`（及 no_jepa/no_next/no_language/frozen ablations） | current target `a_t..` 含已执行 `a_t`；JEPA cond `a_t..` 含 stale 首步、缺 `a_{t+32}`；next target 从 future obs row 已执行命令开始；retained future 实际约 raw +36.8 | 以 causal 协议重训 `full_v2` 新锚点；用新锚点重跑 no_jepa/no_next/no_language/frozen（否则 ablations 不可比）；重算全部 L1/Exec16/prefix/JEPA/H1 指标；同时报告 strict 与 frame-weighted |
| A1 `full_v2_prev_action` / `..._no_language` | 离线 `previous_action=a_{t-1}` 不是最近已执行 `a_t`；`next_previous=a_{t+31}` 不是 future obs 的最近已执行 `a_{t+32}`；在线 `_previous_action` 却是最后执行动作 → 离线/在线语义差一步；t=0 `a_0`（gripper=1）被 mask | 将 offline 改为 `previous_action=a_t`、`next_previous=a_{t+32}`（并改新 target）；重跑两个变体；history 因果探针需区分 correct(current a_t)/no-history/stale(a_{t-1})/mismatched；现有 A1 收益（val -12%, blind -13.4% L1 等）只能作为 legacy 结果保留，不能声称“正确 last-executed history”证据 |
| A2 `..._qpos` 两变体 | qpos 排列/对齐本身正确（row t post-a_t，非未来泄漏），但训练目标仍是旧 `a_t..`、JEPA/next 语义仍错位；A2 的 val/blind 混合收益可能混入“qpos 预测已执行 a_t”的假信号；`inference.py` 仅 16D state，未支持在线 30D | 在 causal 目标与新锚点上重训两个匹配 A2 变体（保留 A1 修正）；重跑 qpos 因果探针；修正 loss/评测口径；再决定 qpos mask/独立 encoder/误差加权；A2 在线状态构造见 §6.2；A3（相对 qpos）设计也须同步改成 causal 目标（`a_{t+1..}-q_t`，下一分支 `a_{t+33..}-q_{t+32}`） |
| next-action/JEPA 结论 | 旧 next L1 在“预测 future obs row 自身已执行命令”上计算，首步被 trivialized；旧 JEPA cond 端点错位；retained t+32 实际约 raw +36.8 | 重训后重算 next 指标与新时间对齐参考（target start `a_{t+33}`、prev `a_{t+32}`）；JEPA 重新验证 scene/robot 拆分；不要再引用旧 next L1 作为“提前规划”证据 |
| 语言/P0 其他诊断 | 均基于 legacy 训练目标；作为“旧协议下诊断”仍可保留，但不能直接迁移到新协议 | 新锚点重训后复跑语言反事实、JEPA identity、梯度冲突等；在报告中明确它们的训练协议版本 |
| 任何闭环/部署判断 | 尚无闭环；A1 online 语义与 offline 不一致；A2 online 未接线；retained 物理时间可变 | 仅在 causal 协议与匹配重训后，才谈闭环；闭环前先做离线的 self-history/分块 rollout 探针；保留“无闭环结果”声明 |

**解释上的关键点**：

- 旧 persistence 参照（`a_t` vs `a_t..`）的首步为 0 是构造上的必然；旧报告“模型 exec16 是 persistence 2.6–4.9×”中，persistence 数值被已执行命令美化。修正后 retained causal persistence Exec16 为 0.053852/0.057112/0.050908，Full32 为 0.091814/0.104388/0.083055；raw causal 为 Exec16 0.047209/0.039942/0.044846、Full32 0.081395/0.074693/0.074171。**模型旧数字不能直接与新参照作比值**（模型 targets 仍是旧定义）；但即使粗略并排，persistence 仍然很强（new first-step ~0.005–0.007；copy 首步 ~0.007–0.021），所以修正因果不会让 persistence 门槛消失；旧模型的 exec16 领先幅度也不应继续被解读为“已接近”。
- A1 的“history 有用”证据（no-history/mismatched 更差）在旧协议下仍是真实观测；stale history 携带信息；但**因果解释**应改为“stale a_{t-1} 提供历史/运动趋势信息”，而非“提供了最近已执行命令”。修正后的 `a_t` 是正确输入；需要重跑探针看收益是否变化。
- A2 qpos 在旧目标下可能被用来近似当前已执行 `a_t`（尤其 arm qpos 与 `a_t` 极近）；修正后 qpos 仍可能帮助预测 `a_{t+1}`（copy-state 首步显示 qpos 对下一步仍有 ~0.008–0.014 的 L1 信息），但训练信号不同，不能沿用旧结论。
- 语言、JEPA scene/robot 等 P0 结论：在重训新锚点前，只能作为 legacy 观察；不应与 causal 后的模型混写。

---

## 6. A1/A2 代码与在线构造审计

### 6.1 A1 当前实现

`dataloader/robotwin_dataset.py:99–121`：

```python
future = min(t + h, length - 1)
frames = (int(self.frames[idx]), int(self.frames[start + future]))
indices = t + self.steps
mask = torch.from_numpy(indices < length)
actions = torch.from_numpy(self.vectors[start + np.minimum(indices, length - 1), :14])
previous_index = start + max(t - 1, 0)
next_previous_index = start + min(t + h - 1, length - 1)
previous_valid = t > 0
next_previous_valid = t + h < length
previous_action = raw a_{t-1} (t>0) else zeros
next_previous_action = raw a_{t+h-1} else zeros
```

- **A1 `previous_action` = retained `a_{t-1}`**（t=0 全零 + mask=False），不是最近已执行/当前命令 `a_t`。
- **`next_previous_action` = retained `a_{t+h-1}` = `a_{t+31}`**（mask `t+h<length`），而 future obs `t+h=t+32` 的最近已执行是 `a_{t+32}`；当前值也晚一步。
- `future_observation_mask = t+h<length` 正确对应 future obs 有效；`previous_action` 编码器只追加到 action/progress head joint，不进入 JEPA world（`policy.py:436–446`, A1 报告）；因此修复 history 不会自动修复 JEPA conditioning，后者必须通过 current action chunk 的 shift 来修。
- **在线 mismatch**：`experiments/robotwin_v2/inference.py:176–193` 首次决策发零 + mask=False；`step()` 在 269 行 `self._previous_action = action.copy()`，即在下次决策时传入“最后弹出的动作”。假设按当前 chunk 执行 16 步 `a_t..a_{t+15}`，新观测为 row t+15（post `a_{t+15}`），在线传入 `a_{t+15}`；而离线在 row t+15 训练用的是 `a_{t+14}`。因此在线 A1 实际喂的是“当前 row 已执行命令”，离线喂的是“再前一条”，存在一步 train/deploy 差异。改成 offline `previous_action=a_t` 后，二者一致（在线新观测的 last executed = 当前 row 已执行命令）。
- t=0：所有 split 的 `a_0` 唯一值为 `[0,0,0,0,0,0,1,0,0,0,0,0,0,1]`（双臂 0，双 gripper 命令 1.0）；当前 mask=False 的零向量等价于双 gripper command=0，与真实初始命令不同。若保留 a_t 作为 history，t=0 应 valid；若要保留“pre-episode history”概念，应单独加槽，不应连同当前 `a_0` 一起 mask。

### 6.2 A2 状态布局与在线 30D 构造

**已核对的布局**（`build_qpos_cache.py:27–43, 118–134`；`dataloader/robotwin_dataset.py:137–153`；A2 config）：

- `qpos_state.f32` 14D：`[left_arm6, left_gripper_norm(1), right_arm6, right_gripper_norm(1)]`（实测；gripper norm 由 raw qpos 经 `clip((raw - scale[0])/(scale[1]-scale[0]),0,1)`）。
- A2 每臂 15D：`[endpose(7), gripper command(1), measured arm qpos(6), measured gripper norm(1)]`；总 30D = left15 + right15。dataset 用 `poses = action_state[[idx, future], 14:]`（16D endpose+cmd），`qpos = qpos_state[[idx, future]]`，拼接为 `[poses[0,:8], qpos[0,:7], poses[0,8:], qpos[0,7:]]`；future 仍取 retained `t+32`。30D 的 state bounds 在 `robotwin_stats_qpos.json`（train-only，扩展 16D bounds）；归一化用 policy 的 30D buffers。**该布局/对齐本身正确**（qpos row t 是 post-a_t 测量，与 o_t 同帧；不是未来状态）。
- `inference.py:169–213` 目前只做：
  `state = torch.from_numpy(observation_pose(observation["endpose"])).reshape(1,-1)`（第 176 行）→ 16D；**没有读 qpos，也没有 per_arm_dim/30D 分支**。A2 checkpoint 的 state encoder 期望 per_arm_dim=15；用当前 V2Inference 加载 A2 配置会 state 维度不匹配（或无法构造 30D）。A2 目前只完成了离线训练/评估，在线未接线。

**在线 30D 构造建议**（在同一观测时刻读取，读取顺序与 `collect_qpos_replay.read_state` 一致）：

```python
# 假设 observation = env.get_obs()（或 rollout 已缓存的最新帧），env 为 RoboTwin Base_Task
r = env.robot
left_endpose  = env.get_arm_pose("left")    # 7D: pos(3)+quat(4)
right_endpose = env.get_arm_pose("right")
left_grip_cmd = r.get_left_gripper_val()    # 命令，== observation["endpose"]["left_gripper"] / HDF5 列
right_grip_cmd = r.get_right_gripper_val()
left_arm_qpos = r.get_left_arm_real_jointState()[:6]   # entity.get_qpos() 的 6 个臂关节 (rad)
right_arm_qpos = r.get_right_arm_real_jointState()[:6]
# 实测夹爪：不能从 get_*_arm_jointState()/get_*_gripper_val() 取（那是命令）；
# 要读 entity.get_qpos() 的 fl_joint7/fr_joint7（active joint index），再按 embodiment scale 归一化：
# lg_norm = clip((raw_l - left_gripper_scale[0]) / (left_gripper_scale[1]-left_gripper_scale[0]), 0, 1)
# right 同理；可复用 collect_qpos_replay.py:120-156 的 index_grippers/read_state 逻辑
state30 = np.concatenate([
    np.asarray(left_endpose).reshape(-1), [left_grip_cmd],
    np.asarray(left_arm_qpos).reshape(-1), [left_grip_norm],
    np.asarray(right_endpose).reshape(-1), [right_grip_cmd],
    np.asarray(right_arm_qpos).reshape(-1), [right_grip_norm],
])  # 7+1+6+1+7+1+6+1 = 30
# 用 robotwin_stats_qpos.json 的 30D state bounds（policy.normalize_state）归一化后输入
# 当前执行的命令 a_t（作为 causal input / A1 previous_action）：
a_t = np.concatenate([
    np.asarray(r.get_left_arm_jointState()[:6]).reshape(-1), [left_grip_cmd],
    np.asarray(r.get_right_arm_jointState()[:6]).reshape(-1), [right_grip_cmd],
])  # == observation["joint_action"]["vector"] / HDF5 joint_action/vector 当前 row
```

要点：

- `get_*_arm_jointState()` 是 **drive target 命令**；`get_*_arm_real_jointState()` 是**实测臂 qpos**；夹爪实测必须走 entity qpos 的 joint7 + scale，不能用 `get_*_gripper_val()`（命令）冒充。`endpose` 的 gripper 也是命令；`get_arm_pose()` 返回 7D pos+quat（与 HDF5 endpose 对齐，QPOS_COLLECTION §1.1）。
- 必须**同一时刻、动作执行后**读这些值：`env.get_obs()` 返回的 observation 里有 `observation/head_camera/rgb`、`endpose`、`joint_action`、`pointcloud`；qpos 不在 HDF5/observation 里，需要额外调用 robot getter（或在 rollout wrapper 中在同一捕获点读取）。`env.get_obs()` 渲染一次可能有开销；离线 WSL RT 阻塞时不可在线用参考 RT，raster 回退只用于非参考实验。
- 训练侧 `future_state` 用 future retained/raw 帧的相同 30D 布局；qpos 在 future 帧也是 post-action 实测。在线若使用 A2 模型，必须把 `_model_inputs` 的 state 改为上述 30D（并在 V2Inference 中传入 env 或预构造的 observation["qpos"]），否则当前 16D 输入与 A2 checkpoint 不兼容。
- 归一化：A2 policy 的 state_min/max 已为 train 30D bounds；在线不要重新用当前帧 min/max 或 eval split bounds；保持与训练一致的 train bounds（`robotwin_stats_qpos.json`）。
- `get_normal_real_gripper_val()` 与 entity qpos 的 raw（m）需区别；QPOS_COLLECTION 记录 raw 限位 [0,0.04765]m，命令 scale [-0.01,0.045]，所以命令 0 对应实测 norm≈0.1818。A2 训练用实测 norm；在线也应用实测 norm，而不是命令。若在线部署只想要命令，则应重训/重定义 A2 输入，不要混用。

---

## 7. 限制与未验证项

1. **没有像素级 RGB 因果验证**：见 §2.3。代码 + qpos offset 0 支持 RGB 也 post-a_t 的推断，但严格证明仍需行对齐渲染对比；本次 WSL 下参考 RT 不可用，raster 只验证单帧；非参考渲染不能作为 benchmark/因果金标准。
2. **qpos 是回放重构，不是原始 bit-exact qpos**：offset 0 已全量验证，但动态段有跟踪残差（right max 51 mm；>5mm 3.12% all rows；handover_block 最大），且 qpos 每个 `take_action` 只采一次（非 250 Hz 物理子步）。因此时序结论稳健，但 qpos 数值/夹爪物理滞后含回放误差；A2 的结论也受此影响。
3. **raw 全行 vs retained 采样**：raw 协议 frame 加权包含所有 hold 行（更多容易样本）；retained 去重后更偏向非静止段。两者数值不能仅归因于“因果定义”；本报告用 hybrid 诊断分离，最终选择协议时要同时决定采样/加权方式（可按 raw 行采样，或保留 retained 采样并明确偏差）。
4. **`retained-obs + raw-target` 混合协议只是诊断**：未来观测需 raw future 帧，当前 cache 不支持；不能直接拿来做 JEPA/next 训练。
5. **没有训练/闭环**：本审计不改 checkpoint、不训练、不 rollout；不能给出修正后模型性能或闭环成功率。A1 的 stale-history 探针旧结果仍属 legacy；A2 的 val/blind 方向也不能替代 causal 重训结果。
6. **lead 的 `action_timing_audit.py` 是未跟踪文件**：其 `timing_audit.json` 在本审计开始时已存在；本报告独立实现并复现了其关键数字，同时发现其 strict 条件、`exec16_l1_masked`（micro）、`first_step` subset 混用、`grip_eq_endpose_frac=1.0` 的构造含义等需要修正/说明。`target_vs_hdf5_action_max_abs_diff` 是回放 target vs HDF5，不是 cache 不一致。
7. **archive/README 不含逐帧时序字段**：只提供 seed/scene/plan 数据；时序结论来自代码与回放。未从 raw HDF5 直接读取原始 qpos（HDF5 无 qpos 数据集）。所有 qpos 证据都来自 `robotwin_v2_qpos` 回放采集（QPOS_COLLECTION 已记录 offset 0 约定）。
8. **并发工作树改动未审阅**：审计期间检测到其他协作者新增了 B0–B4 causal 配置、v23 causal timing tests/scripts 并修改了 dataloader/policy/inference 等文件（见头部说明）。本报告没有读取/验证这些新实现，也没有把其行为计入任何结论；若它们已修正 §5 的索引，请以独立复核为准。

---

## 8. 复现命令与文件索引

- 独立审计脚本：`/home/weiqi/robotwin_work/timing_audit_independent.py`
- 独立结果 JSON：`/home/weiqi/robotwin_work/timing_audit_independent.json`
- 运行日志：`/home/weiqi/robotwin_work/timing_audit_independent.log`
- 关键数字表：`/home/weiqi/robotwin_work/key_numbers.txt`；完整摘要：`/home/weiqi/robotwin_work/timing_audit_summary.txt`
- 辅助脚本：`extract_key_numbers.py`、`summarize_independent.py`、`extra_numbers.py`、`inspect_manifest.py`、`inspect_first_actions.py`、`inspect_archive.py`、`dump_lead_timing.py`
- lead 预备脚本/结果（未跟踪，仅对照）：`/home/weiqi/Roll-JEPA/experiments/robotwin_v2/action_timing_audit.py`、`/home/weiqi/Roll-JEPA/experiments/robotwin_v2/results/mini_ablations/v21/p15/timing_audit.json`
- 已有 qpos 采集/对齐报告：`/home/weiqi/robotwin_work/QPOS_COLLECTION.md`、`/home/weiqi/robotwin_work/QPOS_PROBE.md`；仓库内副本 `experiments/robotwin_v2/` 下同名文件；`data/robotwin_v2_qpos/manifest.json` 的 `alignment_convention`
- 现有 P0/P1 报告：`experiments/robotwin_v2/V21_P0_DIAGNOSTICS.md`、`V21_P1_ACTION_HISTORY.md`、`V21_P1_QPOS_A2.md`

复现：

```bash
# WSL 内
cd /home/weiqi/robotwin_work
/home/weiqi/Roll-JEPA/.venv/bin/python timing_audit_independent.py
/home/weiqi/Roll-JEPA/.venv/bin/python extract_key_numbers.py > key_numbers.txt
# 从 Windows 侧
wsl.exe -e bash -lc 'cd /home/weiqi/robotwin_work && /home/weiqi/Roll-JEPA/.venv/bin/python timing_audit_independent.py'
```

**最终建议（给 lead 的优先级）**：

1. 先冻结“raw vs retained”协议与“严格完整窗口 vs masked frame-weighted”评测口径；本报告建议最终主实验用 **raw 因果协议**，短期为节省重采集成本可先用 **retained 自洽 shift**，但两者不能混报。
2. 最小代码修正（dataloader）：`steps = np.arange(1, 2*h+1)`；current=`actions[:h]`、next=`actions[h:]`；`previous_action=a_t`（t=0 用 `a_0`，mask=True）；`next_previous=a_{t+h}`、mask=`t+h<L`；future obs/mask 不动；JEPA conditioning 自动改为新 current chunk。随后重训 **新 full_v2 锚点 + A1 两变体 + A2 两变体 + 全部消融**，再重跑所有探针/语言/JEPA 诊断。
3. 在重训前，任何对 A1/A2 收益、next/JEPA、persistence 倍数的结论都只能按 **legacy 协议历史结果**引用；不要将旧模型数字与新 causal persistence 直接做比值，更不要宣称闭环效果。

---

*本报告的所有模型/基线数字仅用于时间因果与评测口径审计；没有修改任何 checkpoint 或数据，也没有声称任何闭环结果。*


---

## 9. 后续快速复核（09:15，响应 lead）：raw 协议 val/blind 差异归因

**结论：不是 raw space 的 action/episode 装载、排序、horizon、ep_end 或 mask bug；差异来自 action 归一化 bounds 的选择。**

- 我用 raw cache 与直接读 HDF5 `joint_action/vector` 两种方式复核：raw cache `action_state.f32[:, :14]` 与 HDF5 命令**逐位一致（max abs diff = 0.0，全部 split）**；episodes 数/行数一致（148/25,123、48/4,722、149/22,759）；raw causal（offset=1, H=16）first-step 有效帧数 24,975 / 4,674 / 22,610，masked valid frames 同；每集 `ep_end` 正确。train 全部数字一致（0.047209 / first 0.005821），也说明 horizon/mask/装载逻辑无 split 特异性问题。
- **本报告 §4.3 的 raw 数值使用 train-split action bounds**（`data/robotwin_v2_cache_train/robotwin_stats.json` 的 `robotwin2.action.min/max`），与已有 V2 policy 的训练/评估归一化、P0 retained 基线一致（P0 同样只用 train bounds）。
- **lead 的 raw cache / `protocol_metric_baselines.py` 使用每个 split 自己的 `robotwin_stats.json`**（raw cache 的 val/blind action bounds 与 train 不同；retained cache 的 split stats 也与 train 不同，且与 raw cache 的 split stats 相同）。用 split-specific bounds 复算得到 lead 的数字：val Exec16 **0.045530**、first **0.005526**；blind Exec16 **0.045942**、first **0.005765**；train 因 split=train，两边相同 **0.047209 / 0.005821**。用 train bounds 复算即本报告数字：val **0.039942 / 0.004850**；blind **0.044846 / 0.005631**。

| raw causal（offset1, H16, persistence `a_t`） | train bounds（本报告/已有 eval 口径） | split-specific bounds（lead / `protocol_metric_baselines`） |
| --- | ---: | ---: |
| Train Exec16 / first | 0.0472089 / 0.0058208 | 0.0472089 / 0.0058208（相同 bounds） |
| Val Exec16 / first | **0.0399417 / 0.0048497** | **0.0455303 / 0.0055262** |
| Blind Exec16 / first | **0.0448459 / 0.0056307** | **0.0459424 / 0.0057645** |
| first-step / masked valid frames（T/V/B） | 24,975 / 4,674 / 22,610 | 同左（与 bounds 无关） |

- 因此：**lead 的 val/blind 数字在“split 各自 bounds”下正确；本报告的 raw 数字在“train-only bounds”下正确**；两者不是同一个归一化口径，均不是数据/掩码 bug。
- **建议**：若要和现有 V2 模型（policy 用 train bounds 归一化）及旧 retained/P0 基线直接比较，`protocol_metric_baselines.py` 的 raw 与 legacy_retained 都必须统一用 **train bounds**（可从 raw/retained cache 的 `robotwin_stats.json` 取 train split 的 action bounds）。当前脚本对每个 split 读取自己的 stats，会让 val/blind 基线与模型评测口径不一致（Exec16 约 +10–14%、first-step +0.0007–0.0011），并且 raw 与 model 数字不可直接比较。若只做各 split 内部分析，split bounds 也可用，但必须显式标注“不能与 train-bound 数值/模型指标混比”；建议结果 JSON 同时记录两种口径。

**关于 raw causal t=0 history 的确认**：

- **是**：raw causal 目标为 `a_{t+1..t+32}` 时，raw row `t` 的当前/最近已执行命令是 `a_t`；t=0 应取 **`a_0`**（setup 后 home drive target：arms 全 0，双 gripper 命令 1.0，即 `[0,0,0,0,0,0,1,0,0,0,0,0,0,1]`），**mask=True**，不能沿用旧 `t>0` 规则。公式 `previous_valid = (t + shift - 1 >= 0)` 在 `shift=1` 时对所有 t（含 t=0）为 True，正确；`previous_index = t + shift - 1` 在 t=0 取到 `a_0`。
- retained causal（若采用）同理：current previous=`a_{r_t}`，t=0 为 `a_0`，mask=True。
- **next 分支也要同步**：未来观测 row `j=t+32` 的最近已执行命令是 `a_j=a_{t+32}`；若 next 分支按 `shift` 实现，next previous 索引应为 `t + h + shift - 1`（shift=1 时为 `a_{t+32}`），valid 条件为 future obs 有效 `t+h<L`；next target 起点为 `j+1`（`a_{t+33}`）。不要只改 current `previous_valid` 而保留 next_previous=`a_{t+31}`。
- 补充：t=0 的 `a_0` 虽然 arms=0，但 gripper=1；如果坚持“episode 开始没有历史”的语义，应只对独立 pre-episode history 槽 mask，而不能把 `a_0` 当不存在/零向量（零会导致 gripper 闭合语义）。

*（本节为快速复核，只追加；未修改仓库/数据/checkpoint；raw cache 与 `protocol_metric_baselines.py` 是并发协作者新增的未跟踪/修改文件，本复核只读取与复算，未改动它们。）*
