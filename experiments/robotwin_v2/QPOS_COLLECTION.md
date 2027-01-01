# RoboTwin 真实关节 qpos 全量采集与 HDF5/endpose 对齐（task-9）

日期：2027-01-02（AWST）  
范围：在 `/home/weiqi/RoboTwin`（pinned `5fafb0e`）+ `/home/weiqi/robotwin_env` 中，用 HDF5 `joint_action/vector` 离线回放，采集 **train/val/blind 全部 clean episodes** 的实测关节 qpos 到新目录 `/home/weiqi/Roll-JEPA/data/robotwin_v2_qpos/`；未修改现有 HDF5/cache/code/checkpoint。**所有 `eval_success`/`success_first_row` 均来自专家 HDF5 动作回放，不是 V2 策略闭环结果。**
产出：
- 数据：`/home/weiqi/Roll-JEPA/data/robotwin_v2_qpos/raw/<task>/demo_clean/<episode_stem>.npz`（345 个，15 MB）
- 清单：`/home/weiqi/Roll-JEPA/data/robotwin_v2_qpos/manifest.json`（hdf5→npz、raw_rows、seed、valid 行数、alignment）
- 汇总：`/home/weiqi/Roll-JEPA/data/robotwin_v2_qpos/collection_summary.json`、`alignment_diagnostics.json`；副本在 `/home/weiqi/robotwin_work/qpos_collection_summary.json`、`qpos_alignment_diagnostics.json`
- 校验：`/home/weiqi/robotwin_work/qpos_validation.json`；采集器：`/home/weiqi/robotwin_work/collect_qpos_replay.py`；日志：`/home/weiqi/robotwin_logs/qpos_*.log`

## 0. 覆盖与状态（TL;DR）

| 指标 | 结果 |
| --- | --- |
| 覆盖 episodes | **345 / 345**（train 148、val 48、blind 149；7 个任务；0 失败、0 缺失于 cache 清单）
| 覆盖 raw rows | **52,604 / 52,604**（HDF5 raw 行数；all **valid=True**，0 个 NaN/无效行）
| 文件 | 345 个独立 npz，`raw/<task>/demo_clean/episodeN.npz`，总大小 15 MB；`manifest.json` 498 KB
| 种子映射 | `episode N → archive <task>.zip:<task>/demo_clean/seed.txt 第 N 项`；345 条校验 **0 mismatch**（注意各任务 seed 列表非连续，如 handover_block 第 4 项=5）
| 墙钟 | 全量 3 worker 并行：**03:14:00 → 03:25:24 = 11 分 24 秒**（worker 自身 elapsed 676.5/682.4/679.8 s）；pilot（含 KeyError 修复重跑）+额外对齐验证约 3.7 分钟；总 task 用时约 28 分钟（在 60–75 min 时间盒内）
| 每集耗时 | mean **5.9 s**，max 32.24 s；其中 replay 总 1533.8 s（mean 4.446 s/ep），setup 总 472.1 s（mean 1.368 s/ep；**首条任务 20.7–21.4 s，后续复用 env 仅 0.11–0.13 s**）
| 资源 | 3 worker 并行时 GPU 已用约 **7.5 GB / 20 GB**（nvidia-smi 观测；cuRobo 初始化用 GPU，采集本身无 RT 渲染）；RAM 约 6 GB；3 个 worker 日志无 Vulkan/CUDA/Traceback 错误
| 对齐约定 | **row 0 = setup_demo 后初始状态（home，不执行动作）；row t (t>=1) = `env.take_action(joint_action/vector[t], 'qpos')` 执行完后的实测状态；与 HDF5 `endpose` row t 对齐（offset 0）** |
| 对齐验证 | pilot 5 episodes（click_bell 0/1/2、handover_block 0、place_a2b_left 0，共 671 行）：offset 0 平均误差 **1.89 mm** vs offset -1 6.70 mm、offset +1 7.58 mm；最佳 offset 计数 0:387 / -1:45 / +1:234（少数并列行动作近乎静止）；row0 与 HDF5 row0 误差 **0.000 mm**；全量 52,604 行 endpose 误差 left mean 0.511 mm/p99 3.12 mm，right mean 1.033 mm/p99 22.29 mm（动态段少量大偏差，见 §2） |

说明：`handover_block` 缺 episode29、`place_a2b_left` 缺 episode44、`turn_switch` 缺 episode38/46、`place_a2b_right` 缺 episode46 —— 这些在 `data/robotwin_v2_cache_*/episodes.json` 与 archive zip 中均不存在（已核对），不属于采集失败；我们严格按 cache 清单采集。

## 1. 对齐验证（qpos ↔ HDF5 row / endpose）

### 1.1 约定（已据此落盘）

- **row 0**：`setup_demo` 刚完成、尚未执行任何 `take_action` 的状态。env 的 drive target 与 HDF5 `joint_action/vector[0]` 完全一致（click_bell: max abs diff 0.0），实测初始臂 qpos 为 ~0；`get_arm_pose` 与 HDF5 `endpose` row0 完全一致（5 个 pilot episode 均 **0.000 mm / 四元数 0 / gripper cmd 0**）。
- **row t（t≥1）**：执行 `env.take_action(HDF5 joint_action/vector[t], action_type='qpos')` 完成后的状态，对应 HDF5 **row t**（offset 0），不是 row t+1。全量 npz 的 `row_index` 即为该 row；所有 valid 行 `take_action_cnt == row_index`（0 mismatch）。

### 1.2 pilot 定量结果（`alignment_diagnostics.json`）

对每个 valid row t，用 env 实测 endpose 与 HDF5 endpose 的 row t-1 / t / t+1 分别比较（位置误差取左右臂较大者，mm）：

| episode | rows | 最佳 offset 计数 (-1 / 0 / +1) | 平均位置误差 mm (-1 / 0 / +1) | 最大位置误差 mm (-1 / 0 / +1) | row0 误差 |
| --- | --- | --- | --- | --- | --- |
| click_bell ep0 (seed0) | 81 | 3 / **50** / 27 | 7.108 / **0.777** / 7.759 | 23.409 / **2.028** / 25.484 | 0.000 mm |
| click_bell ep1 (seed1，右臂动作) | 76 | 2 / **45** / 28 | 3.767 / **0.463** / 4.131 | 11.791 / **1.495** / 12.672 | 0.000 mm |
| click_bell ep2 (seed2) | 78 | 3 / **49** / 25 | 6.071 / **0.695** / 6.714 | 19.866 / **1.549** / 21.724 | 0.000 mm |
| handover_block ep0 (seed0) | 284 | 32 / **148** / 103 | 7.989 / **3.500** / 9.406 | 31.170 / **36.504** / 47.356 | 0.000 mm |
| place_a2b_left ep0 (seed3) | 152 | 5 / **95** / 51 | 5.844 / **0.790** / 6.186 | 21.731 / **1.810** / 23.642 | 0.000 mm |
| **合计** | **671** | **45 / 387 / 234** | **6.70 / 1.892 / 7.578** | **31.17 / 36.504 / 47.36** | **0.000 mm** |

结论：**offset 0 最优**（平均 1.89 mm，明显优于 -1 的 6.70 mm 与 +1 的 7.58 mm）。逐行 best-offset 中 “+1” 占 234/671，主要集中在动作几乎静止、相邻两行 endpose 差异小于 1 mm 的段（t 与 t+1 亚毫米并列）；offset 0 的总体均值/最大误差与 row0 零误差共同确认 row t ↔ HDF5 row t。handover_block 的右臂动态段个别行残差较大（max 36.5 mm），但其 offset 0 均值 3.50 mm 仍显著优于 ±1（7.99/9.41 mm），不是行号偏移。

### 1.3 全量对齐误差（52,604 行，`qpos_validation.json`）

- `endpose_left_pos_err` (mm)：mean 0.511、median 0.286、p90 1.146、p99 3.121、max 34.493；>5 mm 254 行（0.48%）、>10 mm 115、>20 mm 27。
- `endpose_right_pos_err` (mm)：mean 1.033、median 0.343、p90 1.343、p99 22.290、max 51.111；>5 mm 1,639 行（3.1%）、>10 mm 1,253、>20 mm 679。
- 大残差几乎全部集中在 `handover_block` 右臂动态段（每集 right_pos_max 平均 31.4 mm；1,216/13,830 行 >5 mm；left 0 行 >5 mm），其次 turn_switch（left 172/right 216 行 >5 mm）、place_a2b_left/right 少量；`click_bell` 与 `click_alarmclock` >5 mm 行数为 0/2 与 0。
- 四元数误差：left max 0.0059、right max 0.0026（1-|dot|）；初始 row0 误差 0。
- 这些残差来自回放跟踪误差/接触动力学（见 §2.2），不是标签行号错位；全量仍统一采用 offset 0，且 `row_index`、`take_action_cnt` 明确可追溯。

## 2. 实测数据质量与语义

### 2.1 维度/单位（与 npz 一致）

- `left_arm` / `right_arm`：`[T,6]` float32，**rad**，来自 `robot.get_left_arm_real_jointState()`（`left_entity.get_qpos()`，`fl_joint1..6` / `fr_joint1..6`）。
- `left_gripper_raw` / `right_gripper_raw`：`[T]` float32，**m**，来自 entity qpos 的 `fl_joint7`/`fr_joint7`（prismatic，URDF 限位 [0, 0.04765] m）。
- `left_gripper_norm` / `right_gripper_norm`：`[T]` float32，[0,1]，`clip((raw - (-0.01))/(0.045 - (-0.01)), 0, 1)`（scale 来自 embodiment config）。**这是实测夹爪归一化位置**。
- 夹爪**命令**另存为 `left_gripper_cmd` / `right_gripper_cmd`（来自 `get_*_arm_jointState()[-1]`，与 HDF5 gripper 列一致）；它们与实测 norm 不同（见 §2.3）。
- 全量 arm qpos 范围（按任务）大致落在 [-2.0, 3.0] rad（如 click_bell left [-1.395, 2.268]、right [-1.473, 2.433]；handover_block left [-1.395, 2.792]、right [-0.012, 2.783]；place_a2b_left left [-1.571, 2.522]、right [-2.018, 2.541]），与 HDF5 命令量级一致，单位确认为 rad。

### 2.2 回放跟踪误差（全量 52,604 行）

- 臂 qpos 与 drive target（即 HDF5 命令）之差：left mean |err| 0.002 rad、median 0、p90 0.005、p99 0.031、**max 0.374 rad**；right mean 0.002、median 0、p90 0.005、p99 0.039、max 0.322 rad。绝大多数行 <0.01 rad，但存在少量大偏差行（最大 0.37 rad，主要出现在 handover/turn_switch 的接触/快速段），与 §1.3 的 endpose 大残差一致。参考 click_bell 首轮 probe：左臂 MAE 0.0029 rad、max 0.0065 rad；seed0 回放同样。
- 命令 vs 最终 drive target：逐行检查 `left_arm_target/right_arm_target` 与 HDF5 既一致（pilot/参考 probe 中 absmax 0.0）；`endpose_*_gripper_cmd_err` 全量最大 0.0。
- 结论：**约 97% 以上的行** qpos/endpose 与 HDF5 命令高度一致；少量动态行有可量化跟踪偏差，已保留在数据中（未丢弃/未伪造），供 A2/A3 训练时按需 mask 或加权。

### 2.3 夹爪实测 vs 命令（重要）

- 全量 `|gripper_norm - gripper_cmd|`：left mean 0.178、median 0.002、p90 0.743、p99 0.879、max 1.0；right mean 0.179、median 0.001、p90 0.740、p99 0.905、max 1.0。
- 原因：命令 0 映射 raw -0.01 m，但 URDF 物理下限是 0 m → 实测停在 **norm=0.1818**（raw 0.0），命令 0 与实测 0.1818 恒差 ~0.18；另外闭合/接触时命令与实际有滞后/卡住，少数行差值接近 1.0。命令值（HDF5 gripper / `gripper_cmd`）**不能替代**夹爪真实 qpos；A2/A3 的“真实 qpos”应使用 `*_gripper_raw/_norm`。`left_gripper_cmd`/`right_gripper_cmd` 另存以便对照或构造动作标签。

### 2.4 专家回放成功事件（非策略）

- `success_first_row`：339/345 episodes 在回放过程中 `check_success()` 至少一次返回 True；首次成功 row：min 55、median 134、max 289；`success_flag` 共 5,732 行；click_bell ep0 首次成功在 row 63（复现了 task-8 观察）。
- 6 个 episode 未触发成功（数据仍完整有效，`success_first_row=-1`）：`place_a2b_left` episode1/7/17、`place_a2b_right` episode5/11/21（均为放置类接触/对位段，回放跟踪与原始专家有差异）。
- 采集器把 `check_success` 包成“记录首次 True 但返回 False”，因此 `take_action` 不会在成功处提前停止，能完整回放 success 之后的收尾动作；`env.get_obs` 设为 no-op → **全程不触发相机渲染**（无需 RT），因此 WSL 的 RT 阻塞不影响本采集。
## 3. 数据格式（与 lead 约定一致）

目录：`/home/weiqi/Roll-JEPA/data/robotwin_v2_qpos/raw/<task>/<scene>/<episode_stem>.npz`（本批全部为 `demo_clean`；345 个文件；`episode_stem` 如 `episode0`）。

每个 npz（`np.load` 无 pickle；名称来自 `manifest.json.array_schema`）：

| 数组 | 形状/类型 | 语义 |
| --- | --- | --- |
| `left_arm` | [T,6] float32 | 实测左臂 6 关节 qpos（rad，`fl_joint1..6`） |
| `right_arm` | [T,6] float32 | 实测右臂 6 关节 qpos（rad，`fr_joint1..6`） |
| `left_gripper_norm` | [T] float32 | 实测左夹爪归一化位置 [0,1]（由 raw qpos + scale 得到） |
| `right_gripper_norm` | [T] float32 | 实测右夹爪归一化位置 |
| `left_gripper_raw` | [T] float32 | 实测左夹爪 prismatic qpos（m） |
| `right_gripper_raw` | [T] float32 | 实测右夹爪 prismatic qpos（m） |
| `left_gripper_cmd` / `right_gripper_cmd` | [T] float32 | 夹爪归一化**命令**（= env `get_*_gripper_val` / HDF5 gripper 列；仅作对照） |
| `left_arm_target` / `right_arm_target` | [T,6] float32 | row t 执行后的 drive target（= HDF5 joint_action 对应段） |
| `valid` | [T] bool | 该行是否测量有效；本次 **全部 True**（若无效则 float 数组为 NaN） |
| `row_index` | [T] int32 | HDF5 raw row 号 0..T-1 |
| `endpose_env` | [T,16] float32 | row t 后 `env.get_arm_pose`：`[left_pose(7), left_gripper_cmd, right_pose(7), right_gripper_cmd]` |
| `endpose_left_pos_err` / `endpose_right_pos_err` | [T] float32 | env endpose vs HDF5 endpose row t 的位置误差（m） |
| `endpose_left_quat_err` / `endpose_right_quat_err` | [T] float32 | 四元数误差 `1-|dot|` |
| `endpose_left_gripper_cmd_err` / `endpose_right_gripper_cmd_err` | [T] float32 | gripper 命令字段误差（全量 0） |
| `take_action_cnt` | [T] int32 | row t 后 `env.take_action_cnt`（row0=0；valid 行==row_index） |
| `success_first_row` | int32 scalar | 回放中首次 `check_success()` 为 True 的 row；-1 表示未触发（专家回放，非策略） |
| `success_flag` | [T] uint8 | row >= success_first_row（在 valid 内） |
| `seed` | int64 scalar | 来自 archive `seed.txt` 第 N 项 |

**T = HDF5 raw 行数**（不是 retained cache 行数）。要映射到现有 V2 cache 的 retained frames，请用 `data/robotwin_v2_cache_*/frames.i32`（例如 click_bell clean episode0：HDF5 raw 81 行，cache retained 70 帧，frames.i32 = [0,2,3,...,80]）。`row_index` 即 raw 行号，可直接用 `frames[retained_idx]` 索引本 npz。

`manifest.json` 每集字段：`split/task/scene/episode/stem/seed/hdf5/hdf5_rel/npz/status/raw_rows/valid_rows/invalid_rows/success_first_row/success_hit/setup_s/replay_s/total_s/mean_step_ms/alignment{...}/errors/npz_bytes`；并含 `alignment_convention`、`array_schema`、`seed_mapping`、`counts`、`missing`、`failures`。`manifest.json` 顶层 `episodes` 与预期 episode 一一对应（345 条）。

## 4. 覆盖明细

| split | task | episodes（cache/archive 实际） | raw rows | valid rows | status |
| --- | --- | --- | --- | --- | --- |
| train | click_bell | 50/50 | 3,908 | 3,908 | 全部采集，0 失败 |
| train | handover_block | 49/49（缺 ep29，源数据无） | 13,830 | 13,830 | 全部采集，0 失败 |
| train | place_a2b_left | 49/49（缺 ep44） | 7,385 | 7,385 | 全部采集，0 失败 |
| val | turn_switch | 48/48（缺 ep38, ep46） | 4,722 | 4,722 | 全部采集，0 失败 |
| blind | click_alarmclock | 50/50 | 4,317 | 4,317 | 全部采集，0 失败 |
| blind | handover_mic | 50/50 | 11,162 | 11,162 | 全部采集，0 失败 |
| blind | place_a2b_right | 49/49（缺 ep46） | 7,280 | 7,280 | 全部采集，0 失败 |
| **合计** | 7 tasks | **345/345** | **52,604** | **52,604** | **0 失败 / 0 缺失** |

- 缺失的 5 个索引（handover_block 29、place_a2b_left 44、turn_switch 38/46、place_a2b_right 46）在 cache `episodes.json` 与 archive HDF5 中均不存在（checked），因此“expected”按 cache 实际清单计数，不列为失败。
- `success_first_row` 触发：339/345 episodes；未触发 6 个：place_a2b_left ep1/7/17、place_a2b_right ep5/11/21（见 §2.4）。

## 5. 耗时与并行

| 阶段 | 时间 |
| --- | --- |
| 全量 3 worker 墙钟 | **03:14:00 → 03:25:24 AWST = 684 s（11m24s）** |
| worker 自身 elapsed | 676.5 / 682.4 / 679.8 s（worker0/1/2，各 115 episodes） |
| setup 合计/平均 | 472.1 s / 1.368 s per ep（每任务首个 episode 20.7–21.4 s——cuRobo 初始化；之后复用 env 仅 **0.11–0.13 s**） |
| replay 合计/平均 | 1533.8 s / 4.446 s per ep；按任务均值：click_bell 1.97、handover_block 8.13、place_a2b_left 4.30、turn_switch 2.52、click_alarmclock 2.30、handover_mic 7.87、place_a2b_right 4.01 s/ep |
| 平均/最大每集总耗时 | 5.9 s / 32.24 s |
| pilot 对齐验证 | pilot 共 3 次运行（前两次在 npz 写出后因 diagnostics 字符串键 KeyError 失败，修复后 32 s 通过）约 2.6 分钟；额外 handover_block/place_a2b_left 对齐诊断 64 s；合计约 3.7 分钟 |
| 并行资源 | 3 worker 并行；GPU 已用约 7.5 GB（nvidia-smi 观测；cuRobo 初始化占 GPU，采集本身不渲染）；RAM 约 6 GB；CPU 20 核可用 |

关键优化：**同一进程内按任务复用 env 对象**——`setup_demo` 第二次起仅 0.11–0.13 s（probe 验证 24.83 s → 0.13 s），而每集仍需重新初始化场景/机器人，但 cuRobo planner 保留。3 个 worker 按全局 episode 序号 `idx % 3` 分配（每个任务各 ~1/3 episode），各 worker 每任务只初始化一次 planner；故 345 集只需 ~21 次冷启动。

## 6. 采集方法 / 复现命令

采集器：`/home/weiqi/robotwin_work/collect_qpos_replay.py`（663 行；`--merge` 合并 manifest）。

```bash
export ROBOTWIN_ROOT=/home/weiqi/RoboTwin
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json
export LD_LIBRARY_PATH=/usr/lib/wsl/lib:/usr/lib/x86_64-linux-gnu
cd /home/weiqi/robotwin_work
# 3 worker（各 115 episodes；可 --tasks/--splits/--episode-stems 过滤）
for i in 0 1 2; do
  /home/weiqi/robotwin_env/bin/python collect_qpos_replay.py --num-workers 3 --worker-id $i --manifest-name worker$i \
    > /home/weiqi/robotwin_logs/qpos_worker$i.log 2>&1 &
done
wait
# 合并 manifest + collection_summary + alignment_diagnostics
/home/weiqi/robotwin_env/bin/python collect_qpos_replay.py --merge
# pilot 对齐诊断（写入 _manifests/pilot_*.json，merge 时并入 alignment_diagnostics）
/home/weiqi/robotwin_env/bin/python collect_qpos_replay.py --splits train --tasks click_bell \
  --episode-stems episode0 episode1 episode2 --num-workers 1 --worker-id 0 \
  --alignment-diagnostics --pilot-out /home/weiqi/robotwin_work/qpos_pilot_clickbell.json \
  --manifest-name pilot_worker0
```

流程（每 episode）：
1. 从 cache `episodes.json` 取 HDF5 路径；从 archive `data/robotwin_v2_archives/<task>.zip:<task>/<scene>/seed.txt` 取第 N 项 seed（N=文件号）；打开 HDF5 取 `joint_action/vector`（T×14）与 `endpose`（T×16）。
2. `setup_demo(now_ep_num=ep, seed=seed, is_test=True, **task_options)`；`env.step_lim=max(5000, T+50)`。
3. 用 wrapper 包 `env.check_success`：调用原函数并记录首次 True 的 row，但始终返回 False，因此 `take_action` 不会中途因 `eval_success` 提前返回，也不进入成功分支的 `get_obs()`；`env.get_obs` 设为 no-op，彻底避免 RT 渲染。
4. row0 读取初始状态；对 t=1..T-1：`env.take_action(actions[t].astype(float32), action_type="qpos")` → 读真实 qpos（arm qpos 来自 entity、夹爪 raw 来自 `*_joint7` qpos）与 `env.get_arm_pose` → 计算与 HDF5 endpose row t 的误差 → 存 npz。
5. 每 episode 写 partial manifest（崩溃安全）；`--merge` 汇总为 `manifest.json`/`collection_summary.json`/`alignment_diagnostics.json`。

输出目录下另有 `cache_build_summary.json`（03:26，由 lead 的 A2 cache builder 生成，**不是本采集器产出**，未改动）。

## 7. 已知限制 / 失败

- **0 失败**（345/345 episodes `status=ok`；无 `errors`）；无重试、无失败 episode。
- 少数行存在回放跟踪偏差（§1.3/§2.2）：handover_block 动态右臂最多约 51 mm endpose / 0.37 rad qpos 偏差；全量 endpose >5 mm 行比例 left 0.48%、right 3.1%。这些行仍 `valid=True`（数据是实测的，不是坏值）；如需严格对齐的子集，可按 npz 中的误差数组加 mask。
- 6 个 episode 的 `success_first_row=-1`（§2.4），是回放未触发环境成功判定，不是采集失败；不要把这些当成“专家轨迹失败”。
- qpos 每 `take_action` 采样一次（动作结束后），不是 250 Hz 物理子步采样；若 A2/A3 需要子步频率，需另加采样（未做）。
- 仅采集 clean 场景、全部 7 个任务；未采 `demo_randomized`（task 未要求），未采集图像/点云（本采集不需要渲染）。
- `eval_success`/`success_*` 仅来自专家 HDF5 动作回放；**没有任何 V2 策略闭环成功率**。
- 本采集未修改 Roll-JEPA 现有代码、V2 cache/HDF5、checkpoint；新增数据目录为 `data/robotwin_v2_qpos/`。

## 8. 产物索引

- `/home/weiqi/Roll-JEPA/data/robotwin_v2_qpos/manifest.json`（345 episodes，hdf5→npz、raw_rows、seed、valid、alignment、convention）
- `/home/weiqi/Roll-JEPA/data/robotwin_v2_qpos/collection_summary.json`（覆盖/耗时/对齐/pilot）
- `/home/weiqi/Roll-JEPA/data/robotwin_v2_qpos/alignment_diagnostics.json`（5 pilot episodes offset 对比）
- `/home/weiqi/Roll-JEPA/data/robotwin_v2_qpos/raw/<task>/demo_clean/episode*.npz`（345 文件，15 MB）
- `/home/weiqi/robotwin_work/qpos_collection_summary.json`、`qpos_alignment_diagnostics.json`、`qpos_validation.json`（副本/校验）
- `/home/weiqi/robotwin_work/qpos_pilot_clickbell.json`、`qpos_pilot_handover_block.json`、`qpos_pilot_place_a2b_left.json`
- `/home/weiqi/robotwin_work/collect_qpos_replay.py`、`run_qpos_collection.sh`
- 日志：`/home/weiqi/robotwin_logs/qpos_worker{0,1,2}.log`、`qpos_collect_pilot.log`、`qpos_pilot_{handover_block,place_a2b_left}.log`、`qpos_merge.log`、`reuse_probe.log`