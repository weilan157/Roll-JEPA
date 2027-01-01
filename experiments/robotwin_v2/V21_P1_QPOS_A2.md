# Roll-JEPA V2.1 P1：真实关节 qpos 采集、对齐与 A2 状态输入

> 日期：2027-01-02（Australia/Perth）  
> 分支：`experiment/rolljepa-v2`  
> 前序：P0 见 [V21_P0_DIAGNOSTICS.md](V21_P0_DIAGNOSTICS.md)；A1 历史动作见
> [V21_P1_ACTION_HISTORY.md](V21_P1_ACTION_HISTORY.md)（commit `4d096c3`）  
> 范围：**不启动 35 任务训练**；完成真实 qpos 全量采集与对齐，并把实测 qpos 作为
> A2 状态输入做匹配训练/离线评估；A3 相对 qpos 动作为设计与下一步（本轮不训练）。

## 0. 摘要

- **真实 qpos 已全量采集并完成对齐**：345/345 clean episodes（7 任务）、
  52,604/52,604 raw rows、0 失败/0 invalid。对齐约定为 row0=setup_demo 初始
  状态、row t=执行 HDF5 action row t 后状态，与 HDF5 endpose **row t
  （offset 0）**；pilot 671 行 offset0 平均位置误差 1.89 mm（offset −1/+1
  为 6.70/7.58 mm），全量 left mean 0.511 mm / right mean 1.033 mm。少量动态
  回放段有较大跟踪偏差（handover_block 右臂 worst 51 mm；>5 mm 行比例 left
  0.48%/right 3.1%），误差数组随 npz 保存。
- **A2 数据与代码已打通**：最终 cache 为 train [21,785,14]、val [3,280,14]、
  blind [19,832,14] 的 retained-frame 实测 qpos（`qpos_state.f32`）与 30D
  state bounds；A2 状态为每臂 15D
  `[endpose(7), gripper cmd(1), arm qpos(6), gripper norm(1)]` ×2 = 30D，
  `per_arm_dim=15`。action head 输入与 JEPA world 维度保持 1792/1920 与 640
  不变，A1 history 保留；旧 16D 配置/checkpoint 兼容。
- **A2 的 action 结果随 split 一致地反向**：两个匹配配置（`no_language + history`
  与 `full + history`）加入 qpos state 后，**val L1 都略差**（0.1849→0.1897，
  **+2.6%**；0.2288→0.2324，**+1.6%**），但 **blind 都改善**
  （0.1291→0.1251，**−3.1%**；0.1335→0.1279，**−4.2%**；blind task-equal
  −2.5%/−3.2%）。blind 改善主要来自 `handover_mic`（−4.8%/−6.2%），
  `place_a2b_right` 在两个变体中都变差（+3.7%/+2.5%）；因此不能宣称 qpos
  有一致净收益，也不能忽略其 blind 信号。
- **qpos 因果探针确认两个模型都确实使用 qpos**：no_language 变体的
  correct / mean_qpos（训练中心）/ shuffled_qpos 的 val L1 为
  **0.1897 / 0.3375 / 0.1944**，blind 为 **0.1251 / 0.1810 / 0.1292**；
  full 变体为 **0.2324 / 0.3312 / 0.2355**（val）与
  **0.1279 / 0.1720 / 0.1319**（blind）。mean_qpos 是分布外对照，
  shuffled_qpos 为 batch 内近似错配，二者都变差，说明 A2 的 val 退化不是
  “模型忽略 qpos”，而是 qpos 信号/表示/数据质量的净效应问题。
- **结论**：A2 数据采集与工程实现完成，但当前回放 qpos + 直接拼接 state 的
  方案没有带来一致净收益（val 两个变体都变差、blind 两个变体都改善、量级
  约 ±2–4%）。因此暂不把 qpos 接入 35 任务，也暂不进入 A3 训练；下一步先做误差感知 qpos mask/
  加权、独立 qpos encoder、夹爪分离，或更好的 qpos 采集，再评估 A3（相对
  qpos 动作，设计与风险见 §5）。仍然没有闭环结果。

## 1. 真实 qpos 全量采集与对齐

完整审计见 [QPOS_COLLECTION.md](QPOS_COLLECTION.md)；采集器快照为
[collect_qpos_replay.py](collect_qpos_replay.py)，机器可读汇总在
[results/mini_ablations/v21/p1/qpos/](results/mini_ablations/v21/p1/qpos/)。

### 1.1 覆盖与耗时

- 在 WSL（`/home/weiqi/RoboTwin` @ `5fafb0e`、`/home/weiqi/robotwin_env`）中用
  HDF5 `joint_action/vector` 离线回放，采集 train/val/blind **全部 345 个 clean
  episodes**（train 148、val 48、blind 149）的真实 qpos：**52,604 / 52,604 raw
  rows，全部 valid=True，0 失败/0 缺失**。数据在
  `data/robotwin_v2_qpos/raw/<task>/demo_clean/episodeN.npz`（15 MB）。
- seed 映射为 `episode N → archive <task>.zip:<task>/demo_clean/seed.txt 第 N 项`
  （各任务 seed 列表非连续）；345 条校验 0 mismatch。
- 3 worker 并行墙钟 **11 分 24 秒**；每集 mean 5.9 s / max 32.24 s；同进程复用
  env 后 setup 从 ~21 s 降到 0.11–0.13 s；无需 RT 渲染（`env.get_obs` no-op，
  `check_success` 包装为记录但不提前停止）。专家回放在 339/345 集中触发过环境
  success；6 个放置类 episode 未触发（数据仍完整），这些 `success_*` 仅来自
  专家动作回放，不是 V2 策略闭环。
- 采集器把 `check_success` 包装为“记录首次 True 但返回 False”，所以能完整
  回放 success 之后的收尾动作；`eval_success/success_flag` 见 npz。

### 1.2 对齐约定与验证（offset 0）

- **row 0** = `setup_demo` 后、尚未执行动作的初始状态；与 HDF5 row0 的 endpose
  误差 0.000 mm、四元数/gripper 命令误差 0（5 个 pilot 全部）。
- **row t (t≥1)** = 执行 `env.take_action(joint_action/vector[t], "qpos")` 后的
  实测状态，对应 HDF5 **endpose row t（offset 0）**，不是 t±1；所有 valid 行
  `take_action_cnt == row_index`（0 mismatch）。
- pilot 5 episodes（click_bell 0/1/2、handover_block 0、place_a2b_left 0，共
  671 行）：offset 0 平均位置误差 **1.89 mm**，明显优于 offset −1 的 6.70 mm
  与 +1 的 7.58 mm；最佳 offset 计数 0:387 / −1:45 / +1:234（“+1”多数是动作近乎
  静止、相邻行 endpose 差 <1 mm 的并列行）；row0 误差 0.000 mm。
- 全量 52,604 行：left endpose mean **0.511 mm** / p99 3.12 / max 34.49 mm，
  right mean **1.033 mm** / p99 22.29 / max 51.11 mm；>5 mm 行比例 left 0.48%、
  right 3.1%，主要集中在 **handover_block 动态右臂**（该任务每集 right_pos_max
  平均 31.4 mm）以及 turn_switch 的少数动态段。这是回放跟踪/接触差异，不是行号
  偏移（offset ±1 的均值显著更差）。

### 1.3 语义、夹爪真实值与限制

- 15 MB npz 每集包含 `left_arm/right_arm [T,6]`（rad）、`left/right_gripper_raw
  [T]`（m）、`left/right_gripper_norm [T]`（[0,1]）、夹爪命令、endpose_env、
  逐行 endpose 误差、valid、row_index、take_action_cnt、success/seed 等；T 为
  HDF5 raw 行数。
- **夹爪命令不能冒充真实 qpos**：全量 `|gripper_norm − gripper_cmd|` mean 0.178、
  p90 ~0.74、max 1.0；命令 0 映射 raw −0.01 m，但 URDF 物理下限 0 m，实测停在
  norm=0.1818。A2 输入使用实测 `*_gripper_norm`，夹爪命令仍保留在 endpose 中
  作为“指令”。
- 臂 qpos vs 命令：mean |err| 0.002 rad、p99 0.031/0.039、max 0.374 rad；绝大多数
  行 <0.01 rad，少量快速/接触段偏差大。qpos 是**回放重构的实测值**，不是原始
  episode 的 bit-exact 内部 qpos；全量仍统一采用 offset 0，误差数组随 npz 提供，
  可按需 mask/加权。A2 本轮使用全部 valid 行（未按误差过滤），这是解释结果时
  必须考虑的噪声来源。
- 每个 `take_action` 后采样一次（非 250 Hz 子步）；只采 clean；未采集图像；
  无策略闭环结果。

### 1.4 从 raw qpos 到 retained-frame cache

`build_qpos_cache.py` 用现有 cache 的 `frames.i32` 把 raw row qpos 对齐到
retained 帧，并写入：

- `data/robotwin_v2_cache_{split}/qpos_state.f32`：train [21,785,14]、val
  [3,280,14]、blind [19,832,14]；顺序为
  `[left_arm(6), left_gripper_norm(1), right_arm(6), right_gripper_norm(1)]`；
- `robotwin_stats_qpos.json`：保留原 stats 的 meta/action 统计，并把 16D state
  bounds 扩展为 30D（布局见 §2.1），同时记录 qpos 自身 min/max；
- `qpos_meta.json`：源 npz、raw rows、retained 选中行、qpos min/max 与 sha256。

示例（click_bell episode0）：HDF5 raw 81 行、cache retained 70 帧，
`frames.i32=[0,2,3,...,80]`，cache 取 raw row 0,2,3,... 的 qpos；raw/retained
索引不混用。所有 qpos 选定行 finite；gripper 范围 [0.182, 1.0]（物理下限
对应 0.1818）。

## 2. A2 实现：实测 qpos 状态输入

### 2.1 状态布局与网络

A2 把每臂状态从 8D 扩展为 15D：

```
per-arm state 15D = [endpose(7), gripper command(1), measured arm qpos(6), measured gripper qpos norm(1)]
state 30D = [left_15D, right_15D]
```

- `RoboTwinDataset` 可选读取 `dataset.qpos_vectors_path`（默认不读，旧行为 16D
  完全不变）；若提供，则按上述布局拼成 30D `state`/`future_state`。
- `BimanualStateEncoder` 配置 `model.state.per_arm_dim: 15`；总输出维度仍
  256（2×128），因此 **action head 输入维度（1792/1920）与 JEPA world 维度
  （640）不变**；只是 robot state embedding 现在编码 endpose+实测 qpos。
  A1 历史分支保持不变。
- 归一化：`state_min/max` 30D 来自 train split 的 endpose 边界 + qpos 边界；
  A2 policy 仍用 train bounds 归一化所有 split；evaluation split 只切换数据集
  路径，不改变 policy 的 norm buffers。
- 旧配置默认 `qpos_vectors_path` 缺失 → 16D state，旧 checkpoint 严格兼容。
  `resolve_config_paths` 新增 `dataset.qpos_vectors_path` 与
  `evaluation.*.qpos_vectors_path` 的绝对路径解析。
- 相关代码：`dataloader/robotwin_dataset.py`、`train_v2.py`（路径解析/批传递）、
  `build_qpos_cache.py`、`qpos_state_probe.py`；A2 配置
  `configs/ablations/full_v2_prev_action_qpos.yaml` 与
  `full_v2_prev_action_no_language_qpos.yaml`（均保留 A1 history）。
- 新测试：`tests/test_v22_qpos_state.py`（7 项）覆盖 30D 状态拼接、legacy 16D
  回退、state encoder、history+qpos policy forward、A2 配置/路径解析、30D bounds
  扩展、qpos cache builder 的 retained 选择与 qpos probe 条件。V2 单测合计见
  §6。

### 2.2 训练配置与对照

- `full_v2_prev_action_no_language_qpos`：A1 最佳配置（no_language + history）+
  实测 qpos state；
- `full_v2_prev_action_qpos`：A1 full（language + history）+ 实测 qpos state。

两配置只改变 state 输入（30D / per_arm_dim 15）与 qpos 数据路径，其他训练
预算、seed、三阶段计划、动作头、JEPA、历史分支均与对应 A1 变体一致。因此：
- 与对应 A1 变体的差异 = A2 qpos state 的贡献（同 seed、同预算）；
- 与 P0 锚点的差异 = A1 history + A2 qpos 的合计。

## 3. 结果

### 3.1 训练曲线与成本（A2 首变体）

`full_v2_prev_action_no_language_qpos`（A1 最佳配置 + qpos state）完整未中断
训练：

| Stage | Val action L1 ↓ | Val raw MAE ↓ | Val next L1 ↓ | Val JEPA MSE ↓ | Gripper acc ↑ | Stage 时间 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| stage1 / epoch1 | 0.20002 | 0.23976 | 0.17528 | 0.08005 | 0.8224 | 406.2 s |
| stage2 / epoch2 | 0.19176 | 0.23088 | 0.16036 | 0.08538 | 0.8242 | 458.7 s |
| stage3 / epoch3 | **0.18973** | 0.22781 | **0.15425** | 0.08226 | 0.8264 | 585.2 s |

- 三个阶段合计 1450.1 s（24.2 min），最佳 stage3；对应 A1 `no_language`
  锚点同阶段为 0.19206 / 0.18542 / 0.18494（合计 1478.8 s）。A2 在每个阶段
  都略差：**+4.1% / +3.4% / +2.6%**。
- 配对记录：`full_v2_prev_action_qpos`（带语言）评估见 §3.5。

### 3.2 主结果与 A1 锚点对比

独立 val/blind 复评与训练验证一致（A2 val 0.18973）；L1 越低越好：

| Variant | Val L1 | Val exec16 | Val next L1 | Blind L1 | Blind task-eq | Blind exec16 | Blind next L1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `full_v2`（P0） | 0.2599 | 0.2234 | 0.2622 | 0.1541 | 0.1273 | 0.1317 | 0.1794 |
| `full_v2_prev_action`（A1） | 0.2288 | 0.1774 | 0.2208 | 0.1335 | 0.1114 | 0.1058 | 0.1528 |
| `no_language`（P0） | 0.2160 | 0.1766 | 0.2012 | 0.1423 | 0.1212 | 0.1159 | 0.1621 |
| `full_v2_prev_action_no_language`（A1） | **0.1849** | **0.1373** | 0.1594 | 0.1291 | 0.1102 | 0.1002 | 0.1456 |
| `full_v2_prev_action_no_language_qpos`（A2） | 0.1897 | 0.1408 | **0.1543** | **0.1251** | **0.1074** | **0.0967** | **0.1405** |
| `full_v2_prev_action_qpos`（A2） | 0.2324 | 0.1884 | 0.2281 | 0.1279 | 0.1078 | 0.0996 | 0.1457 |

A2 相对对应 A1 锚点（`full_v2_prev_action_no_language`）：

| 指标 | Val（A1 → A2） | Blind（A1 → A2） |
| --- | ---: | ---: |
| Action L1 | 0.1849 → 0.1897（**+2.6% 变差**） | 0.1291 → 0.1251（**−3.1% 改善**） |
| Exec16 L1 | 0.1373 → 0.1408（+2.6%） | 0.1002 → 0.0967（−3.6%） |
| Task-equal L1 | 0.1849 → 0.1897 | 0.1102 → 0.1074（−2.5%） |
| Raw MAE（逐帧） | 0.1976 → 0.2082（+5.4%） | 0.1368 → 0.1320（−3.5%） |
| Prefix1 L1 | 0.1134 → 0.1121（−1.2%） | 0.0735 → 0.0695（−5.4%） |
| Arm left MAE | 0.2004 → 0.2414（+20.5%） | 0.1116 → 0.1090（−2.3%） |
| Arm right MAE | 0.2053 → 0.1854（−9.7%） | 0.1713 → 0.1619（−5.5%） |
| Gripper MAE | 0.1656 → 0.1773（+7.1%） | 0.1087 → 0.1113（+2.4%） |
| Gripper accuracy | 0.8558 → 0.8264 | 0.9152 → 0.9144 |
| Gripper event F1 | 0 → 0.0068 | 0.1038 → 0.1140 |

- **净效应混合、且量级小（约 ±2–3%）**：val 变差主要来自左臂与夹爪；blind
  改善来自双臂（尤其右臂）、整个 chunk/exec16 与 prefix；盲测夹爪事件 F1
  也略升但低于 A1 full 的 0.1317。
- Blind 分任务 L1（A1 → A2）：`click_alarmclock` 0.0701 → 0.0686（−2.3%）、
  `place_a2b_right` 0.0685 → 0.0710（+3.7% 变差）、`handover_mic` 0.1919 →
  0.1828（−4.8%）。与 A1 一致，A2 也在 click/handover 上更好、place 上更差。
- JEPA MSE（A2 val 0.0823 / blind 0.0418）低于 A1（0.1416 / 0.0562），但
  A2 的 robot state embedding 输入已包含 qpos，world 内容不同，**不能**把这
  当作世界模型变好；next-action L1 也略好（val 0.1543 vs 0.1594；blind
  0.1405 vs 0.1456），同样受过 next-history 与共享表征影响。

### 3.3 细粒度指标

下表由 `summarize_v21.py` 生成（`frame` 帧加权，`task-eq`/`episode-eq` 等权；
本表 `raw` 为逐帧平均口径，与 suite 的按有效步加权 raw 略有差异；L1 一致）：

*All numbers are offline demonstration-prediction metrics; not closed-loop success.*

**Validation (turn_switch; 3,280 frames)**

| Variant | Action L1 frame | Action L1 task-eq | Action L1 episode-eq | Raw MAE frame | Exec16 L1 | Exec16 raw | Prefix1 L1 | Prefix4 L1 | Prefix8 L1 | Prefix16 L1 | Prefix32 L1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| full_v2 | 0.2599 | 0.2599 | 0.2595 | 0.2931 | 0.2234 | 0.2542 | 0.1875 | 0.1925 | 0.1999 | 0.2234 | 0.2599 |
| no_language | 0.2160 | 0.2160 | 0.2156 | 0.2368 | 0.1766 | 0.1956 | 0.1579 | 0.1574 | 0.1605 | 0.1766 | 0.2160 |
| full_v2_prev_action | 0.2288 | 0.2288 | 0.2282 | 0.2545 | 0.1774 | 0.1986 | 0.1307 | 0.1375 | 0.1481 | 0.1774 | 0.2288 |
| full_v2_prev_action_no_language | 0.1849 | 0.1849 | 0.1846 | 0.1976 | 0.1373 | 0.1471 | 0.1134 | 0.1139 | 0.1185 | 0.1373 | 0.1849 |
| full_v2_prev_action_no_language_qpos | 0.1897 | 0.1897 | 0.1894 | 0.2082 | 0.1408 | 0.1555 | 0.1121 | 0.1112 | 0.1179 | 0.1408 | 0.1897 |
| full_v2_prev_action_qpos | 0.2324 | 0.2324 | 0.2320 | 0.2644 | 0.1884 | 0.2164 | 0.1525 | 0.1555 | 0.1643 | 0.1884 | 0.2324 |

| Variant | Arm left MAE | Arm right MAE | Gripper MAE | Exec16 arm left | Exec16 arm right | Exec16 gripper | Gripper event F1 | Precision | Recall | Timing MAE (steps) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| full_v2 | 0.3403 | 0.3027 | 0.1233 | 0.2931 | 0.2657 | 0.1033 | 0.0000 | 0.0000 | 0.0000 | - |
| no_language | 0.2534 | 0.2465 | 0.1576 | 0.2117 | 0.2018 | 0.1286 | 0.0000 | 0.0000 | 0.0000 | - |
| full_v2_prev_action | 0.2846 | 0.2562 | 0.1588 | 0.2204 | 0.1989 | 0.1323 | 0.0000 | 0.0000 | 0.0000 | - |
| full_v2_prev_action_no_language | 0.2004 | 0.2053 | 0.1656 | 0.1527 | 0.1471 | 0.1301 | 0.0000 | 0.0000 | 0.0000 | - |
| full_v2_prev_action_no_language_qpos | 0.2414 | 0.1854 | 0.1773 | 0.1887 | 0.1270 | 0.1412 | 0.0068 | 0.0046 | 0.0130 | 0.0000 |
| full_v2_prev_action_qpos | 0.3145 | 0.2505 | 0.1555 | 0.2644 | 0.1967 | 0.1312 | 0.0000 | 0.0000 | 0.0000 | - |

**Blind (three tasks; 19,832 frames)**

| Variant | Action L1 frame | Action L1 task-eq | Action L1 episode-eq | Raw MAE frame | Exec16 L1 | Exec16 raw | Prefix1 L1 | Prefix4 L1 | Prefix8 L1 | Prefix16 L1 | Prefix32 L1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| full_v2 | 0.1541 | 0.1273 | 0.1270 | 0.1695 | 0.1317 | 0.1444 | 0.1156 | 0.1157 | 0.1198 | 0.1317 | 0.1541 |
| no_language | 0.1423 | 0.1212 | 0.1209 | 0.1506 | 0.1159 | 0.1223 | 0.0919 | 0.0951 | 0.1012 | 0.1159 | 0.1423 |
| full_v2_prev_action | 0.1335 | 0.1114 | 0.1112 | 0.1454 | 0.1058 | 0.1155 | 0.0819 | 0.0842 | 0.0907 | 0.1058 | 0.1335 |
| full_v2_prev_action_no_language | 0.1291 | 0.1102 | 0.1100 | 0.1368 | 0.1002 | 0.1060 | 0.0735 | 0.0763 | 0.0839 | 0.1002 | 0.1291 |
| full_v2_prev_action_no_language_qpos | 0.1251 | 0.1074 | 0.1072 | 0.1320 | 0.0967 | 0.1010 | 0.0695 | 0.0729 | 0.0802 | 0.0967 | 0.1251 |
| full_v2_prev_action_qpos | 0.1279 | 0.1078 | 0.1076 | 0.1381 | 0.0996 | 0.1073 | 0.0762 | 0.0775 | 0.0843 | 0.0996 | 0.1279 |

| Variant | Arm left MAE | Arm right MAE | Gripper MAE | Exec16 arm left | Exec16 arm right | Exec16 gripper | Gripper event F1 | Precision | Recall | Timing MAE (steps) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| full_v2 | 0.1390 | 0.2151 | 0.1248 | 0.1142 | 0.1873 | 0.1066 | 0.1265 | 0.1392 | 0.1159 | 0.6704 |
| no_language | 0.1227 | 0.1905 | 0.1143 | 0.0925 | 0.1621 | 0.0921 | 0.0771 | 0.0857 | 0.0701 | 0.6667 |
| full_v2_prev_action | 0.1184 | 0.1814 | 0.1181 | 0.0875 | 0.1499 | 0.0961 | 0.1317 | 0.1450 | 0.1206 | 0.6409 |
| full_v2_prev_action_no_language | 0.1116 | 0.1713 | 0.1087 | 0.0793 | 0.1406 | 0.0820 | 0.1038 | 0.1169 | 0.0933 | 0.6462 |
| full_v2_prev_action_no_language_qpos | 0.1090 | 0.1619 | 0.1113 | 0.0762 | 0.1313 | 0.0848 | 0.1140 | 0.1266 | 0.1037 | 0.6482 |
| full_v2_prev_action_qpos | 0.1161 | 0.1693 | 0.1109 | 0.0859 | 0.1350 | 0.0880 | 0.1254 | 0.1391 | 0.1142 | 0.6464 |

### 3.4 qpos 因果探针

探针输出见 [qpos_state_probe.json](results/mini_ablations/v21/p1/qpos/qpos_state_probe.json)
（含两个 A2 变体）。

`qpos_state_probe.py` 只替换 30D state 中的 qpos 槽位（left 8:15、right
23:30），保持图像、endpose/gripper 命令、语义与 A1 history 不变：

- `correct`：对齐后的实测 qpos；
- `mean_qpos`：全部 qpos 槽位替换为 train bounds 中点（归一化 0；分布外）；
- `shuffled_qpos`：qpos 槽位取自同一 batch 中相隔约半个 batch 的另一帧
  （endpose/gripper 命令仍为当前行，两者不一致）。

| Split | Condition | L1 full | L1 exec16 | L1 task-eq | raw MAE |
| --- | --- | ---: | ---: | ---: | ---: |
| val | correct | **0.1897** | **0.1408** | 0.1897 | 0.2278 |
| val | mean_qpos | 0.3375 | 0.3029 | 0.3375 | 0.3884 |
| val | shuffled_qpos | 0.1944 | 0.1477 | 0.1944 | 0.2317 |
| blind | correct | **0.1251** | **0.0967** | **0.1074** | 0.1375 |
| blind | mean_qpos | 0.1810 | 0.1586 | 0.1722 | 0.1953 |
| blind | shuffled_qpos | 0.1292 | 0.1015 | 0.1126 | 0.1416 |

- 去掉 qpos 信息（mean_qpos）使 val L1 变差 **+77.9%**、blind 变差 **+44.6%**；
  shuffled_qpos 也分别变差 +2.4%/+3.2%（batch 内相邻帧 qpos 相近，错配较弱）。
- 任务级 blind（correct / mean / shuffled）：click_alarmclock 0.0685 / 0.1687 /
  0.0774；place_a2b_right 0.0710 / 0.1263 / 0.0759；handover_mic 0.1828 /
  0.2215 / 0.1843。
- 结论：**A2 模型确实在使用 qpos**（不是忽略 qpos 后因其他训练噪声变差）；
  mean_qpos 的巨大退化包含分布外因素，不能单独作为因果效应量，但结合
  A2 vs A1 的差异仍表明当前 qpos 的净效应并非一致正收益。

### 3.5 带语言 A2 变体（full + history + qpos）

| Stage | Val action L1 ↓ | Val raw MAE ↓ | Val next L1 ↓ | Val JEPA MSE ↓ | Gripper acc ↑ | Stage 时间 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| stage1 / epoch1 | 0.24392 | 0.28439 | 0.24355 | 0.07349 | 0.8482 | 463.5 s |
| stage2 / epoch2 | 0.23804 | 0.27768 | 0.23343 | 0.09055 | 0.8504 | 512.2 s |
| stage3 / epoch3 | **0.23240** | 0.27053 | **0.22809** | 0.09782 | 0.8425 | 788.0 s |

- 三个阶段合计 1763.7 s（29.4 min），最佳 stage3；对应 A1 `full_v2_prev_action`
  锚点为 0.23531 / 0.22897 / 0.22876，A2 三阶段分别差 **+3.7% / +4.0% /
  +1.6%**。
- 相对 A1 full：**val** L1 0.2288→0.2324（+1.6%）、exec16 0.1774→0.1884
  （+6.2%）、raw 0.2545→0.2644（+3.9%）、prefix1 0.1307→0.1525（+16.7%）；
  左臂 MAE 0.2846→0.3145（+10.5%）、右臂 0.2562→0.2505（−2.2%）、
  gripper MAE 0.1588→0.1555（−2.1%）、gripper acc 0.8431→0.8425、
  val 事件 F1 均 0。
- **blind** L1 0.13348→0.12791（**−4.2%**）、task-equal 0.11138→0.10783
  （−3.2%）、exec16 0.10581→0.09959（−5.9%）、raw 0.1454→0.1381（−5.0%）、
  prefix1 0.08190→0.07620（−7.0%）；左臂 0.1184→0.1161、右臂
  0.1814→0.1693、gripper MAE 0.1181→0.1109（−6.1%）、gripper acc
  0.9179→0.9185（≈）；盲测事件 F1 0.1317→0.1254（−4.8%）。
- blind 分任务 L1（A1 full → A2 full）：click_alarmclock 0.0592→0.0593（≈）、
  place_a2b_right 0.0723→0.0742（+2.5% 变差）、handover_mic 0.2026→0.1900
  （−6.2%）。
- qpos 探针（full 变体）：correct / mean_qpos / shuffled_qpos 的 val L1 为
  **0.2324 / 0.3312 / 0.2355**（mean +42.5%，shuffled +1.3%），blind 为
  **0.1279 / 0.1720 / 0.1319**（mean +34.4%，shuffled +3.1%）；exec16 val
  0.1884 / 0.2917 / 0.1932，blind 0.0996 / 0.1508 / 0.1043。即带语言模型同样
  强烈使用 qpos。
- **两个 A2 变体呈现一致的 split 方向**：val 都变差（+2.6% / +1.6%）、blind
  都改善（−3.1% / −4.2%）；因此这不是语言开关的偶然交互，而是 qpos 状态
  在当前训练/数据设置下的系统性 split 差异。它仍然不是“一致正收益”。

## 4. 讨论与限制

- **A2 工程链路完成，但当前形态没有一致收益**：两个匹配变体都呈现
  **val 变差 / blind 改善** 的反向 split 结果（val +2.6%/+1.6%，blind
  −3.1%/−4.2%，量级 2–4%），且 qpos 被证实显著使用。单一 held-out 验证
  任务、单 seed、3 epochs 下不足以宣称 qpos 有效；35 任务训练不能据此启动。
- **qpos 数据质量问题需要正视**：回放 qpos 与 HDF5 endpose 在大多数帧一致
  （left/right mean 0.51/1.03 mm），但动态段有较大偏差。按 A2 实际使用的
  **retained 帧**统计：

  | split / task | mean | >5 mm | >20 mm | max | A2−A1 L1（no_lang / full） |
  | --- | ---: | ---: | ---: | ---: | --- |
  | train `handover_block` | 2.89 mm | 9.43% | 4.94% | 51.11 mm | 训练任务 |
  | val `turn_switch` | 0.87 mm | 1.62% | 0.06% | 32.13 mm | **+2.6% / +1.6%** |
  | blind `click_alarmclock` | 0.72 mm | 0.05% | 0% | 5.23 mm | −2.3% / +0.3% |
  | blind `handover_mic` | 0.93 mm | 0.14% | 0% | 7.57 mm | **−4.8% / −6.2%** |
  | blind `place_a2b_right` | 0.93 mm | 1.47% | 0.36% | 25.62 mm | **+3.7% / +2.5%** |

  一个合理但未证实的假设是：qpos 在误差较低的 blind 任务上帮助表现，在误差
  较高的 val/place 上伤害表现；但训练任务 `handover_block` 的误差最高（>5 mm
  9.43%）却仍让模型学到对 `handover_mic` 有用的信号，说明误差不是唯一因素
  （还可能是任务/臂/表示冗余）。下一步应按 `endpose_*_pos_err` 做误差阈值
  mask/加权、或只对 qpos 高置信帧训练/评估，再重跑 A2 对照；不能把 mixed
  结果归因于单一因素。
- **表示层面**：A2 直接扩宽 per-arm state encoder（15D），qpos 与 endpose
  在同一 LayerNorm/MLP 中混合。也可以尝试独立 qpos encoder / 只输入夹爪
  实测 qpos / 将 qpos 残差相对 endpose 编码，降低冗余与噪声；这些属于
  后续结构消融，本轮未做。
- **A2 不改变 A1/语言/JEPA 结论**：A2 变体均保留 A1 history；带语言版本
  `full_v2_prev_action_qpos` 见 §3.5。qpos 进入了 robot state embedding
  （world 仍 640D 但内容变化），JEPA MSE 不能与 A1 直接比较。P0 的
  persistence gap、语言条件未验证、JEPA scene/robot 结论仍成立。
- **无闭环**：所有 qpos 来自专家 HDF5 回放（seed 来自 archive；6/345 集回放
  未触发 success，但数据完整）；没有 V2 策略闭环或在线 qpos 反馈结果。qpos
  在真实闭环中可从机器人传感器直接读取，不经过回放噪声，但本轮没有闭环。
- **A3 暂缓**：在 A2 没有展示一致净收益、且回放 qpos 有动态段噪声的情况下，
  直接训练 A3（相对 qpos 动作）难以归因；应先完成 A2 的误差 mask/表示
  消融或改进 qpos 质量，再评估 A3。A3 设计见 §5。

## 5. A3：相对 qpos 动作设计与下一步

A3 尚未训练；本轮只完成设计与数据/代码准备评估。基于已对齐的真实 qpos：

- **定义**：对 observation 时刻 `t` 的实测 qpos `q_t ∈ R^14`（12 臂关节 rad +
  2 实测夹爪 norm），把 32 步绝对命令块 `a_{t..t+31}` 的目标改为相对当前
  实测状态的增量 `d_{t+k} = a_{t+k} − q_t`（夹爪按实测 norm 统一）；next-action
  分支在 t+32 的未来观测上预测时，参考应为 `q_{t+32}`，目标为
  `a_{t+32..t+63} − q_{t+32}`，而不是固定使用 t 时刻的 qpos。是否采用
  “相对当前 qpos”还是“相对上一命令”需在 A3 前冻结定义；当前报告按前者设计。
- **归一化与损失**：delta 需单独的 train-split min/max 统计（存入
  `robotwin_stats_qpos.json` 的 `action_delta`），当前绝对 action 统计仍用于
  检查解码后的绝对动作与 JEPA 条件。动作头输出 delta → 反归一化 → 加参考
  qpos → 得到绝对动作；JEPA dynamics 继续以 ground-truth **绝对**动作块为条件
  （保证与 A2 的 world 对照不变）。
- **评估**：A3 必须把预测解码为绝对动作后，用与 A1/A2 相同的绝对 action L1、
  exec16、prefix、分臂、夹爪事件 F1 评估；不能只报告 delta 空间误差。
- **风险**：(1) 夹爪命令与实测 qpos 的物理限位/滞后不同，delta 的夹爪通道
  需明确参考与裁剪；(2) qpos replay 的少量动态段误差会直接进入参考 qpos；
  (3) t=0 与 next-action 参考时点必须一致；(4) 若 A2 表明 qpos 本身无益，A3
  需要先解决 qpos 质量/mask 或改用相对命令，再评估相对动作。
- **建议顺序**：先看 A2 结果；若 A2 有正收益，则实现 A3（delta-to-qpos）并与
  A2 做匹配 3-epoch 对照；若 A2 无收益或负收益，先按误差数组分析/过滤 qpos
  或改为“上一命令/上一实测 qpos”相对定义，再决定是否进入 A3 训练。

## 6. 复现与文件

```bash
# 1) 真实 qpos 批量采集（rb_env；约 11 min / 3 workers；见 QPOS_COLLECTION.md）
#    采集器快照：experiments/robotwin_v2/collect_qpos_replay.py
#    汇总：data/robotwin_v2_qpos/{manifest.json,collection_summary.json,...}
# 2) 构建 retained-frame qpos cache 与 30D stats
.venv/bin/python -m experiments.robotwin_v2.build_qpos_cache --splits train val blind
# 3) A2 训练（按需选一个或两个）
bash scripts/run_v22_qpos.sh full_v2_prev_action_no_language_qpos
# 4) A2 val/blind、detailed 与 qpos 因果探针
bash scripts/collect_v22_qpos.sh full_v2_prev_action_no_language_qpos
# 5) 测试
.venv/bin/python -m pytest experiments/robotwin_v2/tests -q
.venv/bin/python -m pytest experiments/robotwin_v2/tests experiments/qwen35_fusion benchmarks/robotwin -q
```

新增/修改文件：

- `dataloader/robotwin_dataset.py`：可选 qpos state 30D 拼接；
- `experiments/robotwin_v2/train_v2.py`：qpos 路径解析；
- `experiments/robotwin_v2/build_qpos_cache.py`：raw qpos → retained-frame memmap
  与 30D stats；
- `experiments/robotwin_v2/qpos_state_probe.py`：A2 的 correct / mean_qpos /
  shuffled_qpos 因果探针；
- `configs/ablations/full_v2_prev_action{_no_language,}_qpos.yaml`；
- `scripts/run_v22_qpos.sh`、`scripts/collect_v22_qpos.sh`；
- `tests/test_v22_qpos_state.py`；`QPOS_COLLECTION.md`、
  `collect_qpos_replay.py`（采集器快照）；
- 数据/结果：`data/robotwin_v2_qpos/`、`data/robotwin_v2_cache_*/qpos_state.f32`
  与 `robotwin_stats_qpos.json`（本地数据，不入库）；评测结果在
  `results/mini_ablations/v21/p1/qpos/`；采集汇总在
  `results/mini_ablations/v21/p1/qpos/qpos_*.json`；训练日志/指标归档到
  `results/mini_ablations/{train_logs,training_metrics}/`。

测试结果：V2 单测 **70 passed**（原有 63 + 新增 7 项 A2 测试）；V2 + 旧
Qwen/legacy/robotwin 套件 **215 passed**（2 个既有 multiprocessing fork
DeprecationWarning）。裸 `pytest` 仍会因可选 `benchmarks/metaworld` 缺包中断
（历史问题，本轮未改）。
