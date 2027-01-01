# 冻结盲测与 D0–D3 Oracle 诊断（adapter-centric）

> 日期：2027-01-01。对应计划中的任务 1（冻结盲测任务集与评测协议）和任务 2
> （D0–D3 oracle 诊断与延迟）。本报告所有结论均基于本仓库实际运行结果；
> 权重、缓存和训练日志在 `checkpoints/`、`runs/` 下（被 `.gitignore` 忽略），
> 代码、冻结清单、结果 JSON 和本报告进入版本库。

## 0. 结论摘要

- **盲测集已冻结**：12 个 LIBERO-90 任务、2 trials/task（24 episodes/条件），与
  40 个训练任务、之前 5 个复杂任务（C1–C5）、之前 5 个简单未见过任务以及
  资产/行为异常的 C6 全部不相交；协议在运行前写入
  [`oracle/blind_suite.json`](oracle/blind_suite.json)。
- **主结果**（24 episodes/条件，单 seed 8）：

  | 条件 | 成功 | 成功率 | plan p50 | plan p95 | plan p99 | 首动作均值 | 单集耗时 |
  | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | D0 基线 | **0/24** | 0.0% | 14.9 ms | 47.2 ms | 109.5 ms | 412.3 ms | 45.4 s |
  | D1 人工语义 | **0/24** | 0.0% | 15.3 ms | 39.3 ms | 74.2 ms | 226.0 ms | 44.6 s |
  | D2 真值几何 | **0/24** | 0.0% | 15.3 ms | 41.8 ms | 71.4 ms | 203.6 ms | 41.2 s |
  | D3 真值阶段 | **2/24** | 8.3% | 15.0 ms | 42.1 ms | 87.3 ms | 201.4 ms | 38.8 s |

- **D1 与 D0 的差别只覆盖 b5、b6 两个任务**（D1 修正 b5 的放置目标、补回 b6 的
  “backward”限定）；两者都是 0/24。当前 base policy 在盲测集上处于地板，因此
  这个实验无法检验“语义标签是否正确”本身的作用；而且 D1 仍经过冻结的
  闭集接口，OOV 短语会落到 `<unk>`、未在 40 任务标签中出现的连续/方向取值
  缺乏训练信号（见 §5）。
- **D2 的几何适配器在源任务留出验证集上没有学到有效信号**：masked L1 从
  frozen base 的 0.0234546 只降到 0.0234349（-0.08%）；详细扫描见 §3.3。
  盲测上 D2 与 D1/D0 相同，均为 0/24。这是对“当前源训练数据 + 14 维几何 +
  小残差适配器”这一具体 D2 实现的否定结果，不是对“几何永远无用”的证明。
- **D3 的唯一成功来自 b11（`LIVING_ROOM_SCENE3_pick_up_the_alphabet_soup_and_put_it_in_the_tray`）**：
  首次通过 2/2，而该任务在 D0/D1/D2 都是 0/2；事后 10-trial 复测为 **D0 2/10、
  D1 2/10、D2 1/10、D3 8/10**（D3 vs D0 配对 McNemar p≈0.031，D3 vs D2 p≈0.016；
  未做多重校正，且是看到首次结果后选定的单任务）。由于 b11 是纯 pick→place，
  D3 的“分阶段几何”在两个阶段都退化为与 D2 相同的任务级几何，唯一实际变化是
  **基座策略接收当前单步子任务条件而不是整条两步条件**。因此 b11 的信号支持
  “单步条件粒度可能有用”，不能作为“阶段几何或几何接地起作用”的证据。
  b5/b7/b8 的第一子目标始终未达成，阶段几何从未进入后续阶段；
  b2/b3/b4/b9/b10/b12 进入了 phase=1 但未完成放置。
- **统计边界**：首次通过中 D3 vs D0 / D2 的配对精确 McNemar 都是 p=0.5（仅 +2/−0），
  D1/D2 vs D0 全部为 0/24。24 episodes/条件不足以支撑整体强结论；b11 的 10-trial
  复测给出单任务信号（p≈0.031 vs D0），但它来自事后选定的任务、未做多重校正，
  不能外推到其余 11 个任务（D3 仍 0/2）。后续需要按同一协议扩大 trials/tasks。
- **停止条件判断**：D2 的几何信号为负，D3 的唯一正信号来自单步条件而非几何分支，
  且只在一个任务上得到事后确认。按原计划，**现在不应马上投入完整感知系统**；
  优先方向应是（a）审计/对照开放 VLA 或动作先验，（b）若继续 oracle 路线，先做
  可部署的单因子诊断：把“gripper 触发的单步子任务条件切换”与“几何/阶段几何”
  分开，在更多 pick/place 任务和更大 trials 上验证；只有证明条件粒度/阶段信号
  能稳定转化为成功率，才值得往感知系统扩展。

## 1. 冻结盲测任务集

清单：[`oracle/blind_suite.json`](oracle/blind_suite.json)（version 1，
`frozen_at: 2027-01-01`，名称 `adapter-centric-blind-libero90-v1`）。

- 来源：LIBERO-90；12 个任务覆盖相对位置、长程多步、OOV、实例选择、新场景。
- 选择原则：先排除 40 个训练任务、C1–C5、早期 5 个简单未见任务和 C6
  `LIVING_ROOM_SCENE4_stack_the_left_bowl_on_the_right_bowl_and_place_them_in_the_tray`；
  其余候选经过 env reset/step 与目标对象/目标 body 映射验证后冻结。
- 任务列表（完整任务名与描述见清单）：

  | id | 任务 | 类别 | 步数 | phase_mode |
  | --- | --- | --- | ---: | --- |
  | b1 | `KITCHEN_SCENE6_put_the_yellow_and_white_mug_to_the_front_of_the_white_mug` | relative_position | 2 | pick_place |
  | b2 | `KITCHEN_SCENE7_put_the_white_bowl_to_the_right_of_the_plate` | relative_position, oov | 2 | pick_place |
  | b3 | `LIVING_ROOM_SCENE5_put_the_red_mug_on_the_left_plate` | relative_position, oov, instance_selection | 2 | pick_place |
  | b4 | `STUDY_SCENE1_pick_up_the_yellow_and_white_mug_and_place_it_to_the_right_of_the_caddy` | relative_position | 2 | pick_place |
  | b5 | `KITCHEN_SCENE10_close_the_top_drawer_of_the_cabinet_and_put_the_black_bowl_on_top_of_it` | long_horizon | 3 | first_goal_then_grip |
  | b6 | `KITCHEN_SCENE10_put_the_butter_at_the_back_in_the_top_drawer_of_the_cabinet_and_close_it` | long_horizon, instance_selection, spatial_qualifier | 3 | grip_then_goal |
  | b7 | `KITCHEN_SCENE1_open_the_top_drawer_of_the_cabinet_and_put_the_bowl_in_it` | long_horizon | 3 | first_goal_then_grip |
  | b8 | `KITCHEN_SCENE3_turn_on_the_stove_and_put_the_frying_pan_on_it` | long_horizon, oov | 3 | first_goal_then_grip |
  | b9 | `STUDY_SCENE4_pick_up_the_book_in_the_middle_and_place_it_on_the_cabinet_shelf` | oov, instance_selection | 2 | pick_place |
  | b10 | `KITCHEN_SCENE9_put_the_frying_pan_on_the_cabinet_shelf` | oov | 2 | pick_place |
  | b11 | `LIVING_ROOM_SCENE3_pick_up_the_alphabet_soup_and_put_it_in_the_tray` | oov, new_scene | 2 | pick_place |
  | b12 | `STUDY_SCENE4_pick_up_the_book_on_the_right_and_place_it_under_the_cabinet_shelf` | relative_position, oov, instance_selection | 2 | pick_place |

  类别覆盖（按 episode 计，任务可多标签）：relative_position 10、long_horizon 8、
  oov 14、instance_selection 8、new_scene 2、spatial_qualifier 2。

- 评测协议（首次通过，清单 `protocol`）：
  - target demonstrations：**0**；source training：40 任务 × 3 demos；
  - 2 trials/task（LIBERO-90 的初始状态 0、1），24 episodes/条件；
  - execution horizon 9，max steps 500，warmup 10 步 dummy action，eval seed 8；
  - 每个条件都在相同的 task、初始状态和 seed 下评测，因此可按
    `(task_id, episode)` 配对；
  - 条件定义：D0 = 现有冻结 lowrank-low checkpoint + v2 Qwen 标签；
    D1 = D0 + 人工修正标签；D2 = D1 + 源任务训练的几何残差适配器 + 盲测
    真值对象/目标几何；D3 = D2 + 当前子任务条件 + 分阶段真值几何。
  - D2/D3 的真值几何只用于诊断，**不是可部署输入**；D0/D1 中也没有使用任何
    盲测示范或几何真值。

## 2. 实现

### 2.1 条件标签

- D0 使用 `runs/libero90_qwen_labels_v2.json`。
- D1 使用 [`oracle/blind_oracle_labels.json`](oracle/blind_oracle_labels.json)，
  由 `blind_suite.build_oracle_labels()` 在 v2 标签上只做两处人工修正：
  - b5：把 `place` 的目标从 `top drawer of the cabinet` 改为 `cabinet`，
    关系保持 `on`（任务要求把碗放在柜顶，不是放进抽屉）；
  - b6：给 `place butter in top drawer` 补上 `direction=backward`（“at the back”）。
- 12 个任务里只有 b5、b6 的 D0/D1 标签不同；其余 10 个任务 D0=D1。
- 两处修正均有单测锁定（`tests/test_oracle.py`）。

### 2.2 真值几何与阶段机

[`oracle/geometry.py`](oracle/geometry.py) 只读取 simulator 状态：

- `goal_spec(env)` 从 `env.env.parsed_problem["goal_state"]` 读取 primary movable
  object、target region 和 fixture；`map_target()` 把 LIBERO region/body 名映射到
  MuJoCo body（柜体子 body、炉灶 burner、shelf/caddy 等）。12 个盲测任务的
  goal_spec 全部映射成功。
- `geometry_vector(env, spec, gripper_qpos, source_body=None, target_body=None)`
  输出 14 维：`[src-eef(3), tgt-eef(3), tgt-src(3), gripper_qpos(2), 三个距离(3)]`。
  EEF 取 `gripper0_eef` body。
- `gripper_is_closed(obs, threshold=0.02)`：`min(q0, -q1) < 0.02`。
- `goal_predicates(env)` 逐条调用 `env.env._eval_predicate(state)`；所有盲测任务
  在初始状态（trial 0）下目标谓词均为 False，因此阶段都从 0 开始。
- 阶段规则（`update_phase`）：
  - `pick_place`：phase 0→1 当夹爪闭合；之后保持 phase 1。
  - `first_goal_then_grip`：phase 0→1 当 `goal_predicates[0]` 为真；phase 1→2
    要求进入 phase 1 后**先观测到夹爪张开**、再观测到闭合，避免在完成
    close/open 子任务时夹爪恰好闭合而跳过 pick 阶段。
  - `grip_then_goal`：phase 0→1 当夹爪闭合；phase 1→2 当 `goal_predicates[0]`
    为真。
- 这些都是启发式阶段信号（部分目标谓词 + 夹爪），不是完美 gold phase；D3 使用
  单步条件，基座策略在训练标签中主要见到多步条件，因此 D3 还带有条件分布
  偏移（见 §5）。

### 2.3 D2/D3 几何残差适配器

- 代码：[`oracle/geometry_policy.py`](oracle/geometry_policy.py)、
  [`oracle/train_geometry_adapter.py`](oracle/train_geometry_adapter.py)。
- 结构：`[geometry, base_action]` → LayerNorm → Linear(126→128) → GELU/Dropout →
  Linear(128→128) → GELU/Dropout → Linear(128→112)；最终层零初始化，标量 gate
  初值 1.0，所以初始化时残差精确为 0，D2 起点与 D0/D1 **逐动作相同**。
- 最终选定配置不使用 task embedding（`task_embedding_dim=0`）；尝试过带 384 维
  task embedding 的配置，源验证集更差（§3.3）。因此 D2 的几何支路只依赖真值
  几何和 frozen base action，不依赖（可能 OOV 的）语言条件。
- 训练数据来自 40 个源任务（不是盲测）：`build_geometry_cache.py` 读取每个源任务
  的 3 条 clean 示范（224 渲染数据），用 `sim.set_state_from_flattened` 回放
  `states` 读取真值 body 位置；对每帧缓存 geometry、frozen base policy 的
  normalized action chunk、示范 next-action chunk（+16 步，padding mask）以及
  完整任务条件嵌入（最终配置不使用）。
- 缓存覆盖：**32 个源任务、14,467 帧**（每任务 3 demos，270–849 帧/任务），
  构建耗时 198.1 s。8 个任务被排除：2 个纯 fixture 动作任务
  （`open_the_middle_drawer_of_the_cabinet`、`turn_on_the_stove`）和 6 个
  多 movable 目标任务；完整列表在 `runs/oracle/cache/build_full.log`。
- 训练/验证按**源任务**划分：27 训练任务、5 验证任务（seed 8 随机抽样，
  验证任务 id 10/13/17/19/30）。训练目标为 normalized `target_action - base_action`
  的 masked L1；验证集上 zero-residual 基线即 frozen base 本身。
- 超参与选择：30 epoch、batch 256、lr 3e-4、wd 1e-2、dropout 0.1、hidden 128；
  最佳验证 epoch 为 6；随后在全部 32 个源任务上从零重训 6 epoch 作为最终模型。
  可训练参数 47,469，最终 gate 0.9815。**没有使用任何盲测标签、示范或几何。**
- 元数据保存在 `checkpoints/arch_complex/oracle/geometry_lowrank/adapter.json`
  （checkpoint 被 gitignore；报告中的数值可直接从该 JSON 核对）。

### 2.4 闭环评测与聚合

- [`oracle/eval_oracle.py`](oracle/eval_oracle.py)：一个任务、一个条件的闭环
  runner；与既有 `eval_libero90_fusion.py` 相同的观测预处理（wrist RGB 224、
  `prepare_libero_rgb_uint8(rotate=True)`、proprio 7 维、bf16 autocast、execution
  horizon 9），D2/D3 时在归一化动作上叠加适配器残差。
- [`oracle/run_oracle.py`](oracle/run_oracle.py)：按条件调度 12 个任务的子进程
  （最多 5 个并行），汇总成功率、所有 plan 调用的 p50/p95/p99、首动作延迟、
  单集耗时；每个 episode 记录完整 `plan_latencies_ms` 和（D3）`final_phase`、
  `goal_predicates`。
- [`oracle/aggregate_oracle.py`](oracle/aggregate_oracle.py)：从 per-task summary
  汇总出 `results/oracle_diagnostics_summary.json`，并计算各条件间的配对
  McNemar exact p（按 `(task_id, episode)` 对齐）。
- [`oracle/benchmark_latency.py`](oracle/benchmark_latency.py)：单任务、串行、
  无其他 GPU 作业的延迟复测；与主跑（5 路并行、且 D0 与缓存构建/训练重叠）区分。

## 3. 结果

### 3.1 主结果（首次通过：12 任务 × 2 trials = 24 episodes/条件）

来自 `results/oracle_diagnostics_summary.json`：

| 条件 | 成功/总数 | 成功率 | plan 调用数 | plan p50 | plan p95 | plan p99 | 首动作均值 | 首动作 p95 | 单集耗时均值 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D0 | 0/24 | 0.0% | 1344 | 14.90 ms | 47.17 ms | 109.45 ms | 412.3 ms | 1245.4 ms | 45.41 s |
| D1 | 0/24 | 0.0% | 1344 | 15.31 ms | 39.31 ms | 74.24 ms | 226.0 ms | 485.0 ms | 44.64 s |
| D2 | 0/24 | 0.0% | 1344 | 15.27 ms | 41.85 ms | 71.44 ms | 203.6 ms | 434.0 ms | 41.18 s |
| D3 | 2/24 | 8.3% | 1297 | 15.04 ms | 42.09 ms | 87.27 ms | 201.4 ms | 462.4 ms | 38.76 s |

- 所有 D0/D1/D2 episode 都跑满 500 步（1344 = 24 × 56 次 plan）。D3 的 2 个成功
  episode 分别在 286、291 步结束（32、33 次 plan），所以总 plan 调用少 47 次，
  单集耗时均值也被拉低。
- 逐任务：D0/D1/D2 的 12 个任务全部 0/2；D3 只有 b11 为 2/2，其余 11 个任务
  仍 0/2。
- 类别汇总（D3）：new_scene 2/2、oov 2/14；relative_position 0/10、
  long_horizon 0/8、instance_selection 0/8、spatial_qualifier 0/2。D0/D1/D2
  所有类别均为 0。
- 配对检验（按 `(task_id, episode)`，24 对）：D1 vs D0、D2 vs D1 都是 24 对
  均失败，exact McNemar p=1.0；D3 vs D0 / D2 都是 only-D3 = 2、only-other = 0，
  exact p=0.5。**不能据此声称 D3 有统计显著提升。**

### 3.2 D3 的阶段机是否真的运行了？

D3 每个 episode 的 `final_phase` 与最终目标谓词：

| 任务 | phase_mode | D3 final_phase（2 trials） | 最终 goal_predicates | 解释 |
| --- | --- | --- | --- | --- |
| b1 | pick_place | 0, 0 | False, False | 夹爪未闭合，未进入 place |
| b2 | pick_place | 1, 1 | False, False | 已抓取，进入 place，未完成放置 |
| b3 | pick_place | 1, 1 | False, False | 已抓取，进入 place，未完成放置 |
| b4 | pick_place | 1, 1 | False, False | 已抓取，进入 place，未完成放置 |
| b5 | first_goal_then_grip | 0, 0 | False/False, False/False | close 子目标未达成 |
| b6 | grip_then_goal | 0, 1 | False/False, False/False | 1 次抓取但未完成放置 |
| b7 | first_goal_then_grip | 0, 0 | False/False, False/False | open 子目标未达成 |
| b8 | first_goal_then_grip | 0, 0 | False/False, False/False | turn_on 子目标未达成 |
| b9 | pick_place | 1, 1 | False, False | 已抓取，进入 place，未完成放置 |
| b10 | pick_place | 1, 1 | False, False | 已抓取，进入 place，未完成放置 |
| b11 | pick_place | 1, 1 | **True, True** | 抓取→放置，任务成功 |
| b12 | pick_place | 1, 1 | False, False | 已抓取，进入 place，未完成放置 |

结论：阶段机确实被夹爪状态触发（8 个任务至少一次进入 phase 1），但只有 b11
同时完成了最终目标；b5/b7/b8 的第一子目标从未达成，因此 D3 对它们的分阶段几何
从未进入过后续阶段。阶段机没有让失败任务“起死回生”。

### 3.3 源任务留出验证：几何残差适配器学到了什么？

在 5 个留出源任务上（验证帧数合计 348+389+404+451+601 = 2193；训练帧数 14,467-2,193 = 12,274）：

| 配置 | task emb | hidden | lr | epochs | wd | dropout | zero-residual 验证 L1 | 最佳验证 L1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 0 | 256 | 1e-3 | 20 | 1e-4 | 0.0 | 0.0234546 | 0.0234861（变差） |
| **B（选中）** | **0** | **128** | **3e-4** | **30** | **1e-2** | **0.1** | **0.0234546** | **0.0234349（-0.08%）** |
| C | 0 | 256 | 1e-4 | 20 | 1e-4 | 0.0 | 0.0234546 | 0.0234490 |
| D | 384 | 128 | 1e-4 | 30 | 1e-2 | 0.1 | 0.0234546 | 0.0234609 |
| E | 0 | 64 | 3e-4 | 20 | 1e-2 | 0.0 | 0.0234546 | 0.0234481 |

- 5 个验证任务为：`pick_up_the_black_bowl_from_table_center_and_place_it_on_the_plate`、
  `pick_up_the_black_bowl_on_the_ramekin_and_place_it_on_the_plate`、
  `pick_up_the_black_bowl_on_the_wooden_cabinet_and_place_it_on_the_plate`、
  `pick_up_the_cream_cheese_and_place_it_in_the_basket`、
  `STUDY_SCENE1_pick_up_the_book_and_place_it_in_the_back_compartment_of_the_caddy`。
- 最佳配置只比 frozen base 低 0.0000197（相对 0.08%），且不同配置互有胜负；
  这说明在当前 32 个源任务、3 条示范/任务、14 维几何、frozen base 的设置下，
  **源任务上的可迁移残差信号基本为零**。因此 D2 的零提升并不意外。
- 带 384 维 task embedding 的配置更差；这符合“task embedding 记忆源任务、
  对留出任务没有泛化”的预期，也支持最终选择无 task embedding 的几何支路。

### 3.4 延迟

- **主跑延迟**（§3.1）是 5 路并行闭环、同一张 RTX 3080 上测得的；D0 还和缓存
  构建/首次适配器训练重叠，因此 D0 的首动作均值 412 ms、p95 1245 ms 明显受
  系统负载影响，**不能拿它和 D1/D2/D3 做策略延迟比较**。稳态 plan p50 在
  14.9–15.3 ms 之间，p95 39–47 ms，p99 71–109 ms；单集 500 步失败轨迹约
  41–45 s，其中大部分时间花在 env step/渲染/夹爪复位控制上，而不是 planner
  （每 9 步一次约 15 ms 的 plan）。
- **独立串行延迟复测**（b1，2 trials × 300 steps，无其他 GPU 作业）：

  | 条件 | plan mean | plan p50 | plan p95 | plan p99 | 后续 plan 均值 | 首动作 trial0 / trial1 | 单集耗时 |
  | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | D0 | 18.69 ms | 13.18 ms | 24.13 ms | 49.79 ms | 15.16 ms | 247.3 / 23.0 ms | 17.6 s |
  | D1 | 17.64 ms | 12.77 ms | 24.25 ms | 43.99 ms | 14.48 ms | 219.9 / 24.3 ms | 17.5 s |
  | D2 | 18.71 ms | 13.70 ms | 23.46 ms | 45.28 ms | 15.68 ms | 224.5 / 13.0 ms | 17.7 s |
  | D3 | 19.09 ms | 14.30 ms | 27.13 ms | 32.98 ms | 15.98 ms | 230.8 / 12.6 ms | 17.5 s |

  串行结果显示：4 个条件的稳态（后续）plan 均值在 14.5–16.0 ms，p50
  12.8–14.3 ms，p95 23.5–27.1 ms；D2/D3 的 oracle 开销约 0.9 ms/plan，
  推理 policy 均值约 9.7–11.4 ms。首动作在 trial 0 含冷启动约 220–247 ms，
  trial 1 为 13–24 ms（因此 n=2 的“首动作 p95”没有意义，表中直接列原始值）。
  300 步失败轨迹单集约 17.5 s（约 58 ms/步），planner 每 9 步调用一次，
  不是主要耗时来源；env 观测/渲染与控制仍是墙钟时间的大头。
  D2/D3 相对 D0/D1 的稳态 plan 增量约 1–2 ms（每 9 步一次），在单线程短测中
  不构成主要瓶颈；但这是 batch=1、单任务、300 步的结果，不代表长时 p99 或
  多进程并发部署延迟。

### 3.5 探索性复测：b11（事后、单任务）

在看到首次通过中 b11 的 2/2 后，对该任务补跑了 **10 trials/条件**（初始状态 0–9，
其余协议相同；明确标注为 post-hoc exploratory，不计入冻结首次通过结果）。
D0、D1、D2、D3 四个条件各 10 trials，结果：

| 条件 | 成功 | 成功率 | 成功 episode 的步数 | 最终 phase（成功 episode） |
| --- | ---: | ---: | --- | --- |
| D0 | 2/10 | 20% | 250, 171 | 0, 0 |
| D1 | 2/10 | 20% | 250, 171 | 0, 0 |
| D2 | 1/10 | 10% | 265 | 0 |
| D3 | **8/10** | **80%** | 286, 291, 180, 150, 180, 212, 153, 126 | 4 个 phase=1、4 个 phase=0 |

- D0/D1 在 10 trials 下是 2/10，说明首次通过 D0 的 0/2 属于小样本波动；
  D3 的 8/10 与首次 2/2 一致。配对精确 McNemar：D3 vs D0 为共同成功 2、
  仅 D3 成功 6、仅 D0 成功 0（p≈0.031）；D3 vs D2 为共同成功 1、仅 D3 成功 7、
  仅 D2 成功 0（p≈0.016）；D2 vs D0 为 1/10 vs 2/10（p=1.0）；D1 vs D0 完全相同。
- 由于 b11 的两个阶段都是 pick/place，D3 与 D2 的几何输入完全相同；D2 与 D3
  的实际差别只有基座看到的条件：D2 是整条“pick soup and put it in tray”，
  D3 是单步“pick soup”/“place soup in tray”。因此这张表支持的是**单步子任务
  条件**对 b11 的增益，不是几何/阶段几何的增益，也不能解释为 D3 阶段机优于
  D2（D2 没有阶段机）。
- D3 成功的 8 个 episode 中有 4 个 final_phase=0，也就是从未进入 place 条件却
  最终满足目标；这提示单步 pick 条件本身（或环境谓词在这些轨迹上提前满足）
  可能已经足够，阶段切换并非每次成功都必要。需要逐帧阶段日志与单因子实验
  （只换条件 vs 只换阶段几何 vs 二者都换）才能进一步归因。
- 这是**事后、单任务**的探索性复测，p 值未做多重校正；它不能外推到其余 11 个
  任务（D3 在其余任务仍是 0/2）。但它至少说明：b11 在当前基座下不是不可解，
  首次通过的 2 trials 不足以区分 20% 与 80% 这类差异；后续正式盲测应至少
  使用 10 trials/task。

## 4. 诊断与决策

1. **地板效应是首要事实。** 冻结基座（40 任务 × 3 示范的 lowrank-low）在这 12 个
   盲测任务上 D0=0/24；D1/D2 也没有任何成功。此前 5 个复杂任务上零样本同样是
   0/10–0/25。当前瓶颈在**跨场景零样本动作能力**，不是单个语义/几何/阶段标签
   的缺失。24 episodes 的 0/24 也不能证明“oracle 无效”，只能说明当前注入方式
   不足以突破地板。
2. **D1 不能检验“语义正确性”的上限。** 只有 b5/b6 的标签变化，且冻结接口会把
   新短语映射为 `<unk>`，方向/关系等取值只在有限训练标签上拟合。需要真正的
   组合语义泛化，应训练同预算的上下文表征/扩展词表，而不是把 D1 的 0/24 解读为
   “语义不重要”。
3. **D2 的否定结果属于这个具体实现。** 源验证集没有可迁移残差，说明在 40 任务
   已有基座已经很接近示范动作（L1≈0.023）时，14 维位置几何的小残差难以提供
   超出视觉策略的通用修正；盲测上也没有成功。若要继续验证“几何接地是否值得”，
   应改用包含 EEF 朝向、更大源任务集、直接重训动作头或几何条件化的更强 D2，
   并用更大 trials 验证；在那之前，不应据此投入完整感知系统。
4. **b11 的单任务信号指向“单步条件粒度”，不是几何或阶段几何。** b11 的两个
   阶段都是 pick/place，`step_bodies` 返回的 source/target 与 D2 完全相同，因此
   D2→D3 的实质差别只有基座看到的条件：整条两步条件 vs 当前单步子任务条件。
   事后 10-trial：D3 8/10 vs D0 2/10（p≈0.031）、D2 1/10（p≈0.016）；D0 2/10 vs
   D2 1/10（p=1.0）。这支持“单步子任务条件可能降低条件接口的组合难度”，但仍
   是单任务、事后证据，且 D3 成功中有 4 个 episode 并未触发阶段切换
   （final_phase=0），需要逐帧阶段日志和更细的单因子设计。若该效应可复现，
   它可以用“标签切分 + gripper 触发条件切换”实现，无需真值几何。
5. **按原停止条件行动，但保留阶段条件的线索。** D2 几何为负；D3 的唯一正信号
   来自条件粒度，且是单任务。近期不应先把预算放进完整感知系统；优先做：
   - 开放 VLA / 动作先验的兼容性与延迟审计（动作空间、proprio、相机、许可、
     450M 级基座在 40 ms p95 预算下的可行性）；
   - 若继续本路线，先做“常驻整条条件 vs 当前单步条件切换”的同预算对照，覆盖
     全部 12 个盲测任务（≥10 trials/task），并把阶段切换限制为可部署信号
     （gripper、目标谓词或学得阶段器），再决定是否重训动作头/加几何表征；
   - 少样本适配仍是当前更可靠的保底路线（k=5 10-trial 46/50 vs 38/50，p≈0.022，
     见 [ADAPTER_CENTRIC_ABLATIONS.md](ADAPTER_CENTRIC_ABLATIONS.md)）。

## 5. 局限

- **样本量小**：12 任务 × 2 trials = 24 episodes/条件，单 seed；首次通过结果
  只适合方向性判断。0/24 尤其不能证明等价，D3 的 2/24 也不能证明显著提升。
- **D3 不是完美 gold phase**：阶段来自部分目标谓词 + 夹爪阈值，不是示范分段或
  学得的阶段分类器；b11 之外的多数 pick/place 任务只进入 phase 1 就失败。
- **D3 的条件分布偏移**：D3 给基座的是单步子任务条件，而训练标签以多步组合为主；
  因此 D3 同时改变了条件粒度与几何，且 b11 上只改变了条件粒度。
- **D1 的接口限制**：OOV 短语落到 `<unk>`，未在源标签中出现的 `direction` 等
  类别缺少训练信号；D1 不是不受接口限制的“语义上限”。
- **D2 的实现限制**：14 维几何不含 EEF 朝向/图像特征；适配器只有 47k 参数，
  残差以 frozen base 动作锚定；源验证集几乎没有信号。它否定的是这个具体
  实现，不是所有几何条件化方案。
- **延迟口径**：主跑是 5 路并行、且 D0 与缓存构建/训练重叠；首动作含首次
  CUDA/模型 warmup。串行复测只覆盖 b1 的 2×300 步，不能代表所有任务；真实
  部署还需要独立进程、固定频率和 p99 级别的长时测量。
- **盲测集选择偏差**：12 个任务是 LIBERO-90 中在验证过可运行、映射成功的候选里
  冻结的；它们偏难（OOV/长程/相对位置），结果不能直接外推到全部 90 个任务。
- **D3 的 b11 事后复测**是在看到首次 2/2 后才选定该任务的，存在选择偏差，且
  p 值未做多重校正；D0 的 0/2 在 10-trial 中变为 2/10，说明首次通过的小样本
  波动不可忽略。报告已明确区分首次通过（2/24）与探索性复测（b11，10 trials/条件）。

## 6. 复现

环境变量（WSL）：

```bash
cd /home/weiqi/Roll-JEPA
export LIBERO_HOME=/home/weiqi/datasets/roll-jepa/LIBERO-master
export LIBERO_CONFIG_PATH=/home/weiqi/datasets/roll-jepa/libero_dataset_hdf5_224/libero_config
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="/home/weiqi/Roll-JEPA:/home/weiqi/datasets/roll-jepa/LIBERO-master:/home/weiqi/datasets/roll-jepa/libero_dataset_hdf5_224"
```

```bash
# 1) 源任务几何缓存（约 3 分钟；仅使用 40 个源任务）
.venv-libero/bin/python -m experiments.qwen35_fusion.oracle.build_geometry_cache

# 2) 源任务训练/留出验证 + 最终适配器（选中的配置）
.venv/bin/python -m experiments.qwen35_fusion.oracle.train_geometry_adapter \
  --task-embedding-dim 0 --hidden-dim 128 --lr 3e-4 --epochs 30 \
  --weight-decay 1e-2 --dropout 0.1

# 3) D0–D3 主评测（12 任务 × 2 trials，最多 5 并行）
.venv/bin/python -m experiments.qwen35_fusion.oracle.run_oracle \
  --conditions D0 D1 D2 D3 --trials 2 --max-steps 500 --parallel 5

# 4) 汇总、串行延迟复测
.venv/bin/python experiments/qwen35_fusion/oracle/aggregate_oracle.py
.venv/bin/python experiments/qwen35_fusion/oracle/benchmark_latency.py

# 5) 测试（纯 CPU，141 passed）
.venv/bin/python -m pytest \
  experiments/qwen35_fusion/tests experiments/qwen35_fusion/arch/tests \
  experiments/qwen35_fusion/oracle/tests -q
```

说明：D0/D1 不依赖缓存或适配器，可独立先跑；D2/D3 需要先完成步骤 1–2。
`benchmark_latency.py` 复用 `eval_oracle.py`，默认在 b1 上跑 2 trials × 300 steps，
并写到独立目录 `runs/oracle/latency/`，不会覆盖主结果。

## 7. 新增文件

| 文件 | 作用 |
| --- | --- |
| [`oracle/blind_suite.json`](oracle/blind_suite.json) | 冻结的 12 任务盲测清单与协议 |
| [`oracle/blind_suite.py`](oracle/blind_suite.py) | 清单读取、D1 标签修正 |
| [`oracle/blind_oracle_labels.json`](oracle/blind_oracle_labels.json) | D1 标签（v2 + b5/b6 修正） |
| [`oracle/geometry.py`](oracle/geometry.py) | 真值 goal_spec、映射、14 维几何、阶段机 |
| [`oracle/geometry_policy.py`](oracle/geometry_policy.py) | 零初始化几何残差适配器与存取 |
| [`oracle/build_geometry_cache.py`](oracle/build_geometry_cache.py) | 从 40 源任务构建几何/动作缓存 |
| [`oracle/train_geometry_adapter.py`](oracle/train_geometry_adapter.py) | 源任务训练/留出验证脚本 |
| [`oracle/eval_oracle.py`](oracle/eval_oracle.py) | 单任务闭环 D0–D3 评测 |
| [`oracle/run_oracle.py`](oracle/run_oracle.py) | 路径隔离的并行 runner 与汇总 |
| [`oracle/aggregate_oracle.py`](oracle/aggregate_oracle.py) | 主结果 JSON 与配对 McNemar |
| [`oracle/benchmark_latency.py`](oracle/benchmark_latency.py) | 串行延迟复测 |
| [`oracle/tests/test_oracle.py`](oracle/tests/test_oracle.py) | 19 个 oracle 单测 |
| [`results/oracle_diagnostics_summary.json`](results/oracle_diagnostics_summary.json) | D0–D3 主结果（含逐任务与配对检验） |
| [`results/oracle_followup_b11.json`](results/oracle_followup_b11.json) | b11 事后 10-trial 探索性复测 |
| [`results/oracle_latency_serial.json`](results/oracle_latency_serial.json) | 串行延迟复测结果 |

运行时产物（不提交）：`checkpoints/arch_complex/oracle/geometry_lowrank/adapter.pt`
与 `adapter.json`；`runs/oracle/cache/geometry_source_lowrank.{pt,json}`；
`runs/oracle/{D0,D1,D2,D3}/`；`runs/oracle/followup/`；`runs/oracle/latency/`。
