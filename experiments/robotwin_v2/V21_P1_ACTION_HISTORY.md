# Roll-JEPA V2.1 P1：历史动作输入（A1）与真实 qpos 采集可行性

> 日期：2027-01-02（Australia/Perth）  
> 分支：`experiment/rolljepa-v2`  
> 前序：P0 诊断与修正见 [V21_P0_DIAGNOSTICS.md](V21_P0_DIAGNOSTICS.md)（commit `d1335d1`）  
> 范围：**不启动 35 任务训练**；只做 P1 的 A1（上一时刻已执行动作历史输入）匹配
> 实验，以及 A2/A3（真实关节 qpos 输入 / 相对 qpos 动作）的数据采集可行性审计。

## 0. 摘要

- **A1 已实现并完成两个匹配变体**：只把上一时刻已执行命令（14D）编码为 128D
  历史向量，追加到 action/progress head 的 joint 输入；JEPA world 保持
  `[scene(384); robot(256)]` = 640D 不变。旧配置默认关闭，旧 checkpoint 严格
  兼容。
- **两个 A1 变体都显著优于各自 P0 锚点**（3 epochs / 同一 seed / 同一预算）：

  | Run | Val action L1 | Val exec16 | Blind action L1 | Blind task-eq | Blind exec16 |
  | --- | ---: | ---: | ---: | ---: | ---: |
  | `full_v2`（P0 锚点） | 0.2599 | 0.2234 | 0.1541 | 0.1273 | 0.1317 |
  | `full_v2_prev_action` | **0.2288（−12.0%）** | **0.1774（−20.6%）** | **0.1335（−13.4%）** | **0.1114（−12.5%）** | **0.1058（−19.6%）** |
  | `no_language`（P0 锚点） | 0.2160 | 0.1766 | 0.1423 | 0.1212 | 0.1159 |
  | `full_v2_prev_action_no_language` | **0.1849（−14.4%）** | **0.1373（−22.2%）** | **0.1291（−9.2%）** | **0.1102（−9.1%）** | **0.1002（−13.5%）** |

- **因果探针支持“正确历史确实被使用”**：full+history 的 val L1 在
  teacher-forced / no-history / mismatched-history 下为
  **0.2288 / 0.2604 / 0.2832**，blind 为 **0.1335 / 0.1602 / 0.1728**；
  no_language+history 的 val 为 **0.1849 / 0.2109 / 0.2552**，blind 为
  **0.1291 / 0.1566 / 0.1662**。去掉历史后两个模型分别回到接近 P0 锚点的水平
  （0.2604 vs 0.2599；0.2109 vs 0.2160），而错误历史更差。
- **但仍未跨过 persistence**：最好的 A1 变体 exec16 仍为 persistence 的
  **2.76×（val：0.1373 vs 0.0498）与 2.23×（blind：0.1002 vs 0.0449）**；
  full-chunk L1 为 1.91×（val）/1.65×（blind）。相对 P0 的 2.6–4.9× 有改善，
  但绝对不是可用策略。
- **代价与限制**：val 上 gripper MAE/accuracy 变差；blind 上 gripper 反而略好，
  事件 F1 为 full+history 0.1317（最高）、no_language+history 0.1038；
  val 事件 F1 仍为 0。离线评估使用专家历史 teacher forcing，部署时用模型自身
  历史；尚未测自历史/分块 rollout 差距。没有闭环结果。
- **qpos 可行性已证实**：WSL 不渲染回放可读取 **14D 主动关节实测 qpos**
  （6×2 臂 rad + 2 夹爪 raw/norm）；单条 episode 约 23–29 s；seed 来自 archive
  `seed.txt`；成功分支 `get_obs()` 可 guard。A2/A3 下一步可直接写批量采集器，
  但 retained-frame 对齐与正式采集器仍未完成（见 §2）。

## 1. A1 设计：只把历史接入动作决策

P0 的结论是：所有 V2 模型在 exec16 上仍落后 persistence 2.6–4.9 倍，且模型输入
只有当前图像与 16D endpose/gripper，没有历史动作。A1 只增加一个最小、可部署的
历史条件：**上一时刻已执行动作命令**（`a_{t-1}`，14D）。

### 1.1 数据字段与掩码

- 历史取自 `action_state.f32` 中的专家 14D 动作（与动作目标同源、同训练集
  bounds 归一化）。因此离线训练使用 **expert previous action**，属于 teacher
  forcing；部署时只能使用上一条实际执行命令，见 §1.4。
- `RoboTwinDataset.__getitem__` 新增：
  - `previous_action`（14D raw）：t>0 时为 retained 序列中上一帧的专家动作；
    t=0 时为全零；`previous_action_mask` 标记是否有效。
  - `next_previous_action` / `next_previous_action_mask`：next-action 分支输入
    未来观测（t+32）时，使用该时刻的上一命令 `a_{t+31}`；若未来目标无效
    （t+32 ≥ episode 长度）则全零并 mask=False。
- 归一化后，mask=False 的行先清零再送入编码器，并额外输入 validity scalar，
  所以“无历史”是独立可学习嵌入，而不是把“归一化零动作”误认为真实历史。
- 注意：cache 的 `action_state.f32` 是 **retained frames**（例如 click_bell
  episode0 为 70 帧，HDF5 原始 81 帧）；A1 的历史索引与训练动作目标在同一
  retained 序列上计算，不混用 raw/retained 索引。retained 序列只丢弃近似静止帧，
  因此“上一 retained 动作”近似于上一条实际执行命令；严格的 raw 帧历史可作为
  后续细化项。

### 1.2 网络结构

新增 `PreviousActionEncoder`（`state.py`）：

```
[normalized previous action (14) || validity (1)]
  -> Linear(15, 128) -> GELU -> Dropout -> Linear(128, 128) -> LayerNorm
  -> 128-d history embedding
```

- history embedding **只追加到 action/progress head 的 joint 输入**；
  `full_v2` 的 joint 维度 1792 → 1920（+128），新增参数约 **0.18M**
  （history encoder 18.8K；action head 输入层 131.3K；progress head 33.0K）。
- **JEPA world latent 保持 640 维不变**，dynamics head、JEPA 目标和动作条件均
  不改；因此 A1 不是把历史泄漏进“未来世界”目标，只是让动作头在预测当前/下一段
  动作时看到历史。
- next-action 分支共享 action head，因此其 joint 也包含 next-history；它仍是
  teacher-forced 的辅助/诊断头，不用于部署时的动作生成。
- 旧配置默认 `model.action_history.enabled=false`：不构建编码器、action head
  仍为 1792 维；旧 checkpoint（例如 clean `full_v2`）严格加载不受影响（已用真实
  `full_v2/best.pt` 验证，action head input=1792）。

### 1.3 训练配置

新增两个与 P0 锚点逐项匹配的配置（只改历史开关）：

- `configs/ablations/full_v2_prev_action.yaml`：clean `full_v2` + action history；
- `configs/ablations/full_v2_prev_action_no_language.yaml`：P0 的 `no_language`
  （`model.semantic.mode: none`）+ action history。

两者均保持：3 训练任务 / 1 验证 / 3 盲测、seed 8、3 epochs（每阶段 1 epoch）、
batch 4 × grad-accum 2、warmup 20、相同学习率与解冻计划。训练入口
`scripts/run_v21_p1_history.sh` 顺序训练两个变体，日志写入
`runs/logs/<run>.log`。

补充：`full_v2_prev_action_no_language` 第一次训练在 stage3 早期遇到一次
`CUDA error: unknown error`（发生在我把评估与训练并发时）；失败记录归档为
`train_logs/full_v2_prev_action_no_language_crashed.txt` 与
`training_metrics/full_v2_prev_action_no_language_crashed.jsonl`。随后在 GPU
空闲下从头完整重跑，stage1/2 验证指标与失败前逐位一致（0.19206/0.18542），
主结果使用这次**完整 clean 重跑**。

### 1.4 推理路径与 teacher-forcing 差距

`V2Inference` 现在维护 `_previous_action`：

- 每个 episode 第一次决策发送全零 + mask=False（无历史）；
- 每次 `step()` 实际弹出的动作成为下一次决策的历史；`reset()`/`set_plan()`
  清空历史；
- `predict_chunk()` 本身不执行动作、不更新历史；
- `predict`/`encode`/`forward` 全链路传递 `previous_action(_mask)`。

已用真实 `full_v2_prev_action/best.pt` + 真实验证帧验证：首次 `step` 时历史
未提供，发送全零 + mask=False；执行 16 步后 `_previous_action` 等于最后执行动作，
下一次 replan 时以该动作作为历史；`reset()` 后历史清空；输出均为有限 14D。

**关键限制**：离线评估用专家 `a_{t-1}`（teacher forcing）；闭环部署时模型看到
的是自己刚执行的动作。因此离线指标会偏乐观，实际部署还取决于自生成历史的
稳定性。本报告不把离线改善当作闭环收益；后续需加自历史/分块 rollout 探针与
真实闭环评测。

### 1.5 测试

新增 `tests/test_v21_action_history.py`（6 项）：配置开关、编码器 mask 语义、
retained 序列的历史/next-history/episode 边界、历史只改 joint 不改 world、
forward 缺历史时的报错、V2Inference 首帧无历史/执行后传上一条已执行动作。
现有 V2 单测全部通过；合计见 §6。

## 2. 真实关节 qpos 与相对动作采集可行性

由独立子任务完成，完整审计见 [QPOS_PROBE.md](QPOS_PROBE.md) 与
[results/mini_ablations/v21/p1/qpos_probe_summary.json](results/mini_ablations/v21/p1/qpos_probe_summary.json)；
探针脚本的仓库快照为 [qpos_probe.py](qpos_probe.py)。本节结论均来自 RoboTwin
环境的真实运行（WSL，`/home/weiqi/robotwin_env`），**不是** V2 策略闭环结果。

### 2.1 现有 HDF5 的 `joint_action` 是什么

- `joint_action/vector`（14D）是 **drive target 命令**：`[左臂6, 左夹爪归一化,
  右臂6, 右夹爪归一化]`，来自 `robot.get_*_arm_jointState()`；夹爪通道是归一化
  命令（1 开 / 0 闭），不是实测夹爪位置。
- HDF5 无 qpos 数据集；`endpose` 是末端位姿；`_traj_data` 是 planner 路径。
- 真实手臂 qpos 可从 `robot.get_left/right_arm_real_jointState()[:-1]`（6 rad/臂）
  读取；真实夹爪需 `entity.get_qpos()` 中 `fl_joint7`/`fr_joint7` 的 raw 位移
  （m），再用 scale `[-0.01, 0.045]` 归一化。可用真实 qpos 维度为 **6×2 臂 +
  2 夹爪 = 14D**（实体 qpos 每臂 38 维，含被动/手指关节，不能直接全部当状态）。
- 命令与实测的差异（click_bell episode0，80 步回放）：手臂追踪误差 12 关节
  MAE 0.00077 rad、最大 0.00646 rad（≈0.37°）；**夹爪**在命令 0 时实测停在
  norm=0.1818（raw qpos=0 m，物理下限 0 与命令 scale 下限 -0.01 不一致），
  最大偏差 0.1818。**夹爪命令不能冒充真实夹爪 qpos。**

### 2.2 不渲染回放读取 qpos 已跑通

在 WSL 上，`setup_demo` 后可完全跳过 `get_obs()`，直接读取真实 qpos；用
`env.take_action(row, action_type="qpos")` 回放 HDF5 命令：

- seed=100000 回放 80 步：`obs_calls=0`，无 `take_picture`；setup 21.1 s，
  回放 1.77 s（mean 22 ms/步，max 43 ms），单条约 23 s；
- seed=0（与 archive `seed.txt` 中 episode0 对应）回放 63 步触发环境
  `eval_success=True`；该成功分支会调用 `env.get_obs()`，在 WSL 参考 RT 环境
  会命中已知 `Vulkan Device is not visible to CUDA`，因此 qpos-only 采集必须
  monkeypatch/替换成功分支的 `get_obs`（或到原生 Linux RT 主机跑）。这里的
  `eval_success` 来自回放专家动作，不是 V2 策略 rollout。
- **seed 不在 HDF5 中**：archive `data/robotwin_v2_archives/<task>.zip` 内含
  `demo_clean/seed.txt`（click_bell 为 `0..49`，episode i → seed i）、
  `scene_info.json`、`instructions/`、`_traj_data/` 等；当前 `robotwin_v2_subset`
  只保留了 HDF5。
- 单条耗时约 23–29 s（setup 占 90%+），50 条串行约 19–24 min；同进程复用 env
  的批量采集尚未测。

### 2.3 A2/A3 接入路径与剩余工作

- **可行方案 A（推荐）**：读 archive seed → `setup_demo` → 回放
  `joint_action/vector` → 每步保存实测 14D qpos（臂 rad + 夹爪 raw/norm）到
  独立文件；不改原 HDF5/cache，不依赖渲染；需在成功分支屏蔽 `get_obs`。
- **方案 B（源头采集）**：在 RoboTwin `get_obs()` 的 `pkl_dic` 增加
  `joint_qpos` 字段，现有递归 HDF5 写入器可自动写出；但原始采集每帧 `get_obs`
  需要 RT，在 WSL 当前被阻塞。
- **未完成/需先验证**：批量采集器尚未写；`qpos` 与 retained-frame 的精确对齐
  尚未验证（raw 81 行 vs cache 70 帧）；同进程复用 env 的耗时；成功分支
  `get_obs` 的正式 patch；`a_{t+1}` 与当前观测的时序对齐也需用 FK/endpose
  对照确认后再用于 A2/A3 训练。因此本报告**不**给出 A2/A3 的训练结果或收益
  声明；A1 也不依赖 qpos（历史只使用已有命令）。
- 关于维数：实测可用主动关节真值为 **14D**。若评审的“28 维”指
  `14D 当前 qpos + 14D 命令/上一时刻`，可由新采集 14D qpos 与已有 14D 命令
  组合；若指“16D endpose + 14D qpos”，则为 30D。两者都需在 A2 前冻结定义，
  不能把 38 维实体 qpos 全量当状态。

**P1 A2 跟进（2027-01-02，后续工作）**：本节的可行性已推进为全量采集：
345/345 clean episodes（52,604 raw rows）完成实测 14D qpos 采集，offset 0
对齐验证通过；A2 已把 qpos 接入 30D state 并训练两个匹配变体。结果见
[V21_P1_QPOS_A2.md](V21_P1_QPOS_A2.md)：两个 A2 变体 val 变差
（+2.6%/+1.6%）、blind 改善（−3.1%/−4.2%），qpos 被模型显著使用但尚无一致
净收益；A3 只完成设计、未训练。

## 3. 结果

### 3.1 训练曲线与成本

两个 A1 变体的未中断训练（所有指标为 val，3 训练任务 / 1 验证任务；越低越好）：

| Run | Stage | Val action L1 ↓ | Val raw MAE ↓ | Val next L1 ↓ | Val JEPA MSE ↓ | Gripper acc ↑ | Stage 时间 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `full_v2_prev_action` | stage1 / epoch1 | 0.23531 | 0.27006 | 0.23269 | 0.09580 | 0.8556 | 461.4 s |
| `full_v2_prev_action` | stage2 / epoch2 | 0.22897 | 0.26443 | 0.22274 | 0.13169 | 0.8657 | 511.3 s |
| `full_v2_prev_action` | stage3 / epoch3 | **0.22876** | **0.26490** | **0.22082** | 0.13023 | 0.8431 | 772.0 s |
| `full_v2_prev_action_no_language` | stage1 / epoch1 | 0.19206 | 0.22243 | 0.17436 | 0.10733 | 0.8447 | 402.3 s |
| `full_v2_prev_action_no_language` | stage2 / epoch2 | 0.18542 | 0.21496 | 0.16290 | 0.14165 | 0.8639 | 476.9 s |
| `full_v2_prev_action_no_language` | stage3 / epoch3 | **0.18494** | 0.21575 | **0.15936** | 0.14160 | 0.8558 | 599.6 s |

- `full_v2_prev_action` 三个阶段合计 **1744.7 s（29.1 min）**，最佳 stage3；
  与 clean `full_v2` 的 1771.7 s（29.5 min）预算相近。
- `full_v2_prev_action_no_language` 合计 **1478.8 s（24.6 min）**，最佳 stage3；
  stage3 raw MAE 略高于 stage2，但选择指标 L1 更低，按原规则选 stage3。
- 训练曲线显示两个 A1 变体在每个阶段都优于对应 P0 锚点的同一阶段：
  full 锚点 0.26485 / 0.25998 / 0.25988 → A1 0.23531 / 0.22897 / 0.22876；
  no_language 锚点 0.2271 / 0.2179 / 0.2160 → A1 0.19206 / 0.18542 / 0.18494。

### 3.2 主结果与 P0 锚点对比

独立 val/blind 复评与训练时验证一致（`full_v2_prev_action` val 0.22876，
`full_v2_prev_action_no_language` val 0.18494）。L1 主表（越低越好）：

| Variant | Val L1 | Val exec16 | Val next L1 | Val JEPA MSE | Blind L1 | Blind task-eq | Blind exec16 | Blind next L1 | Blind JEPA MSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `full_v2`（P0） | 0.2599 | 0.2234 | 0.2622 | 0.1556 | 0.1541 | 0.1273 | 0.1317 | 0.1794 | 0.0613 |
| `full_v2_prev_action` | **0.2288** | **0.1774** | **0.2208** | 0.1302 | **0.1335** | **0.1114** | **0.1058** | **0.1528** | 0.0491 |
| `no_language`（P0） | 0.2160 | 0.1766 | 0.2012 | 0.1540 | 0.1423 | 0.1212 | 0.1159 | 0.1621 | 0.0676 |
| `full_v2_prev_action_no_language` | **0.1849** | **0.1373** | **0.1594** | 0.1416 | **0.1291** | **0.1102** | **0.1002** | **0.1456** | 0.0562 |

注意：JEPA world latent 未改动，JEPA MSE 的变化是共享视觉/融合表征训练变化的
伴随结果，**不能**解释为 A1 改善了世界模型；P0 的 scene/robot 拆分结论仍成立。

相对变化：

| 对比 | Val L1 | Val exec16 | Blind L1 | Blind task-eq | Blind exec16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `full_v2` → `full_v2_prev_action` | **−12.0%** | **−20.6%** | **−13.4%** | **−12.5%** | **−19.6%** |
| `no_language` → `full_v2_prev_action_no_language` | **−14.4%** | **−22.2%** | **−9.2%** | **−9.1%** | **−13.5%** |
| `full_v2_prev_action` → `full_v2_prev_action_no_language` | −19.2% | −22.6% | −3.3% | −1.1% | −5.3% |

与 persistence 的关系（P0 已确认 `a_t` 与 `a_{t-1}` 是强参照）：

| 方法（均使用专家动作，仅作参照） | Val full L1 | Val exec16 | Blind full L1 | Blind exec16 |
| --- | ---: | ---: | ---: | ---: |
| 当前动作 persistence `a_t` | 0.09685 | 0.04975 | 0.07814 | 0.04489 |
| 上一动作 persistence `a_{t-1}` | 0.10439 | 0.05711 | 0.08305 | 0.05091 |
| 时间对齐 next 参考 `a_{t+31}` | 0.06002 | 0.04858 | 0.06311 | 0.03667 |
| `full_v2_prev_action` | 0.2288 | 0.1774 | 0.1335 | 0.1058 |
| `full_v2_prev_action_no_language` | 0.1849 | 0.1373 | 0.1291 | 0.1002 |

- 最好的 A1 变体（no_language+history）exec16 仍为 persistence 的
  **2.76×（val）/ 2.23×（blind）**；full-chunk L1 为 **1.91× / 1.65×**。
- 相对 P0 的 2.6–4.9× 有实质收窄（A1 full 3.57× val / 2.36× blind；A1
  no_language 2.76× / 2.23×），但仍有明显差距；不能因为离线改善就认为策略
  可部署。

### 3.3 细粒度指标（exec16/prefix/分臂/夹爪事件/等权）

完整逐任务表见 [detailed_table.md](results/mini_ablations/v21/p1/detailed_table.md)，
下表嵌入完整结果（`frame` 为帧加权，`task-eq`/`episode-eq` 为任务/Episode 等权；
本表 `raw` 是逐帧 raw MAE 均值，与 suite 的按有效步加权 raw 略有差异；L1 口径一致）：

*All numbers are offline demonstration-prediction metrics; not closed-loop success.*

**Validation (turn_switch; 3,280 frames)**

| Variant | Action L1 frame | Action L1 task-eq | Action L1 episode-eq | Raw MAE frame | Exec16 L1 | Exec16 raw | Prefix1 L1 | Prefix4 L1 | Prefix8 L1 | Prefix16 L1 | Prefix32 L1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| full_v2 | 0.2599 | 0.2599 | 0.2595 | 0.2931 | 0.2234 | 0.2542 | 0.1875 | 0.1925 | 0.1999 | 0.2234 | 0.2599 |
| no_language | 0.2160 | 0.2160 | 0.2156 | 0.2368 | 0.1766 | 0.1956 | 0.1579 | 0.1574 | 0.1605 | 0.1766 | 0.2160 |
| full_v2_prev_action | 0.2288 | 0.2288 | 0.2282 | 0.2545 | 0.1774 | 0.1986 | 0.1307 | 0.1375 | 0.1481 | 0.1774 | 0.2288 |
| full_v2_prev_action_no_language | 0.1849 | 0.1849 | 0.1846 | 0.1976 | 0.1373 | 0.1471 | 0.1134 | 0.1139 | 0.1185 | 0.1373 | 0.1849 |

| Variant | Arm left MAE | Arm right MAE | Gripper MAE | Exec16 arm left | Exec16 arm right | Exec16 gripper | Gripper event F1 | Precision | Recall | Timing MAE (steps) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| full_v2 | 0.3403 | 0.3027 | 0.1233 | 0.2931 | 0.2657 | 0.1033 | 0.0000 | 0.0000 | 0.0000 | - |
| no_language | 0.2534 | 0.2465 | 0.1576 | 0.2117 | 0.2018 | 0.1286 | 0.0000 | 0.0000 | 0.0000 | - |
| full_v2_prev_action | 0.2846 | 0.2562 | 0.1588 | 0.2204 | 0.1989 | 0.1323 | 0.0000 | 0.0000 | 0.0000 | - |
| full_v2_prev_action_no_language | 0.2004 | 0.2053 | 0.1656 | 0.1527 | 0.1471 | 0.1301 | 0.0000 | 0.0000 | 0.0000 | - |

**Blind (three tasks; 19,832 frames)**

| Variant | Action L1 frame | Action L1 task-eq | Action L1 episode-eq | Raw MAE frame | Exec16 L1 | Exec16 raw | Prefix1 L1 | Prefix4 L1 | Prefix8 L1 | Prefix16 L1 | Prefix32 L1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| full_v2 | 0.1541 | 0.1273 | 0.1270 | 0.1695 | 0.1317 | 0.1444 | 0.1156 | 0.1157 | 0.1198 | 0.1317 | 0.1541 |
| no_language | 0.1423 | 0.1212 | 0.1209 | 0.1506 | 0.1159 | 0.1223 | 0.0919 | 0.0951 | 0.1012 | 0.1159 | 0.1423 |
| full_v2_prev_action | 0.1335 | 0.1114 | 0.1112 | 0.1454 | 0.1058 | 0.1155 | 0.0819 | 0.0842 | 0.0907 | 0.1058 | 0.1335 |
| full_v2_prev_action_no_language | 0.1291 | 0.1102 | 0.1100 | 0.1368 | 0.1002 | 0.1060 | 0.0735 | 0.0763 | 0.0839 | 0.1002 | 0.1291 |

| Variant | Arm left MAE | Arm right MAE | Gripper MAE | Exec16 arm left | Exec16 arm right | Exec16 gripper | Gripper event F1 | Precision | Recall | Timing MAE (steps) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| full_v2 | 0.1390 | 0.2151 | 0.1248 | 0.1142 | 0.1873 | 0.1066 | 0.1265 | 0.1392 | 0.1159 | 0.6704 |
| no_language | 0.1227 | 0.1905 | 0.1143 | 0.0925 | 0.1621 | 0.0921 | 0.0771 | 0.0857 | 0.0701 | 0.6667 |
| full_v2_prev_action | 0.1184 | 0.1814 | 0.1181 | 0.0875 | 0.1499 | 0.0961 | 0.1317 | 0.1450 | 0.1206 | 0.6409 |
| full_v2_prev_action_no_language | 0.1116 | 0.1713 | 0.1087 | 0.0793 | 0.1406 | 0.0820 | 0.1038 | 0.1169 | 0.0933 | 0.6462 |

关键观察：

- **改善覆盖整个 chunk 与所有 prefix**：full+history 的 val prefix1
  0.1875→0.1307（−30.3%）、prefix16/exec16 0.2234→0.1774（−20.6%），
  blind prefix1 0.1156→0.0819（−29.1%）、exec16 0.1317→0.1058（−19.6%）；
  no_language+history 同样改善（val prefix1 −28.2%、exec16 −22.2%；blind
  prefix1 −20.0%、exec16 −13.5%），不是只改善尾部。
- **手臂误差大幅改善**：full+history val 平均 arm MAE 0.3215→0.2704（−15.9%）、
  blind 0.1770→0.1499（−15.3%）；no_language+history val 0.2499→0.2029
  （−18.8%）、blind 0.1566→0.1414（−9.7%）。
- **val 上 gripper 出现 trade-off**：full+history 的 val gripper MAE
  0.1233→0.1588（+28.9%），gripper accuracy 0.9135→0.8431；no_language+history
  val gripper MAE 0.1576→0.1656（+5.1%），accuracy 0.8821→0.8558。
  但 **blind** 上 gripper MAE 改善（full 0.1248→0.1181，−5.3%；no_language
  0.1143→0.1087，−4.9%），accuracy 基本持平或略升（full 0.9170→0.9179；
  no_language 0.9111→0.9152）。
- **夹爪事件 F1**：val 所有变体仍为 0（未学会闭合/释放时机）；blind 上
  full+history 为 **0.1317**（P0 full 0.1265，precision 0.1392→0.1450，
  recall 0.1159→0.1206，timing 0.6704→0.6409 steps），是当前最高；
  no_language+history 为 0.1038（P0 no_language 0.0771）。即 A1 在 blind 上
  略微改善了夹爪事件，但没有解决 val 的夹爪时序问题。
- **任务间不一致仍然存在**：blind 分任务 L1（full / no_language / A1 full /
  A1 no_language）为：
  - `click_alarmclock`: 0.0670 / 0.0773 / **0.0592** / 0.0701；
  - `place_a2b_right`: 0.0747 / 0.0736 / 0.0723 / **0.0685**；
  - `handover_mic`: 0.2402 / 0.2127 / 0.2026 / **0.1919**。
  A1 full 在 click 与夹爪事件 F1 上更好；A1 no_language 在 place 与 handover
  上更好。整体 task-equal 两者接近（0.1114 vs 0.1102），no_language+history
  略优。
- **语言结论未变**：即使加入历史，去掉语言仍使 val L1 改善 19.2%、blind
  帧加权改善 3.3%（task-equal 1.1%），说明 P0 的“当前 task-level step-0 语言
  条件未被验证”结论没有因 A1 改变；click 上语言仍有正作用。A1 与语言改造需
  分开评估，不能把 A1 的收益归给语言。

### 3.4 历史因果探针（teacher-forced / no-history / mismatched-history）

探针输出见 [action_history_probe.json](results/mini_ablations/v21/p1/action_history_probe.json)。
`mismatched_history` 用同一任务中相隔约半个数据集的真实上一命令替换当前历史
（同一 mask）；`no_history` 将历史清零并 mask=False。均为离线 teacher-forced
诊断，不是部署历史或闭环结果。本表 raw MAE 为按有效步 micro 口径（与训练验证/
suite 一致），与 §3.3 逐帧平均 raw 略有差异；L1 口径一致。

| Variant | Split | Condition | L1 full | L1 exec16 | L1 task-eq | raw MAE |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `full_v2_prev_action` | val | teacher_forced | **0.2288** | **0.1774** | 0.2288 | 0.2649 |
| `full_v2_prev_action` | val | no_history | 0.2604 | 0.2096 | 0.2604 | 0.2914 |
| `full_v2_prev_action` | val | mismatched_history | 0.2832 | 0.2334 | 0.2832 | 0.3085 |
| `full_v2_prev_action` | blind | teacher_forced | **0.1335** | **0.1058** | **0.1114** | 0.1509 |
| `full_v2_prev_action` | blind | no_history | 0.1602 | 0.1367 | 0.1402 | 0.1735 |
| `full_v2_prev_action` | blind | mismatched_history | 0.1728 | 0.1527 | 0.1579 | 0.1961 |
| `full_v2_prev_action_no_language` | val | teacher_forced | **0.1849** | **0.1373** | 0.1849 | 0.2157 |
| `full_v2_prev_action_no_language` | val | no_history | 0.2109 | 0.1617 | 0.2109 | 0.2408 |
| `full_v2_prev_action_no_language` | val | mismatched_history | 0.2552 | 0.2105 | 0.2552 | 0.2760 |
| `full_v2_prev_action_no_language` | blind | teacher_forced | **0.1291** | **0.1002** | **0.1102** | 0.1428 |
| `full_v2_prev_action_no_language` | blind | no_history | 0.1566 | 0.1322 | 0.1403 | 0.1649 |
| `full_v2_prev_action_no_language` | blind | mismatched_history | 0.1662 | 0.1446 | 0.1548 | 0.1860 |

解读：

- full+history：teacher→no-history 的 L1 变差 **+13.8%（val）/+20.0%（blind）**，
  →mismatched 变差 **+23.8%/+29.4%**；no_language+history：no-history 变差
  **+14.1%/+21.3%**，mismatched 变差 **+38.0%/+28.7%**。错误历史在两个模型、
  两个 split 上都比无历史更差，说明模型不是只把历史当作一般正则，而是在依赖
  具体历史内容。
- 去掉历史后，full 变体 val 0.2604 ≈ clean full 0.2599，no_language 变体
  val 0.2109 略优于 no_language 锚点 0.2160；因此 A1 相对 P0 锚点的改善主要
  来自有效历史条件，而不是其他结构/训练差异（这也与匹配训练曲线一致）。
- 任务级敏感度差异大（blind teacher / no_history / mismatched L1）：
  full+history：click 0.0591/0.0936/0.1141，place 0.0723/0.1041/0.1466，
  handover 0.2026/0.2231/0.2129；no_language+history：click
  0.0701/0.1103/0.1249，place 0.0685/0.0965/0.1398，handover
  0.1919/0.2141/0.1998。click/place 对历史极敏感；handover 对历史依赖较弱，
  且 mismatched 在 handover 上甚至略好于 no-history。
- 解释边界：no-history 对 A1 模型是分布外输入，但独立训练的 P0 锚点在相同
  数据上达到相似/更差的 L1，因此“历史带来收益”有跨模型支持；不过探针测的是
  专家历史，不是部署历史。

## 4. 讨论与限制

1. **A1 是目前 V2 第一个清晰、可复现的离线动作收益**：两个匹配变体在 val、
   blind、exec16、prefix、分臂误差上均一致改善，且因果探针显示正确历史比
   无历史/错历史更好。它验证了 P0 的首要建议：当前动作表示缺少历史，是一个
   比继续扩大视觉模型更优先的瓶颈。
2. **但离可用仍很远**：即使最好的 A1 变体，exec16 仍是 persistence 的
   2.2–2.8 倍；full-chunk L1 也落后约 1.7–1.9 倍。P0 的 persistence/exec16/
   事件 F1 门槛尚未跨过，35 任务训练继续暂缓。
3. **Teacher forcing 差距**：离线评估使用专家上一动作；部署时
   `V2Inference` 只能使用自己刚执行的动作。模型在自历史下是否仍稳定、误差
   是否累积，本轮未测。下一步应增加自历史与 16 步分块离线 rollout 探针，再
   进入真实闭环。
4. **Retained-frame 近似**：历史取 retained 序列上一帧（而非 raw HDF5 上一行）。
   retained 仅丢弃近似静止帧，故近似等价于上一执行命令；但若要求严格部署
   对齐，应在 cache 中显式存 raw 帧索引/上一条原始命令。该近似同样影响
   teacher-forced 评估，需在后续自历史探针中复核。
5. **夹爪 trade-off**：A1 在 val 上提升手臂却降低 gripper MAE/accuracy；blind
   上夹爪略好、事件 F1 改善，但 val 事件 F1 仍为 0。可能原因是整体 L1 由
   手臂主导，历史条件使模型更倾向复制上一夹爪状态，或夹爪变化样本被手臂
   损失淹没。后续需夹爪专用历史/损失、事件级监督或阶段条件；不能只看总 L1。
6. **next-action/JEPA 不被 A1 证明**：next-action 分支现在看到 a_{t+31}，
   它的 L1 改善（full val 0.2622→0.2208）不能当作“提前规划”能力；JEPA world
   完全没改，MSE 变化只是共享表征训练的伴随现象；P0 的 scene/robot、语言、
   梯度结论仍然有效。
7. **qpos 采集可行但不完整**：14D 真值可在 WSL 不渲染回放取得，单条约
   23–29 s；但批量采集器、retained-frame 对齐、成功分支 `get_obs` patch、
   同进程复用 env 都未完成。A2/A3 的训练结果本轮没有，不应提前声称。

## 5. 下一步

1. **A2：真实关节状态输入（首轮完成，结果 mixed）**：全量 qpos 已采集并对齐
   （345/345，offset 0）；A2 两个匹配变体 val 变差、blind 改善，qpos 被模型
   显著使用但净效应不一致；下一步按 `endpose_*_pos_err` 做误差 mask/加权、
   独立 qpos encoder、夹爪分离或改进 qpos 采集后再评估（见
   [V21_P1_QPOS_A2.md](V21_P1_QPOS_A2.md)）。
2. **A3：相对 qpos 动作（设计完成，未训练）**：在拿到实测 qpos 后，把动作
   目标改为相对当前/上一实测关节位置的增量（注意夹爪 raw 物理限位与归一化
   口径），与 A2 一起对照 persistence 和 A1；不要用专家当前目标动作作为
   “当前 qpos”参照。鉴于 A2 尚无一致净收益，A3 暂缓启动。
3. **A1 的部署侧验证**：增加“自历史”（模型自己上一动作）与 16 步分块离线
   rollout 探针，量化 teacher-forcing 到部署历史的差距；在真实闭环可用后
   再判断收益。
4. **夹爪专项**：分析 A1 val gripper 退化原因，尝试夹爪专用历史/事件损失/
   阶段标签，并用事件 F1 与 exec16 监测，不只优化加权 L1。
5. **语言/JEPA**：沿用 P0 结论，语言条件与 JEPA 目标仍需单独修正；A1 不改变
   这两部分的结论，也不应被解释为整体方案已可用。
6. 35 任务 / 24-epoch 训练继续暂缓，直到 A1/A2/A3 在一组清晰对照中跨过离线
   persistence 参照（至少 exec16），并具备闭环评估条件。

## 6. 复现与文件

```bash
# A1 两个变体训练（约 30 min/个；已有 best.pt 默认跳过，FORCE=1 重训）
bash scripts/run_v21_p1_history.sh
# A1 val/blind、detailed（含 exec16/prefix/arm/gripper events）与历史反事实探针
bash scripts/collect_v21_p1_history.sh
# 测试
.venv/bin/python -m pytest experiments/robotwin_v2/tests -q
# V2 + 旧 Qwen/legacy/robotwin 套件（不含需单独 metaworld 环境的可选测试）
.venv/bin/python -m pytest experiments/robotwin_v2/tests experiments/qwen35_fusion benchmarks/robotwin -q
```

新增/修改文件：

- `experiments/robotwin_v2/state.py`：`PreviousActionEncoder`；
- `experiments/robotwin_v2/policy.py`：可选 action history 编码、joint 维度、
  forward/encode/predict 传递；
- `dataloader/robotwin_dataset.py`：历史/next-history 字段与 mask；
- `experiments/robotwin_v2/train_v2.py`：`prepare_batch` 传递历史字段；
- `experiments/robotwin_v2/inference.py`：`_previous_action` 生命周期；
- `experiments/robotwin_v2/detailed_eval.py`：把历史字段传入 `policy.predict`；
- `configs/ablations/full_v2_prev_action*.yaml`：A1 匹配配置；
- `experiments/robotwin_v2/action_history_probe.py`：teacher-forced / no-history /
  mismatched-history 因果探针；
- `experiments/robotwin_v2/summarize_v21.py`：支持 `--variants/--title`；
- `experiments/robotwin_v2/qpos_probe.py`：qpos 探针脚本快照（需在
  `/home/weiqi/robotwin_env` 中运行）；
- `scripts/run_v21_p1_history.sh`、`scripts/collect_v21_p1_history.sh`；
- `tests/test_v21_action_history.py`；`QPOS_PROBE.md`；
- 结果在 `results/mini_ablations/v21/p1/`：两个 run 的 val/blind 复评 JSON、
  `detailed/`、`detailed_summary.json`、`detailed_table.md`、
  `action_history_probe.json`、`qpos_probe_summary.json`；
- 训练日志/指标归档：`results/mini_ablations/train_logs/full_v2_prev_action*.txt`
  与 `results/mini_ablations/training_metrics/full_v2_prev_action*.jsonl`
  （含失败尝试 `*_crashed.*`，主结果来自 clean 重跑）；新 checkpoint 在
  `checkpoints/robotwin_v2/mini_ablations/full_v2_prev_action*/`（checkpoints
  不入库）。

测试结果：A1 本轮结束时 V2 单测 **63 passed**（原有 57 + 新增 6 项 A1 测试）；V2 + 旧 Qwen/legacy/robotwin 套件 **208 passed**（2 个既有 multiprocessing fork DeprecationWarning）。后续 A2 追加 7 项测试后增至 **70 / 215**，见 [V21_P1_QPOS_A2.md](V21_P1_QPOS_A2.md)。直接运行裸 `pytest` 仍会在收集可选 `benchmarks/metaworld/test_mt50.py` 时因缺少 `metaworld` 包中断（历史问题，未改）。
