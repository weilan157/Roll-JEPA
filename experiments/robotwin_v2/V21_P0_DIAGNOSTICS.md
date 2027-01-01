# Roll-JEPA V2.1 P0 诊断与评测修正

> 日期：2027-01-02（Australia/Perth）  
> 分支：`experiment/rolljepa-v2`  
> 对应上一轮：commit `c1c2e33` 的 mini-benchmark 训练与消融  
> 范围：**不启动 35 任务全量训练**；先修正评测口径与训练对照，补做语言/JEPA
> 诊断、真实关节状态审计和闭环环境调查。

## 0. 本轮修正摘要

上一轮报告（`TRAINING_AND_ABLATIONS.md`）得出了若干负结果，但复核发现有几处
需要修正/补强：

1. **next-action 与 next-persistence 的比较时间不对齐，相关结论撤回。**
   V2 的 next-action 分支输入是 **t+32 的真实未来观测**，预测 t+32..t+63 的动作；
   旧基线用 `a_t`（当前动作）重复 32 次与它比较。时间对齐后，重复
   `a_{t+31}` / `a_{t+32}` 的验证 L1 只有 **0.0600 / 0.0521**，远好于模型的
   next-action L1（clean full 0.2622）。因此不能再说“模型 next-action 优于
   persistence”；§2 给出完整对照。
2. **盲测聚合是帧数加权的，会掩盖任务间不一致。** 3 个盲测任务帧数差异大
   （`handover_mic` 占 48.9%）；`no_language` 的聚合改善几乎全部来自
   `handover_mic`。clean full 下帧加权改善为 7.7%，**任务等权改善仅 4.8%**；
   前两个任务（`click_alarmclock`、`place_a2b_right`）的均值反而是
   `full_v2`（0.07083）优于 `no_language`（0.07543）。详见 §2。
3. **旧 `full_v2` 是中断恢复的，stage2/3 跳过了 warmup 且 DataLoader 顺序可能
   不同。** 已修复 stage-boundary resume 的 warmup 逻辑，并完整重跑了**未中断**
   的 `full_v2`；旧结果保留在 `legacy_resumed_full_v2/`。clean full 的验证
   action L1 为 **0.25988**（最佳为 stage3），排序和结论不变，但后续对照必须
   使用 clean full。详见 §3。
4. **当前动作 persistence（以及上一时刻动作 persistence）仍显著优于模型。**
   验证集重复当前专家动作 L1 为 0.09685（exec16 0.04975）、重复上一专家动作为
   0.10439（exec16 0.05711）；clean full 为 0.25988（exec16 0.2234）。实际执行
   的是前 16 步，即使只看 exec16，模型仍远落后于这些专家动作参照。详见 §2、§4。
5. **JEPA 的“未来预测优势”几乎全部来自机器人自身状态，scene 预测反而比恒等
   预测差约 5 倍。** clean full 的 world MSE 从恒等 0.1983 降到 0.1556，但拆分：
   robot 0.4911→0.3658，scene **0.0030→0.0154**。这是本轮最重要的新发现之一，
   §6 给出全部 JEPA 变体和动作扰动对照。
6. **语言反事实诊断显示：正确语言没有优于错误语言；清空语言反而大幅改善
   action L1。** `full_v2` 在 `turn_switch` 上：correct L1 0.2599、空语言
   **0.1769**、换物体 0.2597、换技能 0.2587；语义 token 改变但融合注意力几乎
   不变（余弦 ~0.9995），scene token/attention 完全不变。详见 §5。
7. **现有 HDF5 没有真实测量关节位置 qpos**，只有 endpose 与专家目标动作；
   A2/A3（真实关节状态、相对 qpos 动作）不能靠现有离线数据安全实现。详见 §7。

本轮所有数字仍是离线真实示范指标，**不是闭环成功率**。35 任务全量训练、更大
模型、Flow、在线 MPC 和灵巧手继续暂缓。

## 1. 数据与前一轮实验

数据协议不变：3 训练任务 / 1 验证任务 / 3 盲测任务（148 / 48 / 149 episodes；
21,785 / 3,280 / 19,832 retained frames；归一化只用训练 split）。
变体不变：`full_v2`、`no_jepa`、`no_next_action`、`no_language`、
`frozen_backbones`，3 epochs（每阶段 1 epoch）、seed=8、batch=4、grad_accum=2。
除 §3 的 clean full 重跑外，其余 4 个变体 checkpoints 未变。

## 2. 评测口径修正一：时间对齐基线与任务/Episode 等权

### 2.1 时间对齐的 persistence 基线

`time_aligned_baselines.py` 使用与 V2 评估相同的训练集归一化、夹爪权重 0.2 与
32 步有效 mask；`exec16` 是仅前 16 步（实际执行 horizon）的同一指标。所有参考
动作都来自专家动作，仅作诊断下界，不是可部署策略。

| 方法（全部使用专家动作） | Val L1 ↓ | Val exec16 ↓ | Blind L1 ↓ | Blind exec16 ↓ |
| --- | ---: | ---: | ---: | ---: |
| 当前动作 persistence：重复 `a_t` | 0.09685 | 0.04975 | 0.07814 | 0.04489 |
| 上一动作 persistence：重复 `a_{t-1}`（跳过每集首帧） | 0.10439 | 0.05711 | 0.08305 | 0.05091 |
| 旧 next-persistence：重复 `a_t` 去预测 t+32 chunk | 0.35831 | 0.34721 | 0.20272 | 0.18342 |
| 时间对齐 next 参考：重复 `a_{t+31}` | **0.06002** | 0.04858 | **0.06311** | 0.03667 |
| target-start 专家参考（特权）：重复 `a_{t+32}` | **0.05209** | 0.04055 | **0.05906** | 0.03226 |
| clean `full_v2` 当前 action | 0.2599 | 0.2234 | 0.1541 | 0.1317 |
| clean `full_v2` next-action（输入未来观测） | 0.2622 | - | 0.1794 | - |
| `no_language` 当前 action | 0.2160 | 0.1766 | 0.1423 | 0.1159 |
| `no_language` next-action | 0.2012 | - | 0.1621 | - |

- 旧报告中的 **0.3583 / 0.2027** 对应“用 t 时刻动作重复去预测 t+32 chunk”，
  时间线比 next-action 分支早 32 步，**不能与 next-action 比较**；相关“模型优于
  next-persistence”结论撤回。
- 使用目标动作块开始前的 `a_{t+31}` 仍有 0.0600 / 0.0631 的 L1；模型 next-action
  （0.2622 / 0.1794）仍远高于这一参考。next-action 分支目前不是一个“提前 32 步
  规划”的强指标。
- 当前 action 的上一时刻 persistence（0.1044 / 0.0831；exec16 0.0571 / 0.0509）
  也优于所有模型；这支持把“历史动作/当前可测量参考”作为比扩大视觉模型更优先
  的 P1 方向（见 §7）。
- 任务等权/Episode 等权版本保存在 `v21/time_aligned_baselines.json`；例如盲测
  当前 persistence 的 task-equal L1 为 0.07677、episode-equal 为 0.07659；
  `a_{t+31}` next 参考的 task-equal L1 为 0.05151、episode-equal 0.05121。

### 2.2 任务等权、Episode 等权与逐任务贡献

盲测按任务分解（数据集与详细口径见 `v21/detailed_table.md`）：

| Variant | Blind frame L1 | Blind task-equal L1 | Blind episode-equal L1 | 前两任务均值（click+place） | handover_mic L1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| clean full_v2 | 0.1541 | 0.1273 | 0.1270 | **0.07083** | 0.24025 |
| no_jepa | 0.1518 | 0.1248 | 0.1246 | **0.06758** | 0.23917 |
| no_next_action | 0.1576 | 0.1308 | 0.1306 | 0.07501 | 0.24247 |
| no_language | **0.1423** | **0.1212** | **0.1209** | 0.07543 | **0.21266** |
| frozen_backbones | 0.1564 | 0.1294 | 0.1291 | 0.07222 | 0.24370 |

`no_language` 相对 clean full 的帧加权盲测改善为 **−0.01185（−7.7%）**，分解：

| 任务 | 帧数 | Full L1 | No-language L1 | 差值 | 对聚合改善的贡献 |
| --- | ---: | ---: | ---: | ---: | ---: |
| click_alarmclock | 3,811 | **0.06699** | 0.07726 | +0.01027 | **+0.00197（使 no_language 变差）** |
| place_a2b_right | 6,330 | 0.07468 | **0.07360** | −0.00108 | −0.00035（改善） |
| handover_mic | 9,691 | 0.24025 | **0.21266** | −0.02759 | **−0.01348（占总改善 114%）** |

- 帧加权的 −7.7% 中，`handover_mic` 的贡献超过 100%，`click_alarmclock` 反而
  抵消了一部分。任务等权后改善缩小到 **−4.8%**（0.1273→0.1212）；前两个任务
  均值反而变差（0.07083→0.07543，+6.5%）。
- 因此“去掉语言在盲测上更好”主要是**长轨迹 handover_mic 的改善**；不是所有
  任务都支持去掉语言。`click_alarmclock` 上 `full_v2` 更好；`place_a2b_right`
  上 `no_jepa` 最好（0.07091）。
- 任务等权/Episode 等权的差异小于帧加权差异：episode-equal 与 task-equal 很接近
  （如 full 0.1270 vs 0.1273），说明主要偏差来自**任务间帧数不均衡**，而不是
  同任务内长 episode 主导。

## 3. 训练对照修正：未中断 full_v2 重跑

### 3.1 Resume warmup 修复

旧 `train_v2.py` 对任何 `--resume` 都把 `warmup_steps` 设为 0，包括从 stage1
checkpoint 恢复到全新 stage2 的情况。现已改为 `resume_warmup_steps(...)`：

- **跨阶段 resume**（checkpoint stage ≠ 当前 stage）：保留配置的 20 步 warmup；
- **同阶段中途 resume**：优化器/scheduler 会重建，沿用 warmup=0 的近似；
  真正的严格恢复仍建议使用未中断 run（本轮 full_v2 即如此）。

单元测试覆盖上述两种情况（`tests/test_v2_data.py`）。

### 3.2 Clean full_v2 验证曲线

未中断重跑（`runs/logs/full_v2_clean.log`，归档到
`results/mini_ablations/train_logs/full_v2.txt`）：

| Epoch / Stage | Train loss | Val action L1 ↓ | Val raw MAE ↓ | Val next L1 ↓ | Val JEPA MSE ↓ | Val JEPA cos ↑ | Gripper acc ↑ | Epoch time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 / stage1（frozen） | 0.14500 | 0.26485 | 0.30134 | 0.27095 | 0.13350 | 0.9308 | 0.9060 | 447.8 s |
| 2 / stage2（last-4） | 0.07720 | 0.25998 | 0.29889 | 0.26211 | 0.15132 | 0.9213 | 0.9153 | 490.4 s |
| 3 / stage3（all） | 0.04672 | **0.25988** | **0.29851** | 0.26216 | 0.15556 | 0.9190 | 0.9136 | 781.9 s |

- 全程 stage 时间 449.8 + 495.0 + 826.9 = **1771.7 s（29.5 min）**，未中断；
  old resumed full 三次 epoch 的累计耗时约 34.3 min（539.7 + 591.4 + 927.4 s）。
- Clean full 的验证 action L1 与旧 resumed 版本仅差约 0.0006–0.0008；最佳 epoch
  从 stage2 变为 stage3（stage2 0.25998 vs stage3 0.25988，几乎并列）。
  **结论排序不变**：`no_language` (0.2160) < `no_jepa` (0.2562) <
  `frozen_backbones` (0.2579) < clean `full_v2` (0.2599) < `no_next_action`
  (0.2677)。旧 resumed 结果保存在
  `results/mini_ablations/legacy_resumed_full_v2/` 与
  `train_logs/full_v2_resumed_attempt.txt`。
- Clean full 的独立复评：val action L1 0.25987 / raw MAE 0.29851；盲测
  `click_alarmclock` 0.0670、`place_a2b_right` 0.0747、`handover_mic` 0.2402，
  帧加权聚合 0.1541。相对 clean full 的 val 改善：`no_language` −16.9%、
  `no_jepa` −1.4%、`frozen` −0.75%、`no_next_action` +3.0%。
- Clean 的 JEPA identity 诊断也重跑了（见 §6）。旧 resumed full 的旧数字保留在
  `legacy_resumed_full_v2/`，不再作为主对照。

## 4. 评测口径修正二：exec16/prefix、分臂、夹爪事件与 Episode 等权

完整逐指标结果见 `v21/detailed_table.md`；这里嵌入主表。`detailed_eval.py` 在
每个任务上同时计算 frame/task/episode 等权、有效步加权的 L1、prefix 1/4/8/16/32、
分臂/夹爪 MAE 与夹爪事件 F1。注意：本表的 `raw` 是**逐帧 raw MAE 的均值**，
而上一轮 suite 的 raw MAE 是**按有效步加权的 micro 均值**，二者略有差别；
归一化加权 L1 均是逐帧平均，口径一致。

**Validation (turn_switch; 3,280 frames)**

| Variant | Action L1 frame | Action L1 task-eq | Action L1 episode-eq | Raw MAE frame | Exec16 L1 | Exec16 raw | Prefix1 L1 | Prefix4 L1 | Prefix8 L1 | Prefix16 L1 | Prefix32 L1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| full_v2 | 0.2599 | 0.2599 | 0.2595 | 0.2931 | 0.2234 | 0.2542 | 0.1875 | 0.1925 | 0.1999 | 0.2234 | 0.2599 |
| no_jepa | 0.2562 | 0.2562 | 0.2558 | 0.2902 | 0.2210 | 0.2525 | 0.1887 | 0.1914 | 0.1998 | 0.2210 | 0.2562 |
| no_next_action | 0.2677 | 0.2677 | 0.2674 | 0.3038 | 0.2425 | 0.2791 | 0.2165 | 0.2196 | 0.2259 | 0.2425 | 0.2677 |
| no_language | 0.2160 | 0.2160 | 0.2156 | 0.2368 | 0.1766 | 0.1956 | 0.1579 | 0.1574 | 0.1605 | 0.1766 | 0.2160 |
| frozen_backbones | 0.2579 | 0.2579 | 0.2575 | 0.2902 | 0.2238 | 0.2541 | 0.1886 | 0.1933 | 0.2007 | 0.2238 | 0.2579 |

| Variant | Arm left MAE | Arm right MAE | Gripper MAE | Exec16 arm left | Exec16 arm right | Exec16 gripper | Gripper event F1 | Precision | Recall | Timing MAE (steps) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| full_v2 | 0.3403 | 0.3027 | 0.1233 | 0.2931 | 0.2657 | 0.1033 | 0.0000 | 0.0000 | 0.0000 | - |
| no_jepa | 0.3281 | 0.3050 | 0.1319 | 0.2844 | 0.2677 | 0.1110 | 0.0019 | 0.0015 | 0.0026 | 0.0000 |
| no_next_action | 0.3530 | 0.3137 | 0.1269 | 0.3225 | 0.2865 | 0.1262 | 0.0000 | 0.0000 | 0.0000 | - |
| no_language | 0.2534 | 0.2465 | 0.1576 | 0.2117 | 0.2018 | 0.1286 | 0.0000 | 0.0000 | 0.0000 | - |
| frozen_backbones | 0.3382 | 0.2990 | 0.1197 | 0.2943 | 0.2650 | 0.1009 | 0.0000 | 0.0000 | 0.0000 | - |

**Blind (three tasks; 19,832 frames)**

| Variant | Action L1 frame | Action L1 task-eq | Action L1 episode-eq | Raw MAE frame | Exec16 L1 | Exec16 raw | Prefix1 L1 | Prefix4 L1 | Prefix8 L1 | Prefix16 L1 | Prefix32 L1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| full_v2 | 0.1541 | 0.1273 | 0.1270 | 0.1695 | 0.1317 | 0.1444 | 0.1156 | 0.1157 | 0.1198 | 0.1317 | 0.1541 |
| no_jepa | 0.1518 | 0.1248 | 0.1246 | 0.1676 | 0.1288 | 0.1419 | 0.1103 | 0.1119 | 0.1168 | 0.1288 | 0.1518 |
| no_next_action | 0.1576 | 0.1308 | 0.1306 | 0.1744 | 0.1402 | 0.1554 | 0.1267 | 0.1274 | 0.1308 | 0.1402 | 0.1576 |
| no_language | 0.1423 | 0.1212 | 0.1209 | 0.1506 | 0.1159 | 0.1223 | 0.0919 | 0.0951 | 0.1012 | 0.1159 | 0.1423 |
| frozen_backbones | 0.1564 | 0.1294 | 0.1291 | 0.1718 | 0.1344 | 0.1473 | 0.1183 | 0.1187 | 0.1228 | 0.1344 | 0.1564 |

| Variant | Arm left MAE | Arm right MAE | Gripper MAE | Exec16 arm left | Exec16 arm right | Exec16 gripper | Gripper event F1 | Precision | Recall | Timing MAE (steps) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| full_v2 | 0.1390 | 0.2151 | 0.1248 | 0.1142 | 0.1873 | 0.1066 | 0.1265 | 0.1392 | 0.1159 | 0.6704 |
| no_jepa | 0.1436 | 0.2059 | 0.1245 | 0.1188 | 0.1767 | 0.1067 | 0.1195 | 0.1261 | 0.1137 | 0.6552 |
| no_next_action | 0.1480 | 0.2133 | 0.1371 | 0.1256 | 0.1957 | 0.1237 | 0.0891 | 0.1010 | 0.0797 | 0.6508 |
| no_language | 0.1227 | 0.1905 | 0.1143 | 0.0925 | 0.1621 | 0.0921 | 0.0771 | 0.0857 | 0.0701 | 0.6667 |
| frozen_backbones | 0.1440 | 0.2151 | 0.1253 | 0.1192 | 0.1884 | 0.1084 | 0.0979 | 0.1070 | 0.0903 | 0.6439 |



### 4.1 关键观察

- **exec16 比 32 步全 chunk 容易，但仍远落后于 persistence。** clean full 的
  val action L1 从 32 步的 0.2599 降至 exec16 的 0.2234；盲测 0.1541→0.1317。
  `no_language` 仍最好（val exec16 0.1766、盲测 0.1159），`no_jepa` 次之
  （0.2210 / 0.1288），`no_next_action` 最差（0.2425 / 0.1402），frozen 与 full
  接近（0.2238 / 0.1344）。但 val exec16 persistence 只有 0.04975、盲测 0.04489，
  所有模型都仍是其 **2.6–4.9 倍**（val exec16 3.5–4.9×、盲测 2.6–3.1×）；
  下一轮动作表示必须首先跨过这个参照。
- **更早的 prefix 仍在模型下明显较差。** clean full val prefix1/4/8/16/32 为
  0.1875/0.1925/0.1999/0.2234/0.2599；盲测为 0.1156/0.1157/0.1198/0.1317/0.1541。
  误差单调增长，但没有“前几步几乎正确”的迹象。
- **任务/Episode 等权不改变排序，但压缩 no_language 的优势（见 §2）。**
- **夹爪事件时序基本没有学会。** 在 val 上所有变体的 gripper transition F1
  约为 **0–0.002**（clean full TP=0、FP=785、FN=384；no_language TP=0、FP=1382、
  FN=384）。盲测 F1 也只有 0.077–0.127（clean full 0.1265、no_jepa 0.1195、
  frozen 0.0979、no_next 0.0891、no_language 0.0771）；虽然匹配事件的时序误差
  约 0.64–0.67 步，但 precision/recall 都很低，且有大量假阳性开合。
  低连续 gripper MAE 掩盖了“抓取/释放时机错误”这一关键失败。
- **手臂不均衡明显。** clean full 在 val 上左臂 MAE 0.3403、右臂 0.3027；
  盲测左臂 0.1390、右臂 0.2151。分任务看，`place_a2b_right` 右臂 0.1103 vs
  左臂 0.0633，`handover_mic` 右臂 0.3311 vs 左臂 0.2157（clean full）。
  `no_language` 改善了两臂（val 0.2534/0.2465、盲测 0.1227/0.1905），但右臂
  仍是盲测较大误差来源；这支持后续按臂/接触阶段诊断，而不是只看总 L1。
- **语言消融的 trade-off**：`no_language` 的 arm 误差更低，但 gripper MAE 反而
  更高（val 0.1576 vs full 0.1233；盲测 0.1143 vs 0.1248），且事件 F1 更差
  （盲测 0.0771 vs 0.1265）；即“去掉语言”主要改善手臂轨迹，没有改善夹爪时序。
- **Episode 等权与 task 等权接近**（如 full blind 0.1270 vs 0.1273），进一步
  确认帧加权偏差主要由跨任务帧数不均衡造成。

## 5. 语言敏感性诊断

`language_sensitivity.py` 在相同图像/状态上，对 `turn_switch` 全验证集 3,280 帧
运行四种条件：正确计划（press switch）、空语言（none phrases + zero fields）、
错物体（训练任务 click_bell：press bell）、错技能（synthetic pick switch）。
所有模型均为 5 个已有 checkpoint，无重新训练。

| Variant | Correct L1 | Empty L1 | Shuffled object L1 | Counterfactual skill L1 | Empty raw diff | Shuffled raw diff | Counterfactual raw diff |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| full_v2 | 0.2599 | **0.1769** | 0.2597 | 0.2587 | 0.2406 | 0.0066 | 0.0380 |
| no_jepa | 0.2562 | **0.1868** | 0.2564 | 0.2550 | 0.2378 | 0.0042 | 0.0345 |
| no_next_action | 0.2677 | **0.1851** | 0.2684 | 0.2617 | 0.2391 | 0.0037 | 0.0243 |
| no_language | 0.2161 | 0.2161 | 0.2161 | 0.2161 | 0 | 0 | 0 |
| frozen_backbones | 0.2579 | **0.1782** | 0.2579 | 0.2557 | 0.2296 | 0.0067 | 0.0333 |

`Empty/Shuffled/Counterfactual raw diff` = 相对 correct 的预测动作 raw MAE 绝对差；
`no_language` 作为对照对语义条件完全不敏感（所有条件逐位相同，gripper accuracy
保持 0.8821）。语言使用变体的 Gripper accuracy 在空语言下从约 0.87–0.92 降到
约 0.84–0.85，而 action L1 明显更低（手臂轨迹更好、夹爪状态更差），与其训练期
ablation 的 trade-off 一致。
注：本表 `no_language` 的 0.2161 与 §4 的 0.2160 来自不同评估脚本（`language_sensitivity.py`
与 `detailed_eval.py`）的独立运行，末位相差约 1e-5，属四舍五入差异。

**语义 token 与注意力诊断（前 32 帧 probe，各语言条件对 correct）：**

| 条件 | Source token L2 | Target token L2 | Task token L2 | Scene token max abs | Source attention cos | Target attention cos | Scene attention max abs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Empty | 1.37–1.66 | 0.025–0.026 | 16.83–17.04 | 0 | 0.9989–0.9996 | 0.9992–0.9998 | 0 |
| Shuffled object | 2.95–3.04 | 0 | 0.19–0.27 | 0 | 0.9994–0.9998 | 1.0000 | 0 |
| Counterfactual skill | 0 | 0 | 11.49–11.90 | 0 | 0.9994–0.9998 | 0.9996–0.9999 | 0 |

（各列给语言使用变体的范围；`no_language` 对这些条件的 token/attention 变化
均为 0。）

**关键结论：**

1. **正确语言没有比错误语言更好。** 把 source 从 `switch` 换成 `bell`（训练中
   见过的错物体 press）几乎不改变动作（预测差约 0.005–0.007 raw MAE），L1 也
   基本不变（0.2599 vs 0.2597）；换成 pick switch（同物体、错技能）只引起约
   0.02–0.04 的动作变化，L1 略好于 correct。换言之，当前模型对对象/技能语义
   不敏感，或至少没有把“正确语义”转成更低的动作误差。
2. **清空语言反而大幅改善动作 L1（full 0.2599→0.1769；其余语言变体同样约
   −27% 到 −32%）。** 这是最强的语言反事实结果：模型在空条件下手臂轨迹更准，
   但 gripper accuracy 降低；说明当前语言条件本身可能在干扰动作预测，而不是
   提供有用任务信息。
3. **融合注意力几乎不随语言改变。** 虽然语义 token（source/task）在 empty/
   shuffled/counterfactual 下显著变化，source/target 注意力图与 correct 的余弦
   相似度仍 >0.9989，而 scene token 与 scene attention 逐位不变（max diff 0）。
   因此 Task-Guided Fusion 目前并没有实现“语言把注意力引向对应物体”的机制；
   语言最多通过语义 token 直接进入 joint/action head 产生有限影响。
4. 注意力/动作机制图见
   `results/mini_ablations/v21/attention_maps/full_v2/attention_grid.png`。
   注意：没有物体级分割/标注，“注意力是否对准开关”只能结合可视化与后续带
   标注实验判断；本结论是“注意力几乎不随条件变化 + 正确语言不优”。
5. **限制**：仅在 `turn_switch` 一个验证任务上做语言反事实；`empty` 定义为
   none phrases + zero field IDs（不是零 embedding）；单 seed、3 epochs；盲测
   上 `click_alarmclock` 的语言效应相反（语言消融变差），因此不能外推为“语言
   普遍无用”。结论是**当前 task-level step-0 语言条件未被验证有效，且在本任务
   上产生负迁移**。

## 6. JEPA 动作条件、Scene/Robot 分项与梯度诊断

### 6.1 clean full 的 scene/robot identity 拆解

完整验证集 1,744 个有效 future 帧（470 个 batch），world = `[scene(384); robot(256)]`：

| Variant | Identity world MSE | Learned world MSE | Identity scene MSE | Learned scene MSE | Identity robot MSE | Learned robot MSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| clean full_v2 | 0.1983 | **0.1556** | **0.0030** | 0.0154（差 5.1×） | 0.4911 | **0.3658** |
| no_next_action | 0.1657 | **0.1162** | **0.0013** | 0.0089（差 7.1×） | 0.4123 | **0.2771** |
| no_language | 0.1989 | **0.1540** | **0.0031** | 0.0128（差 4.1×） | 0.4925 | **0.3657** |
| frozen_backbones | 0.1958 | **0.1519** | **0.0046** | 0.0162（差 3.5×） | 0.4827 | **0.3554** |

- **JEPA 的 world MSE 优势完全由 robot-state 子空间贡献**：correct 预测把
  robot MSE 从约 0.48 降到约 0.36，但把 scene MSE 从约 0.003–0.005 提高到约
  0.009–0.016，反而比“直接复制当前 scene”差 3.5–7.1 倍。world 维度中 robot
  占 256/640、scene 占 384/640，因此 world MSE 总体仍下降；但这不能说明 JEPA
  学到了环境 dynamics。
- `no_next_action` 的 JEPA-only 配方在 scene/robot 两处都学到更多（robot MSE
  0.277、scene MSE 0.0089），但 scene 仍比 identity 差 7 倍；其 action 最差。
- 结合 §4/§5，JEPA 的“非平凡动力学”主要是**机器人自身状态预测**，不是对象/
  环境未来变化；这与上一轮仅凭 world MSE 的乐观解读相反。

### 6.2 动作条件扰动

相同当前 world latent / future target，仅改变输入动作条件（3,280 帧中 1,744 个
有效 future 帧；shuffled_batch 为 batch 内错位）：

| Variant | Condition | World MSE | Scene MSE | Robot MSE | World cosine |
| --- | --- | ---: | ---: | ---: | ---: |
| full_v2 | correct expert | **0.1555** | 0.0154 | **0.3658** | **0.9190** |
| full_v2 | zero actions | 0.3202 | 0.0585 | 0.7128 | 0.8361 |
| full_v2 | shuffled batch | 0.1636 | 0.0155 | 0.3857 | 0.9147 |
| full_v2 | reversed time | 0.3335 | 0.0188 | 0.8057 | 0.8229 |
| full_v2 | repeat first | 0.3204 | 0.0188 | 0.7729 | 0.8283 |
| full_v2 | policy prediction | 0.3299 | 0.0149 | 0.8025 | 0.8303 |
| no_next_action | correct expert | **0.1161** | 0.0089 | **0.2770** | **0.9395** |
| no_next_action | zero actions | 0.2702 | 0.0392 | 0.6167 | 0.8599 |
| no_next_action | shuffled batch | 0.1237 | 0.0091 | 0.2957 | 0.9354 |
| no_next_action | reversed time | 0.2672 | 0.0109 | 0.6515 | 0.8589 |
| no_next_action | repeat first | 0.2591 | 0.0111 | 0.6311 | 0.8624 |
| no_next_action | policy prediction | 0.2284 | 0.0087 | 0.5580 | 0.8823 |

- 正确专家动作显著优于 zero/reverse/repeat/policy（world/robot MSE 明显更低），
  说明 dynamics 确实在利用动作信息，而不是完全忽略动作先验；shuffled batch
  只带来较小恶化（batch 内状态/动作较相似），但仍比 correct 差。
- 正确/扰动条件下 scene 子空间误差多在 0.009–0.019（zero action 可达 0.0585），
  远小于机器人子空间（0.28–0.81），且几组动作条件扰动对 scene 的影响远小于对
  robot 的影响；zero action 会明显恶化 scene（0.0154→0.0585），但
  reverse/repeat/policy 并不稳定地恶化 scene，有些甚至
  略优于 correct（0.0149/0.0087）。这进一步说明 scene 未来预测没有被可靠学到。
- 把策略自身预测动作作为 JEPA 条件时，误差远高于专家动作（full：world 0.330、
  robot 0.803；no_next：0.228/0.558），表明当前策略动作分布与专家动作动作条件
  存在明显差距，尚不能直接用于在线规划/MPC。
- `no_language` 与 `frozen` 呈相同模式（correct 最优、scene 误差小且对扰动不
  一致）；详见 `v21/jepa_action_probe.json`。

### 6.3 梯度余弦（action / next-action / JEPA）

clean full（epoch 3、stage3，24 个验证 batch 中 16 个有有效梯度；共享参数为
semantic 0.32M、fusion 8.58M、state 0.02M、vision 92.88M；text 不计入）：

| Pair | n | Mean cos | Median cos | Negative fraction |
| --- | ---: | ---: | ---: | ---: |
| action vs JEPA（overall） | 16 | +0.0464 | +0.0438 | 0.1875 |
| action vs next-action（overall） | 16 | +0.1445 | +0.1029 | 0.0 |
| JEPA vs next-action（overall） | 16 | +0.0384 | +0.0450 | 0.125 |
| action vs JEPA（fusion） | 16 | +0.0493 | - | 0.3125 |
| action vs JEPA（state） | 16 | −0.0149 | - | 0.5 |
| action vs JEPA（vision） | 16 | +0.0765 | - | 0.1875 |

- 没有发现 action 与 JEPA 在整体共享参数上存在强直接梯度冲突（mean +0.046，
  仅 18.75% batch 为负）；action 与 next-action 略正相关（+0.145，0 负）。
  state encoder 子模块的 action-vs-JEPA 略负（−0.015，50% 负），fusion/vision
  略正；semantic 不进入 JEPA 的 world latent，因此 action-vs-JEPA 无定义。
- 因此“JEPA 伤害动作”更可能不是简单的直接梯度抵消，而是目标/表示不匹配、
  scene 目标质量、单 horizon、无 EMA target、loss 权重等；需要后续表征探针
  与目标修改，而不能仅靠删除 JEPA 或加大权重解决。

## 7. 真实关节状态审计（P1 前置）

当前 HDF5（例如 `data/robotwin_v2_subset/click_bell/.../episode0.hdf5`）的
所有数据集为：

- `endpose/{left,right}_endpose`、`endpose/{left,right}_gripper`：末端位姿与夹爪；
- `joint_action/{left,right}_arm`、`joint_action/{left,right}_gripper`、
  `joint_action/vector`：**专家目标动作**；
- `observation/{head,front}_camera/{rgb,cam2world_gl,extrinsic_cv,intrinsic_cv}`；
- `pointcloud`（当前为空）。

**没有真实测量关节位置 qpos。** 因此：

- P1 的 A2/A3（16→28 维状态、相对 qpos 动作）**不能仅靠现有 HDF5 实现**；
  需要 RoboTwin 仿真器采集时记录真实关节状态，或获取含 qpos 的数据源。
- 不能把 `joint_action`（专家目标命令）当作“当前真实关节状态”输入，否则是
  标签/特权信息泄漏。
- 在拿到真实 qpos 前可先做 A1：把**上一时刻已执行命令**作为历史输入（训练用
  专家上一动作 teacher forcing，部署用策略上一动作），并明确它不是真实 qpos；
  相对动作也应以“上一命令”或当前可测量状态为参考，不能以当前专家目标动作
  为参考。

**P1 跟进（2027-01-02，task-8，见 [QPOS_PROBE.md](QPOS_PROBE.md)）**：真实关节
qpos 并非不可获得。WSL 上可跳过渲染、回放专家命令读取实测 qpos：主动关节真值
为 **14D（6×2 臂 rad + 2 夹爪 raw/norm）**，每臂实体 qpos 共 38 维（含被动/
手指关节，不应全量当状态）；单条 episode 约 23–29 s，seed 需从 archive
`seed.txt` 读取。A2 若按“16D endpose + 14D qpos”则为 30D；若评审的 28 维指
`14D 当前 qpos + 14D 命令/上一时刻`，也可由新采集 qpos 与已有命令组合，但需在
训练前冻结定义。A1 已先完成（见 [V21_P1_ACTION_HISTORY.md](V21_P1_ACTION_HISTORY.md)），
它只使用已有命令历史，不依赖真实 qpos。随后（A2 跟进，见
[V21_P1_QPOS_A2.md](V21_P1_QPOS_A2.md) 与
[QPOS_COLLECTION.md](QPOS_COLLECTION.md)）已完成 345/345 clean episodes 的
全量 qpos 采集、offset 0 对齐与 A2 对照：A2 两变体 val 变差、blind 改善，
qpos 被模型使用但尚无一致净收益；A3 只做设计。

## 8. RoboTwin 闭环仿真环境调查

由独立子任务完成，详版见 [SIM_SETUP_AUDIT.md](SIM_SETUP_AUDIT.md) 与机器可读的
`results/sim_setup.json`（状态 `partial_blocked`）。本机只做了环境、渲染与
最小任务初始化调查，**没有运行闭环 rollout**。

### 8.1 已打通

- 冻结 RoboTwin 2.0 到 `5fafb0efb7bab9678796642b05a8939ca1068a47`（与
  `benchmarks/robotwin/check_env.py` 的 `SIMULATOR` 常量一致；上游 main 已
  重构为 XPolicyLab，不兼容现有 eval，未采用），检出到 `/home/weiqi/RoboTwin`。
  独立 Python 3.10.22 环境 `/home/weiqi/robotwin_env`：torch 2.4.1+cu121、
  SAPIEN 3.0.0b1、mplib 0.2.1、pytorch3d 0.7.8（官方 cu121 wheel）、
  `nvidia-curobo==0.7.8`（从 pinned `ebb7170` 源码编译）、warp-lang 1.10.1；
  `pip check` 干净。为在仿真环境内加载 V2，额外安装 transformers 4.51.3
  （4.49 缺 `Siglip2Model`），并将 huggingface-hub 由 pin 的 0.25.0 升到
  0.36.2（已记录为 soft 偏差）。
- 最小 clean 资产：`objects.zip` 3.74 GB、`embodiments.zip` 0.22 GB 已下载
  解压（objects 4.4 GB、embodiments 901 MB）；10.97 GB `background_texture.zip`
  **未下载**（clean 路径不需要；仅为 `check_env` 建了空目录）。`demo_randomized`
  仍需该纹理包。
- 设置 `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json` 与
  `LD_LIBRARY_PATH=/usr/lib/wsl/lib:/usr/lib/x86_64-linux-gnu` 后：上游
  `script/test_render.py` 输出 **Render Well**；仓库
  `python -m benchmarks.robotwin.check_env` **exit 0 通过**（输出
  `Loaded MotionGen CuroboPlanner pytorch3d._C NVIDIA GeForce RTX 3080` →
  `Render Well` → `RoboTwin environment check passed`）。
- 参考 RT 路径 `click_bell` clean 的 `setup_demo` **成功（23.87 s）**，cuRobo
  在 RTX 3080 上初始化。V2 `V2Inference` 在该 Python 环境内（CPU）实测可加载
  `full_v2/best.pt`（19.9 s）并输出有限 `(32,14)` action chunk，`step` 后
  queue=15、horizon=16；无需改 `V2Inference` 代码。

### 8.2 硬阻塞与未完成事项

- **WSL2 没有 NVIDIA Vulkan ICD**（`/usr/share/vulkan/icd.d/nvidia_icd.json`
  不存在，`/usr/lib/wsl/lib` 无 libvulkan），`vulkaninfo` 只能看到 Mesa
  lavapipe（`cudaId=-1`）。SAPIEN 光线追踪是 RoboTwin 2.0 base task 所需：
  参考路径 `click_bell` 在 `env.get_obs()` 的第一次
  `left_camera.take_picture()` 抛 `RuntimeError: Vulkan Device is not visible
  to CUDA`。**GPU 物理/规划与软件渲染可用，但 RT 相机在 WSL 不可用。**
- 因此**没有运行任何闭环 rollout，没有任何成功率、语言改写/反事实或 few-shot
  数字**。V2 rollout harness（`/home/weiqi/robotwin_work/v2_rollout_click_bell.py`）
  已写但未验证；动作布局（左 6 关节 + 左夹爪 idx6 + 右 6 关节 + 右夹爪 idx13）、
  queue/refresh、`eval_success` 读取均仅为代码核对。另已准备 raster 回退副本
  `/home/weiqi/RoboTwin-raster`（shader `default`）但**未验证**，且属非参考
  渲染、不能当作 benchmark 结果。

### 8.3 下一步接入

1. 参考闭环评测需到原生 Linux + NVIDIA Vulkan 主机（或提供 NVIDIA Vulkan 的
   远程 GPU 机）复现冻结环境，先跑通 `check_env` 与 1-trial `click_bell`；
   安装/构建命令已冻结在 `SIM_SETUP_AUDIT.md` §2。
2. 若留在 WSL：可先用 raster 回退跑 1-trial `click_bell`，只验证动作布局/
   队列/`eval_success` 协议，并明确标注非参考渲染、无 benchmark 含义。
3. 协议验证通过后，按 `SIM_SETUP_AUDIT.md` §5.3 给
   `eval_robotwin_roll_jepa.py` 增加 V2 backend（plan 绝对路径、跳过 instruction
   采样、worker 内加载与内存），先跑 1-trial `click_bell` clean + 1 个 held-out
   任务，再谈 50-trial 正式协议与完整 50 任务 plan 表。
4. 若推进 `demo_randomized`，再下载 10.97 GB `background_texture.zip`；并决定
   是否拆出 `requirements-eval-v2.txt` 以固定 V2 依赖。

## 9. 更新后的结论与下一步

1. **先修基础动作/评测（P0+P1）**：加入历史动作输入和（待真实 qpos 后的）
   相对关节动作；用 exec16/prefix、夹爪事件 F1 与闭环成功率共同判断。
   当前即便是 exec16，所有模型仍远逊于 persistence（val 0.0498/exec16、
   盲测 0.0449/exec16）；任何改进都应先跨过这一离线参照。
2. **重新设计语言条件（P2）**：本轮反事实显示正确语言并不优于错物体/错技能，
   空语言反而更好，注意力几乎不随语言变化；需增加任务/短语、episode 级计划、
   可审计阶段标签与更强的视觉接地监督，并修复未来帧 next-action 的跨阶段条件。
   在此之前语言不应作为 V2 的有效组件宣传。
3. **重做 JEPA 目标（P3）**：scene 预测比恒等差 3.5–7.1 倍，world 优势主要来自
   robot-state。先做 latent 分项 loss（scene/robot 加权）、EMA target、
   λ sweep、multi-horizon 与表征探针；若 scene 预测仍不如恒等，不应继续把它
   作为世界模型主线。当前暂不删除 JEPA，但不再把 world MSE 下降当作世界模型
   证据。
4. **数据规模**：不直接从 3 任务跳到 35 任务；先 8–10 个共享技能任务族、多
   seed、完整验证集；按用户建议冻结未参与调优的盲测任务。35 任务 24-epoch
   继续暂缓，直到基础动作、语言、JEPA 分别通过门槛。
5. **闭环评测**：按 §8 的环境与阻塞结论推进（先解决 WSL 无 NVIDIA Vulkan RT
   的问题或迁到原生 Linux GPU 主机）；离线指标不能替代闭环。

## 10. 复现与文件

```bash
# P0 前置：未中断 full_v2 重跑（约 30 min）
.venv/bin/python -m experiments.robotwin_v2.train_v2 \
  --config experiments/robotwin_v2/configs/ablations/full_v2.yaml \
  --run_name full_v2 --save_dir checkpoints/robotwin_v2/mini_ablations
# 全部 P0 诊断（复评、detailed、语言、JEPA、梯度）
bash scripts/run_v21_p0_diagnostics.sh
# 测试
.venv/bin/python -m pytest experiments/robotwin_v2/tests -q
# V2 + 旧 Qwen/legacy/robotwin 套件（本轮 202 passed）
.venv/bin/python -m pytest experiments/robotwin_v2/tests experiments/qwen35_fusion benchmarks/robotwin -q
```

测试结果：V2 单测 **57 passed**；V2 + 旧套件 **202 passed**（2 个既有
multiprocessing fork DeprecationWarning）。直接运行裸 `pytest` 会在收集
`benchmarks/metaworld/test_mt50.py` 时因未安装可选依赖 `metaworld` 中断，本轮
未改该历史测试；实际运行范围以上述两条命令为准。

新增脚本：

- `time_aligned_baselines.py`：时间对齐 persistence 基线（含 exec16）；
- `detailed_eval.py` + `summarize_v21.py`：prefix/exec16、分臂、夹爪事件、
  task/episode 等权；
- `language_sensitivity.py` + `plot_language_attention.py`：语言反事实、动作/
  语义/注意力敏感性；
- `jepa_action_probe.py`：动作扰动、Scene/Robot 分项；
- `jepa_identity_probe.py`：扩展 scene/robot identity 拆解；
- `gradient_conflict_probe.py`：action/next/JEPA 梯度余弦；
- `scripts/run_v21_p0_diagnostics.sh`：统一运行入口。

结果位于 `results/mini_ablations/v21/`；clean full 与旧 resumed full 的历史
记录位于 `results/mini_ablations/` 与 `legacy_resumed_full_v2/`；视觉注意力图在
`v21/attention_maps/full_v2/attention_grid.png`。仿真环境审计与机器可读状态在
`SIM_SETUP_AUDIT.md` 与 `results/sim_setup.json`；外部环境、日志与 harness 在
`/home/weiqi/RoboTwin*`、`/home/weiqi/robotwin_env`、`/home/weiqi/robotwin_work`
与 `/home/weiqi/robotwin_logs`。
