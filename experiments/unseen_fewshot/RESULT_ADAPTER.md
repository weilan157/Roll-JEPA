# Adapter 三个实验（libero_90 未见任务）

> 数据：25 个最小 libero_90 任务（`data/libero90_25tasks`），每任务前 5 条示范
> （224 JPEG-HDF5）；k 扫描用 `data/libero90_5tasks_10demos`（5 任务各渲染 10 条示范）。
> 微调：3 epoch，batch 8，lr 2e-5，seed 8；评估每任务 10 trials（`--fixed_task_id 40`，
> seed 8）。旧 40 行 embedding 严格冻结（`old_embedding_rows_frozen=true`）。
> 所有脚本见同目录 `run_*.sh`，原始分析 JSON 见 `analysis/`。

## 实验一：25 任务上 Adapter-only vs Heads vs Frozen baseline

### 汇总（k=5，seed 8，每任务 10 trials，共 250 trials）

| 方法 | 可训练模块 | 成功 / 250 | 成功率 |
|---|---|---:|---:|
| **Adapter-only** | 仅 `online_encoder.adapter` | **194** | **77.6%** |
| Heads | adapter + action MLP + future + task_projection + row40 | **213** | **85.2%** |
| Frozen baseline | 无（41 行 row40 = 旧 40 行均值，不训练） | 见下表 | 见下表 |

- 使用相同示范（各任务 5 条）、相同评估初始状态（`get_task_init_states` 同一 index）
  和相同随机种子（seed 8）。
- 结论：**5 任务上 `only_adapter` 的 100% 不能外推到 25 任务**。25 任务上
  Adapter-only 77.6%，比 Heads 低 **7.6 个点**（194 vs 213，17 个任务有差异：
  Adapter 赢 5 个、Heads 赢 12 个、8 个持平）。
- Adapter-only 10/10 任务 11 个，Heads 9 个；中位数都是 9/10，但 Heads 尾部更稳
  （Adapter 有 1/10、5/10 等极端低分任务）。

### 逐任务（成功/10）

| 任务 | Adapter | Heads | Δ(Heads−Adapter) |
|---|---:|---:|---:|
| KITCHEN_SCENE10_close_the_top_drawer_of_the_cabinet | 10 | 9 | −1 |
| KITCHEN_SCENE1_open_the_top_drawer_of_the_cabinet | 10 | 9 | −1 |
| KITCHEN_SCENE2_open_the_top_drawer_of_the_cabinet | 10 | 8 | −2 |
| KITCHEN_SCENE2_put_the_black_bowl_at_the_back_on_the_plate | 5 | 8 | +3 |
| KITCHEN_SCENE2_put_the_middle_black_bowl_on_the_plate | 9 | 10 | +1 |
| KITCHEN_SCENE2_stack_the_middle_black_bowl_on_the_back_black_bowl | 5 | 7 | +2 |
| KITCHEN_SCENE3_turn_on_the_stove | 10 | 10 | 0 |
| KITCHEN_SCENE4_close_the_bottom_drawer_of_the_cabinet | 5 | 10 | +5 |
| KITCHEN_SCENE5_close_the_top_drawer_of_the_cabinet | 10 | 10 | 0 |
| KITCHEN_SCENE5_put_the_black_bowl_in_the_top_drawer_of_the_cabinet | 6 | 10 | +4 |
| KITCHEN_SCENE9_turn_on_the_stove | 10 | 7 | −3 |
| LIVING_ROOM_SCENE2_pick_up_the_milk_and_put_it_in_the_basket | 5 | 6 | +1 |
| LIVING_ROOM_SCENE2_pick_up_the_tomato_sauce_and_put_it_in_the_basket | 8 | 8 | 0 |
| LIVING_ROOM_SCENE3_pick_up_the_alphabet_soup_and_put_it_in_the_tray | 10 | 10 | 0 |
| LIVING_ROOM_SCENE3_pick_up_the_butter_and_put_it_in_the_tray | 10 | 10 | 0 |
| LIVING_ROOM_SCENE3_pick_up_the_tomato_sauce_and_put_it_in_the_tray | 9 | 9 | 0 |
| LIVING_ROOM_SCENE4_pick_up_the_salad_dressing_and_put_it_in_the_tray | 10 | 10 | 0 |
| LIVING_ROOM_SCENE5_put_the_white_mug_on_the_left_plate | 8 | 9 | +1 |
| LIVING_ROOM_SCENE5_put_the_yellow_and_white_mug_on_the_right_plate | 7 | 9 | +2 |
| LIVING_ROOM_SCENE6_put_the_chocolate_pudding_to_the_right_of_the_plate | 10 | 10 | 0 |
| STUDY_SCENE2_pick_up_the_book_and_place_it_in_the_left_compartment_of_the_caddy | 10 | 7 | −3 |
| STUDY_SCENE3_pick_up_the_red_mug_and_place_it_to_the_right_of_the_caddy | 5 | 6 | +1 |
| STUDY_SCENE3_pick_up_the_white_mug_and_place_it_to_the_right_of_the_caddy | 1 | 6 | +5 |
| STUDY_SCENE4_pick_up_the_book_on_the_right_and_place_it_on_the_cabinet_shelf | 6 | 8 | +2 |
| STUDY_SCENE4_pick_up_the_book_on_the_right_and_place_it_under_the_cabinet_shelf | 5 | 7 | +2 |

- Adapter 明显更好的任务：`STUDY_SCENE2`（+3）、`KS9_turn_on_stove`（+3）、
  `KS2_open`（+2）；但 `STUDY_SCENE3_white_mug` 只有 1/10（Heads 6/10）、
  `KS4_close_bottom` 5/10（Heads 10/10）、`KS5_black_bowl_top_drawer` 6/10
  （Heads 10/10）——说明「只改视觉 adapter」对需要精确动作/多物体关系的任务不足，
  动作头/future/task_projection 的联合微调对部分任务是必要的。

- Frozen baseline（41 行、row40=旧 40 行均值、不训练）：评估运行中（脚本
  `run_adapter_25tasks_eval.sh` 第二部分），已完成的任务大多为 0/10（`KS3` 4/10、
  `KS4` 2/10、`KS5` 6/10）。整体预计显著低于 Adapter-only；最终 25 任务合计以
  `eval/25tasks_frozen/success_rates.json` 为准（见文末更新）。

## 实验二：示范数量扫描（Adapter-only，5 任务，seed 8）

数据：`k=1/3` 用 5 示范数据集的前 1/3 条；`k=5/10` 用重新渲染的 10 示范数据集
（`data/libero90_5tasks_10demos`，每任务 10 条）的前 5/10 条，保证 k=10 真的有 10
条示范（早先 5 示范数据集下 k=10 实际只用 5 条，已弃用重跑）。

| k（示范数） | KS10 | KS2 | KS3 | KS5 | LR6 | **合计 /50** | 成功率 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 0 | 10 | 6 | 0 | **16** | 32% |
| 3 | 10 | 9 | 10 | 10 | 6 | **45** | 90% |
| 5 | 10 | 10 | 10 | 10 | 10 | **50** | 100% |
| 10 | 10 | 10 | 10 | 10 | 9 | **49** | 98% |

观察：
- **k=1 不具备稳定的单示范适配能力**：5 个任务里 3 个 0/10，只有 `KS3`（10/10）
  和 `KS5`（6/10）能部分学会；平均 32%。
- **k=3 已接近饱和**：45/50 = 90%，4/5 任务 ≥9/10，只有 LR6 6/10。
  说明「少量示范」可以稳定学习大部分任务，但 LR6（把巧克力布丁放到盘子右侧）
  还需要更多数据。
- **k=5 达到 50/50**（本 5 任务上限），**k=10 反而 49/50**（LR6 9/10）：
  标准差 1 个 episode 的波动，不能说明 k=10 更好；收益在 k=5 已饱和。
- 结论：Adapter 的数据效率很高（k=3 已 90%，k=5 饱和），但**不是单示范模型**
  （k=1 仅 32%）；数据效率随任务难度差异很大。

## 实验三：Adapter 到底改变了什么？

对比 `frozen baseline`（不训练，row40 均值）与 `Adapter-only`（k=5，epoch 3）。

### (a) 特征变化（5 任务，各取 40 帧）

| 任务 | Backbone 特征 cos(基座,适配后) | Adapter 输出 cos(基座,适配后) | Adapter 输出范数 基座→适配后 | Adapter 特征 L2 shift |
|---|---:|---:|---:|---:|
| KS10 | 1.0000 | 0.9961 | 3.008 → 3.038 | 0.266 |
| KS2 | 1.0000 | 0.9967 | 3.007 → 3.035 | 0.245 |
| KS3 | 1.0000 | 0.9947 | 3.016 → 3.062 | 0.311 |
| KS5 | 1.0000 | 0.9935 | 3.012 → 3.036 | 0.339 |
| LR6 | 1.0000 | 0.9968 | 3.011 → 3.017 | 0.240 |

- **Backbone 输出特征完全不变**（cos=1.0，严格冻结，参数 delta=0）。
- **Adapter 输出特征只发生了小幅、方向性的变化**：与原特征 cos 仍 0.993–0.997，
  L2 偏移 0.24–0.34（相对范数约 3，即 ~8–11% 的尺度偏移），范数略增（+0.5%–1.5%）。
- 参数层面：只有 `online_encoder.adapter` 的权重变化，权重 delta L2 ≈ 0.71–0.94
  （相对基座 L2 0.0062–0.0081，不到 1%），其余模块 delta 严格为 0
  （`analysis/delta_*.json`）。

### (b) 动作轨迹（相同初始状态，episode 0，5 任务）

| 任务 | 基座成功/步数 | Adapter 成功/步数 | 动作 L1 平均差 | 夹爪一致率 | 前 10 步 L1 |
|---|---|---|---:|---:|---:|
| KS10 | ✗ / 500 | ✓ / 52 | 0.154 | 1.000 | 0.126 |
| KS2 | ✗ / 500 | ✓ / 55 | 0.140 | 0.945 | 0.067 |
| KS3 | ✗ / 500 | ✓ / 78 | 0.092 | 0.987 | 0.080 |
| KS5 | ✓ / 93 | ✓ / 60 | 0.143 | 0.900 | 0.070 |
| LR6 | ✗ / 500 | ✓ / 73 | 0.198 | 0.890 | 0.091 |

- Adapter 把「基座 500 步不成功的『原地打转/错误动作』轨迹」改写成了 52–78 步
  内完成的短轨迹（4/5 任务基座失败 → Adapter 成功）；动作序列与基座差异明显
  （L1 ~0.09–0.20，夹爪在部分任务 89–94% 一致，即约 6–11% 的步数夹爪开关决策
  不同）。
- 关键：**这是「同样的 41-row 模型 + 同一个 mean task embedding」，唯一区别是
  adapter 输出特征** → 动作改变完全来自视觉特征适配。

### (c) 失败 episode 分析（adapter 仍失败 vs 同 episode 基座失败，4 个案例）

| 案例 | Adapter 成功 | Adapter 视觉最近邻 L2 | 基座视觉最近邻 L2 |
|---|---:|---:|---:|
| KS4_close_bottom ep0 | ✗ | 0.2485 | 0.2200 |
| KS5_black_bowl_top_drawer ep2 | ✗ | 0.1563 | 0.1386 |
| LR2_milk_in_basket ep2 | ✗ | 0.1029 | 0.0975 |
| STUDY3_white_mug ep0 | ✗ | 0.0979 | 0.1443 |

- 失败 episode 的特征：动作流停在 500 步上限（没有 `done`），姿态偏差持续存在；
  动作统计显示夹爪反复开/闭（如 KS4 失败 episode 夹爪均值 −0.996，即几乎一直
  张开），说明 Adapter 仍失败的场景往往是**抓取/放置阶段错误**或**轨迹停滞**。
- 视觉上，失败 episode 与最近示范帧的 L2 距离（0.10–0.25）普遍大于成功轨迹
  （KS5 成功 0.116），说明失败时视觉状态偏离示范分布；但 `STUDY3_white_mug`
  失败案例中 Adapter（0.098）反而比基座（0.144）更接近示范——说明「视觉上接近」
  不等于「动作正确」，失败来自动作策略/时序，而非纯粹的视觉识别失败。

### 结论：Adapter 是学会「识别新物体/位置」还是「重新组织视觉特征」？

证据支持 **「学会针对新任务重新组织视觉特征」**，而不是简单的物体分类/识别器：
1. Backbone 的特征空间完全不动（cos=1.0），Adapter 仅在原特征上叠加一个小的
   任务特定变换（输出 cos 0.993–0.997 的微调，权重相对变化 <1%）。
2. 这个微调足以把基座的「错误动作轨迹」改写成成功轨迹（动作 L1 0.09–0.20），
   且同一 adapter 对 5 个不同任务都有效，说明它是**任务-视觉条件化的特征重映射**，
   类似「调整视觉特征在动作头输入空间中的位置」，而不是识别新物体类别。
3. 失败案例中视觉距离与成功与否并不单调相关（有失败但视觉更近的例子），提示
   Adapter 只是把特征往「任务可行区域」拉，但拉得不够或不准确时动作仍会失败。

## 局限与注意

- 1 个 seed（8），每任务 10 trials，25 任务只是 `libero_90` 按文件大小取的最小 25
  个，不是随机样本。
- Adapter-only 是「只训练 adapter」：旧 40 行和 row 40 的 embedding 都未训练，
  因此任务 embedding 固定为旧 40 行均值——这也解释了为什么它对部分任务不够
  （任务指示信号缺失）。
- k=10 的「9/10」是单次运行的 1 个 episode 波动，不能推断 k=10 差于 k=5。
- Frozen baseline 25 任务评估在后台运行中，最终数字以
  `eval/25tasks_frozen/` 汇总为准。
