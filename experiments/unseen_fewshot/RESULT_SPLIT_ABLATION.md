# 适配能力拆分实验（Adapter / Action MLP / Task Embedding，libero_90 25 任务）

> 与 `RESULT_ADAPTER.md` 同一设置：25 个最小 libero_90 任务，每任务 5 示范，
> 3 epoch，batch 8，lr 2e-5，seed 8；评估每任务 10 trials（`--fixed_task_id 40`，seed 8）；
> 旧 40 行 embedding 冻结（row 40 初始为旧 40 行均值）。
> 五组均不含 future 分支与 task_projection。数据见 `eval/split25/` 与
> `eval/25tasks_frozen/`；原始脚本 `run_split_ablation_25tasks.sh` /
> `run_split_ablation_25tasks_eval.sh`，汇总脚本 `split_ablation_summary.py`。

## 实验设计

| 组 | Adapter | Action MLP | Task Embedding | 含义 |
|---|---|---|---|---|
| **A** | ✓ 训练 | 冻结 | 固定均值 | 当前 Adapter-only |
| **B** | 冻结 | ✓ 训练 | ✓ 训练 | 动作 + 任务条件（无视觉适配） |
| **C** | ✓ 训练 | 冻结 | ✓ 训练 | 视觉 + 任务条件 |
| **D** | ✓ 训练 | ✓ 训练 | 固定均值 | 视觉 + 动作 |
| **E** | ✓ 训练 | ✓ 训练 | ✓ 训练 | 完整（无 future / task_projection） |

对照：**Frozen baseline**（41 行，row 40 = 旧 40 行均值，不训练任何参数）；
**Heads**（`RESULT_ADAPTER.md` 中的完整 heads：adapter + action MLP + future +
task_projection + row40，即 E + future + task_projection）。

## 汇总（25 任务 × 10 trials = 250）

| 组 | 成功 / 250 | 成功率 | 10/10 任务数 | 中位数 | 最低任务 | vs Frozen |
|---|---:|---:|---:|---:|---:|---:|
| Frozen baseline | **20** | 8.0% | 0 | 0 | 0 | — |
| A | **194** | 77.6% | 11 | 9 | 1 | +174 |
| B | **154** | 61.6% | 6 | 6 | 0 | +134 |
| C | **202** | 80.8% | 7 | 8 | 2 | +182 |
| D | **210** | 84.0% | 10 | 9 | 3 | +190 |
| E | **210** | 84.0% | 8 | 9 | 5 | +190 |
| Heads（旧，含 future+proj） | 213 | 85.2% | 9 | 9 | 6 | +193 |

- **A 组完全复现**旧的 `only_adapter`（25 任务逐任务 0 差异，194/250）。
- D 与 E 同为 210/250：在同一 seed 下，**Task Embedding 对最终成功率没有可测的增益**
  （D→E 均差 0.00，胜 5 负 6 平 14；但 E 的尾部更稳，最低 5 vs 3）。
- 只有 Task Embedding（C 的增益在 A 上）仅 +8（+0.32/任务，胜 11 负 5 平 9）；
  **Task Embedding 单独不能替代 Adapter**：B 只有 61.6%。
- Heads 213 比 E 210 多半来自 future 分支 + task_projection 的小幅贡献（+3，噪声级）。

## 三个核心问题

### 1. Adapter 的收益是否独立于 Task Embedding？

**是。** 固定 Task Embedding 为均值时，Adapter 仍从 Frozen 的 20/250 提到 A 的
194/250（77.6%），且 A 相对 Frozen 是 **25/25 个任务全部更好**（均值 +6.96/10）；
加入 Task Embedding 后只到 C 的 202/250（+8）。即 Adapter 的收益不依赖 Task
Embedding；但只训 Adapter、完全不动 Task Embedding / Action 的分支（A）在
`STUDY_SCENE3_white_mug`（1/10）等任务上仍会明显崩塌。

### 2. Action MLP 是否主要解决精细动作和多物体关系？

**部分成立，但主要证据更准确地说是「Action MLP 是必要条件，而非充分条件」。**
- B（只 Action MLP + Task Embedding、无 Adapter）只有 154/250（61.6%），低于 A
  的 194/250：只改动作头而视觉特征不适配，很多任务几乎学不会（如
  `LIVING_ROOM_SCENE6_chocolate_pudding` 0/10、`STUDY_SCENE3_red_mug` 0/10）。
- 单独看 Action 对「需要动作改写」的任务贡献：A→D（在 Adapter 上加入 Action MLP）
  210 vs 194（+16，胜 10 负 6），且 A 最低的 `STUDY_SCENE3_white_mug` 1→4、
  `KS4_close_bottom` 5→10、`KS5_black_bowl_top_drawer` 6→10 都来自 Action MLP。
- 但 D→E 无增益，说明「精细动作」的瓶颈不是再多一个 Task Embedding。

### 3. Adapter 和 Action MLP 是否存在互补作用？

**存在互补，且视觉适配是主导项，动作适配是消尾项。**
- 两者都在（D/E）时才达到最好且稳定的结果（210/250，10/10 任务 10 个，最低 3–5）；
- 去掉任一：A（无 Action）194，B（无 Adapter）154；单独 C（Adapter+Emb）202、
  单独 Action（B）154，均低于 D/E。
- 逐任务看并非简单叠加：在多数任务上 A/D/E 都满分；差异集中在少数难任务，如
  `STUDY_SCENE2_book`（A 10 / D 6 / E 5）、`STUDY_SCENE3_white_mug`（A 1 / D 4 / E 6）、
  `KS5_black_bowl_top_drawer`（A 6 / D 10 / E 10）——协同是任务依赖的，不是单调。

## 逐任务对照（成功/10）

| 任务 | A | B | C | D | E | Frozen |
|---|---:|---:|---:|---:|---:|---:|
| KITCHEN_SCENE10_close_the_top_drawer_of_the_cabinet | 10 | 8 | 10 | 9 | 9 | 0 |
| KITCHEN_SCENE1_open_the_top_drawer_of_the_cabinet | 10 | 10 | 8 | 9 | 9 | 0 |
| KITCHEN_SCENE2_open_the_top_drawer_of_the_cabinet | 10 | 9 | 10 | 10 | 9 | 0 |
| KITCHEN_SCENE2_put_the_black_bowl_at_the_back_on_the_plate | 5 | 5 | 6 | 9 | 9 | 0 |
| KITCHEN_SCENE2_put_the_middle_black_bowl_on_the_plate | 9 | 7 | 10 | 10 | 10 | 0 |
| KITCHEN_SCENE2_stack_the_middle_black_bowl_on_the_back_black_bowl | 5 | 0 | 6 | 4 | 6 | 0 |
| KITCHEN_SCENE3_turn_on_the_stove | 10 | 10 | 10 | 10 | 10 | 4 |
| KITCHEN_SCENE4_close_the_bottom_drawer_of_the_cabinet | 5 | 10 | 6 | 10 | 10 | 2 |
| KITCHEN_SCENE5_close_the_top_drawer_of_the_cabinet | 10 | 10 | 10 | 10 | 10 | 6 |
| KITCHEN_SCENE5_put_the_black_bowl_in_the_top_drawer_of_the_cabinet | 6 | 5 | 8 | 10 | 10 | 0 |
| KITCHEN_SCENE9_turn_on_the_stove | 10 | 10 | 10 | 10 | 9 | 0 |
| LIVING_ROOM_SCENE2_pick_up_the_milk_and_put_it_in_the_basket | 5 | 2 | 6 | 3 | 5 | 1 |
| LIVING_ROOM_SCENE2_pick_up_the_tomato_sauce_and_put_it_in_the_basket | 8 | 4 | 8 | 9 | 9 | 2 |
| LIVING_ROOM_SCENE3_pick_up_the_alphabet_soup_and_put_it_in_the_tray | 10 | 10 | 10 | 10 | 10 | 4 |
| LIVING_ROOM_SCENE3_pick_up_the_butter_and_put_it_in_the_tray | 10 | 4 | 9 | 10 | 10 | 0 |
| LIVING_ROOM_SCENE3_pick_up_the_tomato_sauce_and_put_it_in_the_tray | 9 | 9 | 9 | 9 | 9 | 1 |
| LIVING_ROOM_SCENE4_pick_up_the_salad_dressing_and_put_it_in_the_tray | 10 | 6 | 7 | 9 | 10 | 0 |
| LIVING_ROOM_SCENE5_put_the_white_mug_on_the_left_plate | 8 | 7 | 9 | 9 | 9 | 0 |
| LIVING_ROOM_SCENE5_put_the_yellow_and_white_mug_on_the_right_plate | 7 | 5 | 7 | 9 | 9 | 0 |
| LIVING_ROOM_SCENE6_put_the_chocolate_pudding_to_the_right_of_the_plate | 10 | 0 | 8 | 10 | 8 | 0 |
| STUDY_SCENE2_pick_up_the_book_and_place_it_in_the_left_compartment_of_the_caddy | 10 | 7 | 9 | 6 | 5 | 0 |
| STUDY_SCENE3_pick_up_the_red_mug_and_place_it_to_the_right_of_the_caddy | 5 | 0 | 9 | 8 | 6 | 0 |
| STUDY_SCENE3_pick_up_the_white_mug_and_place_it_to_the_right_of_the_caddy | 1 | 6 | 2 | 4 | 6 | 0 |
| STUDY_SCENE4_pick_up_the_book_on_the_right_and_place_it_on_the_cabinet_shelf | 6 | 4 | 7 | 8 | 7 | 0 |
| STUDY_SCENE4_pick_up_the_book_on_the_right_and_place_it_under_the_cabinet_shelf | 5 | 6 | 8 | 5 | 6 | 0 |
| **合计 /250** | **194** | **154** | **202** | **210** | **210** | **20** |

## 与之前结果的关系

- **Frozen baseline 已补齐**：25/25 任务，20/250 = 8.0%，仅 7 个任务有非零成功
  （最高 `KS5_close_top_drawer` 6/10）；因此 Adapter 相对完全不适配模型提升 **+174
  个 trial（+69.6 个点）**，是全部适配收益的主要来源。
- 本实验的 E（adapter+action+embedding）与旧 `RESULT_ADAPTER.md` 的 Heads 差异为
  future 分支 + task_projection 的贡献（213 vs 210），在 250 trial 下是噪声级。
- 单 seed（8）、每任务 10 trials、25 任务为 `libero_90` 按文件大小取的最小 25 个非随机子集
  仍是局限；结论的方向（Adapter 主导、Action 互补、Task Embedding 可忽略）应与
  多种子/更多任务再验证。
