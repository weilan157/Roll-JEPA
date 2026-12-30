# 25 个未见任务（libero_90）few-shot 结果

> 数据：从 HF `yifengzhu-hf/LIBERO-datasets/libero_90` 取 25 个最小任务 hdf5（~13.2 GB raw），
> 每任务渲染前 5 条示范为 224 JPEG-HDF5（`data/libero90_25tasks`，~1.9 GB）。
> 微调：`--train_mode heads`（新 embedding 行 40 + adapter + action MLP + future MLP；
> ResNet-18 backbone 冻结），5 条示范，3 epoch，batch 8，lr 2e-5，seed 8。
> 旧 40 行 embedding 严格冻结（`old_embedding_rows_frozen=true`）。
> 评估：每任务 10 trials（`--fixed_task_id 40`，seed 8）。

## 汇总

| 指标 | 值 |
|---|---:|
| 任务数 | 25 |
| 总 trials | 250 |
| 成功 | **213 / 250 = 85.2%** |
| 每任务均值 | 8.52 / 10 |
| 中位数 | 9 / 10 |
| 范围 | 6/10 – 10/10 |
| 满分 (10/10) 任务 | 9 / 25 |
| < 8/10 任务 | 7 / 25 |

对比：同一方法在先前 5 个较小任务上的结果是 47/50 (94%)；扩展到 25 个任务后为
85.2%，说明 5 任务的结果偏乐观（那 5 个多数是「抽屉/炉灶/单一物体」类较简单任务）。

## 逐任务结果

| 成功/10 | 任务 |
|---:|---|
| 10 | KITCHEN_SCENE2_put_the_middle_black_bowl_on_the_plate |
| 10 | KITCHEN_SCENE3_turn_on_the_stove |
| 10 | KITCHEN_SCENE4_close_the_bottom_drawer_of_the_cabinet |
| 10 | KITCHEN_SCENE5_close_the_top_drawer_of_the_cabinet |
| 10 | KITCHEN_SCENE5_put_the_black_bowl_in_the_top_drawer_of_the_cabinet |
| 10 | LIVING_ROOM_SCENE3_pick_up_the_alphabet_soup_and_put_it_in_the_tray |
| 10 | LIVING_ROOM_SCENE3_pick_up_the_butter_and_put_it_in_the_tray |
| 10 | LIVING_ROOM_SCENE4_pick_up_the_salad_dressing_and_put_it_in_the_tray |
| 10 | LIVING_ROOM_SCENE6_put_the_chocolate_pudding_to_the_right_of_the_plate |
| 9 | KITCHEN_SCENE10_close_the_top_drawer_of_the_cabinet |
| 9 | KITCHEN_SCENE1_open_the_top_drawer_of_the_cabinet |
| 9 | LIVING_ROOM_SCENE3_pick_up_the_tomato_sauce_and_put_it_in_the_tray |
| 9 | LIVING_ROOM_SCENE5_put_the_white_mug_on_the_left_plate |
| 9 | LIVING_ROOM_SCENE5_put_the_yellow_and_white_mug_on_the_right_plate |
| 8 | KITCHEN_SCENE2_open_the_top_drawer_of_the_cabinet |
| 8 | KITCHEN_SCENE2_put_the_black_bowl_at_the_back_on_the_plate |
| 8 | LIVING_ROOM_SCENE2_pick_up_the_tomato_sauce_and_put_it_in_the_basket |
| 8 | STUDY_SCENE4_pick_up_the_book_on_the_right_and_place_it_on_the_cabinet_shelf |
| 7 | KITCHEN_SCENE2_stack_the_middle_black_bowl_on_the_back_black_bowl |
| 7 | KITCHEN_SCENE9_turn_on_the_stove |
| 7 | STUDY_SCENE2_pick_up_the_book_and_place_it_in_the_left_compartment_of_the_caddy |
| 7 | STUDY_SCENE4_pick_up_the_book_on_the_right_and_place_it_under_the_cabinet_shelf |
| 6 | LIVING_ROOM_SCENE2_pick_up_the_milk_and_put_it_in_the_basket |
| 6 | STUDY_SCENE3_pick_up_the_red_mug_and_place_it_to_the_right_of_the_caddy |
| 6 | STUDY_SCENE3_pick_up_the_white_mug_and_place_it_to_the_right_of_the_caddy |

## 观察

- 简单/重复模式任务（开/关抽屉、给炉灶开火、单物体放进 tray/plate）普遍 9–10/10。
- 较差的任务集中在 **STUDY 场景**（把书/杯子放到指定位置，6–8/10）和
  **LIVING_ROOM 多物体/特定容器**（牛奶/番茄酱放篮子，6–8/10）：
  这些任务需要更精细的相对位置/多步骤操作，5 条示范 + 3 epoch 不够。
- 25 个任务仅是 `libero_90` 的一个子集（按 hf 文件大小选的最小 25 个），
  任务类型差异大；不能直接当作 90 任务整体的 85%。

## 后续

- 3 个随机种子（`SEEDS="8 16 32"` 重跑 `run_ablation.sh` / `run_25tasks.sh`）以给出置信区间。
- k=1/3/5/10 扫描，观察「每个新任务需要几条示范」。
- §3 的迁移/倒置/新物体实验（`DESIGN.md`）。
