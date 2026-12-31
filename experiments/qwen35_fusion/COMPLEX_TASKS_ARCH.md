# 复杂任务上的架构泛化实验：token cross-attention、多视角/时序、flow-matching + V/Q

日期：2026-12-31。基线提交：`086873d`（本报告与 `arch/` 代码在后续提交中）。

> 后续工作：按“冻结视觉主干 → 主要迁移的 Visual Adapter → 稳定增益的 Action MLP”
> 职责划分实现的 adapter-centric 架构见 [ADAPTER_CENTRIC_ARCH.md](ADAPTER_CENTRIC_ARCH.md)；
> 3-shot 10-trial 复验中 `lowrank_low` / `stable_residual` 均为 40/50，旧强配方 36/50
> （差异在 50 episodes 下不显著；seed 9 的 5-trial 方向一致但 C3 有种子波动）。

本报告对应 [ARCHITECTURE_REVIEW.md](ARCHITECTURE_REVIEW.md) 的三条路线（P0-A/P0-B、
P1-A、P1-B），在**复杂未见 LIBERO-90 任务**上做零样本和 3 条示范适配的闭环对照。
目标不是证明这些想法“应该有效”，而是给出当前数据规模（40 个训练任务 × 3 条示范）
下它们**实际**带来的泛化变化。

## 结论先行

1. **零样本：所有方法在 5 个复杂未见任务上都是 0。** 40 任务动作原生 MLP 基线
   0/25；token cross-attention 0/10；多视角融合 0/10；3 帧时序 0/10；
   flow-matching K=1 0/10、K=8 + Q 重排 0/10。40 任务 × 3 条示范的规模下，
   三条架构改动都没有解锁跨场景零样本。
2. **3 条示范适配后，测出的差异更有信息量（每任务 5 trials，共 25）**：

   | 方法 | C1 bowl→drawer | C2 moka→stove | C3 red mug right of caddy | C4 milk→basket | C5 stove+frying pan | 合计 | 成功率 |
   |---|---:|---:|---:|---:|---:|---:|---:|
   | 腕部 MLP 基线（interface_adapter_action, 10 ep） | 5 | 5 | 4 | 2 | 2 | **18/25** | **72%** |
   | Token cross-attention（TCA） | 5 | 5 | 3 | 1 | 3 | 17/25 | 68% |
   | **多视角（wrist + agentview）** | 5 | 5 | 2 | 2 | 5 | **19/25** | **76%** |
   | 时序（3 帧 wrist 历史） | 5 | 4 | 4 | 1 | 1 | 15/25 | 60% |
   | Flow-matching（K=1） | 4 | 4 | 3 | 0 | 1 | 12/25 | 48% |
   | Flow-matching（K=8 + Q 重排） | 5 | 2 | 2 | 0 | 2 | 11/25 | 44% |

   - **多视角**整体略高于基线（+1 个 episode），最明显的是 3 步 / OOV 的 C5
     （5/5 vs 基线 2/5），但在相对位置任务 C3 上丢了 2 个 episode。
   - **TCA 与基线持平**（-1 episode；C5 +1，C3/C4 各 -1）。
   - **短时序明显变差**（-3；C2/C4/C5 各 -1）。
   - **flow-matching + V/Q 明显低于确定性动作头**（-6 / -7）；K=8 + Q 重排
     （11/25）还略低于 K=1（12/25），价值头没有稳定带来候选选择收益。
3. **在“少量示范获得高成功率”的目标上，现有强基线仍是复杂任务上最稳的**；
   多视角只显示出任务特定的潜在收益（长程多步/OOV），需要更多任务和种子确认。
   没有一条架构路线在 40 任务规模下解决了真正的零样本跨场景泛化。

## 1. 复杂任务基准

从 LIBERO-90 中选取 5 个**未出现在 40 个训练任务里**、且比上一轮 5 个任务更复杂的
任务（多步、相对位置、OOV 物体/场景）：

| 简称 | LIBERO-90 任务 | 步数 | 特点 |
|---|---|---:|---|
| C1 | `KITCHEN_SCENE5_put_the_black_bowl_in_the_top_drawer_of_the_cabinet` | 2 | pick + place into top drawer |
| C2 | `KITCHEN_SCENE8_put_the_right_moka_pot_on_the_stove` | 2 | 相对物体 `right moka pot`，放到炉灶 |
| C3 | `STUDY_SCENE3_pick_up_the_red_mug_and_place_it_to_the_right_of_the_caddy` | 2 | 相对位置 `right_of`，`red mug` |
| C4 | `LIVING_ROOM_SCENE2_pick_up_the_milk_and_put_it_in_the_basket` | 2 | 未见场景组合，milk → basket |
| C5 | `KITCHEN_SCENE9_turn_on_the_stove_and_put_the_frying_pan_on_it` | 3 | 开炉灶 + 拿 frying pan + 放置，长程 |

与 40 任务条件词表相比，这 5 个任务含 4 个 OOV 词：`red`、`frying`、`pan`、`tray`；
`right moka pot` 也不在旧的对象短语表里。标签使用
`runs/libero90_qwen_labels_v2.json`（5 个任务的字段均正确；C1 的 `pick/place`、
C5 的 `turn_on/pick/place` 顺序正确）。

**第 6 个候选任务被排除**：`LIVING_ROOM_SCENE4_stack_the_left_bowl_on_the_right_bowl_and_place_them_in_the_tray`
（4 步叠碗）。该任务的 LIBERO-90 资产 XML 在本机 checkout 中损坏：渲染/重置时报
`No "geom" with name new_salad_dressing_1_g0 exists`。因此不纳入评测，保留在
`arch/tasks.py` 的 `EXCLUDED_COMPLEX_TASKS` 中。

数据：每个任务 5 条示范，共 25 条、4,008 帧；渲染为 224×224 腕部相机 JPEG-HDF5。
多视角/时序实验另从原始 HDF5 构造了：40 训练任务 ×3 条示范（120 episodes）和
5 个复杂任务 ×5 条示范（25 episodes）的多视角数据（agentview 128→224，180° 旋转；
附带 rewards/dones），见 `arch/build_multiview_data.py`、`arch/data.py`。

## 2. 三条架构路线实现了什么

### 2.1 Token-level cross-attention（P0-A/P0-B）

实现：`arch/token_policy.py`。

- 条件 token：把每个步骤的 skill/source/target/relation/direction/gripper 用
  **Qwen3.5-2B 的 tokenizer** 切成子词，取冻结的 Qwen input embedding（2048-d），
  经可训练投影到 384-d，并加上字段类型 embedding 和步序号 embedding。
  离线资产从 40 训练标签 + 90 LIBERO-90 v2 标签构建：71 个字段文本、99 个 Qwen
  token 行、最长 26 token（`arch/build_token_assets.py`）。
- 视觉 token：复用原 adapter 的 49 个视觉输入 token（`ResNet18AdapterEncoder.encode_tokens`，
  不改变任何原权重）。
- cross-attention：4 个可学习 query 对 `[49 visual tokens; N semantic tokens]`
  做 2 层 Transformer decoder cross-attention（8 heads，FFN 4×），mean-pool 后输出
  384-d task embedding，送入原 `task_projection` + 动作头（输入维仍为 775）。
- 可训练参数：conditioner 5.68M + 原 adapter/动作头/future/task_projection 11.98M
  = **17.66M**；backbone 冻结；40 任务 5 epochs、batch 64、1605 步，
  loss 0.085 → 0.060（`checkpoints/arch_complex/tca40/fusion_tca.pt`）。

### 2.2 多视角与短时序（P1-A）

实现：`arch/multiview_policy.py`。

- **多视角**：wrist 特征由冻结的原 `online_encoder` 给出；agentview 分支是原视觉
  编码器的克隆（backbone 冻结，adapter 可训练，5.52M），配一个 0.89M 的
  `CrossViewFusion`：`wrist + sigmoid(gate([LN(w), LN(a)])) * proj(GELU(LN(a)))`，
  residual 输出零初始化，因此初始时**精确退化为 wrist-only 策略**。
  可训练新参数 **6.41M**；基座动作头、条件接口、task_projection 全部冻结。
  40 任务 5 epochs、batch 64；loss 0.059 → 0.057
  （`checkpoints/arch_complex/multiview40/fusion_mv.pt`）。
- **短时序**：`TemporalFusion`（0.675M）对最近 3 帧 wrist 特征做 GRU + gated
  residual（当前帧为最后一帧，residual 零初始化，初始时精确退化为当前帧策略）。
  40 任务 5 epochs；loss 0.059 → 0.057
  （`checkpoints/arch_complex/temporal40/fusion_temporal.pt`）。
- 评测时多视角相机为 `('robot0_eye_in_hand', 'agentview')`，时序 `history_len=3`；
  统一 eval 循环见 `arch/eval_arch.py`。

### 2.3 Flow-matching + V/Q 价值专家（P1-B）

实现：`arch/flow_value.py`。

- **FlowActionHead**（3.30M）：输入为与确定性动作头完全相同的 775-d context
  `[features(384) | task_projection(condition_emb)(384) | normalized_state(7)]`，
  加噪动作块 16×7 和平滑时间嵌入（128-d），输出速度场（3×1024 MLP）。
  训练用 rectified flow：`x_t=(1-t)x0+t·eps`，预测 `eps-x0`，mask 只计有效动作；
  推理用 8 步 Euler 从 t=1 积分到 t=0。
- **ValueExpert**（1.39M）：独立 V 头和 Q 头，输入 context（Q 额外拼接动作块），
  回归从原始 HDF5 的 rewards/dones 计算的目标；使用 `return_to_go`（γ=0.99）。
- 40 任务 20 epochs、batch 128、3200 步；flow loss 1.65 → 0.23（最终 batch 0.20），V/Q MSE ≈ 3e-4
  （`checkpoints/arch_complex/flow40/fusion_flow.pt`）。
- 推理：K=1 直接输出一个流采样动作块；K=8 时生成 8 个候选，用 Q 头打分取最高。

### 2.4 与已有基线的关系

- **零样本基线**：`zeroshot_an_mlp`（40 任务 ×3 条示范、5 epochs、
  `interface_heads` 训练得到的腕部 MLP 融合 checkpoint），直接复用
  [ZERO_SHOT_PI1.md](ZERO_SHOT_PI1.md) 的模型。
- **3-shot 基线**：同一批复杂任务上使用上一轮最佳少样本配方
  `interface_adapter_action`（10 epochs、batch 8、lr 2e-5、`interface_lr=1e-4`、
  seed 8）。每个架构的 3-shot 变体也从其 40 任务 checkpoint 出发，按对应模块
  （TCA/多视角/时序/flow+VQ）与 matched 的 interface/adapter/动作头训练 10 epochs。
  注意：基线与新架构的初始化来源不同（基座 epoch45 + 蒸馏接口 vs 40 任务动作原生
  checkpoint），所以这是“两条完整配方”的对照，不是完全对称的单因素实验。

## 3. 评测协议

- 闭环 LIBERO-90，OSMesa 渲染，224×224，`execution_horizon=9`，`max_steps=500`，
  warmup 10 步，seed 8，与之前一致；同一组初始状态（episode 0..T-1）。
- 零样本：基线 5 trials/task（25 episodes），新架构 2 trials/task（10 episodes，
  因为全部失败、延长只会增加耗时）。
- 3-shot：每任务 5 trials（共 25 episodes），6 个方法均一致。
- 5 个任务、单训练 seed、50 episodes 以内，Wilson 区间仍很宽；表内 1–3 个
  episode 的差异不能当作统计显著，只作方向性证据。

## 4. 结果

### 4.1 零样本（复杂任务）

| 方法 | C1 | C2 | C3 | C4 | C5 | 合计 |
|---|---:|---:|---:|---:|---:|---:|
| 腕部动作原生 MLP（40 任务） | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 | 0/25 |
| Token cross-attention | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/10 |
| 多视角融合 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/10 |
| 3 帧时序融合 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/10 |
| Flow-matching K=1 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/10 |
| Flow-matching K=8 + Q 重排 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/10 |

（此前在旧 5 任务上，基座+蒸馏接口的零样本为 1/10；复杂任务的难度更高，本轮 5 个
方法全部为 0。C1/C2 在 3-shot 下都容易到 5/5，说明零样本失败不是“任务不可执行”，
而是基座跨场景迁移不足。）

### 4.2 3 条示范适配

见“结论先行”表。逐任务观察：

- **C1（bowl→top drawer）**：所有方法基本都能学会（flow K=1 4/5，其余 5/5 或接近）。
- **C2（right moka pot→stove）**：基线/TCA/多视角 5/5；时序 4/5；flow K=1 4/5，
  K=8+Q 只有 2/5。
- **C3（red mug right of caddy）**：基线 4/5、时序 4/5；TCA 3/5、flow 3/2；
  多视角只有 2/5。多视角在相对位置任务上没有优势。
- **C4（milk→basket）**：全场最难：基线/多视角 2/5，其余 ≤1/5，flow 0/5。
  这条任务需要识别新场景里的 milk 与 basket；现有表征仍不足。
- **C5（turn on stove + frying pan，3 步）**：多视角 5/5（比基线 +3），
  TCA 3/5（+1），flow K8+Q 2/5、K1 1/5，时序 1/5。多视角的全局视野对长程/OOV
  组合最有用，但样本只有 25 个 episode，需更多任务确认。

### 4.3 Flow matching 与 V/Q 选择

- 确定性动作头（基线 18/25）明显强于 flow 头（K=1 12/25）。可能原因：
  flow 头从零在 40 任务 ×3 条示范上训练，虽 20 epochs 把 flow MSE 降到 0.20，
  但远不足以替代原仓库在完整 LIBERO-40 训练集上训练的动作头；同时 3-shot 适配
  只训练 10 epochs，数据量（每任务 3 条）对生成式专家偏少。
- K=8 + Q 重排（11/25）没有超过 K=1（12/25）：C1 +1、C2 -2、C3 -1、C5 +1、C4 0。
  V/Q 目标（γ=0.99 的 return-to-go）数值尺度很小（V/Q MSE≈3e-4），且 Q 只在
  示范动作块上训练；对生成出的分布外候选做排序并不可靠。需要更好的价值目标
  （进度/成功率/优势、分位数回归）和更多动作数据/更大预训练。

## 5. 怎么理解“对复杂任务泛化帮助最大”？

- **零样本层面：没有赢家。** 三条架构在当前规模下都没有把复杂任务的零样本成功率
  从 0 拉起来；瓶颈仍是大规模动作原生预训练和视觉主干的跨场景泛化，而不是条件
  通路或动作头的结构。
- **3-shot 层面**：视觉上下文（多视角）对 **长程多步 + OOV 物体**（C5）有可见帮助，
  整体 19/25 vs 18/25，但会牺牲相对位置任务（C3）；TCA 与基线相当；短时序和
  flow+VQ 在当前数据和训练配方下没有收益。
- 因此推荐：**若要在复杂任务上用 3 条示范取得较高成功率，仍以
  `interface_adapter_action` 10 epochs / `interface_lr=1e-4` 的腕部强基线为首选
  （18/25）**；若任务以多步、OOV 物体为主，可尝试多视角融合（19/25，C5 5/5），
  但需要在更多任务/种子上验证。flow-matching + V/Q 与短时序目前不建议作为
  少样本方案。

## 6. 复现

代码：`experiments/qwen35_fusion/arch/`；原始日志/结果：`runs/arch_complex/`
（git 忽略）；checkpoint：`checkpoints/arch_complex/`（git 忽略）。

```bash
# 0) 复杂任务（5 个）raw 下载与腕部渲染（已做）
#    raw:        datasets/roll-jepa/libero_dataset_original/libero_90_complex
#    rendered:   datasets/roll-jepa/libero90_complex_5tasks/libero_90_hdf5_224
#    40 训练任务渲染: datasets/roll-jepa/libero_40_hdf5_224

# 1) 多视角/奖励数据（agentview + rewards + dones）
for suite in libero_goal libero_spatial libero_object libero_10; do
  .venv/bin/python experiments/qwen35_fusion/arch/build_multiview_data.py \
    --rendered-dir datasets/roll-jepa/libero_40_hdf5_224/${suite}_hdf5_224 \
    --out-dir datasets/roll-jepa/libero_40_multiview_224/${suite}_hdf5_224 --workers 4 --skip-existing
done
.venv/bin/python experiments/qwen35_fusion/arch/build_multiview_data.py \
  --rendered-dir datasets/roll-jepa/libero90_complex_5tasks/libero_90_hdf5_224 \
  --out-dir datasets/roll-jepa/libero90_complex_5tasks_multiview_224/libero_90_complex_hdf5_224 --workers 4

# 2) 复杂任务的 k-shot 视图
.venv/bin/python experiments/qwen35_fusion/arch/build_complex_views.py \
  --source-root datasets/roll-jepa/libero90_complex_5tasks/libero_90_hdf5_224 \
  --out-root experiments/qwen35_fusion/runs/arch_complex/views --ks 1 3 5
.venv/bin/python experiments/qwen35_fusion/arch/build_complex_views.py \
  --source-root datasets/roll-jepa/libero90_complex_5tasks_multiview_224/libero_90_complex_hdf5_224 \
  --out-root experiments/qwen35_fusion/runs/arch_complex/mv_views \
  --suite-name libero_90_complex_single --camera-names robot0_eye_in_hand agentview --ks 1 3 5

# 3) Qwen token 资产（需要 Qwen3.5-2B）
.venv/bin/python experiments/qwen35_fusion/arch/build_token_assets.py

# 4) 40 任务训练
.venv/bin/python experiments/qwen35_fusion/arch/train_tca.py \
  --base-config experiments/qwen35_fusion/runs/zeroshot_an/libero40_3demos.yaml \
  --base-checkpoint checkpoints/llm_qwen35_fusion/roll_jepa_epoch_45.pt \
  --labels experiments/qwen35_fusion/runs/condition_labels.json \
  --output checkpoints/arch_complex/tca40/fusion_tca.pt --epochs 5 --batch-size 64
.venv/bin/python experiments/qwen35_fusion/arch/train_multiview.py --mode multiview \
  --data-config experiments/qwen35_fusion/runs/zeroshot_an/libero40_3demos.yaml \
  --data-root datasets/roll-jepa/libero_40_multiview_224 \
  --labels experiments/qwen35_fusion/runs/condition_labels.json \
  --output checkpoints/arch_complex/multiview40/fusion_mv.pt --epochs 5 --batch-size 64 --lr 1e-4
.venv/bin/python experiments/qwen35_fusion/arch/train_multiview.py --mode temporal --history-len 3 \
  --data-config experiments/qwen35_fusion/runs/zeroshot_an/libero40_3demos.yaml \
  --data-root datasets/roll-jepa/libero_40_multiview_224 \
  --labels experiments/qwen35_fusion/runs/condition_labels.json \
  --output checkpoints/arch_complex/temporal40/fusion_temporal.pt --epochs 5 --batch-size 64 --lr 1e-4
.venv/bin/python experiments/qwen35_fusion/arch/train_flow.py \
  --data-config experiments/qwen35_fusion/runs/zeroshot_an/libero40_3demos.yaml \
  --data-root datasets/roll-jepa/libero_40_multiview_224 \
  --labels experiments/qwen35_fusion/runs/condition_labels.json \
  --output checkpoints/arch_complex/flow40/fusion_flow.pt --epochs 20 --batch-size 128 --gamma 0.99

# 5) 零样本 / 3-shot 评测
.venv/bin/python experiments/qwen35_fusion/arch/run_arch_eval.py \
  --checkpoint checkpoints/arch_complex/tca40/fusion_tca.pt --name tca40_zs --trials 2
.venv/bin/python experiments/qwen35_fusion/arch/run_baseline_fewshot.py --ks 3 --recipe strong --trials 5
.venv/bin/python experiments/qwen35_fusion/arch/run_arch_fewshot.py --arch tca multiview temporal flowvq \
  --k 3 --epochs 10 --trials 5

# 6) 汇总
.venv/bin/python experiments/qwen35_fusion/arch/summarize_arch_results.py
```

机器可读汇总：`results/arch_complex_summary.json`。测试：提交 `fa46e00` 当时为现有
49 个单元测试 + 新增 57 个 arch 测试，共 **106 passed**；后续 adapter-centric
工作追加 14 个测试，当前全集为 **120 passed**。

## 7. 局限与未尝试

1. **规模**：只有 5 个复杂任务、1 个训练 seed、3-shot 25 episodes、零样本 10
   episodes；置信区间很宽，1–3 个 episode 的差异只能作为方向性证据。C6 因资产
   损坏未纳入。
2. **数据量**：三条架构都在 40 任务 ×3 条示范上训练。原仓库基座动作头在完整
   LIBERO-40 训练集上训练，而 flow 头只看到 20,596 帧；多视角 agentview 训练图
   来自原始 128×128 上采样（224），与评测时仿真渲染的 224×224 agentview 有域差；
   没有重新用仿真渲染 40 任务 ×3 示范的双视角数据。
3. **训练起点不完全对称**：3-shot 基线从 epoch45 + 蒸馏接口出发，新架构从各自
   40 任务 checkpoint 出发并额外训练新模块；两者都 10 epochs，但不是严格的单因素
   对照。
4. **TCA**：为覆盖本基准，token assets 用 40 训练标签 + 90 LIBERO-90 v2 标签构建，
   因此 5 个复杂任务走的是完整短语 lookup；对任意新措辞的逐词/子词回退仍然有限
   （很多词会落到 `<unk>`）。cross-attention 只在动作损失下训练，没有用未来的
   视觉/视频 token 目标或大规模多任务数据。
5. **时序/多视角**：只测了 3 帧 wrist、GRU 融合与单视角历史；没有测更长历史、
   多视角时序联合（`MultiViewTemporalPolicy` 已实现但未训练/评测）、条件化
   （FiLM/cross-attn）视觉融合、或解冻 backbone。
6. **flow/VQ**：没有调价值目标/校准、没有用优势/分位数/进度等多种价值信号，也没有
   在更多示范上训练 flow 专家；Q 头的重排结果只说明当前实现没有带来收益，不能
   否定 π1 规模下的 flow + 价值专家。
7. **未测**：k=1 / k=5 的复杂任务新架构对照、多 seed、更多任务族（如 STUDY 的
   书/杯子系列）；以及 π1 式的联合预训练（P2）。
