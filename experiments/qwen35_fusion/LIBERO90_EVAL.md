# LIBERO-90 独立数据集评测：语义理解与动作泛化

测试日期：2026-12-30。评测对象是冻结 Qwen3.5-2B 的**结构化理解**与
`StructuredConditionEncoder` + Roll-JEPA 的**动作泛化**。LIBERO-90 的 90 个任务
均不在原 40 任务训练集中。

结构化汇总见 [results/libero90_eval_summary.json](results/libero90_eval_summary.json)；
逐条标签、逐 episode 记录和原始日志在 git 忽略的 `runs/` 中。

## 结论

| 测试 | 结果 | 说明 |
| --- | ---: | --- |
| Qwen 标签可解析率 | **90/90** | 只表示 JSON/schema 合法，不等于语义正确 |
| 16 条人工检查：粗语义 | **13/16（81.3%）** | 技能序列 + 主要对象/目标/关系 |
| 16 条人工检查：严格 | **11/16（68.8%）** | 另要求保留位置/隔间限定、无多余步骤 |
| 零样本融合策略闭环 | **1/10（10%）** | 5 任务 × 2 trials，无任何示范适配 |
| 每任务 5 条示范适配后闭环 | **44/50（88%）** | 5 任务 × 10 trials；Wilson 95% CI 76.2–94.4% |

> 后续更新（2026-12-30）：新增“关闭类指令不得凭空输出 open”的规则后，语义检查提升为
> **粗语义 14/16、严格 12/16**；表中 44/50 的 5-demo 适配结果仍是在旧标签下得到的。
> π1 启发的动作原生训练与零样本复测见 [ZERO_SHOT_PI1.md](ZERO_SHOT_PI1.md)；
> 修正标签后零样本融合仍为 1/10。

**理解能力**：对常见的 pick/place、炉灶开关、不同抽屉与颜色/左右限定，Qwen 多数能
正确结构化；但在关闭类任务上会把 `close` 误解为 `open`+`close`、`turn_off` 或把
多步顺序/对象对调，复杂限定会丢失。因此不能把“90/90 合法”当作语义理解通过。

**动作泛化**：不做适配的零样本动作基本不可用（1/10；不是严格的 0，但 10 个 episode
不足以证明有效泛化）。每任务仅给 5 条示范、微调 `interface_heads` 后达到 44/50，
说明**动作头可以在少量示范下快速适配新的结构化条件**；这不是零样本泛化。
此外，KS10/KS5 的 Qwen 标签带有多余的 `open` 步骤，适配后仍为 10/10，说明动作
成功并不等于语义标签正确。

## 1. 数据与环境

### 1.1 未见任务与示范

从 LIBERO-90 中选取与仓库已有 unseen-fewshot 结果相同的 5 个任务，便于参照：

| 短名 | LIBERO-90 任务 | 语义类型 | 渲染示范 / 帧 |
| --- | --- | --- | ---: |
| KS10 | `KITCHEN_SCENE10_close_the_top_drawer_of_the_cabinet` | close 抽屉 | 5 / 364 |
| KS2 | `KITCHEN_SCENE2_open_the_top_drawer_of_the_cabinet` | open 抽屉 | 5 / 349 |
| KS3 | `KITCHEN_SCENE3_turn_on_the_stove` | turn_on | 5 / 459 |
| KS5 | `KITCHEN_SCENE5_close_the_top_drawer_of_the_cabinet` | close 抽屉 | 5 / 375 |
| LR6 | `LIVING_ROOM_SCENE6_put_the_chocolate_pudding_to_the_right_of_the_plate` | pick + 相对位置 place | 5 / 406 |

- 仿真框架：[LIBERO-master.zip 与 render support](https://modelscope.cn/models/yangfan97/roll_jepa_libero/files)。
- 原始示范：[yifengzhu-hf/LIBERO-datasets](https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets)
  的 `libero_90`，经 `hf-mirror.com` 下载了上述 5 个任务的 50 条原始轨迹（约 2.05 GB），
  每个取前 5 条并按原数据预处理渲染成 224×224 JPEG-HDF5（25 条，1,953 帧；
  25/25 的末状态满足任务条件）。
- 仿真环境：独立 `.venv-libero`，Python 3.10.22、PyTorch 2.6.0+cu124、
  torchvision 0.21.0+cu124、robosuite 1.4.1、Gym 0.26.2、MuJoCo 3.3.7、
  NumPy 1.26.4。
- WSL 的 `/dev/dri` 设备没有给当前用户权限，EGL 初始化失败，因此本报告的渲染和
  闭环评测都用 **OSMesa 软件渲染**（`MUJOCO_GL=osmesa`、`PYOPENGL_PLATFORM=osmesa`）。
  在该环境下 LIBERO-90 的 `OffScreenRenderEnv` 创建、`set_init_state`、step 均正常。
- PyTorch 2.6 默认 `weights_only=True`，本地 LIBERO 的 `get_task_init_states` 读取
  init states 时不兼容；评测前把该调用补成 `weights_only=False`（仅改本地
  `LIBERO-master`，不在 Roll-JEPA 仓库中）。

### 1.2 语义标签

- Qwen：`Qwen/Qwen3.5-2B`，本地路径 `/home/weiqi/models/Qwen3.5-2B`，BF16，
  使用 `.venv`（PyTorch 2.15.0+cu132、Transformers 5.24.0）。
- 对 LIBERO-90 全部 90 条任务语言生成条件，90/90 可解析，平均延迟 **2073.6 ms/条**。
- 90 条标签共出现 43 个不同的 `source/target` 短语；40 任务蒸馏接口的对象词表有
  41 项，其中 **16 个 LIBERO-90 短语未见**，**32/90** 个未见任务至少含一个未见短语。
  本次 5 个动作测试任务的短语都在旧词表内；对含新短语的任务，接口支持按 token
  扩展对象词表（新行初始化为旧 `<unk>` 行）后再微调。
- 标签生成使用与 40 任务相同的固定提示词、严格解析和规则对齐，不针对 LIBERO-90
  调参。全部原始标签与 Qwen 原始输出在 `runs/libero90_qwen_labels.json`。

## 2. 语义理解检查

`eval_libero90_understanding.py` 对 16 个代表性任务按人工检查表
`libero90_understanding_checklist.json` 打分：

- **粗语义**：技能序列完全一致；每步必须出现主要对象/目标关键词；关系字段一致。
- **严格语义**：粗语义通过，并保留 `front`、`right`、`back compartment` 等限定。

### 2.1 结果

- 粗语义：**13/16**；严格语义：**11/16**；检查表文件与逐条失败原因在
  `runs/libero90_understanding_results.json`。
- 通过的典型任务：
  - `open top drawer of the cabinet`、`turn on/off the stove`；
  - `put the frying pan on the stove`、`put the wine bottle on the wine rack`、
    `put the frying pan under the cabinet shelf`（`below`）；
    `put the chocolate pudding to the right of the plate`（`right_of`）；
  - 带 `right` 限定的 `put the right moka pot on the stove`；
    `put the chocolate pudding in the top drawer ... and close it` 三步计划。
- 失败或无严格通过：

| 任务 | Qwen 输出问题 | 判定 |
| --- | --- | --- |
| `close the top drawer of the cabinet` | 输出 `open` + `close`，凭空多一个 `open` | 粗/严失败 |
| `close bottom drawer ... and open top drawer` | 输出 `open(bottom)` + `close(top)`，顺序与对象都反了 | 粗/严失败 |
| `close the microwave` | 输出 `turn_off(microwave)` | 粗/严失败 |
| `put the butter at the front in the top drawer ... and close it` | 主结构正确，但丢了 `front` | 粗过/严失败 |
| `... place it in the back compartment of the caddy` | 输出 `target=caddy, relation=in`，丢了 `back compartment` | 粗过/严失败 |

未纳入 16 条检查的 90 条标签中也有明显问题，例如
`stack the middle black bowl on the back black bowl` 被扩成两轮 `pick/place` 且对象
限定混乱，`close top drawer` 在多个场景重复出现“多一个 open”。这些错误在
`runs/libero90_qwen_labels.json` 中可直接复核。

## 3. 动作泛化闭环测试

评测脚本：`eval_libero90_fusion.py`。动作协议与仓库 `eval_roll_jepa.py` 一致：
224×224 wrist RGB、7 维末端位姿、动作块 16×7、每次执行前 9 步再规划、先前 10 步
dummy action、最大 500 步；条件在每个 episode 内固定。

### 3.1 零样本（不训练）

使用原 epoch-45 checkpoint + 40 任务蒸馏接口（`fusion_interface.pt`）+ 90 条
LIBERO-90 标签，直接预测条件嵌入。5 个任务各 2 trials，最大 300 步，seed 8。

| 任务 | 成功 |
| --- | ---: |
| KS10 close top drawer | 0/2 |
| KS2 open top drawer | 0/2 |
| KS3 turn on stove | 0/2 |
| KS5 close top drawer | 1/2 |
| LR6 pudding right of plate | 0/2 |
| **合计** | **1/10（10%）** |

该结果与仓库 README 中已有的 40 任务 checkpoint 零样本 unseen-task 结果（0/13）
方向一致，且支持之前的判断：**当前条件接口基本没有零样本控制泛化能力**。
本测试只有 10 个 episode、2 个初始状态/任务，Wilson 95% 区间约 1.8%–40.4%；
不能据此声称零样本性能优于已有基线。

### 3.2 每任务 5 条示范适配

对每个任务单独微调：

- 初始权重：原 epoch-45 checkpoint + 40 任务蒸馏接口；
- 可训练参数：`interface_heads`（条件接口、视觉 adapter、action MLP、
  future-feature 分支、`task_projection`；ResNet-18 backbone 冻结），
  共 12,179,614 个参数；
- 数据：每任务前 5 条渲染示范（364–459 帧）；3 epochs、batch 8、
  lr `2e-5` 余弦退火至 `8e-6`、seed 8；
- 闭环：每任务 10 trials、最大 500 步、seed 8、执行 horizon 9，使用同一 LIBERO-90
  初始状态索引 0–9。

| 任务 | Qwen 条件（摘要） | 适配后成功 | 成功 episode 平均步数 | 失败 episode |
| --- | --- | ---: | ---: | --- |
| KS10 close top drawer | `open`+`close` | **10/10** | 52.9 | — |
| KS2 open top drawer | `open` | **6/10** | 67.8 | #4,7,8,9 |
| KS3 turn on stove | `turn_on` | **10/10** | 79.5 | — |
| KS5 close top drawer | `open`+`close` | **10/10** | 59.3 | — |
| LR6 pudding right of plate | pick+place `right_of` | **8/10** | 102.0 | #2,5 |
| **合计** | | **44/50（88%）** | 71.4 | 6 个失败 |

作为参照，仓库 `experiments/unseen_fewshot/README.md` 记录了同一组 5 个任务在
“新增 task-embedding 行 + heads 微调”下 **47/50（94%）**。两者不是严格受控对比
（该结果使用 EGL、训练日程和 task embedding 行更新方式不同），但同处约 90% 区间，
说明本条件接口在**有 5 条示范适配**时能接近原少样本适配方案；KS2 open drawer 与
LR6 相对位置放置仍有明显提升空间。单 seed、每任务 10 trials 不足以比较 1–2 个
episode 的差异。

### 3.3 动作成功与语义理解的关系

KS10 与 KS5 的 Qwen 标签都包含多余的 `open` 步骤，严格语义检查失败，但适配后
闭环都是 10/10。原因并非标签被修正，而是动作监督微调可以学会把“这个特定条件
向量”映射到任务所需动作；条件只充当任务专用键时，标签语义不完全正确并不会阻止
拟合。因此：

- **闭环成功率**支持“少样本动作适配可行”；
- 它**不支持**“Qwen 理解了未见任务”或“条件接口具备零样本语义泛化”；
- 两者必须分开报告，不能用一个 88% 的数字替代语义检查。

## 4. 复现要点

以下路径和命令用于本 WSL 环境，任务/数据在 `runs/` 与 `checkpoints/` 下（均被
git 忽略，不进入提交）。完整环境变量：

```bash
cd /home/weiqi/Roll-JEPA
export LIBERO_HOME=/home/weiqi/datasets/roll-jepa/LIBERO-master
export LIBERO_CONFIG_PATH=/home/weiqi/datasets/roll-jepa/libero_dataset_hdf5_224/libero_config
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="/home/weiqi/Roll-JEPA:$LIBERO_HOME:/home/weiqi/datasets/roll-jepa/libero_dataset_hdf5_224"
```

语义检查（`.venv`）：

```bash
.venv/bin/python experiments/qwen35_fusion/eval_libero90_understanding.py \
  --labels experiments/qwen35_fusion/runs/libero90_qwen_labels.json
```

零样本融合评测（`.venv-libero`）：

```bash
.venv-libero/bin/python experiments/qwen35_fusion/eval_libero90_fusion.py \
  --checkpoint checkpoints/llm_qwen35_fusion/roll_jepa_epoch_45.pt \
  --interface checkpoints/llm_qwen35_fusion/fusion_interface.pt \
  --labels experiments/qwen35_fusion/runs/libero90_qwen_labels.json \
  --task_names KITCHEN_SCENE10_close_the_top_drawer_of_the_cabinet \
    KITCHEN_SCENE2_open_the_top_drawer_of_the_cabinet \
    KITCHEN_SCENE3_turn_on_the_stove \
    KITCHEN_SCENE5_close_the_top_drawer_of_the_cabinet \
    LIVING_ROOM_SCENE6_put_the_chocolate_pudding_to_the_right_of_the_plate \
  --num_trials 2 --max_steps 300 --seed 8 \
  --output_dir experiments/qwen35_fusion/runs/libero90_zero_shot_5tasks
```

少样本适配时，每个任务一个单任务 YAML（由 `roll_jepa_epoch45.yaml` 派生，
`task_suites` 只有一个包含该任务渲染数据的 suite），再运行：

```bash
.venv/bin/python experiments/qwen35_fusion/train_qwen_fusion.py \
  --mode finetune \
  --base_config experiments/qwen35_fusion/runs/libero90_adapt_views/ks5_close/config.yaml \
  --base_checkpoint checkpoints/llm_qwen35_fusion/roll_jepa_epoch_45.pt \
  --labels experiments/qwen35_fusion/runs/libero90_qwen_labels.json \
  --interface checkpoints/llm_qwen35_fusion/fusion_interface.pt \
  --trainable interface_heads --epochs 3 --batch_size 8 --lr 2e-5 --num_workers 2 \
  --output checkpoints/libero90_qwen35_fusion/ks5_close/fusion_checkpoint.pt
```

然后用完整融合 checkpoint 闭环评测（每个任务 10 trials；10 步 warmup 后最多执行
500 步策略动作）：

```bash
.venv-libero/bin/python experiments/qwen35_fusion/eval_libero90_fusion.py \
  --checkpoint checkpoints/libero90_qwen35_fusion/ks5_close/fusion_checkpoint.pt \
  --task_names KITCHEN_SCENE5_close_the_top_drawer_of_the_cabinet \
  --num_trials 10 --max_steps 500 --seed 8 \
  --output_dir experiments/qwen35_fusion/runs/libero90_adapt_eval/ks5_close
```

## 5. 限制

- 仅测试 5 个 LIBERO-90 任务（共 90 个），每任务 2 个零样本 episode / 10 个适配后
  episode，单 seed；不能作为完整 LIBERO-90 分数。
- 语义检查是 16 条的人工结构化清单，不是全量语义标注；90/90 合法只说明格式。
- 适配是每任务独立微调，不是多任务联合训练；没有验证适配后跨任务泛化。
- 使用 OSMesa、PyTorch 2.6 评测；与仓库原有 EGL/PyTorch 版本的数值和速度可能有
  差异，且没有做严格的对齐基线复跑。
- 闭环测试使用**离线的固定 Qwen 条件**，未把在线异步慢系统接入仿真；因此测试的
  是条件接口与动作头的泛化，而不是 Qwen 实时异步闭环的端到端延迟。
- 失败 episode 数量虽少，但 KS2 的 6/10 等结果方差大；应扩任务数、trials 和 seed
  后报告置信区间。
