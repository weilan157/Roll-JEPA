# π1 启发的零样本泛化实验

日期：2026-12-30。这里的 **π1** 指 Physical Intelligence 于 2026-12-16 发布的
机器人基座模型 π1（不是 π0 或 π0.5）。本文件记录把 π1 的核心思想迁移到当前
Qwen3.5-2B + Roll-JEPA 原型后的实现、对照实验和结论。

## 结论先行

1. **没有获得可靠的零样本闭环提升。** 在原 5 个 LIBERO-90 未见任务、每任务 2 trials
   的零样本测试中，所有学得的条件接口变体都是 **1/10**（v2 标签），与原始基线相同；
   修正标签前，action-native MLP 曾得到 **2/10**，但修正标签后回到 **1/10**。
   `1/10 → 2/10` 只有 10 个 episode，不足以称为泛化改进。
2. **语义理解有明确小改进。** 新增 `open(X)+close(X)` 中多余 `open` 的规则后，
   16 条人工检查从 **13/16 粗语义、11/16 严格语义** 提升到
   **14/16、12/16**。
3. **当前瓶颈是基座动作策略的跨场景泛化，而不是 Qwen 接口本身。** 未见任务
   `KITCHEN_SCENE3_turn_on_the_stove` 的 Qwen 条件与训练任务
   `turn_on_the_stove` **完全相同**，直接用训练任务 9 的 task embedding 做闭环
   仍是 **0/2**；而 action-native 模型在训练任务 `turn_on_the_stove` 上是 **2/2**。
   这说明即使把语义条件映射得完全正确，当前 40 任务基座策略也无法稳定零样本迁移到
   新场景。
4. **π1 式零样本更像是数据规模与动作原生预训练带来的涌现能力，而不是一个可以
   单独嫁接的模块。** 在 40 个训练任务、每任务 3 条示范、23M 参数策略的规模下，
   把语义接口换成 π1 启发的动作原生训练/分解式表示仍不足。

## π1 的关键机制与本次取舍

根据 Physical Intelligence 的公开技术报告/博客及公开解读，π1 的要点包括：

- **动作原生预训练（action-native）**：动作从预训练第一天起就与图像、视频、语言
  一起参与优化，而不是先完成 VLM 再“外挂”动作头；视觉编码器也由动作/视频等内容
  共同塑造。
- **混合 Transformer（Mixture-of-Transformers）**：语言/视觉主干 + 生成专家
  + 价值专家。生成专家用 flow matching 生成连续动作块，并在训练时预测未来视频
  latent；推理时不使用视频分支。
- **价值专家**：预测 V/Q，用于长程任务和动作质量判断。
- **数据规模与异构性**：互联网图文、第一视角视频、机器人数据混合；π1 的零样本
  跨构型能力是公开报道中的“涌现”结果，并非专门针对零样本训练的模块。

参考：[π1 技术报告](https://www.pi.website/download/pi1.pdf)、
[π1 博客](https://www.pi.website/blog/pi1)、
[深蓝社区架构解读](https://www.shenlanxueyuan.com/news/detail/292)、
[TechOrange 报道](https://techorange.com/2026/12/17/physical-intelligence-launches-pi1-robot-model/)。

| π1 机制 | 本次在 Roll-JEPA 原型中的实现 | 状态 |
| --- | --- | --- |
| 动作从第一天参与条件表征学习 | 不再只把条件蒸馏到旧 task ID；在 40 个训练任务的动作+next-action+future-feature 损失下联合训练条件接口与动作头 | 已实现、已测试 |
| 组合式语义表征 | 新增 `AdditiveConditionEncoder`：每个字段独立投影后按步序相加，参数量 92,928 | 已实现、已测试 |
| 训练时未来视觉监督 | 复用 Roll-JEPA 的 future-feature 分支；其梯度通过共享动作头/任务投影进入条件接口 | 已存在，纳入 action-native 训练 |
| 数据/上下文异质性 | 40 个训练任务各 3 条示范（120 条、20,596 帧）+ 字段 dropout + 结构化条件 | 小规模近似 |
| 强化语义健壮性 | 关闭类任务不允许凭空多出 `open` 的规则（v2 标签） | 已实现、语义检查提升 |
| flow matching 连续生成专家 | 未实现；当前动作头仍是确定性 MLP | 未做 |
| 价值专家 V/Q 与候选重排 | 未实现；无大规模成功/进度/偏好标签 | 未做 |
| 从零训练视觉编码器、跨机器人/视频/图文预训练 | 未实现；当前只有单机器人 LIBERO、冻结 ResNet-18 backbone | 未做 |

## 数据与实验协议

- **训练任务**：原 40 个 LIBERO 任务，四套件 `libero_goal`、`libero_spatial`、
  `libero_object`、`libero_10`。从官方四套原始 HDF5 中各取每任务前 3 条示范，
  用与 40 任务训练一致的 pre-action wrist JPEG-HDF5 流程渲染，共 120 条示范、
  **20,596 帧**。新建
  [render_libero_suite_subset.py](render_libero_suite_subset.py) 负责子集渲染。
  渲染数据与 checkpoint 任务顺序完全一致（40/40 匹配）。
- **测试任务**：仍为上一轮 5 个 LIBERO-90 未见任务（KS10、KS2、KS3、KS5、LR6），
  每个任务 2 trials、最大 300 步、seed 8、执行 horizon 9、warmup 10。
  这是小样本零样本筛查，不是完整 LIBERO-90 评测。
- **基座**：`roll_jepa_epoch_45.pt` + 40 任务蒸馏接口
  `fusion_interface.pt`。训练任务标签仍为 40 条 Qwen 标签。
- **闭环环境**：`.venv-libero` + OSMesa（见
  [LIBERO90_EVAL.md](LIBERO90_EVAL.md)）。零样本条件来自离线 Qwen 标签，
  不把在线异步慢系统放入仿真闭环。

### 三种接口设置

1. **baseline**：旧 MLP 条件接口（193,824 参数），仅做 40 任务条件→task embedding
   蒸馏，动作头保持原样。
2. **action-native MLP**：从蒸馏接口初始化，`interface_heads` 全部解冻，在 40 任务
   示范上以动作/future-feature 损失训练；接口 LR `2e-4`、基座 LR `2e-5`，
   batch 64、5 epochs、seed 8。
3. **action-native additive**：`AdditiveConditionEncoder` 从零开始，
   `interface_heads` 训练；接口 LR `1e-3`、基座 LR `2e-5`，batch 64、8 epochs；
   分别测试 `field_dropout=0` 与 `0.1`。该编码器把每个字段独立投影到 384 维后
   求和，比整条件 MLP 更接近“字段可组合”的归纳偏置。
4. 另做 **additive distillation**（不加动作训练）作为架构消融，以及 **结构化原型
   路由诊断**：用 IDF 加权的字段 token 余弦相似度把未见条件匹配到 40 个训练任务中
   最相近的一个，直接使用其 action-native task embedding（不使用测试标签结果）。

## 结果

### 1. 语义检查：v2 规则的小幅提升

| 指标 | 原标签 v1 | 修正标签 v2 |
| --- | ---: | ---: |
| 90 条标签可解析 | 90/90 | 90/90 |
| 16 条人工检查：粗语义 | 13/16 | **14/16** |
| 16 条人工检查：严格 | 11/16 | **12/16** |

修正规则只删除“指令没有要求 open，却输出 `open(X)` 紧接 `close(X)`”的多余 open；
它把 KS10/KS5 的关闭抽屉标签从 `open+close` 修成 `close`。仍有错误：
`close bottom drawer and open top drawer` 被对调为 `open(bottom)+close(top)`，
`close microwave` 被解析成 `turn_off(microwave)`；`front`、`back compartment`
限定仍可能丢失。

### 2. 零样本闭环（5 个未见任务 × 2 trials）

| 条件接口 | 训练标签 | 零样本成功 | 成功的任务 |
| --- | --- | ---: | --- |
| baseline MLP（蒸馏） | v1 | 1/10 | KS5 1/2 |
| baseline MLP（蒸馏） | v2 | 1/10 | KS5 1/2 |
| additive（仅蒸馏） | v1 | 1/10 | KS10 1/2 |
| action-native MLP | v1 | **2/10** | KS5 2/2 |
| action-native MLP | v2 | 1/10 | KS5 1/2 |
| action-native additive | v1 | 1/10 | LR6 1/2 |
| action-native additive | v2 | 1/10 | LR6 1/2 |
| action-native additive + field dropout 0.1 | v1 | 1/10 | LR6 1/2 |
| action-native additive + field dropout 0.1 | v2 | 1/10 | LR6 1/2 |
| 结构化原型路由诊断（训练任务 ID 硬映射） | v2 | **2/10** | LR6 2/2 |

10 个 episode 的二项置信区间很宽（1/10 的 Wilson 95% CI 约 1.8%–40.4%；2/10 约
5.7%–51.0%）。这些结果不能支持“某个方法稳定优于 baseline”。action-native MLP
在 v1 标签下的 2/10 也没有在 v2 标签下复现；additive 在两个版本下都只有 LR6 有
偶发成功。

### 3. 为什么零样本仍然弱：三个诊断

**(a) 相同语义条件仍会失败，说明基座跨场景迁移不足。**
`KITCHEN_SCENE3_turn_on_the_stove` 与训练任务 `turn_on_the_stove` 的 Qwen 条件
逐字段相同；把未见任务直接绑定到训练任务 9 的 task embedding，闭环仍是 0/2。
action-native MLP 在训练任务 `turn_on_the_stove`（`libero_goal`）上则是 2/2。
所以失败主要不是“条件没理解对”，而是当前动作策略/视觉编码器对未见场景和初始状态
没有零样本迁移能力。

**(b) 原型路由只在 LR6 上成功。**
按字段 token 的 IDF 加权余弦，5 个任务的最近训练任务映射为
KS10→31、KS5→31、KS2→1、KS3→9、LR6→38。用这些训练 task embedding 直接闭环：
只有 LR6（训练任务 38，同一场景的巧克力布丁右置任务）得到 2/2，其余均为 0/2。
可见即使语义匹配是“人工理想”的，当前基座最多也只覆盖 LR6 这类场景/技能高度
相近的任务。

**(c) 分解式条件编码器的泛化指标更差。**
留一任务蒸馏（40 折，seed 0，500 步）中：

| 编码器 | 留出任务嵌入 cosine 均值 | 投影后 task-feature cosine 均值 | Top-1 / Top-5 | MRR |
| --- | ---: | ---: | ---: | ---: |
| MLP（原） | -0.008 | 0.200 | 0/40；9/40 | 0.128 |
| Additive | -0.0009 | 0.095 | 0/40；7/40 | 0.117 |

Additive 的字段分解没有自动带来组合泛化；它需要动作梯度来学习字段对动作的贡献，
但 40 个任务、每任务 3 条示范的动作数据仍不足以让它形成可迁移的字段语义。

## 结论与下一步

**本次尝试的结论是：在 40 任务、3 条示范/任务、冻结视觉 backbone、23M 参数策略的
规模下，π1 启发的条件接口改造不能可靠改善零样本动作泛化。** 语义规则修正能改善
结构理解，但“理解正确”与“动作能零样本迁移”之间还隔着基座策略的场景泛化能力。
这与 π1 公开材料强调的动作原生大规模预训练和涌现式零样本一致：π1 的成功依赖
数据规模、异构性和从零联合训练视觉/动作/语言，而不是单个小模块。

要把这条路线真正推进到可用的零样本，优先级是：

1. **扩大动作原生数据**：增加任务/场景/构型/示范数量；把更多 LIBERO-90 或其他
   机器人数据纳入训练，而不是只加条件接口参数。当前每任务 3 条示范只是最小
   bootstrap。
2. **动作原生训练视觉与动作主干**：不再只微调接口和动作头；让视觉编码器与
   future-feature/动作目标共同训练，或从头联合训练（π1 路线）。
3. **生成式动作专家 + 价值专家**：引入 flow matching 动作块/未来视频 latent
   生成器与 V/Q 价值头，至少用价值头在候选语义解释（learned interface /
   prototype routing / 多种字段 dropout）之间做选择；这需要相应的成功/进度标签
   和更大数据。
4. **对象词级组合**：当前 source/target 仍是整短语查表，未见短语直接 `<unk>`；
   引入 word/subword 嵌入、Qwen 同义改写增强，才能覆盖 LIBERO-90 中 32/90 个
   含未见短语的任务。
5. **在可用范围内保持务实**：当前每任务 **5 条示范的少样本适配**仍是可靠路径
   （上一轮 44/50 = 88%）；零样本应作为研究指标单独报告，不能用适配后的成功率
   替代。

## 复现入口

```bash
# 训练集子集渲染（每个套件一次；需要一个 OSMesa 可用的 .venv-libero）
export LIBERO_HOME=/home/weiqi/datasets/roll-jepa/LIBERO-master
export LIBERO_CONFIG_PATH=/home/weiqi/datasets/roll-jepa/libero_dataset_hdf5_224/libero_config
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
export PYTHONPATH="/home/weiqi/Roll-JEPA:$LIBERO_HOME:/home/weiqi/datasets/roll-jepa/libero_dataset_hdf5_224"
.venv-libero/bin/python -B experiments/qwen35_fusion/render_libero_suite_subset.py \
  --suite libero_goal --raw_dir /home/weiqi/datasets/roll-jepa/libero_dataset_original/libero_goal \
  --out /home/weiqi/datasets/roll-jepa/libero_40_hdf5_224 --demos 3 --workers 3

# action-native additive（在 .venv 中；MLP 只需换 --encoder_type mlp 并加 --interface）
.venv/bin/python experiments/qwen35_fusion/train_qwen_fusion.py \
  --mode finetune \
  --base_config experiments/qwen35_fusion/runs/zeroshot_an/libero40_3demos.yaml \
  --base_checkpoint checkpoints/llm_qwen35_fusion/roll_jepa_epoch_45.pt \
  --labels experiments/qwen35_fusion/runs/condition_labels.json \
  --encoder_type additive --field_dropout 0.1 \
  --trainable interface_heads --epochs 8 --batch_size 64 --num_workers 4 \
  --lr 2e-5 --interface_lr 1e-3 --seed 8 --device cuda \
  --output checkpoints/libero90_qwen35_fusion/zeroshot_an_additive_fd/fusion_checkpoint.pt

# 零样本闭环（v2 修正标签；.venv-libero）
.venv-libero/bin/python experiments/qwen35_fusion/eval_libero90_fusion.py \
  --checkpoint checkpoints/libero90_qwen35_fusion/zeroshot_an_mlp/fusion_checkpoint.pt \
  --labels experiments/qwen35_fusion/runs/libero90_qwen_labels_v2.json \
  --task_names KITCHEN_SCENE10_close_the_top_drawer_of_the_cabinet \
    KITCHEN_SCENE2_open_the_top_drawer_of_the_cabinet \
    KITCHEN_SCENE3_turn_on_the_stove \
    KITCHEN_SCENE5_close_the_top_drawer_of_the_cabinet \
    LIVING_ROOM_SCENE6_put_the_chocolate_pudding_to_the_right_of_the_plate \
  --num_trials 2 --max_steps 300 --seed 8 \
  --output_dir experiments/qwen35_fusion/runs/zeroshot_an/eval_v2_mlp_zs
```

结果汇总：`results/zeroshot_pi1_summary.json`。
原始日志和逐 episode 记录：`runs/zeroshot_an/`、`runs/retrieval_probe/`。
