# 架构优化评审：从 π1 到当前 Qwen + Roll-JEPA 原型

日期：2026-12-30。基线提交：`be66ebd`。

> 实施状态（2026-12-31）：P0-A/P0-B、P1-A、P1-B 的轻量实现与 5 个复杂未见任务上的
> 零样本 / 3-shot 对照已完成，见 [COMPLEX_TASKS_ARCH.md](COMPLEX_TASKS_ARCH.md)。
> 当前 40 任务 × 3 条示范规模下三条路线都没有带来零样本提升；3-shot 下多视角略优
> （19/25 vs 基线 18/25），TCA 持平（17/25），时序（15/25）与 flow+VQ（12/11 of 25）
> 较差。本文档中的原始分析与优先级保持不变，具体结果与限制以实验报告为准。
>
> 后续（2026-12-31 晚）：按“冻结视觉主干 → 主要迁移的 Visual Adapter → 稳定增益的
> Action MLP”职责划分，实现了 adapter-centric 架构。3-shot 5-trial 筛查中
> `lowrank_low` 与 `stable_residual` 均为 19/25；10-trial 复验为 **40/50（80%）**，旧配方
> 为 36/50（72%）。低秩动作适配器的任务画像更均衡（C3 9/10、C5 7/10）。差异在
> 50 episodes 下不显著；seed 9 的 5-trial 方向一致（18/25 vs 16/25）但 C3 有种子波动。
> 第二轮消融中，k=5 的 10-trial 低秩方案达到 46/50（92%）vs 旧配方 38/50（76%），
> 配对 McNemar `p≈0.022`；CVA 组件、rank/lr、动作 hidden/output 与零样本补测见
> [ADAPTER_CENTRIC_ABLATIONS.md](ADAPTER_CENTRIC_ABLATIONS.md)，主报告见
> [ADAPTER_CENTRIC_ARCH.md](ADAPTER_CENTRIC_ARCH.md)。

这份文档只回答一个问题：**在已经验证“接口/训练调参不能可靠改善零样本”之后，
模型架构上还有哪些值得做的优化，优先级怎么排？**

## 1. 当前架构的真实瓶颈

当前数据流：

```text
文字任务 → Qwen3.5-2B → JSON 条件 → 条件接口 → 384-d 向量
wrist RGB → ResNet-18 + 1-query adapter → 384-d 视觉向量
[视觉, 条件, proprio] → 3×1024 MLP 动作头 → 16×7 动作块
```

实验给出的瓶颈排序：

1. **基座动作策略不能跨场景迁移。** `KITCHEN_SCENE3_turn_on_the_stove` 与训练任务
   `turn_on_the_stove` 的条件逐字段相同，使用训练任务 9 的 embedding 在未见场景
   仍是 0/2；在训练场景是 2/2。仅改条件通路无法突破这一点。
2. **条件通路把变长、带结构的计划压成了一个 384-d 向量。** 当前动作头只能看到
   一个 task-slot 向量；MLP/additive 编码器需要在 40 个任务上把这个向量和动作
   对应起来，容易记忆整条件，而不是共享字段效果。留一任务测试 Top-1 = 0/40。
3. **source/target 是整短语查表。** 40 任务词表只有 41 个短语；LIBERO-90 的 90 条
   指令出现了 43 个短语，其中 16 个未见，32/90 个任务至少含一个未见短语。这些短语
   直接落到 `<unk>`，与动作头如何解释无关就先丢信息了。
4. **视觉侧只有单帧 wrist RGB，且冻结、语义无关。** 无 agentview、无时序历史、
   无任务条件化的视觉特征。π1 让视觉编码器在动作/视频/语言监督下一起学习；
   当前视觉表征天然缺少跨场景/物体关系信息。
5. **动作头是确定性的 MLP，没有候选生成/价值选择。** π1 的 flow matching 生成专家
   与 V/Q 价值专家都不存在；无法在测试时生成多个动作或解释并选优。

## 2. 建议的目标架构

π1 的核心不是“更强的条件编码器”，而是让语言/视觉/动作在同一个生成过程中共同
被塑造。按当前算力，可把目标架构缩小为：

```text
多视角/短历史 RGB ──► 视觉 token 编码器 ──┐
                                           ├─► 动作专家（cross-attn + MoE/MLP）
Qwen 结构化计划 ──► 子词/字段 token 序列 ──┤        │
                                           │        ├─► flow-matching 动作块生成
proprio/历史动作 ──────────────────────────┘        └─► V/Q 价值头（训练）
                                                             │
                                                   候选动作选择 / 异步执行
```

四层改造，按“证据强度 × 实现成本”排序。

### P0-A：把整短语查表换成子词/词级 token（最低成本，先做）

**问题**：32/90 个 LIBERO-90 任务含 OOV 短语，闭集短语词表无法覆盖。

**做法**：

- 直接复用 Qwen tokenizer 的 token id，或训练一个小 word/subword 词表；source/target
  不再映射到单个短语 embedding，而是产生 `[L]` 个共享 token embedding。
- 将字段类型（skill/source/target/relation/gripper）和步序（0..3）作为 token
  embedding 加到子词表示上；上层用 mean/attention pooling 替代短语表。
- 构造上兼容现有 checkpoint：新 token embedding 表作为新增模块，初始化为零或从旧
  短语表复制已知短语；其余动作头仍可加载。

**收益**：把“OOV 直接 `<unk>`”变成语义组合问题；对 5 个当前零样本任务没有直接
影响（它们的短语都在旧词表），但对 32/90 个任务和真正开放语言是必要的。

**验收**：新增 OOV 留出测试；检查 `frying pan`、`red mug`、`tray` 等短语的 token
覆盖率与跨任务动作迁移。不要再用 5 个已见短语任务单独判断这一项。

### P0-B：用 token-level cross-attention 替代单个 task-slot 向量

**问题**：384-d 单向量把多步计划压平；动作头看不到字段/步骤结构。

**做法**：

- 条件侧输出语义 token `S ∈ R^{[B,N_s,d]}`（每步字段 + 子词 + 步序编码）。
- 视觉侧除当前 1 个 query 外，保留 adapter 的视觉 token `V`；新增一个 2 层
  **条件 action adapter**：以 `[B,Q,d]` 的可学习/视觉 query 对 `[S; V]` 做
  cross-attention，输出 1 个 384-d 向量（兼容现动作头），或输出多个 token 后接
  Transformer/MLP 动作头。
- 先只替换当前条件接口，动作头输入维度仍保持 775，最大化复用原 checkpoint；
  等验证有效再扩展到 token-to-action Transformer。
- 训练目标直接使用现有动作 + next-action + future-feature 损失；条件 token 与
  adapter 从动作数据学习，视觉 backbone 可先冻结、随后低学习率解冻。

**为什么可能有效**：动作头不再只看到一个任意 task embedding，而是能对不同字段
token 做注意力；共享字段（close、top drawer、plate）在不同任务中复用同一 token，
组合新条件时可以组合字段贡献。π1 的 MoT 也是让动作专家读取语言/视觉上下文，
而不是把上下文压成 task ID。

**风险**：40 任务 × 3 条示范仍可能不足以训练注意力；需要 P0-A/P1 的数据扩容和
OOD 验证。建议先做 1–2 层、约 1–3M 参数的轻量版本。

### P0-C：可学习的语义记忆/原型读出头（对少量已见场景立即可用）

**问题**：学得接口对未见组合外推不稳定；但基座已有 40 个动作监督过的 task
embedding（action-native prototypes）。

**做法**：

- 增加 key-value memory：key 是训练条件/语义 token，value 是 40 个训练 task
  embedding；query 是当前条件，cross-attention/softmax 读出 embedding。
- 与 P0-B 的条件路径相加，用 gate（由 query 与最近 key 的相似度、条件覆盖率、
  entropy 决定）在“学习条件输出”和“原型读出”间切换。
- 训练时让 gate 在留出任务/扰动条件上学习校准；**不要**用测试集结果调阈值。

**证据**：结构化原型路由诊断在 LR6 上为 2/2，而学得接口为 0/2；但其它 4 个任务
0/2，说明它只能作为组件，不是独立方案。语义相似度必须按动作相关字段（skill、
target、relation）加权，而非简单词袋。

### P1-A：多视角/短时序视觉条件化（针对真正的跨场景瓶颈）

**问题**：即使条件映射完全正确，基座动作策略在未见场景也 0/2；单帧 wrist 视角
缺少全局物体关系。继续改语言接口的边际收益已经很低。

**做法**：

- 增加 `agentview` 相机分支（可与 wrist 共享 ResNet-18 或轻量适配器），用 cross-
  attention 融合两路视觉 token；现有 `camera_names` 支持多相机，但动作头输入
  维度会变化，需要新权重/训练数据。重新渲染时保留 `agentview` 即可。
- 加入 2–3 帧 wrist 历史或轻量 GRU/状态 token；对抽屉、微波炉等遮挡/接触任务，
  单帧无法判断运动趋势。
- 在 adapter 内用条件 token 做 FiLM/cross-attn（P0-B），让“看哪里”受任务语义
  影响；这是 π1 式“视觉表征与动作/语言共同训练”的小规模实现。

**成本/风险**：需要重新渲染多相机数据和更大训练；无法复用 40 任务 wrist-only
checkpoint 的视觉输入维度，需新建 head 并验证域内性能不下降。优先级高于 flow
matching 的纯生成改造，因为当前瓶颈是感知/场景泛化而不是动作多峰性。

### P1-B：flow-matching 动作生成专家 + V/Q 价值专家（π1 的结构核心）

**问题**：确定性 MLP 动作头无法生成候选、衡量动作质量或在多种语义解释间选择；
缺少 π1 的生成专家/价值专家。

**做法**：

1. **Flow-matching 动作专家**：输入 = 视觉/条件 token + 当前 proprio + 带噪动作块
   `x_t ∈ R^{[16×7]}` + flow time `t`；预测速度场 `v_θ`；训练目标为条件 flow
   matching 的 MSE。推理从噪声出发，用 4–10 步 Euler/Heun 积分得到动作块。
   训练时与未来视觉 latent 预测共享生成专家参数（可分别加动作/视频分支头）。
2. **V/Q 价值专家**：输入 = 融合 token + proprio（V），以及动作块（Q）；目标可用
   原始 HDF5 的 `rewards`/`dones` 构造折扣回报、成功/进度分位数和优势。
   训练使用分布式回归/分位数损失，避免只有 0/1 成功标签。
3. 推理时生成 K 个候选动作块，由价值头打分选择；异步执行器只提交被选中的块。

**成本**：最高；需要动作数据扩容（每条轨迹的奖励/进度）、新训练脚本、推理
时延预算。没有足够数据和调参前，flow matching 不会自动改善零样本；它解决的是
动作分布多峰性和**候选选择**。

### P2：真正的 π1 式动作原生预训练

如果目标是“涌现式零样本”，最终需要：

- 不再冻结 ResNet-18，而是让视觉编码器与动作/未来视频/语言目标共同从大数据
  预训练；知识从视觉、视频、机器人数据、人类第一视角数据迁移。
- 用 Qwen3.5-2B 的**token 序列/多层表示**作为动作专家的 KV 上下文（可 LoRA），
  而不是只把它当离线 JSON 标注器；但必须用动作监督学习投影，不要直接把池化
  hidden state 当语义相似度。
- 多任务/多场景/多机器人混合训练，留出完整任务族和场景族做零样本评测。

当前只有 40 任务 × 3 条示范、单机器人、冻结视觉 backbone；在这个规模下期望
π1 式零样本并不现实。P2 是研究路线，不是下一周的功能改动。

## 3. 推荐执行顺序

| 顺序 | 改造 | 估算成本 | 主要针对的瓶颈 | 验收 |
| ---: | --- | --- | --- | --- |
| 1 | P0-A 子词/词级条件 token + OOV 覆盖 | 低 | OOV 短语直接 `<unk>` | OOV 任务 token 覆盖、留出语义测试 |
| 2 | P0-B token-level cross-attention 条件 adapter | 中 | 单向量/整条件记忆 | 留一任务 Top-1/Top-5、零样本闭环（≥10 trials） |
| 3 | P0-C 语义记忆/原型读出头 | 低 | 未见字段组合的 OOD 回退 | 留出任务校准 gate，不使用测试集调参 |
| 4 | P1-A agentview/历史帧 + 条件化视觉 adapter | 中高 | 基座跨场景迁移 | 训练场景不退化；未见场景零样本对照 |
| 5 | P1-B flow-matching + V/Q 候选重排 | 高 | 多峰动作、候选选择 | best-of-K 相对 top-1 增益；价值头校准 |
| 6 | P2 从零视觉/动作联合预训练、Qwen token KV | 很高 | 规模导致的零样本缺失 | 跨任务/场景/机器人留出评测 |

**最小下一个 PR 建议**：只做 P0-A + P0-B（语义 tokenizer + 轻量条件 cross-attn
adapter），保留现有动作/未来分支和 checkpoint 加载逻辑；在同一批 LIBERO-90
未见任务上把 trials 从 2 提到 ≥10，并新增 OOV 任务（如 `frying pan`、`red mug`、
`tray`）作为验证集。没有这一步，继续调大 MLP/additive 接口或加训练轮数不会
解决已定位的两个瓶颈。

## 4. 不应该优先做的事

- **不要在 5 个测试任务的 10 个 episode 上调字段匹配器/阈值**；这会把 2/10 的
  噪声当成信号，无法泛化到其它 85 个 LIBERO-90 任务。
- **不要继续只堆大条件 MLP**：它只是在 40 个 task embedding 上做函数拟合；
  留一测试已经显示无组合泛化。
- **不要直接把 Qwen 池化 hidden state 接到动作头**：不同任务的 hidden state
  几何不由动作监督组织；π1 的做法是用动作/视频目标共同塑造语言/视觉表征，
  而不是拿一个冻结 LLM 的池化向量做余弦检索。
- **不要把少样本适配成功率（44/50）当零样本证据**：它们是两个不同问题；当前
  零样本应如实报告为 1/10，并把数据扩容和架构改造列为主要工作。

## 5. 证据与文件

- [ZERO_SHOT_PI1.md](ZERO_SHOT_PI1.md)：π1 启发的动作原生训练、additive 接口、
  字段 dropout、原型路由诊断及零样本结果。
- [LIBERO90_EVAL.md](LIBERO90_EVAL.md)：LIBERO-90 语义检查、零样本/5-demo 适配协议。
- [interface.py](interface.py)：`StructuredConditionEncoder`（MLP）与
  `AdditiveConditionEncoder`。
- [fusion_policy.py](fusion_policy.py)：当前条件→384-d task-slot→动作头的桥接。
- 基础策略：[models/policy.py](../../models/policy.py)、
  [models/vision_encoder.py](../../models/vision_encoder.py)。

π1 参考：[技术报告](https://www.pi.website/download/pi1.pdf)、
[官方博客](https://www.pi.website/blog/pi1)、
[深蓝社区架构解读](https://www.shenlanxueyuan.com/news/detail/292)、
[TechOrange 报道](https://techorange.com/2026/12/17/physical-intelligence-launches-pi1-robot-model/)。
