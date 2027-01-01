# Qwen3.5-2B + Roll-JEPA：异步语义条件融合实验

本分支（`experiment/qwen35-2b-fusion`）验证一条**慢速语言前端 + 快速动作策略**的
最小落地路径：

- **Qwen3.5-2B 冻结**，只做低频的结构化语义解析，不输出嵌入、不做端到端反传。
- 它输出一个闭集 JSON 计划（最多 4 个原语步骤），字段包括 `skill/source/target/relation/direction/gripper` 和可选的连续 `speed`。
- 一个 **193,824 参数的可学习条件接口** 把该结构化条件映射到 Roll-JEPA 原来的
  384 维任务嵌入空间；`task_projection` 与动作头保持原结构。
- 快系统默认读取最新条件；慢系统在后台线程运行，新的条件到达时只替换尚未提交的动作。

> 当前验证范围：真实权重加载、真实 Qwen3.5-2B 推理、40 个任务离线条目标注、
> 条件接口蒸馏、真实策略的前向烟测、异步逻辑单测，以及独立 LIBERO-90 未见任务上的
> 语义理解与闭环动作测试。LIBERO-90 的完整协议、逐任务结果和限制见
> [LIBERO90_EVAL.md](LIBERO90_EVAL.md)：零样本动作泛化很弱（1/10），每任务 5 条
> 示范适配后为 44/50；语义标注 90/90 可解析，16 条人工检查中粗语义 13/16、
> 严格 11/16。完整 90 任务闭环评测尚未运行。后续 π1 启发的零样本优化实验见
> [ZERO_SHOT_PI1.md](ZERO_SHOT_PI1.md)：没有获得可靠的零样本动作提升（修正标签后
> 各学得变体都是 1/10），但标签规则修正把语义检查提升到粗语义 14/16、严格 12/16。

## 架构

```text
慢系统（后台线程，约 0.3–3 s/次）
  instruction (+ 可选场景图)
        │
        ▼
  Qwen3.5-2B（冻结，BF16）
        │  JSON：{"steps":[{skill, source, target, relation, direction,
        │                    gripper, speed}, ...]}
        ▼
  StructuredCondition（解析、校验、规则对齐）
        │
        ▼
  StructuredConditionEncoder（可学习，193,824 参数）
        │  384-d semantic embedding
        ▼
  Roll-JEPA task_projection ──► action_mlp ──► 16×7 action chunk
        ▲
  wrist RGB + EEF pose（原有快系统输入）
```

关键点是**不把 Qwen 的隐藏状态直接喂给动作头**。Qwen 只生成结构化标签；标签的
语义槽位由一个在小规模离线路目标注上训练的小网络嵌入。Qwen 是生成器，不是可微层。

## 关键设计

### 1. 条件接口复用原因子空间

`CNNBPTTPolicy` 原来计算
`task_projection(task_embedding(task_id))`。新增的可选参数
`task_embedding=` 只替换 **task-ID 查表**这一步，后面的 `task_projection`、动作
MLP、future-feature 分支和视觉编码器全部保持原样：

```python
# 原路径
model.predict(pixel_values, state, task_ids)
# 新路径（条件接口输出 384 维向量）
model.predict(pixel_values, state, task_embedding=condition_embedding)
```

蒸馏把 `StructuredConditionEncoder(condition)` 对齐到 checkpoint 的原任务行
`task_embedding.weight[i]`，同时匹配 `task_projection(task_embedding.weight[i])`。
因此不需要修改动作头的输入维度，回归测试也能逐元素核对：
`predict_action(..., task_ids=i)` 与
`predict_action(..., task_embedding=task_embedding(i))` 完全一致。

### 2. 不端到端训练 Qwen

流程被切成两个离线阶段：

1. `generate_labels.py`：Qwen 对每条任务指令逐条生成并校验结构化条件，写出 JSON。
2. `train_qwen_fusion.py --mode distill`：只用条件 → 任务嵌入的监督训练接口，
   不需要示范。

动作监督的接口/动作头微调用 `--mode finetune`。训练图中没有 Qwen；后续微调也不会
更新 Qwen 权重。

### 3. 异步与“已提交动作不变”

`AsyncSemanticConditioner` 是一个单工作线程、**latest-wins** 的条件服务：

- 生成期间再次 `submit` 会替换待处理请求；
- 旧请求的结果若在更新请求之后才返回，会被丢弃，不会覆盖更新的语义条件；
- 生成异常时保留上一个有效条件，不让快系统拿到空条件或半成品；
- 首次有效结果前可使用 `fallback` 条件，版本号为 0。

`ChunkedActionExecutor` 把“已提交动作不变”实现为：

- 队列里最前面的 `commit_horizon` 个动作是已提交前缀，条件变化时保持不动；
- 新条件到达时调用快规划器，抛出前 `commit_horizon` 个动作，仅用新计划补齐尾部；
- 短队列不足以切分时不重规划，等队列耗尽后用最新条件规划。

这给出了一个明确、可测试的承诺：**已经提交的动作不会被改写；新语义只影响尚未提交
的尾部**。它不承诺慢模型延迟为零，也不保证语义陈旧窗口内不会出现短暂偏差。

### 4. 结构化条件而非 LLM 嵌入

每条条件最多 4 步，每步包含：

```json
{
  "skill": "place",
  "source": "black bowl on the stove",
  "target": "plate",
  "relation": "on",
  "direction": "none",
  "gripper": "open",
  "speed": null
}
```

- 固定闭集：`skill`、`relation`、`direction`、`gripper`。
- 自由短语：`source`、`target`，词表由训练标签收集，未知短语落到 `<unk>`。
- 连续量：`speed` 为 `null` 或 `[0,1]`，以归一化值和“是否提供”拼入接口。
- 接口共享每步槽位的嵌入参数，加位置编码，按步序输出 384 维向量。
- Qwen 原始输出会经过严格 JSON 解析和少量确定性纠错（`in` 关系、`close it`
  指代、缺失/多余的 `pick`）。这些规则在 [schema.py](schema.py) 中实现并有单测。

## 文件

| 文件 | 作用 |
| --- | --- |
| [schema.py](schema.py) | 条件 schema、JSON 解析、提示词、规则对齐 |
| [labels.py](labels.py) | 标签文件读写、LIBERO 任务名 → 指令 |
| [qwen_backend.py](qwen_backend.py) | 冻结 Qwen3.5-2B 推理，文本或图文输入 |
| [interface.py](interface.py) | `StructuredConditionEncoder` 与对象词表 |
| [fusion_policy.py](fusion_policy.py) | 条件驱动的 Roll-JEPA 策略包装 |
| [async_runtime.py](async_runtime.py) | 后台条件服务与已提交动作执行器 |
| [training.py](training.py) | 接口蒸馏、动作监督损失、接口/融合 checkpoint |
| [generate_labels.py](generate_labels.py) | 离线生成任务条件标签 |
| [train_qwen_fusion.py](train_qwen_fusion.py) | 蒸馏或动作监督微调 CLI |
| [evaluate_generalization.py](evaluate_generalization.py) | 留一任务泛化探测（零样本条件接口） |
| [LIBERO90_EVAL.md](LIBERO90_EVAL.md) | LIBERO-90 语义理解与动作泛化评测报告 |
| [ZERO_SHOT_PI1.md](ZERO_SHOT_PI1.md) | π1 启发的零样本条件/动作实验与结论 |
| [ARCHITECTURE_REVIEW.md](ARCHITECTURE_REVIEW.md) | 后续架构优化评审与优先级路线 |
| [FEWSHOT_ABLATION.md](FEWSHOT_ABLATION.md) | k=1/3/5 少样本泛化消融报告（模块/初始化/预算/回放） |
| [COMPLEX_TASKS_ARCH.md](COMPLEX_TASKS_ARCH.md) | 复杂任务上的 token cross-attention / 多视角时序 / flow+VQ 泛化实验 |
| [ADAPTER_CENTRIC_ARCH.md](ADAPTER_CENTRIC_ARCH.md) | 按模块职责改进的 adapter-centric 架构与低秩动作适配器实验 |
| [ADAPTER_CENTRIC_ABLATIONS.md](ADAPTER_CENTRIC_ABLATIONS.md) | CVA 组件、rank/lr、动作 hidden/output、k=1/3/5 与零样本消融补全 |
| [ORACLE_DIAGNOSTICS.md](ORACLE_DIAGNOSTICS.md) | 冻结盲测集、D0–D3 oracle 诊断与延迟报告 |
| [oracle/](oracle/) | 盲测清单、真值几何/阶段、D0–D3 评测、源任务适配器训练与单测 |
| [arch/](arch/) | 架构路线实现、训练/评测脚本与 73 个单元测试 |
| [eval_libero90_understanding.py](eval_libero90_understanding.py) | 90 条 LIBERO-90 标签与 16 条检查表打分 |
| [libero90_understanding_checklist.json](libero90_understanding_checklist.json) | 语义理解人工检查标准 |
| [eval_libero90_fusion.py](eval_libero90_fusion.py) | 零样本/少样本融合策略 LIBERO-90 闭环评测 |
| [render_libero_suite_subset.py](render_libero_suite_subset.py) | 为动作原生训练渲染 40 任务小子集 |
| [build_fewshot_views.py](build_fewshot_views.py) | 构建 k-shot 视图、回放任务与合并标签 |
| [make_prototype_interface.py](make_prototype_interface.py) | 构建 mean/nearest 原型条件编码器（初始化对照） |
| [run_fewshot_ablation.py](run_fewshot_ablation.py) | 少样本消融矩阵训练/评测执行器 |
| [eval_fewshot_checkpoints.py](eval_fewshot_checkpoints.py) | 对已有少样本 checkpoint 做 10-trial 复验 |
| [summarize_fewshot_results.py](summarize_fewshot_results.py) | 汇总消融结果 JSON 并打印 Markdown 表 |
| [smoke_test.py](smoke_test.py) | 真实 Qwen + 真实权重端到端烟测 |
| [roll_jepa_epoch45.yaml](roll_jepa_epoch45.yaml) | epoch-45 策略的本地可加载配置 |
| [tests/](tests/) | 固定种子 CPU 单测（含真实 checkpoint 加载） |

对原仓库的唯一修改是 [models/policy.py](../../models/policy.py) 中新增的可选
`task_embedding=` 覆盖；原 `task_ids` 调用方式完全不变。

## 本机已验证结果

环境：WSL2 Ubuntu 26.04，Python 3.12.15，PyTorch 2.15.0+cu132，Transformers 5.24.0，
NVIDIA GeForce RTX 3080（20 GB 显存）。Qwen3.5-2B 从 ModelScope 下载（`Qwen/Qwen3.5-2B`，
safetensors 4.55 GB，SHA-256 `aa33250c...80b1`），Roll-JEPA 权重位于
`checkpoints/llm_qwen35_fusion/roll_jepa_epoch_45.pt`
（SHA-256 `59e8c1f16d4fc8e7e134b7213390970b7dc9999acd80851458d49a0cec12d49a`）。

### 标签与蒸馏

- 40/40 条任务指令生成出合法条件；40 条条件**互不重复**，覆盖多物体、多步骤、
  抽屉/炉灶/微波炉等 LIBERO 长任务。
- Qwen 标注平均延迟 **2022.5 ms/条**（260 max new tokens；提示词约 1k tokens，
  未安装 `causal-conv1d` / `flash-linear-attention` 优化 kernel）。
- 接口蒸馏 1500 步、9.7 秒：任务嵌入余弦 **1.0000**，MSE **3.6e-11**；
  投影后任务特征 MSE **3.0e-12**。这是对 40 个**已见**任务行的拟合结果，
  不代表未见任务泛化（留一任务测试见下节，零样本 Top-1 为 **0/40**）。
- 真实烟测中 Qwen 输出标准 `pick → place` 两步条件；base 策略的 task-ID 路径与
  条件接口路径在合成输入上的归一化动作最大差 **9.2e-6**（接口蒸馏残差）。

### 快系统烟测

- 真实 Qwen3.5-2B 单次生成 **2655 ms**（971 prompt tokens，67 generated tokens）。
- Roll-JEPA 快路径（wrist RGB 编码 + 条件接口 + 动作头）在 CUDA 上：
  **3.73 ms** 均值、**4.97 ms** p95（batch=1，16×7 动作块，20 次计时）。
- 动作块形状 `(1, 16, 7)`；这是接线/延迟烟测。

### 单测

```bash
.venv/bin/python -m pytest experiments/qwen35_fusion/tests -q
```

覆盖：schema/标签、接口词表与序列化、`CNNBPTTPolicy` 的新旧路径等价、异步
latest-wins/错误恢复、已提交动作保留、蒸馏不改变原因子参数、动作监督梯度路由、
真实 epoch-45 checkpoint 严格加载。

### 泛化边界补测（留一任务）

为量化“换成未见任务还能不能用”，新增
[evaluate_generalization.py](evaluate_generalization.py)：40 折留一任务，每折只
用其余 39 个任务的 Qwen 标签从零蒸馏接口，再测留出任务的条件嵌入、投影后任务
特征和最近邻检索。使用归纳式对象词表（留出任务的未见短语映射为 `<unk>`），
500 步蒸馏，seed 0，RTX 3080 上约 126 秒。每折训练集 39 个任务仍完全拟合，
但留出任务的结果是：

| 指标 | 全部 40 折 | 全部短语均在训练集出现（n=15） | 含未见短语（n=25） |
| --- | ---: | ---: | ---: |
| 留出任务嵌入 cosine 均值 | **-0.008** | -0.034 | +0.008 |
| 留出任务嵌入 MSE 均值 | 1.150 | 1.199 | 1.120 |
| `task_projection` 后特征 cosine 均值 | **0.200** | 0.202 | 0.199 |
| Top-1 / Top-5 任务检索 | **0/40 · 9/40** | 0/15 · 4/15 | 0/25 · 5/25 |
| 平均倒数排名（MRR） | 0.128 | 0.135 | 0.123 |

**解读：当前蒸馏接口没有零样本任务泛化。** 即使留出任务出现的全部短语都在其余
39 个任务中出现（15 折），Top-1 仍是 0，说明它不是把语义字段组合成新条件，
而是在记忆 40 个“条件 → 原任务嵌入”的映射。这与 193,824 参数、40 个训练样本
和逐短语查表（新短语直接 `<unk>`）的设计一致；原任务嵌入又是动作场景特定的任意
ID，没有语义相似度约束。零样本余弦接近 0 不代表“比随机更差”，但足以说明它**不能
零样本替代新任务表示**。

补充的 Qwen 语言解析探测（9 条新指令，非策略评测）中，7 条合理，包括新组合
（ketchup→plate、butter→basket、black bowl→basket）、`open bottom drawer`、
`turn off stove`，以及中文“把牛奶放进篮子里”被翻译成英文条件；但
`push the plate to the left of the bowl` 和 `wipe the table with the cloth`
都被误解析成 `pick + place`。因此**语言前端对新措辞/中文有一定泛化，但对新技能
的解析仍不可靠**。探测记录在 `runs/qwen_paraphrase_probe.json`。

这给出明确的下一步：当前接口只能作为已见任务的兼容初始化；要主张泛化，必须做
动作监督的条件接口/动作头训练（`--mode finetune`）并在留出的 LIBERO-90 任务上
做少样本适配和闭环成功率对比。那部分尚未执行，不能由现有测试推断。

复现留一测试：

```bash
.venv/bin/python experiments/qwen35_fusion/evaluate_generalization.py \
  --seed 0 --steps 500
```

## 复现

以下命令在仓库根目录执行。

### 1. 环境

用 Python 3.12 创建独立环境，先安装与驱动匹配的 CUDA 版 PyTorch，再装轻量依赖：

```bash
uv venv --python 3.12 .venv
# 示例：按本机 CUDA 选择 PyTorch 轮子后安装
uv pip install --python .venv/bin/python -r experiments/qwen35_fusion/requirements.txt
```

本分支测试时的 `torch/torchvision` 来自 WSL 里已有的
`/home/weiqi/realityview/venv`，通过 `.venv` 中的 `.pth` 复用；全新机器请按
PyTorch 官方对应 CUDA 版本安装。模型下载（ModelScope）：

```bash
mkdir -p /home/weiqi/models
modelscope download Qwen/Qwen3.5-2B --local-dir /home/weiqi/models/Qwen3.5-2B
```

### 2. 放置权重与旧配置

```bash
mkdir -p checkpoints/llm_qwen35_fusion
cp /path/to/roll_jepa_epoch_45.pt checkpoints/llm_qwen35_fusion/roll_jepa_epoch_45.pt
```

[roll_jepa_epoch45.yaml](roll_jepa_epoch45.yaml) 只改了两处：把
`dataset.norm_stats_path` 指向仓库内的 `configs/libero_all_stats_proprio7.json`，
并把训练 batch 调小。其余模型超参与 public LIBERO 配置一致。此配置中的
`dataset_dirs` 仍是示例占位路径；做动作头微调前需要改成自己的转换后 LIBERO 数据路径。

### 3. 生成标签、蒸馏接口

```bash
.venv/bin/python experiments/qwen35_fusion/generate_labels.py \
  --checkpoint checkpoints/llm_qwen35_fusion/roll_jepa_epoch_45.pt \
  --model /home/weiqi/models/Qwen3.5-2B --local_files_only \
  --output experiments/qwen35_fusion/runs/condition_labels.json \
  --max_new_tokens 260

.venv/bin/python experiments/qwen35_fusion/train_qwen_fusion.py \
  --mode distill \
  --labels experiments/qwen35_fusion/runs/condition_labels.json \
  --steps 1500 --lr 0.001 --log_every 250 --device cuda
```

生成的标签、接口和报告都在被 `.gitignore` 忽略的 `runs/` 或 `checkpoints/` 下，
不会把权重或数据写入提交。

### 4. 端到端烟测

```bash
.venv/bin/python experiments/qwen35_fusion/smoke_test.py \
  --model /home/weiqi/models/Qwen3.5-2B --local_files_only \
  --report experiments/qwen35_fusion/runs/smoke_report.json
```

`--image path.png` 可以把一张场景图一起交给 Qwen（快系统的 wrist 输入在烟测中仍是
合成的，以免把无关图片当成机器人相机图）。

### 5. 动作监督微调（需要 LIBERO 数据）

先把 [roll_jepa_epoch45.yaml](roll_jepa_epoch45.yaml) 复制为本地 YAML，修改
`dataset.dataset_dirs` 与 `dataset.norm_stats_path`，然后运行：

```bash
.venv/bin/python experiments/qwen35_fusion/train_qwen_fusion.py \
  --mode finetune \
  --base_config /path/to/local_libero.yaml \
  --labels experiments/qwen35_fusion/runs/condition_labels.json \
  --interface checkpoints/llm_qwen35_fusion/fusion_interface.pt \
  --trainable interface_heads --epochs 3 --batch_size 8 --lr 2e-5 \
  --output checkpoints/llm_qwen35_fusion/fusion_checkpoint.pt
```

可训练组（视觉 ResNet-18 backbone 始终冻结）。带 `interface` 前缀的模式会同时
微调条件接口；没有该前缀的模式（`adapter` / `action` / `adapter_action`）冻结
条件接口，只适配基座模块，用于少样本模块消融：

| `--trainable` | 可训练子模块 |
| --- | --- |
| `adapter` | 仅视觉 `online_encoder.adapter`（条件接口冻结） |
| `action` | 仅 `action_mlp/action_output_norm/action_output`（条件接口冻结） |
| `adapter_action` | 视觉 adapter + 动作头（条件接口冻结） |
| `interface` | 仅条件接口 |
| `interface_adapter` | 条件接口 + 视觉 adapter |
| `interface_action` | 接口 + `action_mlp/action_output_norm/action_output` |
| `interface_adapter_action` | 接口 + 动作头 + 视觉 adapter |
| `interface_heads` | 接口 + 动作头 + 视觉 adapter + future-feature 分支 + `task_projection` |
| `interface_all` | 所有 Roll-JEPA 参数 |

建议先用蒸馏权重跑 `interface_action` 或 `interface_heads`，并用小学习率。每一步
只对动作和 future-feature 监督，Qwen 不在优化器里。少样本消融表明，在 `k=1/3/5`
下通常只训练 `adapter`（或 `interface_adapter`）最稳；完整结果见
[FEWSHOT_ABLATION.md](FEWSHOT_ABLATION.md)。

### 少样本泛化：消融结论（k=1 / 3 / 5）

在 5 个未见 LIBERO-90 任务上做了 20 余个配置的少样本消融（每配置 5 trials 筛查，
头部配置 10 trials 复验；详见 [FEWSHOT_ABLATION.md](FEWSHOT_ABLATION.md)）：

- **k=3 / k=5**：`interface_adapter` 筛查均为 25/25（100%，5 trials）；
  10-trial 复验为 k=3 **50/50（100%）**、k=5 **48/50（96%）**。只训 `adapter`
  在 k=3/k=5 均为 24/25（96%）；去掉 adapter 的模式（`interface`、
  `interface_action`、`action`）只有 40–76%。再训练 action head / future /
  task_projection 没有增益（k=5 为 92% vs 100%）。
- **k=1**：10-trial 复验最高为**最近邻训练任务原型初始化 + 只训 `adapter` +
  10 epochs：45/50（90%）**；Qwen 条件 + `interface_adapter_action` +
  10 epochs + `interface_lr=1e-4` 为 **43/50（86%）**；Qwen 条件 + 只训 adapter +
  10 epochs 为 41/50（82%）；均值原型 + adapter + 10 epochs 为 39/50（78%）。
  只训 adapter、3 epochs 仅 6/25（24%）；旧
  3-epoch 均值原型基线为 32%（10 trials）。**适配步数与条件初始化**是 k=1
  的两个主要因素。
- **回放** 40 个训练任务（1 demo/任务）在 k=1 未带来增益（64% vs 68%）。
- 早期 pipeline 的均值原型 + adapter-only k-scan 为 k=1 32%、k=3 90%、k=5 100%
  （10 trials/task）。

推荐：k≥3 用 `interface_adapter`（3 epochs, batch 8, lr 2e-5）；k=1 首选用
“Qwen 语义检索最近训练任务原型 + adapter（10 epochs）”，若无可靠近邻原型则用
`interface_adapter_action` + 10 epochs（或 3 epochs + `interface_lr=1e-4`）。
单示范对相对位置任务（LR6）仍只有 6/10（最近邻原型）或 4/10（Qwen + 接口），
3 条示范才稳定到 10/10。

### 复杂任务上的架构实验（2026-12-31）

在 5 个多步 / 相对位置 / 含 OOV 的未见 LIBERO-90 任务上实现了
[ARCHITECTURE_REVIEW.md](ARCHITECTURE_REVIEW.md) 的三条路线并做闭环对照
（详见 [COMPLEX_TASKS_ARCH.md](COMPLEX_TASKS_ARCH.md)）：

| 方法 | 零样本 | 3-shot（25 episodes） |
|---|---:|---:|
| 腕部 MLP 基线（40 任务动作原生） | 0/25 | **18/25（72%）** |
| Token cross-attention（Qwen 子词/字段 token + 视觉 token） | 0/10 | 17/25（68%） |
| 多视角（wrist + agentview gated fusion） | 0/10 | **19/25（76%）** |
| 短时序（3 帧 wrist GRU fusion） | 0/10 | 15/25（60%） |
| Flow-matching K=1 | 0/10 | 12/25（48%） |
| Flow-matching K=8 + Q 重排 | 0/10 | 11/25（44%） |

- **零样本全部为 0**：当前 40 任务 × 3 条示范的规模下，三条架构都没有解锁跨场景
  零样本泛化。
- **3-shot**：多视角略优（19/25），在 3 步 / OOV 的 C5 上为 5/5（基线 2/5），但在相对
  位置 C3 上丢分；TCA 与基线持平；短时序、flow+VQ 变差；Q 重排未超过 K=1。
- 这些数字来自 5 个任务、单 seed、3-shot 25 episodes，1–3 个 episode 的差异只能作
  方向性证据；当前复杂任务上最稳的少样本方案仍是腕部强基线。

### 模块职责驱动的架构改进（2026-12-31）

按“冻结视觉主干 → 主要迁移的 Visual Adapter → 稳定增益的 Action MLP”重新分配
迁移预算（详见 [ADAPTER_CENTRIC_ARCH.md](ADAPTER_CENTRIC_ARCH.md)）：

- **Frozen ResNet-18** 保持冻结；原始 1-query visual adapter 用 **1e-4** 学习率
  （旧配方 2e-5）作为主要迁移模块。
- **Action MLP 冻结**，只在 hidden / output 上加 **rank=32、103k 参数**的零初始化
  低秩适配器（`lowrank_low`，lr=2e-5）；另测 389k 参数的旁路残差
  `stable_residual`、完整动作头微调、纯冻结动作头，以及先 adapter 后动作头校准的
  两阶段方案。
- 同时实现了带 FiLM、条件 query offset 与 2D 位置的
  `ConditionedVisualAdapter`（新增 463k 参数，初始化精确等于原 adapter），但本轮
  没有净收益，不作为默认。

在 5 个复杂未见任务、3 条示范、**10 trials/task（50 episodes）** 上：

| 方法 | C1 | C2 | C3 | C4 | C5 | 合计 | 成功率 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 旧强配方（adapter 2e-5, full head 2e-5） | 10/10 | 9/10 | 8/10 | 6/10 | 3/10 | 36/50 | 72% |
| **低秩动作适配器 `lowrank_low`** | 10/10 | 8/10 | 9/10 | 6/10 | 7/10 | **40/50** | **80%** |
| 旁路稳定残差 `stable_residual` | 10/10 | 8/10 | 6/10 | 7/10 | 9/10 | **40/50** | **80%** |

- 5-trial 筛查中 `lowrank_low` / `stable_residual` 均为 19/25（旧配方 18/25）；
  10-trial 复验 40/50 vs 36/50（+8pp）。整体配对检验 `p≈0.29 / 0.34`，**不显著**；
  C5 从 3/10 提升到 7/10 或 9/10 是更强的方向性信号，C4 仍 6/10。
- **只提高 adapter LR 没有用**（`adapter_high_full` 17/25）；**只冻结动作头也不够**
  （C5 5/5 但 C3 1/5）。低秩适配器是更均衡的默认：C3 9/10、C5 7/10，可训练参数从
  8.73M 降到 5.82M；旁路残差适合 C5 优先的场景（C5 9/10、C3 6/10）。
- 第二训练 seed（seed 9，5-trial）方向一致：`lowrank_low` 18/25 vs 旧配方 16/25
  （C5 2→4、C4 2→3，但 C3 2→1）；C3 的种子间波动仍需更多任务确认。
- 40 任务 ×3 示范训练的 `lowrank_low` 在复杂任务上零样本仍为 **0/10**；本架构没有
  解决零样本问题。

**第二轮消融补全**（详见 [ADAPTER_CENTRIC_ABLATIONS.md](ADAPTER_CENTRIC_ABLATIONS.md)）：

| k | 旧配方 5-trial | `lowrank_low` 5-trial | 旧配方 10-trial | `lowrank_low` 10-trial |
|---:|---:|---:|---:|---:|
| 1 | 17/25 | 18/25 | - | - |
| 3 | 18/25 | 19/25 | 36/50 | 40/50 |
| 5 | 20/25 | **25/25** | 38/50（76%） | **46/50（92%）** |

- k=5 的 10-trial 是配对 McNemar **p≈0.022**（+9/−1）：C4 5/10→9/10、C5 7/10→10/10、
  C2 6/10→8/10，C3 10/10→9/10；5-trial 的 25/25 有乐观偏差，但 92% vs 76% 的提升成立。
- CVA 组件拆解：PE-only 19/25、FiLM-only 17/25、query-only 18/25、三项全开 20/25；
  全开 10-trial 为 39/50（C5 9/10、C3 6/10），没有超过 `lowrank_low` 的 40/50。
- 动作适配器：hidden-only 18/25、output-only 19/25（仅 36k 参数）、hidden+output
  19/25；output-only 的 10-trial 为 39/50，低于 hidden+output 的 40/50，默认保留
  hidden+output；adapter lr 降回 2e-5 后仅 16/25（C5 1/5），支持 adapter 高学习率
  是主要迁移预算。
- 零样本补测：`control_orig`、`stable_residual`、`lowrank_low` 在 40 任务 ×3 示范下
  均为 **0/10**。

- 局限：5 个任务、主结果单训练 seed、零样本 2 trials/task；CVA 与两阶段的负结果
  只覆盖当前配置；低秩 rank/lr 已做 5-trial 扫描（rank 16/32/64、lr 1e-5–1e-4），
  未做 rank/lr 网格的多 seed 10-trial 复验；output-only 的 10-trial 为 39/50，
  低于 hidden+output 的 40/50。

### 冻结盲测与 D0–D3 oracle 诊断（2027-01-01）

新增冻结盲测集 [`oracle/blind_suite.json`](oracle/blind_suite.json)：12 个 LIBERO-90
任务，与 40 个训练任务、之前 5 个复杂任务（C1–C5）、早期 5 个简单未见任务及
资产/行为异常的 C6 全部不相交；协议固定为 0 target demos、2 trials/task、
execution horizon 9、max steps 500、warmup 10、eval seed 8。按
[ORACLE_DIAGNOSTICS.md](ORACLE_DIAGNOSTICS.md) 运行 D0–D3（24 episodes/条件）：

| 条件 | 成功 | plan p50 | plan p95 | 单集耗时（5 路并行） |
|---|---:|---:|---:|---:|
| D0 基线（v2 标签） | 0/24 | 14.9 ms | 47.2 ms | 45.4 s |
| D1 人工语义标签 | 0/24 | 15.3 ms | 39.3 ms | 44.6 s |
| D2 真值几何残差 | 0/24 | 15.3 ms | 41.8 ms | 41.2 s |
| D3 真值阶段 | **2/24**（全部 b11） | 15.0 ms | 42.1 ms | 38.8 s |

- D1 只修正 b5/b6 两处标签；D1/D2 仍为 0/24。当前基座在盲测集上处于零样本地板，
  这个结果无法检验语义或几何上限。D2 的源任务留出验证 masked L1 仅从
  0.0234546 降到 0.0234349（-0.08%），没有学到可迁移残差。
- D3 首次通过的 2/24 全部来自 b11（`...alphabet_soup...tray`），该任务
  D0/D1/D2 均为 0/2。看到这个信号后对 b11 补跑 10 trials/条件（事后探索，不
  计入首次通过）：**D0 2/10、D1 2/10、D2 1/10、D3 8/10**；D3 vs D0 配对 McNemar
  p≈0.031，D3 vs D2 p≈0.016，未做多重校正。D0 的 0/2 在 10 trials 下变为 2/10，
  说明 2 trials 的波动不可忽略；D3 8/10 与首次 2/2 一致。
- b11 是纯 pick→place，D3 的分阶段几何与 D2 完全相同，实际只把基座条件换成了
  当前单步子任务；D3 成功中有 4 个 episode 甚至没有触发 phase 切换。因此 b11 的
  信号支持**单步子任务条件粒度**，不支持几何或阶段几何；它只在 1 个任务上被
  事后确认，不能外推到其余 11 个任务（D3 仍 0/2）。
- 结论：按停止条件不先投入完整感知系统；优先审计开放 VLA/动作先验，并用
  同预算单因子对照（整条条件 vs 单步条件切换、几何与条件分离）在更多任务上
  复核 b11 线索。逐任务结果、阶段日志、串行延迟复测与复现命令见
  [ORACLE_DIAGNOSTICS.md](ORACLE_DIAGNOSTICS.md)。

## 异步接入

实际控制循环中的用法：

```python
from experiments.qwen35_fusion.async_runtime import (
    AsyncSemanticConditioner, ChunkedActionExecutor,
)

slow = AsyncSemanticConditioner(generator.generate_condition, fallback=initial_condition)
slow.submit("pick up the milk and place it in the basket")

executor = ChunkedActionExecutor(plan_fn=fast_plan, commit_horizon=1)
while not done:
    snapshot = slow.snapshot()          # 永不阻塞
    action = executor.act(observation, snapshot)
    obs, done = env.step(action)
```

`fast_plan(observation, condition)` 应该：
1. 用条件接口得到 384 维 task embedding；
2. 调用 `model.predict_action(..., task_embedding=embedding)`；
3. 返回反归一化后的动作块（或按 `action_execution_horizon` 截断后的块）。

若还没有首个有效条件，`snapshot()` 会返回构造时传入的 `fallback` 版本 0；
如果没有 fallback，则应由调用方等待首个结果后再开始动作。

## 已知限制与下一步

1. **闭环只在 LIBERO-90 子集上验证**：已用 5 个未见任务、每任务 5 条示范适配并各测
   10 trials（44/50），零样本为 1/10；尚未覆盖全部 90 个未见任务，也未在原 40 任务上
   复测。LIBERO-90 评测使用 OSMesa 软件渲染、单 seed，属于子集验证而非完整基准。
2. **蒸馏是 40 个已见任务的拟合**：余弦 1.0 只说明接口能重建旧任务行；新任务需要
   新标签和重新蒸馏/微调。接口已支持扩展对象词表；LIBERO-90 的 90 条标签包含
   16 个 40 任务词表未见短语，32/90 个任务至少含一个未见短语。
3. **慢路径延迟**：当前用参考 PyTorch kernel，Qwen 单次约 2–3 秒，未达到 1–5 Hz。
   需要安装 `causal-conv1d` / `flash-linear-attention`、评估 4-bit 量化或用更短提示词；
   异步架构只能隐藏延迟，不能消除语义陈旧窗口。
4. **标签仍需人工抽检**：LIBERO-90 检查中，`close top drawer` 被多解析出 `open`、
   `close bottom drawer and open top drawer` 的顺序/对象被颠倒、`close microwave`
   被解析成 `turn_off`，部分 `front` / `back compartment` 限定被丢失。动作适配
   仍可能在标签不精确时成功，因此不能把动作成功率当作语义理解正确的证据。
5. **线程而非独立进程**：当前异步服务是单进程工作线程，GPU 上仍会与快路径争用；
   部署时建议把 Qwen 放到独立进程/服务，并用版本号与超时做同样的 latest-wins。
6. **π1 启发的零样本实验没有带来可靠提升**：动作原生多任务训练、分解式字段编码器
   和字段 dropout 在 5 个未见任务的 10-episode 筛查中仍为 1/10；相同语义条件的
   训练任务原型也能 0/2 失败。细节、失败诊断和扩大规模的具体路线见
   [ZERO_SHOT_PI1.md](ZERO_SHOT_PI1.md)。
7. **少样本消融只在 5 个未见任务、单训练 seed、固定 5 trials（筛选）/10 trials（复验）
   下完成**：这些任务偏简单（早期 25 任务上 heads 的 k=5 只有 85.2%，5 任务上为 94%），
   因此绝对成功率不能外推到全部 90 个未见任务；相对排序比绝对值更可信。回放只测了
   一种实现（40 训练任务 × 1 demo、3 epochs），未测多 seed 与跨任务子集。多视角输入、
   flow-matching/value expert 与 token-level cross-attention 已在 5 个复杂未见任务上
   完成首轮零样本/3-shot 对照（见 [COMPLEX_TASKS_ARCH.md](COMPLEX_TASKS_ARCH.md)），
   但同样只有 5 个任务、单 seed，且未做新架构的 k=1/5。见
   [FEWSHOT_ABLATION.md](FEWSHOT_ABLATION.md)。
8. **adapter-centric 改进的统计边界**：5 个复杂任务、主结果 seed 8；k=3 的
   10-trial 40/50 vs 36/50 整体不显著，但 k=5 的 10-trial 46/50 vs 38/50 配对
   McNemar `p≈0.022`；k=1/3 仍属方向性证据。C3 有种子波动，C4 在 k=3 仍难。
   零样本三种动作模块均 0/10。CVA 组件、rank/lr、动作 hidden/output 与 k=1/3/5
   已补测，详见 [ADAPTER_CENTRIC_ABLATIONS.md](ADAPTER_CENTRIC_ABLATIONS.md)。
9. **冻结盲测与 oracle 诊断**：12 任务 ×2 trials（24 episodes/条件）、单 seed；
   D0/D1/D2 均 0/24，D3 2/24（全部 b11）。b11 事后 10-trial 复测为 D0 2/10、
   D1 2/10、D2 1/10、D3 8/10（D3 vs D0 p≈0.031），但这是单任务、事后、未校正
   的证据；D2/D3 在 b11 上几何相同，增益只能归因于单步子任务条件，不能归因于
   几何或阶段几何。D2/D3 的真值几何/阶段输入仅用于诊断；D3 的阶段是启发式
   （部分目标谓词 + 夹爪）。不能据此宣称阶段几何有效，也不应据此先建完整感知
   系统。详见 [ORACLE_DIAGNOSTICS.md](ORACLE_DIAGNOSTICS.md)。
