# Roll-JEPA V2：Structured Language-Guided Predictive Action Model

> 分支：`experiment/rolljepa-v2`（从 `experiment/qwen35-2b-fusion` 的 `382aba2` 切出）。
> 本目录是 V2 的独立实现与首轮基础设施；旧 LIBERO/Qwen adapter-centric 代码与历史
> 权重保持不变，仅用于复现。

## 1. 当前进度（第一版骨架）

本轮先完成 **V2 核心策略与可验证的训练骨架**，不等同于已完成 RoboTwin 全量训练：

- [x] 双臂结构化任务 schema（14 个基础技能、left/right/both、handover、关系/方向、
  open-vocabulary source/target、严格校验与 JSON 序列化）。
- [x] SigLIP 2 双塔封装（NaFlex patchified vision、text token/pooled、角色短语编码、
  冻结/末 N 层解冻）。
- [x] 任务引导视觉融合适配器（独立 scene query + source/target/task 角色交叉注意力；
  scene 不依赖任务条件）。
- [x] 双臂状态编码器（16→2×128，左右共享权重 + arm identity）。
- [x] 全可训练 32×14 双臂 Action MLP（1792→1024×4→448）。
- [x] JEPA 动作条件潜在动力学（scene+state 世界潜变量、32 步动作按 4×8 分组、
  支持多 horizon 预测；V2.0 默认只监督 t+32）。
- [x] 学习式 Progress Head（RUNNING/SUCCEEDED/FAILED + completion）与
  SubtaskManager（成功推进、失败重试/重规划、阶段切换时丢弃旧 action chunk）。
- [x] RollJEPAV2Policy（当前动作/下一动作/JEPA/progress 联合损失、动作/状态归一化、
  checkpoint 保存加载、配置构建）。
- [x] 源任务训练脚手架：RoboTwin 数据包装器、结构化 plan 表、阶段式解冻与
  分组学习率、SigLIP 图像预处理接入、官方评测/未知任务盲测仍待接入真实数据。
- [x] CPU 单测（37 个 V2 测试，随机 tiny SigLIP，不依赖预训练权重）与完整 V2
  smoke；全仓测试（旧 LIBERO/Qwen + V2）**178 passed**。
- [x] 两份基础设施审计：`ROBOTWIN_AUDIT.md`（数据/训练/评测接口、任务划分提案）
  与 `SIGLIP_AUDIT.md`（真实 224 权重加载、FixRes/NaFlex API、EOS 池化、
  参数/冻结）；真实 SigLIP 权重已下载到 `/home/weiqi/models/SigLIP2-base`。
- [x] 真实 SigLIP 权重上的 V2 前向/反传/延迟/显存 probe（`probe_siglip.py` +
  分阶段训练 step probe；结果见 §5.3；仍只是单步/短测，不是完整训练基准）。

本轮**没有**执行完整 RoboTwin 训练或闭环评测，原因见 §5 资产审计：本机没有
RoboTwin HDF5 演示、缓存、仿真器或参考 checkpoint，且训练数据约 500 GiB；
SigLIP 权重虽然已就绪，但真实 RoboTwin 训练仍需要数据/plan/进度标签。

## 2. 架构与用户方案的对应关系

```text
自然语言任务
   ↓ Qwen 3.5-2B（离线结构化规划，离散 JSON，不由动作损失反传）
Structured Task Plan（schema.py）
   ↓ 当前子任务（Progress Head / SubtaskManager）
SigLIP 2 Text Encoder → 角色短语 embeddings ─┐
                                             ├→ PlanSemanticEncoder（角色 + 技能/手臂/关系字段）
Head Camera RGB → SigLIP 2 Vision → patch tokens ┘
                                             ↓
                          TaskGuidedFusionAdapter（fusion.py）
                          ├─ source [B,384]
                          ├─ target [B,384]
                          ├─ scene  [B,384]  ← 独立、非任务条件路径
                          └─ task   [B,384]
双臂状态 [B,16] → BimanualStateEncoder → [B,256]
                                             ↓
joint latent [B,1792] ──→ BimanualActionHead → 32×14 action chunk
      │
      ├─→ ProgressHead → RUNNING / SUCCEEDED / FAILED
      └─ scene + robot_state = world [B,640] ─┐
                                              ├→ DynamicsPredictor
expert actions (normalized) → ActionGroupEncoder (4×8) ┘   → predicted future world [B,640]
                                                              ↑ stop-grad target
future observation (SigLIP scene + future state) ────────────┘
```

明确删除/移出 V2 主路径的旧模块：

- **Geometry Adapter**：不在 V2 中；几何/空间关系通过视觉表征与动作数据学习。
- **旧 Phase Machine**：不在 V2 中；由 `ProgressHead` + `SubtaskManager` 替代。
- **Low-rank Adapter**：不在 V2 中；动作 MLP 完整可训练。
- **Task ID embedding**：V2 主路径不使用；语言/结构化计划是唯一任务条件。V0
  对照仍可继续使用旧 task-ID 模型。

保留的三个 Roll-JEPA 思想：轻量动作映射、并行 action chunk、动作条件未来潜状态
预测。

## 3. 关键设计决定

### 3.1 语言与结构化字段

- `TaskPlan` 只有 `goal` + 有序 `steps`；第一步不支持并行/前置条件图，先用
  `left/right/both` 与 `handover` 的 `from_arm/to_arm` 表达协同。并行步骤是
  后续任务图扩展。
- 每个子任务生成三个 SigLIP 文本角色短语：`source object`、`target/relation/
  direction`、`skill/arm/goal`（handover 额外包含 from/to arm 与 gripper）。
- `PlanSemanticEncoder` 把角色短语投影到 384 维，加上 role embedding；relation/
  direction 只强化 target token，skill/arm/from_arm/to_arm 只强化 task token。
  这样 source/target/task 的字段归属可审计，而不是把所有字段压进一个向量。
- 角色短语与结构化字段都进入同一融合模块；独立 Task Projection 被移除。
- 真实 SigLIP 权重是固定分辨率 FixRes 格式；其文本 `pooler_output` 取最后一个
  padded 位置，直接用会让短角色短语的表示退化为 pad。V2 `encode_text` 改为
  按 `attention_mask` 手工取 EOS 位置 hidden（并在可用时过 `text_model.head`）。
- 文本编码器在 Stage 1/2 冻结，Stage 3 小学习率训练；冻结阶段可缓存角色短语
  特征，减少重复前向（缓存接口后续加入）。

### 3.2 任务引导融合

- SigLIP 2 ViT-B/16 输出 patch tokens。实际下载的
  `google/siglip2-base-patch16-224`（ModelScope 镜像）是**固定分辨率**权重：
  `config.model_type=siglip`，用 transformers 的 `SiglipModel` 加载，图像输入为
  `[B,3,224,224]`、输出 196 个 patch；`SigLIP2Backbone` 同时支持 NaFlex 的
  `Siglip2Model` 路径（patchified `[B,N,patch_dim]` + mask/spatial_shapes，
  可能 pad 到 256）。由 config 自动选择。
- 融合模块先由可学习 scene query 只看视觉 patch，得到 **task-independent
  scene token**；然后 source/target/task 三个角色 query 对 scene token + patch
  tokens 做 cross-attention，再做角色间 self-attention + FFN，重复 2 层。
- 因此切换 `pick→place` 只改变角色/task 路径，不改变 scene latent；JEPA 的
  scene 目标不会把语义变化误认为物理变化。
- 第一版用软注意力，不硬删除非目标 patch；注意力权重可通过
  `return_attention=True` 输出用于诊断（本版不把“attention 高”当作接地证据）。

### 3.3 双臂状态、动作与 JEPA

- 状态：left 8 / right 8 = 16；共享 MLP 编码到每臂 128，arm identity embedding
  区分左右；最终 `[B,256]`。后续灵巧手替换/扩展 state encoder 与动作输出头，
  共享视觉/语言/动作主干。
- 动作：32×14 联合左右臂关节位置目标，执行前 16 步（配置
  `inference.action_execution_horizon: 16`）；完整 Action MLP 训练，
  夹爪维度 6/13 在动作损失中权重 0.2（与原 RoboTwin 配方对齐）。
- JEPA：world latent = `[scene(384); robot_state(256)] = 640`；32 步动作分 4 组
  每组 8 步（112 维）→ ActionGroupEncoder → 384 维 token；DynamicsPredictor 用
  4 步递推产生 t+8/16/24/32 的预测。V2.0 默认 `horizons: [32]`，只用现有数据
  的 t+32 未来帧监督；多时域需要 t+8/16/24 中间帧（后续数据扩展），模块已支持。
- JEPA 目标默认 `stop_gradient`（对 future world detach）；EMA target encoder
  作为后续消融，不在第一版强行加入。
- 第一版不实现在线 MPC；JEPA 只做训练监督（V2.0），动作搜索留待 V2.1 验证
  非专家动作预测能力后再考虑。

### 3.4 Progress Head 与 SubtaskManager

- `ProgressHead` 输入与动作头相同的 joint latent（包含 scene/source/target/task
  与 robot state）→ 3 类 RUNNING/SUCCEEDED/FAILED + 1 个 completion logit。
- `SubtaskManager` 用概率/阈值 + patience 决定继续、推进、重试或重规划；任何推进、
  重试、完成或重规划都会**清空剩余 action chunk**，避免阶段已切换仍执行旧动作。
- V2.0 的 progress 头是**可训练但默认无监督**：`progress_labels_path: null`，
  `lambdas.progress` 只有在提供标签时才生效。标签需要从专家轨迹子任务边界 +
  失败轨迹/人工抽查得到；RoboTwin 原加载器不直接提供这些标签。

### 3.5 训练策略

- `configs/robotwin_v2.yaml` 给出三阶段起点：
  - Stage 1（epoch 1–3）：SigLIP vision/text 冻结；fusion/state/action/dynamics
    训练；lr 1e-4。
  - Stage 2（epoch 4–12）：vision 最后 4 层 + post-LN 1e-5（vision MAP head
    保持冻结，约 28.35M 可训练参数）；text 冻结；其余 1e-4。
  - Stage 3（epoch 13–24）：vision 全 5e-6、text 全 1e-6、其余 2e-5。
- 这是起点而非验证过的最优设置。`train_v2.py` 已实现按 epoch 阶段切换、分组
  AdamW、warmup+cosine、梯度累积、bf16 autocast、checkpoint/恢复（恢复时优化器
  与 scheduler 按当前 stage 重建，见脚本说明）。
- 第一版总损失默认 action + next_action + 0.5×JEPA；progress 仅在有标签时加入；
  grounding loss 不实现（`lambdas.grounding` 必须为 0，避免无标签强行加入）。

## 4. 文件

| 文件 | 作用 |
| --- | --- |
| [schema.py](schema.py) | 双臂 TaskPlan/Subtask schema、别名、严格校验、plan 表加载 |
| [text.py](text.py) | 角色短语、字段 ID、PlanSemanticEncoder、tokenizer/collate 工具 |
| [backbone.py](backbone.py) | SigLIP 2 双塔、NaFlex vision/text 编码、冻结/解冻 |
| [fusion.py](fusion.py) | 独立 scene query + 角色 cross/self-attention 融合 |
| [state.py](state.py) | 双臂状态编码器（共享权重 + arm identity） |
| [action.py](action.py) | 32×14 双臂 Action MLP |
| [dynamics.py](dynamics.py) | 动作分组编码与多 horizon JEPA 动力学 |
| [progress.py](progress.py) | Progress Head、SubtaskManager、progress 标签工具 |
| [losses.py](losses.py) | masked action loss、JEPA world loss |
| [policy.py](policy.py) | RollJEPAV2Policy、build_v2_policy、归一化与语义输入工具 |
| [checkpoint.py](checkpoint.py) | V2 checkpoint 保存/加载 |
| [data.py](data.py) | 把 RoboTwin frame dataset 包装成当前子任务条件数据集 |
| [image.py](image.py) | 原始 uint8 帧 → SigLIP 2 processor 输入的桥接 |
| [train_v2.py](train_v2.py) | 分阶段解冻训练入口、阶段调度/优化器/scheduler 工具 |
| [smoke_v2.py](smoke_v2.py) | 随机 tiny SigLIP 的端到端前向/反传/checkpoint smoke |
| [probe_siglip.py](probe_siglip.py) | 真实 SigLIP 权重 + V2 policy 的延迟/显存/前向反传探针 |
| [stage_probe.py](stage_probe.py) | 真实 SigLIP 下 stage-1/2/3 单步显存/耗时探针 |
| [results/first_probe_siglip.json](results/first_probe_siglip.json) | 首次真实权重探针的可复现结果记录 |
| [configs/robotwin_v2.yaml](configs/robotwin_v2.yaml) | 第一版参考超参与阶段训练配置 |
| [robotwin_b_split.json](robotwin_b_split.json) | 未验证的 35/5/10 任务划分提案（待真实数据审计后冻结） |
| [plans/](plans/) | 结构化任务计划与标签协议（见 plans/README.md） |
| [tests/](tests/) | CPU 单测（tiny SigLIP，无预训练权重依赖） |
| [ROBOTWIN_AUDIT.md](ROBOTWIN_AUDIT.md) | 现有 RoboTwin 数据/训练/评测接口审计（由审计任务产出） |
| [SIGLIP_AUDIT.md](SIGLIP_AUDIT.md) | SigLIP 2 权重、API、延迟/显存审计（由审计任务产出） |

## 5. 审计摘要与未完成项

### 5.1 已验证事实

- 本机当前**没有** RoboTwin 数据（`data/robotwin`）、缓存、RoboTwin 仿真环境
  （SAPIEN/`ROBOTWIN_ROOT` 均无）或 RoboTwin 参考 checkpoint。已有原始结果
  （Clean 86.32%、Randomized 83.68%）来自旧 ResNet-18 + Task ID 策略，是
  **已见任务上的场景泛化**，不能当作语言零样本基线；其推理器还会忽略
  instruction 并在未见任务名上 `set_task` 报错。详见 `ROBOTWIN_AUDIT.md`。
- 真实 RoboTwin 训练 batch（`.venv` 中 synthetic HDF5 验证）：
  `pixel_values`/`future_pixel_values` uint8 `[B,1,3,240,320]`；
  `action_sequence`/`next_action_sequence` float32 `[B,32,14]`；
  `action_mask`/`next_action_mask` bool `[B,32]`；
  `future_observation_mask` bool `[B]`；`state`/`future_state`
  float32 `[B,1,16]`；`task_id` int64 `[B]`。`t+32` 指 **32 个 retained frames**
  （prepare 已去除静止段中间帧），不是原始仿真步。夹爪坐标 6/13 权重 0.2；
  原损失权重 action=1.0、next=1.0、future=MSE×0.5。动作/状态 min-max 来自
  整个 cache 的统计，35 任务子集必须重建自己的 bounds。
- 50 个 RoboTwin 任务名与 `archives.json` 已审计；全量 archives 约
  225.11 GiB（训练集约 155.5 GiB）。`robotwin_b_split.json` 给出一个
  **未验证的 35/5/10 任务划分提案**（训练/验证/盲测任务不相交，且每个留出
  任务有近邻训练任务），尚需用真实数据审查后才能冻结。
- 仓库目前**没有**结构化任务计划/指令、子任务 ID 或 progress 标签；需要新增
  `plans/` 资产并人工审查。`robots` 加载器已提供 t..t+32 的动作/状态；t+8/16/24
  的中间帧可从现有 cache 派生，但当前 batch 未返回，需要改 loader（解码量约
  2.5×）。
- `transformers 5.24.0` 已提供 `SiglipModel`（固定分辨率）和
  `Siglip2Model`（NaFlex）。实际 ModelScope 权重
  `google/siglip2-base-patch16-224` 的 `config.model_type` 是 `siglip`，是
  **FixRes（旧 SigLIP 格式）**，不是 NaFlex；`Siglip2Model.from_pretrained`
  会因 patch embedding 形状不匹配失败。正确离线路径为 `AutoModel`/`SiglipModel`
  + `AutoProcessor`/`SiglipProcessor`（408/408 权重可严格加载）。权重
  `/home/weiqi/models/SigLIP2-base`（1.5 GB，Apache-2.0）：
  `model.safetensors` SHA-256 `612923381c76ec5a9bed335d1c48827e3f2e506ac31b044b63b2031fadee6a0b`；
  **vision 92,884,224 + text 282,303,744 = 375,187,970 参数（fp32）**。
  固定分辨率预处理：`SiglipProcessor` 输出只有 `pixel_values [B,3,224,224]`
  （mean/std=0.5），320×240 默认直接缩放到 224×224，不保持宽高比；
  letterbox 224×168→224 是可选消融。NaFlex 路径（`Siglip2Model`）才需要
  patchified `[B,N,patch_dim]` + mask + `spatial_shapes`；V2 backbone 自动识别。
  文本编码必须手工 EOS 池化（见 §3.1）；视觉末 4 个 block + post_layernorm
  可训练参数 28,353,024（每 block 7,087,872）。延迟/显存审计见 `SIGLIP_AUDIT.md`。
- 现有 `RobotWinInference` 以 task ID 为条件，不能用 35 任务 checkpoint 评测
  未见任务；V2 需要自己的推理适配器（plan 注册表代替 task ID、SigLIP 预处理、
  Progress 阶段切换与 action chunk 清理、保持 16 步执行长度）。已有旧接口保持
  不动，避免破坏历史复现。

### 5.2 首次真实权重测量（lead 运行，2027-01-01）

命令：

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
.venv/bin/python -m experiments.robotwin_v2.probe_siglip \
  --siglip /home/weiqi/models/SigLIP2-base --device cuda --repeats 3
```

测量条件：加载已审计的 FixRes 权重（fp32 权重，未做 bf16 权重转换）；vision
B=1/4 纯前向与 text（3/12 条角色短语）纯前向，warmup 后取 3 次均值；V2 policy
用随机动作/状态/角色 token，batch=1，stage-1 冻结 vision/text，fp32 forward+
backward（不含 optimizer step）。结果（`results/first_probe_siglip.json`）：

| 项目 | 结果 |
| --- | --- |
| 权重加载 | 2.0 s（缓存后）；vision 92,884,224 + text 282,303,744 = 375,187,970 参数 |
| SigLIP vision 前向 | B=1 **5.54 ms**；B=4 **13.21 ms**；patch tokens `[B,196,768]` |
| SigLIP text 前向 | 3 条角色短语 **4.10 ms**；12 条 **5.60 ms**；输出 `[N,768]` |
| V2 policy 总参数 | **392,054,214**（参数占比最大的是 SigLIP text） |
| stage-1 可训练参数 | **16,866,246**（fusion+semantic+state+action+dynamics+progress） |
| stage-1 forward+backward（B=1, fp32） | **0.369 s**，峰值显存约 **1.56 GB** |
| 端到端 action 输出 | `[1,32,14]`，loss 有限 |

另用一个一次性 stage-step probe（bf16 autocast + AdamW，真实 SigLIP，合成 batch；
包含优化器状态，只测单步；`stage_probe.py`，结果同存于
`results/first_probe_siglip.json`）：

| 阶段 | 可训练参数 | batch | 单步峰值显存 | 单步耗时（warm） |
| --- | ---: | ---: | ---: | ---: |
| stage1（vision/text 冻结） | 16.9M | 8 | ~1.73 GB | ~0.10 s |
| stage2（vision 末 4 层 + post-LN） | 45.2M | 4 | ~2.19 GB | ~0.07 s |
| stage3（全部 392.1M） | 392.1M | 4 | **~5.81 GB** | ~0.14 s |

注意：这些是单步、同图 current/future、合成输入、warm-up 后的测量，不是持续吞吐、
多 worker 数据加载、真实图像预处理或长时稳定性测试；不能当作完整训练预算的最终
结论。但它们确认了：**375M 级 SigLIP + V2 头在 RTX 3080 20GB 上做 batch=4 的
stage-3 单步是可行的**，并且 stage-1/2 显存余量充足。完整 bench 脚本（包含 bf16/
fp32、CPU、vision 末 4 层训练的更长测量）仍在审计目录中，尚未完整运行。

### 5.3 尚未完成（下一阶段）

1. **真实 RoboTwin 数据接入与首轮真实训练**：下载少量任务、运行
   `benchmarks.robotwin.prepare` 构建小 cache，审计语言/技能边界，补齐
   `plans/robotwin_task_plans.json`；在真实缓存上跑 `train_v2.py` smoke。
2. **Qwen 规划器**：旧 Qwen backend 输出旧 schema；需要接入 V2 bimanual planner
   提示词/解析与人工审查（约定输出 `TaskPlan` JSON，不得直接相信模型输出）。
3. **Progress 标签与训练**：需要专家轨迹的阶段边界、失败轨迹和人工抽查；
   目前只提供头、管理器与标签生成工具，尚未在 RoboTwin 上生成标签。
4. **Benchmark A/B/C/D**：旧任务 ID 基线回归、35/5/10 未见任务划分（待审计后
   冻结）、语言改写/反事实、0/1/3/5/10-shot；本轮未运行。
5. **SigLIP 真实权重闭环**：权重已下载并完成 API/参数/冻结审计；下一步运行
   `probe_siglip.py` 取得真实延迟/显存，并在真实数据 cache 上做冻结特征/
   小 batch 训练验证，再扩展到完整训练。本报告不声称未测得的延迟数字。
6. **灵巧手**：本版只做 RoboTwin 双臂夹爪；未来按 §3.3 的共享主干 + 机器人专属
   输入/输出适配扩展，不提前构建未验证的多指控制。
7. **多时域 JEPA、EMA target encoder、在线 MPC**：模块支持多 horizon；数据与
   在线动作搜索留待后续消融。

## 6. 快速验证

```bash
cd /home/weiqi/Roll-JEPA
# CPU 单测（随机 tiny SigLIP，不加载 375M 权重）
.venv/bin/python -m pytest experiments/robotwin_v2/tests -q
# 端到端前向/反传/checkpoint smoke（tiny SigLIP；CPU 或 GPU）
.venv/bin/python -m experiments.robotwin_v2.smoke_v2 --steps 3 --batch-size 2
# 真实 SigLIP 权重 + V2 policy 探针（需要本地权重；不同时跑其他 GPU 任务）
.venv/bin/python -m experiments.robotwin_v2.probe_siglip \
  --siglip /home/weiqi/models/SigLIP2-base --device cuda
```

真实训练（需要先准备数据与 plan 表）：

```bash
.venv/bin/python -m experiments.robotwin_v2.train_v2 \
  --config experiments/robotwin_v2/configs/robotwin_v2.yaml \
  --run_name robotwin_v2_smoke --batch_size 4 --max_batches 2 --stop_epoch 1
```

闭环评测（下一阶段）：需要在 RoboTwin 仿真环境中实现与 `RobotWinInference` 对齐的
V2 推理适配器（文本条件替换 task ID、SigLIP 预处理、Progress Head 阶段切换与
action chunk 清理）；目前没有仿真环境，因此未声称任何闭环结果。
