> **仓库快照说明**：本文件同步自 `/home/weiqi/robotwin_work/RASTER_CLOSED_LOOP.md`（2027-01-02），
> harness 副本在 `experiments/robotwin_v2/raster/`，机器可读运行结果在
> `experiments/robotwin_v2/results/raster_eval/`。报告中的绝对路径是原始运行位置。
> 全部结果来自 `/home/weiqi/RoboTwin-raster` 非参考 raster 渲染，不是 RT benchmark，
> 也不是 V2 策略质量/可用性结论。

# WSL Raster 最小闭环协议验证（task-11）

日期：2027-01-02（AWST）  
**重要声明：本文所有结果来自 `/home/weiqi/RoboTwin-raster` 的 raster 渲染副本（SAPIEN shader dir 从 `rt` 改为 `default`，Mesa lavapipe CPU Vulkan），属于非参考渲染。任何 `eval_success`、步数、动作数值仅用于开发/协议验证，不是 RT benchmark 结果，也不能推断 V2 策略在参考 RT 模拟器上的可用性或成功率。**
范围：验证 raster 副本能真实渲染 320×240 head/front 相机并跑通 setup/get_obs/take_action；写最小闭环 harness 验证观测接口、V2Inference 16 步 action queue、动作执行、`eval_success`/step limit 读取；用 expert HDF5 回放和现有 A1 checkpoint 做 1-trial click_bell 协议 smoke；A2 30D 观测接口阻塞点确认。未修改 Roll-JEPA 现有数据/cache/checkpoint（仅外部 `robotwin_work/`、`robotwin_logs/` 与既有 raster worktree；repo 内可选文件未创建）。

产物：
- 报告：`/home/weiqi/robotwin_work/RASTER_CLOSED_LOOP.md`（本文件）
- 机器可读汇总：`/home/weiqi/robotwin_work/raster_closed_loop_summary.json`
- 运行原始 JSON：`raster_obs_probe.json`（`robotwin_logs/`）、`raster_closed_loop_expert.json`、`raster_closed_loop_v2_a1.json`（`robotwin_work/`）
- 图像：`robotwin_work/raster_images/`（head/front/left/right 与 trial 帧）、`robotwin_logs/raster_cl_*`、`raster_obs_*`
- 日志：`robotwin_logs/raster_probe_first.log`、`raster_obs_probe.log`、`raster_closed_loop_expert.log`、`raster_closed_loop_v2_a1.log`、`test_v2_a2_cpu.log`

## 0. 结论摘要

| 项目 | 结果 | 证据 |
| --- | --- | --- |
| raster 是否真实渲染（非空白/结构正确）？ | ✅ 是。4 个相机均渲染 240×320×3 uint8 真实场景；head/front 目视可见铃铛/桌面/机械臂；head mean 229.98/229.25/229.27、std 27.6/28.3/28.2、351 种颜色 | `raster_obs_probe.json`、`raster_images/` |
| 是否跑通 setup / get_obs / take_action？ | ✅ 是。`setup_demo` 24.64 s；4 相机 `get_obs` 首次 22.96 s、二次 6.11 s；`take_action(qpos)` 正常推进物理 | `raster_obs_probe.json` |
| reset 语义？ | RoboTwin 无可用 gym `reset()/step()`；reset 等价 = `env.close_env()` + `env.setup_demo(...)`；同一 env 对象第二次 setup **0.152 s**，`take_action_cnt=0`、`eval_success=False`；两次 trial 的 step 0/16/32 帧 PNG **md5 完全相同**（确定性重置） | `raster_closed_loop_expert.json` |
| 观测接口？ | `obs = env.get_obs()` → `observation.{head_camera,front_camera,left_camera,right_camera}`（全相机）或仅 head（camera speedup）；`head_camera.rgb` = HWC uint8 RGB **240×320×3**；`endpose` 16D（left_endpose7+left_gripper+right_endpose7+right_gripper）；`joint_action.vector` 14D；`pointcloud` 空 | `raster_obs_probe.json`、harness `obs_log` |
| 16 步 action queue？ | ✅ 验证：仅 queue 空时 `get_obs`，refresh 发生在 `take_action_cnt = 0,16,32,48`；首个动作后 `queue_after=15`；新 chunk 起点 = 动作 1/17/33/49；obs 总调用 = loop refresh + 成功分支内部 1 次（expert trial2：4+1=5，一致性 True） | 两个 harness JSON |
| 动作执行/eval_success/step limit？ | ✅ 验证：expert 回放 limit=40 时恰停在 40 步且 `success=False`；limit=350 时在第 **63** 步 `eval_success=True` 并停止（与参考物理回放一致）；`plan_success=True`、`stage_success_tag=True`、`check_success()` True；`env.step_lim` 从上游默认 400 被 harness 正确覆盖为 40/350 | `raster_closed_loop_expert.json` |
| A1 checkpoint (V2Inference) 1-trial protocol smoke？ | ✅ 跑通（raster 非参考）：`full_v2_prev_action_no_language/best.pt`，CPU 加载 10.54 s，49 步后 `eval_success=True`（raster 协议证据，**不是** RT/策略结论）；4 个 chunk、所有动作 finite；policy 总耗时 1.11 s；step 均值 0.064 s（成功步 1.544 s 含内部渲染） | `raster_closed_loop_v2_a1.json` |
| A2 30D 观测 | ✅→（后续 §8）lead 已在未提交的 `V2Inference` 实现 `robot_state_and_qpos`：A2/A3（`per_arm_dim=15`）接受 `observation["state30"]` 或 `observation["qpos"]`；harness 每次刷新附加 `state30`/`qpos` 后，**两个 A2 旧时序 checkpoint 的 1-trial 均成功执行**（primary 48 步 success，no_language 350 步 limit 内无 success）；仅 raster 协议验证，非 RT benchmark/策略质量结论 | 见 §8、`raster_closed_loop_v2_a2*.json` |
| 与参考 RT 差异 | shader `default`（raster）替代 `rt`（SAPIEN 光线追踪+OIDN）；无 RT 阴影/降噪；与 HDF5 RT row0 帧比：raster mean ≈230 vs RT ≈243–246，像素 MAE ≈14.8/255，几何结构一致但光照/阴影域差显著；**policy 在 raster 上的成功不代表 RT** | `raster_obs_probe.json`、图像 |
| 参考 RT 闭环 | ❌ 仍阻塞（WSL 无 NVIDIA Vulkan ICD，`Vulkan Device is not visible to CUDA`），见 `SIM_SETUP_AUDIT.md` | 之前 task 证据 |

## 1. Raster 环境、变量与命令

- 副本：`/home/weiqi/RoboTwin-raster`（git worktree，HEAD `5fafb0efb7bab9678796642b05a8939ca1068a47`，与参考 checkout 同版本；`assets` 与 `envs/curobo` 软链到 `/home/weiqi/RoboTwin`；`envs/_base_task.py:215` 将 `set_camera_shader_dir("rt")` 改为 `"default"`，并移除了 `set_ray_tracing_samples_per_pixel(32)` / `path_depth(8)` / `denoiser("oidn")` 三行 RT 配置）。git status 显示 `M envs/_base_task.py`、assets 软链替换 `_download.py/files`，其余无关。
- 必需环境变量（与参考环境相同，另有针对性）：
  ```bash
  export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json     # Mesa lavapipe (CPU Vulkan) 初始化 SAPIEN renderer
  export LD_LIBRARY_PATH=/usr/lib/wsl/lib:/usr/lib/x86_64-linux-gnu # warp/cuRobo 找到 WSL libcuda（setup_demo 必需）
  ```
  `VK_ICD_FILENAMES` 指向 lvp 后 `sapien.render.get_device_summary()` 为 `llvmpipe (LLVM 22.1.2, 256 bits), cudaId -1, rayTrace 1, cudaMode -1`——**渲染在 CPU，GPU 仅用于 cuRobo 初始化**（nvidia-smi 观测运行后 ~3.8 GB used）。
- 运行命令（harness 必须从 raster root 启动/以 chdir 进入，确保加载的是 raster 的 `envs/_base_task.py`）：
  ```bash
  export ROBOTWIN_ROOT=/home/weiqi/RoboTwin-raster VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json \
         LD_LIBRARY_PATH=/usr/lib/wsl/lib:/usr/lib/x86_64-linux-gnu
  cd /home/weiqi/robotwin_work
  # 全相机观测探针
  /home/weiqi/robotwin_env/bin/python raster_obs_probe.py
  # expert HDF5 回放闭环协议 smoke（两个 trial：limit 40 后 reset，再 limit 350）
  /home/weiqi/robotwin_env/bin/python raster_closed_loop.py --action-source expert \
    --seed 0 --limits 40 350 --execution-horizon 16 --save-images \
    --out /home/weiqi/robotwin_work/raster_closed_loop_expert.json
  # A1 checkpoint 策略协议 smoke（1 trial，limit 350，CPU policy）
  /home/weiqi/robotwin_env/bin/python raster_closed_loop.py --action-source v2 \
    --checkpoint /home/weiqi/Roll-JEPA/checkpoints/robotwin_v2/mini_ablations/full_v2_prev_action_no_language/best.pt \
    --seed 0 --limits 350 --execution-horizon 16 --policy-device cpu --save-images \
    --out /home/weiqi/robotwin_work/raster_closed_loop_v2_a1.json
  ```
- 关键实现：`install_camera_speedup(["head_camera"])`（来自 `benchmarks/robotwin/cameras.py`，在 harness 内调用）仅渲染 head；全相机模式不调用 speedup。harness 未修改任何 repo 文件。

## 2. Raster 渲染验证（全相机与速度）

`raster_obs_probe.py`（seed=0，click_bell clean，未加 camera speedup）：

| 相机 | rgb shape | dtype | mean (R,G,B) | std | 颜色数 | 备注 |
| --- | --- | --- | --- | --- | --- | --- |
| head_camera | 240×320×3 | uint8 | 229.98 / 229.25 / 229.27 | 27.62 / 28.30 / 28.18 | 351 | 对应铃铛俯视场景，与 HDF5 RT row0 结构一致 |
| front_camera | 240×320×3 | uint8 | 216.99 / 211.50 / 211.54 | 27.85 / 29.32 / 29.07 | 639 | 铃铛近景，目视正常 |
| left_camera | 240×320×3 | uint8 | 224.52 / 219.21 / 219.21 | 16.05 / 20.42 / 20.42 | 48 | wrist，偏亮 |
| right_camera | 240×320×3 | uint8 | 223.95 / 218.68 / 218.68 | 15.86 / 20.22 / 20.22 | 40 | wrist，偏亮 |

- `get_obs` 计时（全 4 相机）：**首次 22.96 s**（shader 编译/初始化），**第二次 6.11 s**（稳态）；两次 head 帧 MAE = 0.0（静态场景确定）。
- 加入 `install_camera_speedup(["head_camera"])` 后：`obs["observation"]` 仅含 head rgb（`rgb_cameras=['head_camera']`），稳态渲染 **1.49–1.65 s/帧**；首次（进程内首次渲染）约 **7.1–17.7 s**（expert run 7.1 s；v2 run 因已加载 policy 为 17.7 s；shader/缓存/CPU 竞争导致波动）。4 相机稳态 6.11 s 与 head 稳态 ~1.5 s 说明其余相机各约 1.5 s。
- 与参考 RT 帧对比（HDF5 `click_bell/demo_clean/data/episode0.hdf5` 的 `observation/head_camera/rgb[0]`，seed0；按 RoboTwin legacy 解码约定取 RGB）：raster head mean ≈ (229.98,229.25,229.27)，RT 帧 mean ≈ (242.98,242.50,246.27)，**像素 MAE ≈ 14.77/255**；结构上铃铛/桌面/机械臂几何位置一致，但 raster 无 RT 阴影与 OIDN 降噪、整体更暗/对比不同，且 RT 帧里更清晰的投影阴影在 raster 中缺失或模糊（图像见 `raster_images/obs_probe_head.png`、`obs_probe_front.png` 与参考 `hdf5_head_decoded_bgr2rgb.png` 对照）。
- 状态/几何一致（与渲染无关）：raster env 初始 `endpose` 与 HDF5 row0 一致（left `[-0.2979,-0.3138,0.942,0.7,-0,-0,0.7141]`、right `[0.3064,-0.3128,0.941,0.7036,-0,-0,0.7106]`、gripper 1.0）；`state_30d` 形状 30、finite、min -0.3138 / max 1.0。
- 结论：raster 是**真实、确定性**渲染，可用作协议/接口开发；但它与 RT 存在明显域差，**不能**用于 benchmark 分数或策略质量结论。
## 3. reset / get_obs / step 语义与观测接口

- **reset**：RoboTwin `Base_Task(gym.Env)` 没有可用的业务 `reset()/step()`（`env.close_env()` 内部 `self.close()` 来自 gym 默认 no-op；不存在 `env.reset()` 重置场景的实现）。实际使用的 reset 等价物是：先 `env.close_env()`（可选，首次无需），再 `env.setup_demo(now_ep_num=trial, seed=0, is_test=True, **task_options)`。已验证：
  - 同一 env 对象第一次 setup **22.369 s**（含 cuRobo 初始化）；第二次 setup **0.152 s**（planner 复用）；
  - 第二次 setup 后 `take_action_cnt=0`、`eval_success=False`、`plan_success=True`，loop 从头执行；
  - trial0 与 trial1 在 `take_action_cnt=0/16/32` 保存的 head 帧 **md5 完全一致**（`d8fb72b3...`、`25776c59...`、`8204cd29...`），说明场景+渲染完全重置。
- **obs**：`env.get_obs()` 返回 `{observation, endpose, joint_action, pointcloud}`：
  - `observation[cam]`：`rgb` (240,320,3 uint8 HWC RGB)、`intrinsic_cv` (3,3)、`extrinsic_cv` (3,4)、`cam2world_gl` (4,4)；全相机模式 4 个相机，speedup 模式只渲染 head（`observation` 中仍有 setup 时创建的相机元数据？实际 speedup 下 `rgb_cameras=['head_camera']`）。
  - `endpose`：`left_endpose`(7)、`left_gripper`(1)、`right_endpose`(7)、`right_gripper`(1)，均为命令式 endpose；与 HDF5 row0 一致。
  - `joint_action`：`left_arm`(6)、`left_gripper`(1)、`right_arm`(6)、`right_gripper`(1)、`vector`(14)（命令值）。
  - `pointcloud`：空 (0,)（clean 配置 depth/pointcloud=false）。
  - **env.get_obs 不包含实测 qpos**；A2 所需 30D 需由外部拼接（见 §5）。
- **step**：`env.take_action(action_14d_float32, action_type="qpos")`；内部 `take_action_cnt += 1`，按 TOPP/PD 执行并逐物理步 `check_success()`；命中时置 `eval_success=True` 并在成功分支内部调用一次 `get_obs()`（因此成功步耗时明显更长，且多一次 obs 调用）。`env.step_lim` 控制最大步数；上游 `_eval_step_limit.yml` 的 click_bell 默认 `400`，harness 覆盖为 `40`/`350`。
- **最小闭环 harness**（`raster_closed_loop.py`，319 行）：每 trial 重置 env + action queue；循环：
  1. `refresh = (len(model.queue)==0)`（expert 用本地 deque），仅 refresh 时调用 `env.get_obs()`（记录渲染耗时、rgb 统计、endpose/obs 键、state30、保存 PNG）；
  2. 从 16 步 queue 弹出一个动作；expert 模式在 refresh 时从 HDF5 `joint_action/vector` 顺序取 16 行（row 1 起；row0 为初始 home，不执行）；
  3. `env.take_action(action, action_type='qpos')`；记录 `queue_after`、动作 min/max/finite、左右夹爪值、step 耗时；
  4. 若 `env.eval_success` 则 break；否则直到 `env.take_action_cnt == limit`；
  5. 结束时读 `eval_success/plan_success/stage_success_tag/check_success()`；通过包装 `env.get_obs` 计数校验“总 obs 调用 = loop refresh 次数 + 成功分支内部 1 次”。
  harness 支持 `--action-source expert|v2`、`--limits`、`--execution-horizon`、`--policy-device`、`--save-images`；V2 模式调用 `V2Inference.step(obs)`，queue 由 `model.queue` 管理，`model.reset()` 每个 trial 重置。

## 4. 闭环协议结果（全部为 raster 非参考）

### 4.1 expert HDF5 回放（`raster_closed_loop_expert.json`，click_bell clean seed0 episode0，81 行专家动作）

| trial | limit | 实际步数 | success/eval_success | refresh steps (`take_action_cnt`) | obs 调用（loop + 内部） | 渲染耗时 (s) | setup / loop | 每步 env 耗时 mean / max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 40 | **40** | **False** / False（step limit 正确截断） | 0, 16, 32 | 3 = 3 + 0（一致） | 7.10, 1.65, 1.611 | 22.369 / 11.764 s | 0.029 / 0.048 s |
| 1 | 350 | **63** | **True** / True（成功即停） | 0, 16, 32, 48 | **5 = 4 + 1**（一致；内部 1 次来自成功分支） | 1.847, 1.494, 1.576, 1.531, 1.577 | 0.152 / 9.813 s | 0.0492 / **1.636 s**（step63 含内部 get_obs） |

- trial1 的第 63 步 `take_action` 内部成功分支调用 `get_obs`（渲染 ~1.58 s），随后 `eval_success=True`；`plan_success=True`、`stage_success_tag=True`、`check_success()` True。这与 task-9 参考物理回放（seed0 回放专家动作在 row 63 触发 success）**一致**，说明 raster 渲染不改变物理/成功逻辑，只是改变观测图像。
- 队列验证：动作 1 后 `queue_after=15`；新 chunk 起点 = 动作 1/17/33/49；obs 仅在这些 chunk 开始前渲染；trial0 在 40 步处停止时 queue 还剩 8 步（未再取 obs）。
- 全部动作执行正常，无异常、无 NaN；日志中无 Vulkan/CUDA/Traceback 错误。

### 4.2 A1 checkpoint 策略 1-trial（`raster_closed_loop_v2_a1.json`，**非参考、非 benchmark**）

- 策略：`V2Inference`（CPU，`full_v2_prev_action_no_language/best.pt`，SHA256 `e25e424cc7cb1b52fd79903f931a731a69049f26e1fc7e81a19e041c1a12c8e5`，`uses_action_history=True`，execution_horizon=16，chunk=32）。加载 **10.54 s**（CPU 1.57 GB checkpoint + SigLIP 本地权重）。
- 运行（limit 350，seed 0）：**49 步**后 `eval_success=True`，`plan_success=True`、`stage_success_tag=True`、`check_success()` True；`take_action_cnt=49`。
  - refresh steps = 0,16,32,48；obs 调用 **5 = 4 loop + 1 内部成功**（一致）；渲染耗时 17.726（首次 shader 编译）、1.511、1.488、1.510、1.494 s。
  - 新 chunk 起点（`queue_after=15`）= 动作 1/17/33/49；49 个动作全部 finite，动作范围 [-1.3563, 2.2499]；第 1 动作 left/right gripper cmd = 0.965 / 0.9898，第 49 动作 = 0.1423 / 1.0018（左夹爪闭合过程）；第 1 个 chunk 预测 0.814 s，后续 ~0.09–0.10 s（policy 总 1.108 s、mean 0.0226 s/step）；env step mean 0.0639 s、max 1.544 s（成功步含内部渲染）。
  - setup 23.969 s、loop 26.745 s、total 50.71 s；命令总墙钟 74 s（含进程启动）。GPU 2.0–3.8 GB（cuRobo；渲染/policy 在 CPU）。
- **结论边界**：A1 策略在 raster 上 step-49 成功仅说明“观测→V2Inference(history)→16 步 queue→take_action→eval_success”协议链路可在 raster 副本上跑通。**这不是 RT benchmark 成绩，也不是策略可用性/质量结论**：① raster 与 A1 训练所用 RT 图像存在明显域差（§2）；② 仅 click_bell clean seed0 单 trial；③ 未在参考 RT 主机验证；④ 不得写入 RT benchmark 主结果。expert 回放的 step-63 成功同样仅为协议验证。

## 5. A2 30D 观测接口状态

- harness 已实现 `build_state_30d(env, obs)`：per-arm 15D = `[endpose(7), gripper_cmd(1), arm_qpos(6), gripper_norm(1)]`，左右拼接 **30D**，与 `V21_P1_QPOS_A2.md` 布局一致；每次 refresh 验证 shape=`[30]`、finite=`True`（sample: min -0.3138 / max 1.0；初始 gripper raw 0.04424 m → norm 0.98612）。该函数只在 harness 内，不修改 env/repo。
- 当前 `env.get_obs()` 不含实测 qpos（需 harness 或后续 A2 接入）；当前 `V2Inference._model_inputs` 仍用 `observation_pose(endpose)` 构造 **16D** state。
- 对 A2 checkpoint `full_v2_prev_action_qpos/best.pt` 的试探（`test_v2_a2_cpu.log`）：`V2Inference` **构造成功**（`A2 LOAD OK 7.1 s`，horizon 16/chunk 32），但一次前向在 `policy.normalize_state` 抛：
  `RuntimeError: The size of tensor a (16) must match the size of tensor b (30) at non-singleton dimension 1`。
  → 以上为 lead 更新 `V2Inference` **之前**的历史阻塞记录；该阻塞已由 lead 在未提交的 `robot_state_and_qpos` 实现解除，harness 已更新为每次刷新给 `model.step` 附加 `state30`/`qpos`，A2 1-trial 结果见 **§8**（仍为 raster 非参考协议验证）。

## 6. 已验证 / 未验证 / 阻塞

**已验证（均有真实运行输出）**
- raster 副本真实渲染 head/front/left/right 四相机 240×320×3 RGB；图像非空白、场景结构正确、静态场景二次渲染 MAE=0.0；head/front 目视正常。
- `setup_demo` → `get_obs` → `take_action(qpos)` 全链路跑通；reset（close_env+setup_demo 同对象）0.152 s、状态清零、帧确定性复现。
- 观测接口字段/形状/类型/单位与 V2Inference 期望一致（head rgb HWC uint8 RGB；endpose 16D 键；joint_action 14D）。
- 16 步 queue 语义（refresh 仅当空；chunk 起点 1/17/33/49；queue_after=15）与 obs 调用一致性。
- expert 回放：limit=40 恰好 40 步无 success；limit=350 在 63 步 success 并停止；`eval_success`、`take_action_cnt`、`plan_success`、`stage_success_tag`、`check_success()`、`env.step_lim` 读取均正确。
- A1 checkpoint `V2Inference` 在仿真 env 中 CPU 加载+前向+16 步 queue+动作执行+eval_success 读取跑通（raster 协议 smoke，非 benchmark）。
- 30D state 可由 env obs + robot 实测 qpos 正确拼接（shape 30 finite）。

**未验证 / 阻塞**
1. **参考 RT 闭环仍不可用**：WSL 无 NVIDIA Vulkan ICD，SAPIEN RT `take_picture` 报 `Vulkan Device is not visible to CUDA`（task-7/9 已有证据）；本 task 的 raster 结果不能替代 RT。
2. **A2 1-trial**：初始阻塞（16D vs 30D）已由 lead 的 `robot_state_and_qpos` 更新解除；raster 非参考协议验证结果见 §8（不是 RT benchmark/策略质量结论，A2 旧时序 checkpoint 单 trial）。
3. 仅 click_bell clean seed0，单 trial；未测其它任务/seed、randomized、多 worker 并发、长步数（350 上限未达到，v2 49 步/expert 63 步）。
4. raster 渲染为 CPU（lavapipe）：首帧 7–18 s（编译），稳态 head ~1.5 s/帧、4 相机 ~6.1 s/帧；仅适合开发协议验证，不适合大规模 benchmark；多 worker 并发渲染吞吐未测。
5. `eval_robotwin_roll_jepa.py` 尚未接入 V2 backend/raster 路径；本 harness 为外部独立脚本（未改 repo；可选 repo 文件 `RASTER_EVAL*.md` 未创建）。
6. A1 在 raster 上 step-49 成功**不得**外推为 RT 成功率或策略性能；raster 域差明显（§2）。
7. 未测 A2/A3 的其它 obs（wrist/front 用于策略）、未测 progress head（V2Inference progress_enabled=False）。

## 7. 产物与复现

- 脚本：`/home/weiqi/robotwin_work/raster_obs_probe.py`、`/home/weiqi/robotwin_work/raster_closed_loop.py`、`/home/weiqi/robotwin_work/test_v2_a2_cpu.py`
- 结果：
  - `/home/weiqi/robotwin_logs/raster_obs_probe.json`、`raster_obs_probe.log`
  - `/home/weiqi/robotwin_work/raster_closed_loop_expert.json`、`/home/weiqi/robotwin_logs/raster_closed_loop_expert.log`
  - `/home/weiqi/robotwin_work/raster_closed_loop_v2_a1.json`、`/home/weiqi/robotwin_logs/raster_closed_loop_v2_a1.log`
  - `/home/weiqi/robotwin_logs/test_v2_a2_cpu.log`
  - 汇总 JSON：`/home/weiqi/robotwin_work/raster_closed_loop_summary.json`
- 图像：`/home/weiqi/robotwin_work/raster_images/`（`obs_probe_{head,front,left,right}.png`、`expert_t0_step0000.png`、`expert_t1_step0048.png`、`v2a1_t0_step0000.png`、`v2a1_t0_step0048.png`）；原始逐帧在 `/home/weiqi/robotwin_logs/raster_cl_*.png`
- 参考环境审计：`/home/weiqi/Roll-JEPA/experiments/robotwin_v2/SIM_SETUP_AUDIT.md`、`results/sim_setup.json`；qpos 采集：`experiments/robotwin_v2/QPOS_COLLECTION.md`（repo 内既有）
- 未修改：Roll-JEPA 现有数据/cache/checkpoint、参考 `/home/weiqi/RoboTwin` 源码；仅使用既有 raster worktree（`/home/weiqi/RoboTwin-raster`）与外部 work/logs。repo 内可选 `RASTER_EVAL*` 文件未创建；如需入库请告知，我可按当前内容生成。
---

## 8. 后续追加：A2 30D 在线观测接口 1-trial 协议验证（raster 非参考）

日期：2027-01-02（follow-up，task-11 后续）。**本节结果 = raster 非参考渲染 + A2 旧时序 checkpoint（full+history+qpos / no_language+history+qpos）的接口/协议验证，不是 RT benchmark，不构成策略质量结论。** 仅 click_bell clean seed0、limit=350、execution-horizon=16、policy-device=cpu、单 trial。

### 8.1 接口与 harness 改动

- lead 已在（未提交的）`experiments/robotwin_v2/inference.py` 实现 `robot_state_and_qpos(observation)`：当 `policy.state_encoder.per_arm_dim == 15`（A2/A3）时，接受 `observation["state30"]`（30D，per-arm `[endpose7, gripper_cmd, arm_qpos6, measured_gripper_norm]`）或 `observation["qpos"]`（14D 实测 `[left_arm6, left_grip_norm, right_arm6, right_grip_norm]`）；legacy/A1 仍用 16D endpose。`_model_inputs` 调用它并（若存在）传递 `current_qpos`。
- harness `raster_closed_loop.py` 更新：每次 refresh 计算 `build_state_30d(env, obs)`（30D）与 `build_qpos_14d(env)`（14D），新增 `--state-mode state30|qpos|none`；当 model 存在时构造 `obs_for_model = dict(obs)` 并附加 `state30`（或 `qpos`）传给 `model.step(obs_for_model)`；每个 refresh 记录 `state30`/`qpos14` 的 shape/finite、实际传入的 key；并加入模型/环境异常捕获（记录 traceback 摘要，不中断结果落盘）。
- 布局等价性核对：`state30`（harness）与 lead 代码由 `endpose+qpos` 拼出的 30D 完全一致（`[endpose[:8], qpos[:7], endpose[8:], qpos[7:]]`）。本次额外用 `--state-mode qpos` 验证了等价的 14D 路径。
- 运行命令（示例）：
  ```bash
  export ROBOTWIN_ROOT=/home/weiqi/RoboTwin-raster VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json \
         LD_LIBRARY_PATH=/usr/lib/wsl/lib:/usr/lib/x86_64-linux-gnu
  cd /home/weiqi/robotwin_work
  /home/weiqi/robotwin_env/bin/python raster_closed_loop.py --action-source v2 \
    --checkpoint /home/weiqi/Roll-JEPA/checkpoints/robotwin_v2/mini_ablations/full_v2_prev_action_qpos/best.pt \
    --task click_bell --scene demo_clean --seed 0 --limits 350 --execution-horizon 16 \
    --policy-device cpu --state-mode state30 --save-images \
    --out /home/weiqi/robotwin_work/raster_closed_loop_v2_a2.json
  # 第二个 checkpoint 与 qpos 模式只需换 --checkpoint / --state-mode qpos 与 --out
  ```

### 8.2 结果（全部运行成功、无异常）

| 运行 | checkpoint（A2 旧时序） | state-mode | 构造/加载 | 实际步数 | eval_success | refresh steps | obs（loop + 内部） | state 附加 | 动作 finite / 范围 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `raster_closed_loop_v2_a2.json` | `full_v2_prev_action_qpos/best.pt`（SHA `b529a7a3…d5fe`） | `state30` | ✅ 21.01 s；`per_arm_dim=15, num_arms=2, uses_action_history=True, horizon=16, chunk=32` | **48**（limit 350，成功即停） | **True**（plan_success/stage/check_success 均 True） | 0, 16, 32 | 4 = 3 + 1（一致） | **3/3 refresh 传 `state30`**；state30 shape 30 finite（min -0.3138/max 1.0）；qpos14 也每帧 finite | 48/48 finite；[-1.3554, 2.2297] |
| `raster_closed_loop_v2_a2_nolang.json` | `full_v2_prev_action_no_language_qpos/best.pt`（SHA `bbafecd6…b4244`） | `state30` | ✅ 5.30 s；同上 per_arm_dim=15 等 | **350**（达到 limit，未成功） | **False**（plan_success True、check_success False） | 0,16,…,336（共 22） | 22 = 22 + 0（一致） | **22/22 refresh 传 `state30`**；state30/qpos14 全 finite | 350/350 finite；[-1.3323, 2.1338] |
| `raster_closed_loop_v2_a2_qposmode.json` | `full_v2_prev_action_qpos/best.pt`（同 primary） | `qpos`（14D） | ✅ 3.91 s；同上 | **48**（与 state30 模式完全一致） | **True** | 0, 16, 32 | 4 = 3 + 1（一致） | **3/3 refresh 传 `qpos`**（state30 也每帧 finite） | 48/48 finite；[-1.3554, 2.2297]（与 state30 模式相同） |

其他计时/资源（raster、CPU policy）：
- primary：setup 29.679 s（首 trial 冷启动；首 obs 渲染 18.434 s）、loop 26.625 s、total 56.30 s；obs render [18.434, 1.668, 1.799, 1.854] s；env step mean 0.078 s / max 1.898 s（step48 成功步含内部渲染）；policy 总 0.759 s（mean 0.0158 s/step）。
- no_language_qpos：setup 28.996 s、loop 60.323 s、total 89.32 s；obs render 首次 6.177 s、稳态 1.66–1.89 s（22 帧）；env step mean 0.0343 s / max 0.093 s；policy 总 3.501 s（22 个 chunk）；check_success_now False。
- qposmode：setup 28.203 s、loop 15.254 s、total 43.46 s；obs render 首次 6.622 s、后续 ~1.74 s；env step mean 0.0785 / max 1.793 s；policy 总 1.155 s。
- 三次运行均 **0 exception / 0 traceback**（`fatal=None, error=None`）；GPU 观测 3.8–6.0 GB（cuRobo；raster 渲染与 policy 在 CPU）。`env.step_lim` 从默认 400 被 harness 覆盖为 350；no_language 运行精确停在 350 步验证 step limit；primary/qposmode 在 48 步 success 提前停止验证 `eval_success` 读取。

### 8.3 关键结论与边界

- **A2 30D 在线接口可用（raster 协议层面）**：`V2Inference` 以 `per_arm_dim=15` 构造成功；`state30`（30D）与 `qpos`（14D）两种观测路径都在每次刷新被 harness 正确传入；所有动作 finite；无异常。`state30` 路径与 `qpos` 路径在 primary checkpoint 上产生相同的 48 步轨迹与相同动作范围，说明 lead 的两种接口构造在本 trial 等价。
- **A2 旧时序 checkpoint 结果只作协议观察**：primary（full+history+qpos）在 raster 上第 48 步触发 `eval_success`；no_language（no_language+history+qpos）在 350 步 limit 内未触发（精确停在 350，`eval_success=False`）；qposmode 与 primary 相同第 48 步 success。**这些不是 RT benchmark 成绩，不构成策略质量排序/可用性结论**：raster 与训练用 RT 图像存在域差（§2）、仅 click_bell clean seed0 单 trial、A2 旧时序 checkpoint（非新 B3/B4 因果时序）、CPU 单进程。不得写入 RT benchmark 主结果。
- A3/新 checkpoint（如 lead 后续通知）可复用同一 harness：新 A2/A3 30D 接口已由 `--state-mode state30`（或 `qpos`）覆盖；若 A3 引入 `current_qpos` 额外输入，lead 的 `robot_state_and_qpos` 已返回对应 qpos，harness 无需再改（只需换 checkpoint/out）。
- 本 follow-up 未修改 Roll-JEPA 数据/cache/checkpoint/源码；新增/更新仅外部 `robotwin_work/` 与 `robotwin_logs/`。repo 内可选 `RASTER_EVAL*` 文件仍未创建；lead 的未提交改动（inference/policy/dataloader 等）仅被只读加载。

---

## 9. 后续追加：A3 causal/relative 在线推理路径 1-trial 协议验证（raster 非参考）

日期：2027-01-02（follow-up #2）。**本节 = raster 非参考渲染 + B3/B4 causal 协议 checkpoint（relative arm + 独立夹爪头；B4 另有事件头，推理仅用命令头）的接口/协议验证；click_bell clean seed0、limit=350、execution-horizon=16、policy-device=cpu、单 trial。不是 RT benchmark，不构成策略质量或成功率结论；不得写入 RT benchmark 主结果。**

### 9.1 验证的 A3 在线推理特性与 harness 改动

- lead 未提交的 `V2Inference` 新增/生效的 causal 推理逻辑：`history_at_start = (dataset.action_shift == 1)`；每 episode 首决策 `_initial_previous_action(observation)` 从 `observation["previous_action"]` 或 `observation["joint_action"]["vector"]`（env 当前 drive target，14D）seed `previous_action` 且 `previous_action_mask=True`；之后用 `step` 自己执行的动作；`robot_state_and_qpos` 对 `per_arm_dim=15` 从 `observation["state30"]` 返回 30D state + 14D `current_qpos`；policy 的 `relative_arm` 动作头用 `current_qpos` 把相对臂动作还原为绝对命令，夹爪为独立头（B4 事件头仅训练/诊断用，推理走命令头）。
- harness 本轮新增只读观测/记录（不改 `V2Inference`）：
  - 包装 `model._model_inputs`，在每次实际预测时记录：`take_action_cnt`、`history_at_start`、`has_previous_action`、`previous_action_mask`、`previous_action_absmax`、`seed_vs_joint_action_vector_absmax`（首决策 previous_action 与 env `joint_action.vector` 的最大差）、`state_shape`、`has_current_qpos`/`current_qpos_shape`、`obs_has_state30`/`obs_has_joint_action`；
  - refresh 时在 obs_log 记录 `joint_action_vector`（14D env drive target）；trial 结束汇总 `first_decision_history`、`all_decisions_previous_action_mask_true`、`all_decisions_have_current_qpos`、`num_predictions`、`model_inputs_log`；
  - 模型/环境异常均 try/except 记录 traceback；`--state-mode state30` 每次 refresh 把 `state30` 附加到 `obs_for_model`（同 §8）。
- 运行命令（B3；B4 仅换 `--checkpoint` 与 `--out`）：
  ```bash
  export ROBOTWIN_ROOT=/home/weiqi/RoboTwin-raster VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json \
         LD_LIBRARY_PATH=/usr/lib/wsl/lib:/usr/lib/x86_64-linux-gnu
  cd /home/weiqi/robotwin_work
  /home/weiqi/robotwin_env/bin/python raster_closed_loop.py --action-source v2 \
    --checkpoint /home/weiqi/Roll-JEPA/checkpoints/robotwin_v2/mini_ablations/B3_causal_split_no_language/best.pt \
    --task click_bell --scene demo_clean --seed 0 --limits 350 --execution-horizon 16 \
    --policy-device cpu --state-mode state30 --save-images \
    --out /home/weiqi/robotwin_work/raster_closed_loop_v2_b3.json
  ```

### 9.2 结果（B3 与 B4 均运行完成、无异常/traceback）

| 项目 | B3 `B3_causal_split_no_language/best.pt` | B4 `B4_causal_event_no_language/best.pt` |
| --- | --- | --- |
| checkpoint SHA256 / mtime | `6aabe0a3…7c20` / 11:18（1,576,380,097 B） | `6eb41564…b37` / 11:09（1,679,664,363 B；**运行期间 B4 训练仍在写 checkpoint_epoch_2.pt@11:25 → 此为 interim best，若需最终 B4 可训完复跑**） |
| 构造/加载 | ✅ 18.09 s；`per_arm_dim=15, num_arms=2, uses_action_history=True, history_at_start=True, action_representation=relative_arm, uses_relative_arms=True, uses_split_action_heads=True, horizon=16, chunk=32` | ✅ 10.45 s；同上（B4 另含 event_head，但本推理只用命令头） |
| 步数 / limit | **350**（恰好达到 limit，未 success） | **350**（恰好达到 limit，未 success） |
| eval_success / plan / stage / check_success_now | **False** / True / False / False | **False** / True / False / False |
| refresh steps（obs） | 0,16,…,336（**22 次**） | 0,16,…,336（**22 次**） |
| obs 调用（loop + 内部） | **22 = 22 + 0**（一致） | **22 = 22 + 0**（一致） |
| state30 附加 | **22/22** refresh 传 `state30`（shape30 finite，自带 qpos14 finite） | **22/22** refresh 传 `state30` |
| 首决策 history | `take_action_cnt=0`，`history_at_start=True`，`has_previous_action=True`，**`previous_action_mask=True`**，`previous_action_absmax=1.0`，**`seed_vs_joint_action_vector_absmax=0.0`** | 同 B3：mask **True**，seed diff **0.0**，prev_absmax 1.0 |
| 后续决策 | 全部 22 次 `previous_action_mask=True`；全部 22 次 `has_current_qpos=True`（shape [1,14]）；decision@take_action_cnt=16/32 的 previous_action absmax=1.26845/1.798，与当时 env joint_action.vector 差 0.0 | 全部 22 次 mask True、全部 22 次 current_qpos True（[1,14]）；22 次预测 |
| 动作 finite / 范围 | 350/350 finite；[-1.2560, 2.0094]（绝对 qpos 量级） | 350/350 finite；[-1.2626, 2.0546] |
| chunk 起点（queue_after=15） | 1,17,33,49,65,81,97,113,129,145,…（16 步/块） | 1,17,33,49,65,81,… |
| 首/末动作 | 首：lg 1.0002 / rg 1.0018，queue_after 15，step 0.261 s，policy 1.686 s；末（step350）：lg -0.0022 / rg 0.9988，queue_after 2，step 0.016 s | 首：lg 0.9961 / rg 0.9914，queue_after 15，step 0.089 s，policy 0.176 s；末（step350）：lg 0.0075 / rg 0.9973，queue_after 2，step 0.018 s |
| 计时 | policy load 18.09 s；setup 32.664 s、loop 75.704 s、total 108.37 s；render 首次 23.341 s、稳态 1.61–1.87 s（22 帧）；env step mean 0.0193 / max 0.261 s；policy 总 4.761 s | policy load 10.45 s；setup 33.653 s、loop 54.316 s、total 87.97 s；render 首次 8.053 s、稳态 1.64–1.76 s；env step mean 0.0172 / max 0.089 s；policy 总 2.99 s |
| 异常 | 无（fatal None, error None, 日志无 Traceback/Vulkan/CUDA error） | 无（同上） |

（命令总墙钟：B3 154 s、B4 117 s，含进程启动与 policy 加载。raster 渲染/策略均在 CPU；GPU 仅 cuRobo 初始化。）

### 9.3 结论与边界

- **A3 在线推理路径在 raster 上跑通**：B3/B4 均能由 `V2Inference` 构造（`per_arm_dim=15`、`history_at_start=True`、`relative_arm`、split heads）并在 16 步 queue 下执行 350 步；**causal 首决策 previous_action 被正确 seed**（`previous_action_mask=True`，且与 env `joint_action.vector` 逐值差 0.0），之后每次决策 mask 均为 True；`state30` 22/22 注入、`current_qpos` 22/22 传入（shape [1,14]）；相对臂动作被还原为绝对 qpos 命令（动作范围与 A2 绝对命令同量级），全部 finite；`step_lim` 350 被正确执行，无异常/traceback。
- **未在 350 步内触发 eval_success**（B3、B4 均 `eval_success=False`，停在 350 limit）。这仅是 **单 trial、click_bell clean seed0、raster 非参考渲染、B3/B4 causal 协议 checkpoint** 的协议观察，**不能**推断 B3/B4 在 RT 上的成功率/优劣/可用性，也不是 RT benchmark 成绩；raster 与 RT 图像存在域差（§2），且 B4 使用的是运行时的 interim best（mtime 11:09，训练仍在写 epoch2）。如需最终 B4 对照，等 B4 训练结束后重跑同一命令即可（无需改 harness）。
- B4 的 event head 仅训练/诊断使用，推理只用命令头（lead 已说明）；本次未验证事件头输出。B3/B4 均未在参考 RT 主机上运行；参考 RT 闭环仍受 WSL Vulkan-CUDA 互操作阻塞（见 `SIM_SETUP_AUDIT.md`）。
- 本节未改 Roll-JEPA 数据/cache/checkpoint/源码；仅新增外部运行 JSON/logs/图像，并更新 `raster_closed_loop_summary.json`（新增 `a3_causal_interface_runs`）与 `robotwin_work/raster_images/`（`v2b3_*`、`v2b4_*`）。repo 内 `experiments/robotwin_v2/RASTER_CLOSED_LOOP.md` 为他人复制版本，本次未改（外部文件为准或由 lead 同步）。
