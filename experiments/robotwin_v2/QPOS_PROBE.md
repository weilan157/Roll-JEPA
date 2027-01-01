# RoboTwin 真实关节 qpos 读取与离线回放采集探测（task-8）

日期：2027-01-02（AWST）  
范围：在已搭好的 RoboTwin 2.0 环境（`/home/weiqi/RoboTwin` @ `5fafb0e`、`/home/weiqi/robotwin_env`，见 `SIM_SETUP_AUDIT.md`）中验证：(1) arm/gripper qpos 的 API 与维度；(2) `click_bell` clean `setup_demo` 后不渲染读取真实 qpos；(3) 用现有 HDF5 `joint_action/vector` 回放并对比实际 qpos 与目标命令；(4) WSL RT 阻塞对纯物理/qpos 采集的影响与每条轨迹耗时；(5) 现有 HDF5 是否含 qpos、若采集需改哪些接口。  
未修改 Roll-JEPA 仓库、V2 数据或 checkpoint；全部脚本/结果在 `/home/weiqi/robotwin_work/` 与 `/home/weiqi/robotwin_logs/`。**未测试策略闭环**；下述 `eval_success=True` 是回放已有专家动作时环境自身的成功判定，不是 V2 rollout 结果。

## 0. 结论摘要

| 问题 | 结果 | 证据 |
| --- | --- | --- |
| 不渲染能否读取左右臂/夹爪 qpos？ | ✅ 能。`setup_demo` 后直接调 `robot.get_*_arm_jointState()` / `get_*_arm_real_jointState()` / `entity.get_qpos()` 即可，无需 `get_obs` | `qpos_probe.json` / `qpos_probe_full.json` / `qpos_probe_seed0.json` |
| HDF5 `joint_action` 是什么？ | 是 **drive target 命令**（`get_*_arm_jointState()` 的 14D 向量：左 6 关节 + 左夹爪归一化 0..1 + 右 6 关节 + 右夹爪归一化），**不是**实测 qpos | 代码 `robot.py:494-505`、`_base_task.py:480-495`；HDF5 无 qpos 数据集 |
| 现有 HDF5 有 qpos 吗？ | ❌ 没有。`data/robotwin_v2_subset/click_bell/demo_clean/data/episode0.hdf5` 仅有 `joint_action/*`、`endpose/*`、`observation/{head,front}_camera/*`、`pointcloud` | `hdf5_info.datasets`（`qpos_like_datasets=[]`） |
| 回放实测 qpos vs 命令差异 | 手臂：drive target 与命令 **完全一致**（max abs 0.0）；实测关节 qpos 与命令最大偏差 **0.00646 rad（≈0.37°）**，12 关节 MAE 0.00077 rad；右臂静止时 9e-6 rad。夹爪：实测归一化 qpos 与命令最大偏差 **0.1818**（命令 0 时实际停在 0.1818，raw qpos 0.0，物理下限 0.0 < 指令 scale 下限 -0.01） | `qpos_probe_full.json.summary`；seed0 同 |
| 维度/单位 | 手臂 6×2 旋转关节，单位 **rad**（URDF `fl_joint1..6`/`fr_joint1..6`，观测值范围约 [-0.6, 2.27] rad）；夹爪命令 2 维为归一化 **[0,1]**（1 开、0 闭），实际夹爪为 prismatic 关节，raw 单位 **m**，URDF 限位 [0, 0.04765] m，scale=[-0.01, 0.045] | `robot_info`；URDF 检查 |
| WSL RT 阻塞是否影响 qpos 采集？ | 纯 qpos 读取 + `take_action(qpos)` 物理/TOPP 路径 **不需要渲染**（seed=100000 回放 80 步，`env.get_obs` 调用次数=0）；但 **成功判定分支会调用 `get_obs()`**（seed=0 精确回放 episode0 时第 63 个动作触发 `eval_success=True` 并调用 `get_obs`，被探针 guard 拦截）；原始数据采集 `_take_picture` 每帧都调 `get_obs` → 必须 RT 渲染 | seed0 日志/JSON |
| 每条轨迹耗时 | `setup_demo` 21.1–27.3 s（cuRobo 初始化占大头，GPU 初始化）；回放 80 个动作 1.77 s（mean 22 ms/步，max 43 ms）；单进程每条 episode 合计 ≈ **23–29 s**（不含图像/视频） | `timings` |
| 最小可行采集方案 | 用 archive 中的 `seed.txt` 恢复每条 episode 的 seed → `setup_demo` → 回放 `joint_action/vector` → 每步读真实 qpos 落盘；或改 `get_obs`/采集接口追加 `joint_qpos` 数据集（见 §4） | §4 |

---

## 1. 代码 API 与维度（`/home/weiqi/RoboTwin/envs/robot/robot.py`）

- `robot.get_left_arm_jointState()` / `get_right_arm_jointState()`（`robot.py:494-505`）：返回 `left_arm_joints` 每个关节的 **`joint.get_drive_target()[0]`**（6 个）+ `get_left_gripper_val()`（归一化命令值），即 **7 维**。`get_left_gripper_val()` 只是 `self.left_gripper_val`（最近一次 `set_gripper` 的归一化命令），不是实测夹爪位置。左右拼接即 HDF5 `joint_action/vector` 的 14D：`[左臂6, 左夹爪, 右臂6, 右夹爪]`（夹爪索引 **6 / 13**，与 V2 训练/`models/losses.py` 一致）。
- `robot.get_left_arm_real_jointState()` / `get_right_arm_real_jointState()`（`robot.py:508-524`）：从 `left_entity.get_qpos()` 取 6 个臂关节的**真实 qpos**（rad），最后一位仍是 `get_left_gripper_val()`（**命令值**，不是真实夹爪 qpos）。返回 7 维 ×2。
- 原始实体 qpos：`robot.left_entity.get_qpos()` / `right_entity.get_qpos()` 各 **38 维**（`len(get_active_joints())=38`）；需用 `active_joints.index(joint)` 映射。臂关节名 `fl_joint1..6` / `fr_joint1..6`；夹爪基座 `fl_joint7` / `fr_joint7`（prismatic，带 mimic 关节 `*_joint8`）。`PhysxArticulationJoint` 没有 `get_qpos()`（探针第一次尝试报 `AttributeError: 'PhysxArticulationJoint' object has no attribute 'get_qpos'`）；必须用 entity 级 qpos（`qpos_probe.py` 已修正）。
- 夹爪真实归一化值：`raw = entity.get_qpos()[active.index(gripper_base_joint)]`；`scale = robot.left_gripper_scale = [-0.01, 0.045]`（m）；`norm = clip((raw - scale[0])/(scale[1]-scale[0]), 0, 1)`。注意 `robot.get_normal_real_gripper_val()`（`robot.py:617-627`）是从 **drive target** 反算，不是从 qpos。URDF 中 `fl_joint7` prismatic 限位 `lower=0 upper=0.04765` → 实际物理下限 0.0 对应 norm=0.1818，而命令 0 映射到 -0.01（低于物理下限），解释了实测夹爪停在 0.1818。
- 臂关节单位：URDF `fl_joint1/2` 为 revolute，limit 写成 `[-10, 10]` rad（占位式宽限位）；动作值如 2.27 rad、-1.39 rad，属 **rad**。`joint.get_limits()` 返回 [-10,10]（SAPIEN 读取 URDF 值，不应当作真实机械限位）。
- HDF5 `endpose`（16D）：`left_endpose`(7) + `left_gripper`(1) + `right_endpose`(7) + `right_gripper`(1)；其中 gripper 字段与 `joint_action/left_gripper` 一致（命令归一化，非实测）。`observation` 下有 `head_camera`、`front_camera`（rgb/intrinsic/extrinsic/cam2world_gl）；`pointcloud` 为空 (T,0)。

探针 `robot_info`：左/右臂关节名、qpos 维度 38、`left_homing=[0]*6`、`right_homing=[0]*6`、gripper_scale 均 [-0.01, 0.045]。

---

## 2. 探针运行与结果

脚本：`/home/weiqi/robotwin_work/qpos_probe.py`（外部；不调用 `env.get_obs`，安装 guard 记录/阻止 `take_action` 成功分支的 `get_obs` 调用；只读 HDF5；`seed`、`steps`、`action-start` 可配）。运行环境变量同 `SIM_SETUP_AUDIT.md`：`VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json`、`LD_LIBRARY_PATH=/usr/lib/wsl/lib:/usr/lib/x86_64-linux-gnu`。

```bash
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json \
LD_LIBRARY_PATH=/usr/lib/wsl/lib:/usr/lib/x86_64-linux-gnu \
/home/weiqi/robotwin_env/bin/python /home/weiqi/robotwin_work/qpos_probe.py \
  --root /home/weiqi/RoboTwin \
  --hdf5 /home/weiqi/Roll-JEPA/data/robotwin_v2_subset/click_bell/demo_clean/data/episode0.hdf5 \
  --seed 100000 --steps 100 --action-start 1 \
  --out /home/weiqi/robotwin_logs/qpos_probe_full.json
```

### 2.1 初始状态（seed=100000，setup_demo 后）

```
setup_demo_s = 21.51（30 步 run）/ 21.13（80 步 run）
env vector_target = [0,0,0,0,0,0, 1, 0,0,0,0,0,0, 1]   # 14D drive target
HDF5 row0         = [0,0,0,0,0,0, 1, 0,0,0,0,0,0, 1]
max |target - row0| = 0.0
left_arm_real  = [-3e-8, -5.7e-7, -4.8e-6, 7.7e-8, 4.6e-7, -8.2e-7] rad
right_arm_real = [-3.3e-8, -5.7e-7, -4.8e-6, 7.7e-8, 4.6e-7, -8.2e-7] rad
left_gripper : raw_qpos 0.04424 m, raw_drive 0.045 m, norm_from_qpos 0.9861, norm_from_drive 1.0
right_gripper: raw_qpos 0.04424 m, raw_drive 0.045 m, norm_from_qpos 0.9861, norm_from_drive 1.0
```

即 `setup_demo` 的 home 状态就是 HDF5 第 0 行；初始真实臂 qpos 几乎为 0（<1e-5 rad），夹爪在张开位（raw 0.0442 vs 指令 0.045）。

### 2.2 episode0 HDF5 内容（`data/robotwin_v2_subset/click_bell/demo_clean/data/episode0.hdf5`）

- `joint_action/vector` (81, 14) float64；`joint_action/{left_arm(81,6), left_gripper(81,), right_arm(81,6), right_gripper(81,)}`；
- `endpose/{left_endpose(81,7), left_gripper(81,), right_endpose(81,7), right_gripper(81,)}`；
- `observation/{head_camera,front_camera}/{rgb (81,) bytes, intrinsic_cv (81,3,3), extrinsic_cv (81,3,4), cam2world_gl (81,4,4)}`；`pointcloud (81,0)`；
- 无 `qpos` 数据集（`qpos_like_datasets=[]`），HDF5 root attrs 为空，**无 seed 字段**；
- 动作范围：左臂 min/max `[-0.596, 0, 0, -1.395, 0, -0.566]` / `[0, 2.273, 2.094, 0, 0.0037, 0]` rad；左夹爪 0..1（37 帧 <0.5，1 次开→闭）；右臂全 0；右夹爪恒 1.0（该 episode 仅左臂动作，`scene_info.json` episode_0 `{a}: left`）。
- **seed 来源**：archive `data/robotwin_v2_archives/click_bell.zip` 内 `click_bell/demo_clean/seed.txt` 内容为 `0 1 2 ... 49`（episode i → seed i）；`scene_info.json` / `instructions/episodeN.json` / `_traj_data/episodeN.pkl` / `video/` 也在 zip 内。当前抽出的 `data/robotwin_v2_subset/...` 只保留 HDF5（data/），没有 seed/scene/instruction 元数据；回放精确场景需从 archive zip 读取 seed。`_traj_data/episode0.pkl` 只存 planner 的 `left_joint_path`/`right_joint_path`（路径规划结果），也**不是**逐帧真实 qpos。
- **与训练 cache 对齐**：`data/robotwin_v2_cache_train/episodes.json` 中 episode0 为 70 个 retained frames（HDF5 原始 81 行；`frames.i32` 首 episode 为 `[0,2,3,...,80]`）。A1 若用历史动作，需要明确用 raw HDF5 81 帧还是 cache retained 70 帧/相应 `action_state.f32`；两者不能混用索引。
### 2.3 HDF5 `joint_action/vector` 回放结果（`env.take_action(action, action_type="qpos")`）

三次真实运行（均不调用 `env.get_obs`，除 seed=0 成功分支被 guard 拦截）：

| run | seed | 回放步数 | setup_demo | 回放总时长 | 每步 dt mean/median/max | 说明 |
| --- | --- | --- | --- | --- | --- | --- |
| A `qpos_probe.json` | 100000 | 30 (rows 1–30) | 21.51 s | 0.95 s | 0.032 / 0.032 / 0.048 s | 只覆盖夹爪仍张开阶段 |
| B `qpos_probe_full.json` | 100000 | 80 (rows 1–80，全 episode) | 21.13 s | 1.77 s | 0.022 / 0.018 / 0.043 s | 完整动作序列，无 success（场景不同） |
| C `qpos_probe_seed0.json` | **0** | 62 完成 + 第 63 步触发 success（共 63 take_action） | 27.31 s | 1.99 s | 0.031 / 0.029 / 0.059 s | 精确原场景；第 63 步 `eval_success=True`，guard 捕获 `get_obs` |

**B（seed=100000，80 步）统计**（`summary`）：

```
command vs drive target absmax: left 0.0, right 0.0       # take_action 设置的目标完全等于命令
real arm qpos - command, left (rad), MAE per joint: [0.00286, 0.00236, 0.00221, 0.00139, 0.00005, 0.00038]
real arm qpos - command, left (rad), max abs per joint: [0.00646, 0.00527, 0.00436, 0.00307, 0.00022, 0.00106]
real arm qpos - command, left overall absmax: 0.00646 rad (≈0.37°)
real arm qpos - command, right overall absmax: 9e-6 rad（右臂静态）
all 12 joints MAE: 0.00077 rad
gripper real-norm - command left : mean +0.0813, absmax 0.1818
gripper real-norm - command right: mean -0.0008, absmax 0.0113
final: take_action_cnt 80, eval_success False, plan_success True, stage_success_tag False
obs_calls 0, errors []
```

**C（seed=0，与 archive `seed.txt` 的 episode0 seed 一致）**：在第 63 个 `take_action` 后 `check_success()` 命中，`eval_success=True`、`stage_success_tag=True`（`final.take_action_cnt=63`）；随后 `take_action` 成功分支调用 `env.get_obs()`，被 probe guard 记录为 `obs_calls=1` 并中断（`errors: ["row 63: success path called env.get_obs (guard fired)"]`）。在未加 guard 的参考 RT 环境里，这一调用会进入 `cameras.update_picture()` → `left_camera.take_picture()` → 命中已知的 `RuntimeError: Vulkan Device is not visible to CUDA`。成功时读取到的夹爪状态：`raw_qpos=0.0`，`raw_drive_target=-0.01`，`normalized_from_qpos=0.1818`，`normalized_from_drive≈0`。其余 62 步统计与 B 接近：left arm max abs 0.00646 rad，right 9e-6 rad，12 关节 MAE 0.00083 rad，left gripper mean +0.0521 / absmax 0.1818。

**夹爪关闭过程的真实跟踪**（B run 片段）：

| row | 命令 left gripper | 实测 normalized(qpos) | raw qpos (m) |
| --- | --- | --- | --- |
| 38 | 0.9246 | 0.9783 | — |
| 40 | 0.7739 | 0.8545 | — |
| 45 | 0.3970 | 0.4815 | — |
| 50 | 0.0201 | 0.1818 | 0.0 |
| 51 | 0.0 | 0.1818 | 0.0 |
| 60–80 | 0.0 | 0.1818 | 0.0 |

结论：手臂关节真实 qpos 与目标命令跟踪良好（最大 ~0.0065 rad），而**夹爪实测 qpos 与归一化命令存在系统性偏差**：命令 0 映射到 raw -0.01 m，但 URDF 物理下限是 0 m，实际停在 norm=0.1818；命令值（`get_*_gripper_val` / HDF5 gripper 字段）不能替代夹爪真实 qpos。若 A2/A3 要学“真实关节 qpos”，必须保存实测夹爪 qpos，并明确归一化口径。

### 2.4 耗时评估

- `setup_demo` = **21.1–27.3 s**（cuRobo planner/CUDA 初始化为主；包含 GPU 使用，但远小于训练）。
- `take_action(qpos)` = **mean 22–32 ms/步**，80 步整段 replay 1.77–1.99 s；读一次左右臂+夹爪真实状态 0.11–0.15 ms。
- 单进程一条 click_bell episode 的 qpos-only 离线回放 ≈ **23–29 s**（setup 占 90%+）；50 条 clean episode 串行约 **19–24 分钟**（未测同一进程复用 env 是否能省 setup；每次 `setup_demo` 都重新初始化机器人/planner）。
- 这是**离线回放已有动作**的耗时，不含图像/视频采集；原始数据采集（`_take_picture` 每帧 `get_obs`）会额外触发 RT 渲染——在 WSL 当前不可用。

---

## 3. WSL RT 阻塞对纯物理/qpos 采集的影响

- **qpos 读取 + 动作回放本身不需要渲染**：B run 80 步 `env.get_obs` 调用 0 次、无任何 `take_picture`，所有真实 qpos 正常读出；`take_action` 内部的 `_update_render()` 只更新 wrist camera pose 和 `scene.update_render()`，不拍照；`render_freq=0` 不创建 Viewer。GPU 仅用于 cuRobo 初始化，物理/TOPP 跟踪在 CPU。
- **但成功分支会要渲染**：`_base_task.take_action` 的每物理步 `check_success()` 命中时设置 `eval_success=True` 并调用 `self.get_obs()`（`_base_task.py:1654-1662`）。C run（seed=0）证明回放专家动作会在第 63 步触发该分支；在 WSL 参考 RT 环境下这会立刻失败。因此 qpos-only 回放/采集在 WSL 必须：
  1. 在 replay harness 中 monkeypatch `env.get_obs`（或在外部副本给 `_base_task` 加 `skip_obs_on_success` 开关），只保留 `check_success()/eval_success/stage_success_tag`；或
  2. 在原生 Linux + NVIDIA Vulkan 主机上运行，允许 `get_obs` 正常拍照。
- 原始数据采集/专家轨迹生成（`play_once` → `move()` → `check_success()` → `get_obs()`；`_take_picture()` 每帧 `get_obs()`）在 WSL 参考 RT 路径均会被卡住；需要同样的 patch/原生 RT 主机。raster 回退（非参考）也未验证。
- **seed 对回放很关键**：seed=100000 时同一段动作未触发 success；seed=0（archive seed.txt）复现了 episode0 的成功事件。HDF5 本身无 seed，需要 archive 的 `seed.txt` / `scene_info.json`（当前 `data/robotwin_v2_subset` 未保留，但 archive zip 仍在 `data/robotwin_v2_archives/`）。

---

## 4. 现有 HDF5 无 qpos：缺口与最小可行采集方案

**已验证缺口**：现有 HDF5 的 17 个数据集里没有 qpos；`joint_action/*` 是 drive target（命令）；`endpose` 是末端位姿；`_traj_data/*.pkl` 是 planner 路径（`left_joint_path`/`right_joint_path` 的 `position/velocity/...`）而非逐帧真实 qpos；因此直接用现有 V2 cache/HDF5 **无法**得到“真实关节 qpos 标签”，只能得到命令标签。

**最小可行方案 A（推荐，改动最小，离线补采）**：外部 replay 采集脚本逐 episode 生成新的 qpos 标签文件（无需改现有 HDF5/cache；不渲染）：
1. 从 `data/robotwin_v2_archives/<task>.zip` 读 `demo_clean|demo_randomized/seed.txt` 得到 episode→seed（click_bell clean 为 0..49；其他任务需核对文件内容）；按需读 `scene_info.json`（物体/臂）与 `instructions/episodeN.json`（若需要语言）。
2. `setup_demo(now_ep_num=ep, seed=seed, is_test=True, **task_options)`；`env.step_lim=limit`。
3. 逐行回放 HDF5 `joint_action/vector[i]`：`env.take_action(row, action_type="qpos")`；harness 中把 `env.get_obs` 换成 no-op/guard 以免 success 时触发 RT；也可只保留 `check_success()` 记录 `eval_success`。
4. 每步后读：`left_arm_real=robot.get_left_arm_real_jointState()[:-1]`、右臂同理；夹爪真实值 `entity.get_qpos()[active.index(gripper_base)]` → 归一化；同时存 `drive_target` 14D、原始夹爪 qpos、`eval_success`、`take_action_cnt`、时间戳。
5. 写新文件（例如每 episode 一个 npz 或按 task 合并的 HDF5 `qpos/{left_arm(6), right_arm(6), left_gripper(1), right_gripper(1), left_gripper_raw(1), right_gripper_raw(1)}` 及 `qpos/vector(14)` 归一化实测向量）；**不要**覆盖原 HDF5/cache；训练读取新字段时保持与 `action_state.f32` 相同的 retained-frame 索引（注意 §2.2 的 81 raw vs 70 retained 差异）。
6. 若需要与训练 V2 同步，建议在 `experiments/robotwin_v2/data.py`/loader 侧按 `frames.i32` 对齐采样，或在新 cache 构建时显式写入 qpos；本次按要求未修改 Roll-JEPA 仓库。

**最小可行方案 B（若要从源头采集“真实 qpos”）**：在 `envs/_base_task.py:get_obs()` 的 `pkl_dic` 增加独立字段（不改动现有 `joint_action` 语义），例如：

```python
# 新字段（真实状态，非命令）
pkl_dic["joint_qpos"] = {
    "left_arm": np.array(self.robot.get_left_arm_real_jointState()[:-1]),   # rad
    "right_arm": np.array(self.robot.get_right_arm_real_jointState()[:-1]), # rad
    "left_gripper_raw": np.array([gripper_raw_qpos(left)]),                  # m
    "right_gripper_raw": np.array([gripper_raw_qpos(right)]),                # m
    "left_gripper_norm": np.array([norm_from_qpos(left)]),                   # [0,1]
    "right_gripper_norm": np.array([norm_from_qpos(right)]),                 # [0,1]
}
```

`envs/utils/pkl2hdf5.py` 的 `create_hdf5_from_dict` 是递归通用的（dict→group，list/np→dataset；rgb 特殊编码），所以无需改 HDF5 写入器；但 **原始数据采集在 WSL 现状下仍被 RT 渲染阻塞**（`_take_picture` → `get_obs` → `take_picture`），必须到原生 Linux GPU 或先解决渲染。若只是在现有离线 HDF5 上补 qpos，方案 A 足够，且已实测可行（不含渲染）。

**补充**：`save_traj_data` 的 `_traj_data/*.pkl` 及 `scene_info`/`seed.txt` 可从 archive 取得；当前 `data/robotwin_v2_subset` 只解出了 `data/`，但 `data/robotwin_v2_archives/*.zip` 仍完整（例如 click_bell.zip 2215 条目，含 seed.txt、scene_info、instructions、_traj_data、video）。

---

## 5. 对 A1/A2/A3 的直接启示

- **A1（历史动作输入）**：HDF5/cache 已有 14D 原始命令（drive target）历史，可直接用于“历史动作”条件；注意 `joint_action` 是命令而非真实 qpos，且 cache 的 `action_state.f32` 只含 retained frames（episode0 70 帧）而 HDF5 是 raw 81 帧；A1 必须与训练 loader 的帧索引/掩码一致（`t..t+31`、尾部 clamp 规则），不要把 raw 与 retained 序列混用。gripper 通道 6/13 是归一化命令 [0,1]，不是实际夹爪开口。
- **A2/A3（真实 qpos 标签或 qpos 输入）**：真实手臂 qpos 可从 `get_*_arm_real_jointState()` 直接读出（rad，7 维含命令式夹爪尾项）；真实夹爪需用 entity qpos + scale 映射；真实 qpos 与命令误差：臂 ≤0.0065 rad（约 0.37°）、夹爪最大 0.18 归一化（物理限位导致）。如果 A2/A3 需要“真实 qpos”做监督/输入，需新增采集并明确是否包含夹爪真值，不能沿用 `joint_action` 的夹爪字段冒充。
- **回放采集可行性**：在已搭好的 WSL 环境中纯 qpos 回放可行（单条 ~23–29 s，80 步 1.8 s），只需要 seed 元数据与 success 分支去渲染 patch；不需要 SAPIEN RT。若还要 RGB 图像/视频，则 WSL 参考 RT 仍阻塞，需原生 Linux GPU 或 raster 回退（未验证、非参考）。
- **不声称闭环**：本次 `eval_success=True` 来自回放专家 HDF5 动作（seed=0），不是 V2 策略 rollout；未测策略成功率。

---

## 6. 局限与未验证

- 仅测 `click_bell` clean `episode0`（81 帧，仅左臂）与 seed 100000/0；未测其他任务、randomized、右臂动作、其他 episode。
- `take_action` 每步只采样一次 qpos（动作结束时）；未逐物理子步记录（`scene.step` 频率 250 Hz）；未测轨迹中更细粒度延迟/跟踪滞后。
- 回放动作与环境原始专家动作不完全等价（TOPP/PD 跟踪误差），因此 seed=0 的 success 虽复现，但不保证所有 episode/其他 seed 一致。
- 方案 A 的独立采集脚本尚未实现为正式采集器（本次仅用 probe 验证单 episode 可跑通并落 JSON）；`_traj_data` 与 archive 元数据的批量解析未展开。
- 未验证 raster 回退下 qpos-only replay；理论上不需要渲染，但未跑。
- 未测试同进程复用 env 的批量采集耗时与内存；未测 50 episodes 批次稳定性。

---

## 7. 复现与产物

- 探针脚本：`/home/weiqi/robotwin_work/qpos_probe.py`（279 行；参数 `--root --hdf5 --seed --steps --action-start --limit --out`）
- 结果：
  - `/home/weiqi/robotwin_logs/qpos_probe.json` + `.log`（seed=100000，30 步）
  - `/home/weiqi/robotwin_logs/qpos_probe_full.json` + `.log`（seed=100000，80 步全 episode）
  - `/home/weiqi/robotwin_logs/qpos_probe_seed0.json` + `.log`（seed=0 精确回放，63 步触发 success / guard）
- 参考环境搭建记录：`experiments/robotwin_v2/SIM_SETUP_AUDIT.md`、`experiments/robotwin_v2/results/sim_setup.json`（Roll-JEPA 仓库内已有；本次未改）
- 复现命令：见 §2 代码块；环境变量 `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json`、`LD_LIBRARY_PATH=/usr/lib/wsl/lib:/usr/lib/x86_64-linux-gnu`（否则 `setup_demo` 在 cuRobo/warp 初始化失败）。
- 未修改：Roll-JEPA 仓库、V2 数据/cache、checkpoint、`.venv`、`.venv-libero`、`/home/weiqi/RoboTwin` 源码。