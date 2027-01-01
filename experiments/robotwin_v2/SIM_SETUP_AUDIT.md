# RoboTwin 2.0 仿真评测环境搭建审计（Roll-JEPA V2）

日期：2027-01-02（AWST）  
范围：在 WSL2（Ubuntu-26.04，RTX 3080 20GB，driver 616.92）上，从零搭建 RoboTwin 2.0 闭环评测所需的最小环境、资产与验证脚本；**只写外部目录**（`/home/weiqi/RoboTwin*`、`/home/weiqi/robotwin_env`、`/home/weiqi/robotwin_work`、`/home/weiqi/robotwin_logs`、`/home/weiqi/robotwin_assets`），Roll-JEPA 主仓库仅新增本文件与 `results/sim_setup.json`，未改训练/模型/结果/README/`.venv`/`.venv-libero`。  
机器可读状态：`experiments/robotwin_v2/results/sim_setup.json`（同目录）。下文所有数字均来自真实命令输出，日志在 `/home/weiqi/robotwin_logs/`。

---

## 0. 结论（TL;DR）

| 项目 | 状态 | 证据 |
| --- | --- | --- |
| RoboTwin 2.0 仓库（冻结 commit） | ✅ 已获取 | `/home/weiqi/RoboTwin` HEAD=`5fafb0efb7bab9678796642b05a8939ca1068a47`，与 `benchmarks/robotwin/check_env.py` 的 `SIMULATOR` 常量一致 |
| 独立 Python 3.10 环境 | ✅ 已建 | `/home/weiqi/robotwin_env`，Python 3.10.22，torch 2.4.1+cu121，SAPIEN 3.0.0b1，pytorch3d 0.7.8，cuRobo 0.7.8（pinned `ebb7170`） |
| 最小 clean 资产 | ✅ 已装（clean 用） | `objects.zip` 3.74 GB、`embodiments.zip` 0.22 GB 解压（objects 4.4 GB、embodiments 901 MB）；`background_texture.zip` 10.97 GB **未下载**（clean 不需要） |
| 上游 `script/test_render.py`（`Sapien_TEST`） | ✅ 在 lavapipe 下 **Render Well**；❌ 无覆盖时 Render Error | `test_render_lavapipe.log` / `test_render_default.log` |
| `python -m benchmarks.robotwin.check_env`（仓库脚本） | ✅ **通过**（需 `VK_ICD_FILENAMES=.../lvp_icd.json`） | `check_env_pass_lavapipe.log`：`Loaded MotionGen CuroboPlanner pytorch3d._C NVIDIA GeForce RTX 3080` → `Render Well` → `RoboTwin environment check passed` |
| 参考 RT 路径下 `click_bell` clean `setup_demo` | ✅ 成功（23.87 s，cuRobo 初始化在 RTX 3080） | `env_probe_reference.log` |
| 参考 RT 路径下 `env.get_obs()` | ❌ **阻塞**：`Vulkan Device is not visible to CUDA` | 第一次 `left_camera.take_picture()` 抛 `RuntimeError` |
| 参考闭环 rollout / 任何成功率数字 | ❌ **未执行 / 不声称** | 被上述 RT 渲染阻塞 |
| V2 `V2Inference` 在仿真环境内加载 + CPU 前向 | ✅ 已实测 | `test_v2_cpu.log`：加载 19.9 s，预测 0.5 s，chunk `(32,14)` finite，`step` 返回 `(14,)`、queue=15 |
| V2 `click_bell` 最小闭环 rollout | ❌ 未执行 | 外部 harness 已写但未验证；无任何成功/失败结果数字 |
| Raster 回退工作副本（非参考渲染） | ⚠️ 已准备，**未验证** | `/home/weiqi/RoboTwin-raster`，shader `default`；仅供协议 smoke，不能当作 benchmark |

**一句话**：环境、依赖、资产、版本校验、SAPIEN renderer 创建和 SAPIEN-TEST 都已打通，`check_env` 真实通过；但 WSL2 没有 NVIDIA Vulkan ICD，SAPIEN 光线追踪相机在 WSL 无法出图（`llvmpipe` 不是 CUDA-visible Vulkan 设备），因此参考闭环评测在 WSL 上无法完成。V2 策略本体与仿真环境的 Python/torch 依赖已证明可兼容（CPU 级实测），下一步要么去原生 Linux GPU 机器跑参考 RT 评测，要么在 WSL 用 raster 回退只做协议验证。

---

## 1. 冻结版本

| 组件 | 版本/commit | 说明 |
| --- | --- | --- |
| Roll-JEPA | branch `experiment/rolljepa-v2`，HEAD `c1c2e33ecb4fed000648dd3a7472bbb391a0b322` | 只读；未改代码 |
| **RoboTwin 2.0** | `5fafb0efb7bab9678796642b05a8939ca1068a47`（`Merge pull request #241 from Tian-Nian/main`） | 由 `benchmarks/robotwin/check_env.py` 与 `ENVIRONMENT.md` 固定；按 SHA 浅抓取。上游 `main` 在 2026-12-01 已是 `11702113eb0ef07d57222e2de88770d020b925c5`（XPolicyLab 重构，无 `script/test_render.py`、无 `envs/curobo` 布局），**不兼容**现有 `eval_robotwin_roll_jepa.py`，未采用 |
| **cuRobo** | `ebb71702f3f70e767f40fd8e050674af0288abe8` | `/home/weiqi/RoboTwin/envs/curobo` 的 git HEAD 固定为该 SHA（供 `check_env` 校验） |
| cuRobo 构建快照 | `89490ddfaac8a56c589bb15ee26d555d1530898b` | `/home/weiqi/curobo_build`，从 pinned 源码复制后本地初始化 git；仅用于绕过 blobless 仓库 `git archive` 卡住的问题；实际安装的 editable 包指向该目录，版本 `nvidia_curobo==0.7.8` |
| pytorch3d | `0.7.8` | 官方预编译 wheel：`pytorch3d-0.7.8-cp310-cp310-linux_x86_64.whl`（20,521,514 B），`https://dl.fbaipublicfiles.com/pytorch3d/packaging/wheels/py310_cu121_pyt241/` |
| V2 checkpoint | `checkpoints/robotwin_v2/mini_ablations/full_v2/best.pt`，1,570,759,323 B，SHA256 `32f7c15ffd61398e3739d235e8f4e4a4835ffee6ad214f5b0e3973d1d6a9a5d3`（mtime 2027-01-02 00:10） | lead 重跑后的当前 best；只读加载，未修改 |

环境（`/home/weiqi/robotwin_env`，Python 3.10.22，`pip check`：`No broken requirements found`）：

```
torch==2.4.1+cu121        torchvision==0.19.1+cu121     numpy==1.26.4
scipy==1.15.3             sapien==3.0.0b1               mplib==0.2.1
gymnasium==0.29.1         toppra==0.6.3                 open3d==0.18.0
opencv-python==4.11.0.86  transforms3d==0.4.2           trimesh==4.4.3
imageio==2.34.2           h5py==3.15.1                  PyYAML==6.0.3
pillow==11.3.0            warp-lang==1.10.1             yourdfpy==0.0.58
numpy-quaternion==2024.0.13 scikit-image==0.25.2       omegaconf==2.3.0
pytorch3d==0.7.8          nvidia-curobo==0.7.8          importlib_resources==7.1.0
transformers==4.51.3      tokenizers==0.21.4            safetensors==0.8.0
huggingface-hub==0.36.2
```

工具链：`/usr/bin/nvcc` 12.4.131（torch 为 cu121；torch cpp_extension 报 minor mismatch 警告但编译成功）、`gcc/g++-13`（系统默认 gcc 15 不用于 CUDA 扩展）、`MAX_JOBS=8`、`TORCH_CUDA_ARCH_LIST=8.6`。  
注：`benchmarks/robotwin/requirements.txt` 原 pin 的 `huggingface-hub==0.25.0` 被 transformers 4.51.3 的依赖升级为 `0.36.2`；这是 V2 所需，已在 `sim_setup.json` 记录。
---

## 2. 环境路径与安装步骤（可复现）

独立目录：

- 仓库：`/home/weiqi/RoboTwin`（`assets/objects`、`assets/embodiments` 已解压；`assets/background_texture/` 空目录）
- 环境：`/home/weiqi/robotwin_env`（7.4 GB）
- 资产压缩包：`/home/weiqi/robotwin_assets`（3.8 GB；`objects.zip`、`embodiments.zip`、`wheels/pytorch3d-...whl`）
- 外部脚本：`/home/weiqi/robotwin_work`；日志：`/home/weiqi/robotwin_logs`
- 未触碰：`/home/weiqi/Roll-JEPA/.venv`、`.venv-libero`

### 2.1 仓库获取（GitHub 慢/不稳）

```bash
mkdir -p /home/weiqi/RoboTwin && cd /home/weiqi/RoboTwin
git init -q && git remote add origin https://github.com/RoboTwin-Platform/RoboTwin.git
git fetch --depth 1 origin 5fafb0efb7bab9678796642b05a8939ca1068a47   # 成功
git checkout -q FETCH_HEAD
```

- full clone `main` 失败（`fatal: early EOF`）；改按 pinned SHA 浅 fetch 成功。
- 网络实测：GitHub HTTPS 可达但慢/偶发 reset；`raw.githubusercontent.com` 单文件需重试；`codeload` ~32 KB/s；`ssh -p 443 git@ssh.github.com` 可认证但大 fetch 超时；HuggingFace 直连超时（000）；`hf-mirror.com` 可达（aria2c 16 连接 ~7 MiB/s）；PyPI/Tsinghua 可达；Aliyun pytorch-wheels 可达（4.4 MB/s）。

### 2.2 Python 环境与依赖

```bash
uv venv --python /home/weiqi/.local/share/uv/python/cpython-3.10.22-linux-x86_64-gnu/bin/python3.10 /home/weiqi/robotwin_env
# torch 从 Aliyun 镜像直接装 wheel（pytorch.org 源下载卡住）
uv pip install --python /home/weiqi/robotwin_env/bin/python \
  --index-url https://pypi.tuna.tsinghua.edu.cn/simple \
  "https://mirrors.aliyun.com/pytorch-wheels/cu121/torch-2.4.1%2Bcu121-cp310-cp310-linux_x86_64.whl" \
  "https://mirrors.aliyun.com/pytorch-wheels/cu121/torchvision-0.19.1%2Bcu121-cp310-cp310-linux_x86_64.whl"
# 其余依赖 = benchmarks/robotwin/requirements.txt 去掉 torch/torchvision
grep -vE '^(torch|torchvision)==' benchmarks/robotwin/requirements.txt > /home/weiqi/robotwin_work/requirements_eval.txt
uv pip install --python /home/weiqi/robotwin_env/bin/python \
  --index-url https://pypi.tuna.tsinghua.edu.cn/simple -r /home/weiqi/robotwin_work/requirements_eval.txt
# pytorch3d 官方 wheel
uv pip install --python /home/weiqi/robotwin_env/bin/python --no-deps \
  /home/weiqi/robotwin_assets/wheels/pytorch3d-0.7.8-cp310-cp310-linux_x86_64.whl
```

SAPIEN/MPLib 两处上游兼容 patch（按 `script/_install.sh` 第 10–48 行的逻辑直接对 site-packages 执行；脚本里 `pip show` 因 PATH 未指向 env 的 pip 而没生效，改为直接用路径 sed）：

```bash
sed -i -E 's/("r")(\))( as)/\1, encoding="utf-8") as/g' \
  /home/weiqi/robotwin_env/lib/python3.10/site-packages/sapien/wrapper/urdf_loader.py
sed -i -E 's/(if np.linalg.norm\(delta_twist\) < 1e-4 )(or collide )(or not within_joint_limit:)/\1\3/g' \
  /home/weiqi/robotwin_env/lib/python3.10/site-packages/mplib/planner.py
```

V2 额外依赖（让 `V2Inference` 能在仿真环境内直接跑）：

```bash
uv pip install --python /home/weiqi/robotwin_env/bin/python \
  --index-url https://pypi.tuna.tsinghua.edu.cn/simple "transformers==4.51.3"
# 选 4.51.3 的原因：V2 backbone.py 顶层同时 import SiglipModel 与 Siglip2Model；
# 4.49.0 没有 Siglip2Model（整条 import 失败，报 "transformers with SigLIP support is required"）。
```

### 2.3 cuRobo（pinned）构建

- 源码先按文件从 raw 下载（184 个源码/配置，2.6 MB；`content/assets/robot` 大网格跳过，ALOHA 用 RoboTwin 自己的资产）。
- `/home/weiqi/RoboTwin/envs/curobo` 用 blobless fetch 得到的 commit/tree 元数据设置 HEAD 为 `ebb7170`；直接在此仓库 `pip install -e .` 会卡在 `setuptools_scm` 的 `git archive HEAD`（promisor 拉缺失网格）。因此复制成 `/home/weiqi/curobo_build`，本地 `git init && commit` 后构建：

```bash
cd /home/weiqi/curobo_build
export MAX_JOBS=8 CC=/usr/bin/gcc-13 CXX=/usr/bin/g++-13 \
  NVCC_PREPEND_FLAGS="-ccbin /usr/bin/g++-13" \
  SETUPTOOLS_SCM_PRETEND_VERSION=0.7.8 TORCH_CUDA_ARCH_LIST="8.6"
/home/weiqi/robotwin_env/bin/python -m pip install -e . --no-build-isolation --no-deps --no-index
# 224 s，成功；日志 /home/weiqi/robotwin_logs/curobo_build2.log
```

构建警告（未阻断）：`The detected CUDA version (12.4) has a minor version mismatch ... PyTorch (12.1)`；`There are no /usr/bin/g++-13 version bounds defined for CUDA version 12.4`。安装后 `import curobo`、`MotionGen`、`CuroboPlanner` 均可导入（`check_env` 已实测）。

### 2.4 资产

- 从 HF 镜像下载（`assets/_download.py` 的 repo `TianxingChen/RoboTwin2.0`，`HF_ENDPOINT=https://hf-mirror.com`，实际用 aria2c 直连镜像）：
  - `objects.zip` 3,737,778,549 B → `/home/weiqi/RoboTwin/assets/objects` 4.4 GB（含 `050_bell` 等 120 个物体）
  - `embodiments.zip` 219,847,741 B → `/home/weiqi/RoboTwin/assets/embodiments` 901 MB（`aloha-agilex` 等）
  - `background_texture.zip` 10,970,687,027 B：**未下载**。`demo_clean.yml` 的 `random_background: false`，`envs/_base_task.py:create_table_and_wall` 只在 `random_background` 为真时读 `assets/background_texture/{seen,unseen}`；clean 场景 `wall_texture/table_texture = None`。但 `benchmarks/robotwin/check_env.py` 会检查 `assets/background_texture` 目录存在——已创建**空目录**使 check_env 通过；`demo_randomized` 需要另下 10.97 GB 压缩包。
- 运行 `python script/update_embodiment_config_path.py`：生成 6 个 `*_tmp.yml → *.yml`；`assets/embodiments/aloha-agilex/curobo_left.yml` 的 `urdf_path` 已变为绝对路径 `/home/weiqi/RoboTwin/assets/embodiments/aloha-agilex/urdf/arx5_description_isaac.urdf`。
- 磁盘占用：`/home/weiqi/RoboTwin` 5.3 GB、`robotwin_env` 7.4 GB、`robotwin_assets` 3.8 GB、`curobo_build` 59 MB；剩余 641 GB。

最小 clean click_bell 资产清单：`assets/objects/050_bell`、`assets/embodiments/aloha-agilex`（含生成的 `curobo_left/right.yml`）、`task_config/{demo_clean,_embodiment_config,_camera_config,_eval_step_limit}.yml`；`description/` 的 JSON 指令模板仅用于旧评测的 `generate_episode_descriptions`（V2 忽略 instruction）。

---

## 3. WSL 运行所需环境变量（重要）

```bash
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json          # 让 SAPIEN 用 Mesa lavapipe 初始化
export LD_LIBRARY_PATH=/usr/lib/wsl/lib:/usr/lib/x86_64-linux-gnu     # 让 warp/cuRobo 找到 WSL libcuda.so.1
```

- 不设 `VK_ICD_FILENAMES`：SAPIEN `_vulkan_tricks` 找不到 `/usr/share/vulkan/icd.d/nvidia_icd.json`，设置 bundled NVIDIA ICD → `SapienRenderer()` 抛 `RuntimeError: failed to find a rendering device`，`Sapien_TEST` 输出 `Render Error`，`check_env` 失败。
- 不设 `LD_LIBRARY_PATH`：`import warp` 只看到 CPU（`Warp CUDA error 100: no CUDA-capable device is detected`），`click_bell.setup_demo` 在 `CuroboPlanner` → `CudaRobotGenerator` 处失败；设 `/usr/lib/wsl/lib` 优先后 warp 显示 `CUDA Toolkit 12.8, Driver 13.4`、`cuda:0 NVIDIA GeForce RTX 3080`，`setup_demo` 成功。
- 即使两者都设，SAPIEN **RT** 相机仍在 `take_picture()` 失败（见 §4.3）。
---

## 4. 验证结果（真实输出）

### 4.1 上游 `script/test_render.py`（`Sapien_TEST`）

```bash
cd /home/weiqi/RoboTwin
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json \
  /home/weiqi/robotwin_env/bin/python script/test_render.py
# → Render Well   (exit 0)
env -u VK_ICD_FILENAMES /home/weiqi/robotwin_env/bin/python script/test_render.py
# → Render Error  (exit 0)
```

`Sapien_TEST` 只创建 renderer/scene，不调用 `take_picture()`；它成功只说明 renderer 能在 lavapipe 上初始化，**不等于**能出图。

### 4.2 仓库 `check_env`（通过）

```bash
cd /home/weiqi/Roll-JEPA
ROBOTWIN_ROOT=/home/weiqi/RoboTwin \
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json \
  /home/weiqi/robotwin_env/bin/python -m benchmarks.robotwin.check_env
# Loaded MotionGen CuroboPlanner pytorch3d._C NVIDIA GeForce RTX 3080
# Render Well
# RoboTwin environment check passed     (exit 0)
```

该脚本依次校验：两个 git revision、7 个包版本（sapien 3.0.0b1 / gymnasium 0.29.1 / numpy 1.26.4 / torch 2.4.1 / torchvision 0.19.1 / mplib 0.2.1 / pytorch3d 0.7.8）、CUDA 可用、`curobo.MotionGen` / `CuroboPlanner` / `pytorch3d._C` 导入、`objects`/`background_texture`/`embodiments/aloha-agilex` 目录、左右 `curobo_*.yml` 的 URDF 存在、`Sapien_TEST()`。全部通过（`background_texture` 为空目录，见 §2.4）。日志：`check_env_pass_lavapipe.log`。

无 `VK_ICD_FILENAMES` 时：`Render Error` → `RuntimeError: SAPIEN render check failed. Check Vulkan and NVIDIA drivers.`（`check_env_novk.log`）。  
首次尝试失败记录（保留证据）：缺 `pytorch3d` metadata（`check_env_attempt1.log`）、缺 `curobo`（`check_env_attempt2.log`）——均已解决。

### 4.3 参考 RT 路径的 `click_bell` clean 环境（setup 成功、get_obs 阻塞）

外部脚本 `/home/weiqi/robotwin_work/env_probe_click_bell.py`（不修改仓库；复刻 `eval_robotwin_roll_jepa.py:task_options` 的 setup 参数，`seed=100000`，`step_lim=350`）：

```bash
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json \
LD_LIBRARY_PATH=/usr/lib/wsl/lib:/usr/lib/x86_64-linux-gnu \
  /home/weiqi/robotwin_env/bin/python /home/weiqi/robotwin_work/env_probe_click_bell.py \
  --root /home/weiqi/RoboTwin --out /home/weiqi/robotwin_logs/env_probe_reference.json
```

实际输出（`env_probe_reference.log`）：

```
torch 2.4.1+cu121 sapien 3.0.0b1 gpu NVIDIA GeForce RTX 3080
sapien devices: GPU: llvmpipe (LLVM 22.1.2, 256 bits) ... cudaId: -1 rayTrace: 1 cudaMode -1
Render Well
Sapien_TEST passed
setup_demo ok {'sapien_test_s': 0.03, 'setup_demo_s': 23.87}
Traceback (most recent call last):
  File ".../env_probe_click_bell.py", line 90, in main
    obs = env.get_obs()
  File "/home/weiqi/RoboTwin/envs/_base_task.py", line 439, in get_obs
    self.cameras.update_picture()
  File "/home/weiqi/RoboTwin/envs/camera/camera.py", line 276, in update_picture
    self.left_camera.take_picture()
RuntimeError: Vulkan Device is not visible to CUDA. You probably need to unset the CUDA_VISIBLE_DEVICES variable. Or you can try other CUDA_VISIBLE_DEVICES until you find a working one.
```

即：`_init_task_env_` 里的场景/机器人/相机/物体/稳定性和 cuRobo planner 全部成功（GPU 规划器初始化），**第一帧观测**在 SAPIEN RT 相机 `take_picture()` 处失败。`play_once()`/expert/`eval_success` 均未执行到。

不设 `LD_LIBRARY_PATH` 时更早失败于 `CuroboPlanner` 初始化：`Warp CUDA error 100: no CUDA-capable device is detected`（同一脚本前一次运行）。

### 4.4 根因分析（Vulkan / EGL / D3D12 / driver）

- `vulkaninfo --summary`：唯一物理设备 `llvmpipe (LLVM 22.1.2, 256 bits)`，`DRIVER_ID_MESA_LLVMPIPE`，CPU 设备；`/dev/dri` 不可用。
- `/usr/share/vulkan/icd.d/` 只有 Mesa ICD（`lvp`, `intel`, `radeon`, `nouveau`, `asahi`, `gfxstream`, `virtio` 等），**没有 `nvidia_icd.json`**；`/usr/lib/wsl/lib/` 有 `libcuda.so.1`、`libd3d12.so`、`libdxcore.so`，但**没有 libvulkan**。
- SAPIEN `_vulkan_tricks.py` 在 `nvidia-smi` 可用且无 `VK_ICD_FILENAMES` 时回退到其 bundled `nvidia_icd.json`（指向 `libGLX_nvidia.so.0`，WSL 不存在）→ `failed to find a rendering device`。
- 强制 `VK_ICD_FILENAMES=lvp_icd.json` 后，renderer 可创建、raster shader（`default`）能出 320×240 图（探针 `render_probe_lavapipe2.log`），但 SAPIEN RT 的 `take_picture()` 需要 **CUDA-visible 的 Vulkan 设备**做 CUDA-Vulkan 互操作；lavapipe `cudaId=-1`，因此报 `Vulkan Device is not visible to CUDA`。这解释了为什么 `check_env`（只创建 renderer）能过，而 `get_obs()`（真正 RT 渲染）失败。
- RoboTwin 官方安装文档的系统支持表亦写明 `WSL / Anything：CPU Sim ✅ / GPU Sim ❌ / Rendering ❌`；本机实测与之一致（GPU 规划/物理可用，RT 渲染不可用）。
- D3D12/Dozen：Mesa 26 的 `dzn`（D3D12 Vulkan）未出现在 ICD 列表；即便补装，它也不是 CUDA-visible Vulkan 驱动，无法满足 SAPIEN 的 CUDA 互操作检查；未继续尝试。当前 Mesa 软件 Vulkan 已足以运行 raster，但无法替代参考 RT。

**可执行替代方案**：
1. **原生 Linux + NVIDIA Vulkan driver**（推荐，参考评测）：在该主机克隆 RoboTwin `5fafb0e`、按 §2 装 `robotwin_env`、拷贝 `assets/objects` 与 `assets/embodiments`（`demo_randomized` 再加 `background_texture`）、跑 `check_env` → `env_probe` → V2 rollout。
2. **WSL raster 回退（仅协议 smoke，非参考）**：`/home/weiqi/RoboTwin-raster` 已准备（git worktree，pinned commit；`envs/_base_task.py:set_camera_shader_dir("rt")` 改为 `"default"` 并移除 RT 采样/降噪配置；`assets` 与 `envs/curobo` 软链到参考目录）。用 §5.4 的未验证命令运行。渲染图与训练时的 RT 图存在域差，**不能报告为 benchmark 成功率**。
3. 远程拆分：RoboTwin 评测已有 policy-server + local-sim 模式可借鉴，但本机作为 simulator 仍受 RT 渲染限制；需把 simulator 放到有 NVIDIA Vulkan 的 Linux 机器。
---

## 5. V2 接入状态与改动清单

### 5.1 已实测：V2Inference 可在仿真 Python 3.10 环境内加载并推理（CPU）

脚本 `/home/weiqi/robotwin_work/test_v2_cpu.py`（`CUDA_VISIBLE_DEVICES=""`，cwd `/tmp`，`sys.path` 指向 Roll-JEPA；随机 uint8 图像 + 零状态，仅验证接口/权重加载）：

```bash
CUDA_VISIBLE_DEVICES="" /home/weiqi/robotwin_env/bin/python /home/weiqi/robotwin_work/test_v2_cpu.py
```

`test_v2_cpu.log`：

```
import ok 3.1
LOAD OK 19.9 s horizon 16 chunk 32 cams ['head_camera'] img (320, 240)
PREDICT OK 0.5 s shape (32, 14) dtype float32 finite True
STEP OK (14,) [...] queue_after 15
```

- 使用 `robotwin_task_plans_subset.json`（含 `click_bell`），checkpoint 配置里 `dataset.plans_path` 是 train_mini，但 `V2Inference(plans=...)` 接受显式 plan 表；checkpoint 内 SigLIP 路径/归一化统计均为绝对路径，从 `/tmp` 加载成功。
- 不需要改 `V2Inference` 代码；在 `robotwin_env` 中加装 `transformers==4.51.3` 即可（CPU 加载 19.9 s、单 chunk 0.5 s；GPU 推理会更快，但需与仿真/cuRobo 分显存）。
- checkpoint 由 torch 2.15 保存，torch 2.4.1 `torch.load(..., weights_only=False)` 加载成功；SigLIP 本地模型 `model_type=siglip`（固定分辨率，非 NaFlex），transformers 4.51.3 的 `SiglipModel` 权重 key 严格匹配（`strict=True` 通过）。

### 5.2 协议核对（代码阅读；未闭环验证）

- **动作维度/臂顺序**：V2 输出 14D qpos。`envs/_base_task.py:take_action` 中 `left_arm_dim = len(left_jointstate)-1 = 6`，切片为左臂 `actions[:, :6]`、左夹爪 `actions[:, 6]`、右臂 `actions[:, 7:13]`、右夹爪 `actions[:, 13]`（左臂在前）。与训练/归一化统计及 `models/losses.py` 的夹爪索引 `[6, 13]` 一致；V2 `chunk` 第 0 步的左右夹爪分别取 `action[6]`/`action[13]`（harness 已这样记录）。
- **动作尺度**：V2Inference `denormalize_action` 已把归一化输出还原为 raw 关节目标；`take_action(..., action_type="qpos")` 接收同一 raw qpos 向量并走 TOPP/PD 跟踪。不要重复归一化/反归一化。
- **queue/step 协议**：`execution_horizon=16 <= action_chunk_size=32`；`V2Inference.step(obs)` 在 queue 空时用当前 obs 重新预测并截取 16 步，否则忽略 obs 依次弹出；对应 `eval_robotwin_roll_jepa.py` 的 `refresh = not model.queue or ...; obs = env.get_obs() if refresh else None; env.take_action(model.step(obs), action_type="qpos")`。`model.reset()` 清空 queue 与 progress manager；`set_task(name)` 选 plan（`click_bell` 已在 subset plan 中）。
- **观测**：`env.get_obs()` 返回 `observation["head_camera"]["rgb"]` 为 HWC uint8 **RGB**（`camera.get_rgba` 用 `get_picture("Color")` float RGBA ×255 → `[:, :, :3]`；head 相机 D435 320×240）。`endpose` 含 `left_endpose`(7)、`left_gripper`(1)、`right_endpose`(7)、`right_gripper`(1) → 16D，正是 `V2Inference._model_inputs` 与 `utils.robotwin_inputs` 读取的字段。`rgb_chw` 直接接受该 RGB；训练侧 RoboTwin loader 用 `cv2.imdecode` 且注释称 legacy 帧解码即 RGB，故不额外做 BGR→RGB；仍建议用一帧真实 HDF5 与一张仿真 RGB 做通道对比复核。
- **eval_success**：`_base_task` 在 `move()` 的每个物理步后调用 `check_success()`，命中即 `self.eval_success=True` 并 `get_obs()`；评测循环每步 `env.take_action(...)` 后读 `env.eval_success`（`click_bell.check_success` 另有 `stage_success_tag` 与夹爪/铃铛接触判定）。本次未走到专家/策略执行，未实测读取值。
- **instruction**：V2 `step(obs, instruction=None)` 显式 `del instruction`；不需要 `generate_episode_descriptions`/`set_instruction`，可省去旧 eval 中该步骤（expert 种子筛选仍需 `env.play_once()`）。
- **相机加速**：`benchmarks.robotwin.cameras.install_camera_speedup(["head_camera"])` 只渲染 head（跳过 wrist/observer/world），V2 只用 head；raster 回退下尤其重要。本次未在参考 RT 路径调用（因 get_obs 已阻塞）。

### 5.3 需要改什么（明确清单）

1. **`eval_robotwin_roll_jepa.py`（必须改，接入点）**
   - `initialize()`：按开关构建 `V2Inference(checkpoint_path=..., plans=<绝对 plan 表>, task_name=None, device=..., execution_horizon=config.inference.action_execution_horizon)`，替代 `RobotWinInference`；不再要求 `config.dataset.camera_names == ["head_camera"]`（V2 构造函数自身会校验单 head 相机）；保留 `install_camera_speedup(["head_camera"])`。
   - `evaluate_task()`：`model.set_task(name)` 改为 V2 的 plan 选择（未在训练任务表中的新任务只要有 plan 即可）；expert 种子筛选保持不变（`env.play_once()` + `env.plan_success` + `env.check_success()`），但 **V2 不需要 instruction 采样**（可跳过 `generate_episode_descriptions`/`set_instruction`）；主循环保持 `refresh = not model.queue`、`env.take_action(model.step(obs), action_type="qpos")`、`if env.eval_success: break`。V2 policy 的归一化界限在 checkpoint 内，无需额外 stats 参数。
   - 输出 `protocol.json`/per-task JSON 结构可不变；建议追加 `policy_class`、`plans_path`、`plans_sha256`、`execution_horizon`、`checkpoint_sha256`、`v2_progress_enabled: false`，避免与旧 task-ID 结果混淆。
   - 每个 `ProcessPoolExecutor` worker 初始化会各自加载 ~1.6 GB checkpoint（CPU ~20 s、RAM ~2–3 GB）；`workers` 需相应保守（或改 policy server 复用）。V2 单步 CPU 0.5 s/16 步，可接受；GPU 推理需单独预算显存。
   - 保持 `os.chdir(root)` 后加载：checkpoint 内 `model.siglip.path`、`dataset.norm_stats_path` 已是绝对路径；`plans` 传绝对路径（不能依赖 cwd）。
2. **`experiments/robotwin_v2/inference.py`**：本次单 trial 路径**无需改动**；可选改进：增加 `from_env_obs(env.get_obs())` 文档/辅助、把 `device` 默认改为配置项、支持 progress 开关（默认关闭）。不需要改 `V2Inference` 的观测字段或动作反归一化。
3. **环境依赖**：`robotwin_env` 需追加 `transformers==4.51.3`、`tokenizers==0.21.4`、`safetensors`、`huggingface-hub>=0.36`（已做）；`benchmarks/robotwin/requirements.txt` 的 `huggingface-hub==0.25.0` pin 与 V2 冲突，应单独维护 eval-with-V2 依赖或升级 pin（本次未改仓库文件）。不要把 `.venv`（py3.12/torch 2.15/transformers 5.24）直接并入仿真 env；如要复用 `.venv`，采用独立 policy-server 进程 + 本地 sim 进程（IPC 传 obs/action）。
4. **`benchmarks/robotwin/check_env.py`**：WSL 需要 `VK_ICD_FILENAMES`/`LD_LIBRARY_PATH`（否则 render fail / warp fail）；`assets/background_texture` 目录检查需下载 10.97 GB 或显式记录 clean-only 空目录例外。参考 RT 评测需原生 NVIDIA Vulkan 主机。
5. **`scripts/eval_robotwin.sh`**：命令形式不变（`ROBOTWIN_PYTHON` 指向 `robotwin_env/bin/python`）；需在环境中导出上述变量；`ROBOTWIN_ROOT=/home/weiqi/RoboTwin`。

### 5.4 未验证的 raster 回退与 rollout 命令（下次可直接跑）

已准备但**未执行**：

```bash
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json
export LD_LIBRARY_PATH=/usr/lib/wsl/lib:/usr/lib/x86_64-linux-gnu
# 1) raster 回退 click_bell 环境探针（非参考渲染，仅验证 get_obs/play_once 链路）
/home/weiqi/robotwin_env/bin/python /home/weiqi/robotwin_work/env_probe_click_bell.py \
  --root /home/weiqi/RoboTwin-raster --seed 100000 \
  --out /home/weiqi/robotwin_logs/env_probe_raster.json
# 2) 1-trial V2 最小闭环（policy 在 CPU；env 在 GPU cuRobo + lavapipe raster）
/home/weiqi/robotwin_env/bin/python /home/weiqi/robotwin_work/v2_rollout_click_bell.py \
  --root /home/weiqi/RoboTwin-raster --seed 100000 --limit 350 \
  --policy-device cpu --save-images \
  --out /home/weiqi/robotwin_logs/v2_click_bell_rollout.json
```

`v2_rollout_click_bell.py` 已实现：加载 V2Inference + subset plans → `setup_demo`（clean, seed 100000）→ `install_camera_speedup(["head_camera"])` → `model.reset()` → 循环 `obs=env.get_obs()`（仅 queue 空时）、`model.step(obs)`、`env.take_action(action, "qpos")`、记录每 chunk 动作/shape/finite/夹爪值/queue、`env.eval_success`、`check_success`、耗时、checkpoint SHA256、版本、模拟器 shader 行；输出 JSON + 可选首/末帧 PNG。**预期风险**：raster 图像与 RT 训练分布差异导致策略动作分布偏移；lavapipe 单帧较慢；`setup_demo` 约 24 s；若 `get_obs` 在 raster 下仍失败，需看 `envs/camera` 是否依赖 RT 特性。这些均未验证，**不得**把其结果当作 benchmark 成功率。

---

## 6. 已知阻塞与下一步

**阻塞（按严重性）**

1. **WSL SAPIEN RT 渲染不可用（hard）**：`setup_demo` 成功但首次 `env.get_obs()` 抛 `RuntimeError: Vulkan Device is not visible to CUDA`；WSL 无 NVIDIA Vulkan ICD，lavapipe 不被 CUDA 识别。没有参考 RT 画面 → 无法做参考闭环评测，任何成功率/闭环数字都不能声称。
2. **`background_texture.zip` 未下载（soft）**：10.97 GB；clean 不需要（代码确认），`demo_randomized` 需要；check_env 的目录检查靠空目录通过。
3. **cuRobo 安装方式特殊（soft）**：`envs/curobo` 是 pinned SHA 的 blobless 仓库（缺 `content/assets` 网格），实际安装来自 `/home/weiqi/curobo_build`；不要在 `envs/curobo` 里运行 `git status`/`git archive`（会触发慢 promisor fetch）。`check_env` 的 revision 校验已通过，`setup_demo` 也验证了运行可用。
4. **V2 依赖偏离 pin（soft）**：`huggingface-hub` 0.25.0 → 0.36.2（为 transformers 4.51.3）；若后续要严格按 `benchmarks/robotwin/requirements.txt` 冻结，需要拆 `requirements-eval-v2.txt`。
5. **V2 闭环未执行（open）**：harness 写好但未验证；动作维度/臂顺序/queue/`eval_success` 读取仅代码阅读，没有运行证据；raster 回退也未验证。

**下一步**

1. 在原生 Linux + NVIDIA Vulkan 主机（或能提供 NVIDIA Vulkan 的 Linux GPU 远程机）复现本审计：按 §2 命令装环境、拷贝 `assets/objects`+`embodiments`（randomized 加 `background_texture`）、跑 `check_env`，再跑 `env_probe_click_bell.py` 与 `v2_rollout_click_bell.py` 的 1-trial click_bell clean。
2. 若必须留在 WSL：先跑 §5.4 的 raster 回退探针 + 1-trial rollout，只作为协议/接口验证；在报告中明确标注非参考渲染、无 benchmark 含义。
3. 协议验证通过后，再按 §5.3 给 `eval_robotwin_roll_jepa.py` 加 V2 backend；先 `click_bell` clean 1 trial + 1 个 held-out task，再谈 50-trial 正式协议；完整 50 任务 plan 表仍待冻结。
4. 决定是否下载 `background_texture.zip` 以支持 `demo_randomized`；并把 `load_stack`/`install_camera_speedup` 等 eval 行为在真实环境中复核。

---

## 7. 证据与文件索引

- 交付：`experiments/robotwin_v2/SIM_SETUP_AUDIT.md`（本文件）、`experiments/robotwin_v2/results/sim_setup.json`
- 日志（`/home/weiqi/robotwin_logs/`）：`check_env_pass_lavapipe.log`、`check_env_novk.log`、`check_env_attempt1/2/3.log`、`test_render_lavapipe.log`、`test_render_default.log`、`render_probe_nvidia_icd.log`、`render_probe_lavapipe2.log`、`env_probe_reference.log/.json`、`test_v2_cpu.log`、`curobo_build2.log`、`pytorch3d_dl.log`、`fetch_curobo.log`、`verify_fetch_curobo.log`
- 外部脚本（`/home/weiqi/robotwin_work/`）：`env_probe_click_bell.py`、`v2_rollout_click_bell.py`、`test_v2_cpu.py`、`render_probe.py`、`requirements_eval.txt`
- 环境/资产：`/home/weiqi/robotwin_env`、`/home/weiqi/RoboTwin`、`/home/weiqi/RoboTwin-raster`、`/home/weiqi/robotwin_assets`、`/home/weiqi/curobo_build`
- 未修改：Roll-JEPA 的既有代码、训练数据、checkpoint、结果 JSON、README、`.venv`、`.venv-libero`；本次仅新增上述两个交付文件。