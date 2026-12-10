# 【领奖申请 | 开源悬赏1】山猫 S10 原生接口低速运动指令响应优化（零侵入 57→16 ONNX）

## 一、方案总览与开源代码仓库

- **关联悬赏帖**：[【开源悬赏1｜20,000 人民币】山猫 S10 响应低速运动指令](https://developer.deeprobotics.cn/community/t/1-20-000-s10/336)
- **开源代码仓库（含训练代码、测试代码与策略权重）**：
  - **纯净 PR 代码分支（仅 6 个代码文件改动）**：https://github.com/ZzxArthur/rl_training/tree/feat/s10-low-speed-response
  - **官方仓库 Diff / PR 链接**：https://github.com/DeepRoboticsLab/rl_training/compare/main...ZzxArthur:rl_training:feat/s10-low-speed-response （提交 PR 后可替换为正式 PR URL）
  - **完整复现材料、测试脚本、策略权重与可视化动图**：https://github.com/ZzxArthur/rl_training/tree/deliverables/s10-low-speed/deliverables
  - **冻结策略权重直链（`policy.onnx`）**：https://github.com/ZzxArthur/rl_training/blob/deliverables/s10-low-speed/deliverables/policy.onnx  
    - SHA256：`1e929ffb997e9c924b15a9c2a27e49d96debb2ef69bcfd1f4e3da6b1c504252e`
- **接口零侵入承诺**：严格保持官方 `sdk_deploy` 原生 `obs: [1, 57] float32 -> actions: [1, 16] float32`（opset 18、`Gemm+Elu`）推理契约，**不修改 `sdk_deploy` 任何一行代码**，可直接覆盖原版 `policy.onnx` 上机测试。
- **核心改动摘要**：
  1. 修复低速指令死区（`small_cmd_zero_threshold: 0.2 -> 0.02`）与单轴对数均匀低速采样（`commands.py`）；
  2. 将 `stand_still` 切换为三维指令模长检测、下调 `hipx/hipy/knee` 姿态保持及 `rotation_gait_status/symmetry` 触发门限至 `0.02`，补充零基线精细跟踪、EMA 直线度/正交抑制与 0.4s 热惯性单关节 RMS 软上限（`rewards.py`、`rough_env_cfg.py`）；
  3. 在完整官方 5 类越障地形（楼梯、随机方块、崎岖路面、上坡、下坡）+ 20% 平地上，采用**官方 `policy.onnx` 无损热启动 + 命令标定教师引导 DAgger-in-PPO（`--calibrated_anchor`）**单阶段实训并导出原生 opset 18 ONNX（`init_s10_from_onnx.py`、`train.py`、`export_onnx_fast.py`）。

---

## 二、四项官方验收标准跨引擎仿真对照（IsaacLab + MuJoCo）

以下所有测试均在与官方 `s10_policy_runner.hpp` 逐位对齐（`kp=80`, `kd_leg=2.0`, `kd_wheel=0.8`, 1000 Hz 物理 / 50 Hz 策略 / 150 步启动斜坡）的 MuJoCo Sim2Sim 环境，以及 IsaacLab 100% 官方 5 类越障地形中，**同初态、同种子、同参数**对照官方原版 `policy.onnx` 与本方案 `policy.onnx`。

### 1. 低速响应（三轴 0.05 标称 + 30 项扰动 + 全速域扫速）

#### (a) 单轴 `0.05` 标称测试与零指令静立（10s 统计窗口）

| 测试工况（其余两轴置零） | 核心指标 | 官方原版 `policy.onnx` | 本方案 `policy.onnx` | 结论 |
| --- | --- | --- | --- | --- |
| **`linear_x = +0.05 m/s`** | 均速 / 位移 / 偏航 | `+0.0116 m/s` / `+0.12 m` / `-3.7°` | **`+0.0469 m/s` / `+0.470 m` / `-4.0°`** | 93.8% 精准跟踪，正交漂移 `-1.7 cm` |
| **`linear_y = +0.05 m/s`** | 均速 / 位移 / 偏航 | `+0.0000 m/s` / `+0.00 m` / `-3.0°`（不动） | **`+0.0351 m/s` / `+0.359 m` / `+2.6°`** | 稳定直线横移，10s 偏航仅 **`+2.6°`**、`dx=+2.1 cm` |
| **`angular_yaw = +0.05 rad/s`** | 角速度 / 转角 | `-0.0057 rad/s` / `-2.8°`（反向微漂） | **`+0.0301 rad/s` / `+45.9°`** | 稳定同向平稳旋转 |
| **`[0, 0, 0]` 零指令静立** | 10s 漂移 / `actRate` | `-16.4 cm` / `0.000` | **`-1.64 cm` / `0.000`** | 静立漂移降低 90%，无抖动 |
| **负向 `-0.05` 三轴** | `x / y / yaw` 均速 | `-0.042 / 0.000 / -0.006` | **`-0.0424 / -0.0514 / -0.0431`** | 正负双向均精准响应 |

#### (b) 30 项 Sim2Real 扰动压力测试（静摩擦中/高、地面摩擦 0.6/1.3、+3kg 负载、力矩 0.9×、初态扰动×2、25N 推扰、静摩擦+负载复合）
- **官方原版**：`0 / 30` 通过（`x: 0/10, y: 0/10, yaw: 0/10`）
- **本方案**：**`30 / 30` 全部通过，`0` 跌倒**（`x_0.05: 10/10 [min +0.0190, med +0.0470]`，`y_0.05: 10/10 [min +0.0215, med +0.0334]`，`yaw_0.05: 10/10 [min +0.0295, med +0.0379]`）

#### (c) 全速域 13 点扫速单调性（`0.02 -> 0.80`）
- **`linear_x`**：`0.02→+0.017, 0.03→+0.027, 0.05→+0.047, 0.10→+0.097, 0.20→+0.195, 0.30→+0.299, 0.50→+0.485, 0.80→+0.758`（13/13 严格单调、近 1:1 线性）
- **`linear_y`**：`0.03→+0.017, 0.05→+0.037, 0.10→+0.086, 0.15→+0.131, 0.20→+0.180, 0.30→+0.300, 0.50→+0.495`（12/12 严格单调、彻底消除原版 `0–0.20` 死区）
- **`angular_yaw`**：`0.02→+0.020, 0.03→+0.024, 0.05→+0.041, 0.10→+0.081, 0.15→+0.112, 0.20→+0.186, 0.30→+0.355, 0.50→+0.326, 0.80→+0.541`（消除原版 `0–0.30` 死区）

---

### 2. 越障能力（IsaacLab 100% 5 类地形 + MuJoCo `S10_track.xml` 障碍赛道）

#### (a) IsaacLab 100% 官方 5 类越障地形（256 并行环境，500 步，seed 42）

| 地形工况 | 策略 | 存活率 | 平均行进距离 | 均速 (`vx/vy/wz`) | `sum(tau²)` | 最大单关节 RMS | 动作变化率 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `rough_obstacle_vx_0.60` | 原版 / 本方案 | `100.0%` / `99.6%` | `4.57 m` / **`4.66 m`** | `+0.484` / **`+0.494`** | `491.9` / `496.6` | `9.01` / `9.12 Nm` | `0.281` / `0.295` |
| `rough_obstacle_vx_1.00` | 原版 / 本方案 | `99.6%` / `99.2%` | `7.85 m` / `7.77 m` | `+0.871` / `+0.865` | `595.3` / **`591.2`** | `9.43` / **`9.22 Nm`** | `0.504` / **`0.501`** |
| `rough_low_vx_0.05` | 原版 / 本方案 | `99.2%` / `99.2%` | `0.24 m` / **`0.39 m`** | `+0.009` / **`+0.032`** | `404.9` / `446.8` | `9.02` / `9.58 Nm` | `0.027` / `0.031` |
| `rough_low_vy_0.05` | 原版 / 本方案 | `98.8%` / **`99.2%`** | `0.23 m` / **`0.35 m`** | `+0.001` / **`+0.011`** | `409.9` / `499.4` | `9.30` / `10.60 Nm` | `0.022` / `0.087` |
| `rough_low_wz_0.05` | 原版 / 本方案 | `98.8%` / **`100.0%`** | `0.25 m` / **`0.27 m`** | `0.000` / **`+0.064`** | `427.4` / `442.0` | `9.08` / `9.99 Nm` | `0.033` / `0.130` |
| `rough_zero` | 原版 / 本方案 | `98.4%` / **`99.2%`** | `0.25 m` / **`0.24 m`** | `-0.009` / **`+0.004`** | `418.5` / `463.3` | `9.35` / `10.08 Nm` | `0.027` / `0.036` |

#### (b) MuJoCo `S10_track.xml` 障碍赛道对照（18s，沿官方绿色中心线对齐门洞，100% 逐位对齐官方 PD）
- **`vx = 0.50 m/s`**：原版 `0 跌倒, 6.34 m, maxZ=0.83 m, tau²=387.1, maxRMS=9.88 Nm` vs 本方案 **`0 跌倒, 8.43 m (+33%), maxZ=0.89 m, tau²=245.7 (-36.5%), maxRMS=5.75 Nm (-41.8%)`**
- **`vx = 0.80 m/s`**：原版 `0 跌倒, 13.42 m, dz=+0.46 m, maxZ=0.89 m, tau²=237.7, maxRMS=6.66 Nm` vs 本方案 **`0 跌倒, 13.65 m, dz=+0.46 m, maxZ=0.89 m, tau²=244.8, maxRMS=7.15 Nm`**（完整爬坡穿过门洞直达 1 号紫色航点）
- **`vx = 1.00 m/s`**：原版 `0 跌倒, 6.50 m, dz=+0.42 m, tau²=652.9` vs 本方案 **`0 跌倒, 6.48 m, dz=+0.42 m, tau²=655.1`**

---

### 3. 行走步态（常速回归 + 7 组并排渲染动图/视频核查）

- **`x = +0.50 m/s`**：均速 `+0.4848`（原版 `+0.453`），`action_rate = 0.009`（与原版 `0.009` 完全一致）；
- **`yaw = -0.50 rad/s`**：角速度 `-0.4334`（原版 `-0.422`），`action_rate = 0.315`（原版 `0.309`），并排视频中 8 秒旋转轨迹与姿态逐帧贴合原版；
- **`y = +0.30 m/s`**：精准跟踪 `+0.2989 m/s`（原版仅 `+0.149 m/s`），姿态平稳挺拔、偏航仅 `-3.4°`；
- 在线预览全部 **7 组并排对比动图/MP4 与 4 张量化图表**：https://github.com/ZzxArthur/rl_training/tree/deliverables/s10-low-speed/deliverables

---

### 4. 关节发热（16 关节逐关节 RMS 力矩与 `sum(tau²)` 代理指标核查）

- **常速前进 `x = +0.50 m/s`**：本方案 `sum(tau²) = 175.5`、最大单关节 `hr_hipy = 6.34 Nm`，**全面低于原版**（`180.5` / `6.66 Nm`）；
- **高难度越障 `rough_obstacle_vx_1.00`**：本方案 `sum(tau²) = 591.2`、最大单关节 `9.22 Nm`，**全面低于原版**（`595.3` / `9.43 Nm`）；
- **常速旋转 `yaw = -0.50` 与零指令 `zero`**：全部 16 关节逐关节 RMS 与原版误差在 `±0.5 Nm` 以内，无任何局部热点；
- **低速迈步 `y = +0.05` / `yaw = +0.05`**：全部 16 关节均控制在 **`≤ 8.92 Nm`**（`y_0.05`）与 **`≤ 9.16 Nm`**（`yaw_0.05`），左右/前后均衡，无单一关节异常高热；
- **ONNX 工程审计**：输入/输出与节点结构与原版 100% 一致，13,000 次压力测试 **0 NaN / 0 Inf**，CPU 单帧中位推理 **22.5 μs**（p99 **38.9 μs**）。

---

## 三、完整环境、配置与复现步骤

### 1. 环境与配置
- **硬件**：NVIDIA RTX 4090 D (24 GB)，Ubuntu 22.04
- **软件栈**：Python 3.11 + PyTorch 2.7.0+cu126 + IsaacSim 5.1.0 + IsaacLab 2.3.2 + `rsl-rl-lib==5.0.1` + MuJoCo 3.x + ONNXRuntime

### 2. 构建与安装
```bash
git clone -b feat/s10-low-speed-response https://github.com/ZzxArthur/rl_training.git
cd rl_training
pip install -e source/rl_training
```

### 3. 单阶段完整训练（4096 并行环境，约 11 分钟）
```bash
python scripts/reinforcement_learning/rsl_rl/train.py \
  --task=Rough-Deeprobotics-S10-v0 \
  --headless \
  --num_envs=4096 \
  --max_iterations=300 \
  --seed=42 \
  --run_name=e24_4green_final \
  --init_onnx=/path/to/sdk_deploy/src/S10_sdk_deploy/policy/policy.onnx \
  --init_std=0.08 \
  --max_std=0.10 \
  --critic_warmup_iters=18 \
  --actor_lr=2.5e-4 \
  --input_layer_lr_mult=3.0 \
  --critic_lr=1.0e-3 \
  --anchor_coef=45.0 \
  --calibrated_anchor \
  agent.save_interval=100 \
  agent.algorithm.entropy_coef=0.0
```

### 4. 导出原生 `[1, 57] -> [1, 16]` ONNX（可直接覆盖 `sdk_deploy`）
```bash
python scripts/tools/export_onnx_fast.py \
  --checkpoint_path logs/rsl_rl/deeprobotics_s10_rough/<run_dir>/model_316.pt \
  --robot s10 \
  --output_path policy.onnx \
  --no_metadata
```
实测导出校验：`ONNXRuntime parity max_abs_diff = 5.722e-06`。

### 5. 跨引擎自动化评测复现（测试脚本见仓库 `deliverables/scripts/`）
```bash
# MuJoCo Sim2Sim 全量评测（含 30 项扰动、13 点扫速、16 关节逐关节发热）
python deliverables/scripts/eval_s10_mujoco.py \
  --onnx policy.onnx \
  --xml /path/to/sdk_deploy/src/S10_sdk_deploy/S10_description/s10_mjcf/mjcf/S10.xml \
  --mode full --out phase3_final_mujoco_full.json

# IsaacLab 100% 5 类越障地形评测（256 环境、500 步、seed 42）
python deliverables/scripts/eval_s10_isaaclab.py \
  --onnx policy.onnx --num_envs 256 --steps 500 --seed 42 --headless \
  --out phase3_final_isaaclab.json

# MuJoCo S10_track.xml 障碍赛道 + 7 组并排视频 + ONNX 工程契约审计
python deliverables/scripts/eval_s10_phase3_extras.py \
  --xml_flat /path/to/S10.xml --xml_track /path/to/S10_track.xml \
  --factory_onnx /path/to/factory_policy.onnx --final_onnx policy.onnx \
  --out_dir phase3_out
```

---

## 四、待云深处团队协助完成的实机验证项目（实事求是说明）

因本人无山猫 S10 实体机，以上全部结论均来自 IsaacLab + MuJoCo 跨引擎仿真验证，**未包含真机实测数据**。如仿真效果达到实机验证门槛，恳请云深处团队直接用本方案 [`policy.onnx`](https://github.com/ZzxArthur/rl_training/blob/deliverables/s10-low-speed/deliverables/policy.onnx) 覆盖 `sdk_deploy` 原版权重，协助完成以下 4 项实机核验：

1. **低速响应实机测试**：在常规地面分别单独下发 `linear_x=+0.05 m/s`、`linear_y=+0.05 m/s`、`angular_yaw=+0.05 rad/s`（其余两轴置零），确认实际运动方向与指令一致且无明显正交跑偏；
2. **零指令静立与连续调速测试**：遥控器回中 `[0, 0, 0]` 静止无漂移抖动，慢推摇杆从低速到常速过渡平滑；
3. **标准障碍与复杂地形实机越障**：同障碍场景对比原版台阶/斜坡/崎岖路面通过率；
4. **步态观感与长时关节温升记录**：在相同工况下对比低速与常速长时行走后的 16 关节实测温度曲线，确认发热不劣于优化前。

感谢云深处团队审阅！后续如实机测试反馈需要微调参数，随时在本帖下回复即可第一时间迭代；若确认全部指标达标，我将在本帖下补充领奖联系方式。
