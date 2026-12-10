关联悬赏帖：[【开源悬赏1｜20,000 人民币】山猫 S10 响应低速运动指令](https://developer.deeprobotics.cn/community/t/1-20-000-s10/336)

完整交付物仓库（含可直接覆盖 `sdk_deploy` 的导出权重 `policy.onnx`、评测脚本与原始 JSON 数据）：https://github.com/ZzxArthur/rl_training/tree/deliverables/s10-low-speed/deliverables

---

## 一、官方原版策略存在的问题（根因分析）

对官方 `Rough-Deeprobotics-S10-v0` 训练代码及原版 `policy.onnx` 进行排查与扫速测试，发现原版在 0.05 单轴指令下几乎不动，主要由三个叠加因素造成：

1. **低速指令在采样阶段被直接清零**：`commands.py` 中 `small_cmd_zero_threshold = 0.2`，导致绝大多数 0.03–0.20 区间的微速指令被强行置零，策略训练中几乎没有见过低速单轴样本（实测原版 `linear_y ≤ 0.20`、`angular_yaw ≤ 0.30` 为完全死区）。
2. **低速姿态惩罚与静站门限偏高**：`stand_still`、腿部姿态保持惩罚以及 `rotation_gait_status / symmetry` 转向迈步奖励的触发阈值均在 0.1，在 0.05 指令下原地不动反而比迈步得分更高。
3. **静立微漂与轮足静摩擦阻力**：原版零指令 `[0, 0, 0]` 存在约 -16 cm / 10s 的缓慢后漂，且缺乏腿/轮关节静摩擦随机化，导致极低速起步容易被静摩擦卡住。

---

## 二、核心优化思路

针对上述问题，我们采用 **原生接口零侵入 + 原版权重无损热启动 + 命令标定教师引导（DAgger-in-PPO）** 路线：

- **坚持 `sdk_deploy` 零修改**：严格保持原生 `[1, 57] → [1, 16]`（opset 18、Gemm+Elu）推理契约，导出的 `policy.onnx` 可直接替换原版权重上机测试。
- **复用原版隐藏的优质阈值步态**：对原版 `policy.onnx` 扫参发现，原版在刚越过死区的阈值附近（如 `vx ≈ 0.11`、`vy ≈ 0.29`、`wz ≈ +0.47 / -0.22`）已经具备平顺、笔直且低发热的迈步步态。
- **DAgger-in-PPO 闭环蒸馏 + 中高速越障锚定**：在 IsaacLab 真实 5 类越障地形 + 平地的闭环状态上，利用平滑单调的命令标定映射将原版高质量阈值步态迁移至 0.03–0.15 低速区间，同时在中高速越障与常规速度区间严格锚定原版策略，避免纯 RL 强推低速导致的常速退化、横移偏航甩尾与单关节过热。

---

## 三、具体代码改动（仅 6 个文件，零侵入 `sdk_deploy`）

1. `source/rl_training/.../mdp/commands.py`：开放可配置的 `small_cmd_zero_threshold`（S10 降至 0.02），新增 40% 单轴对数均匀低速采样槽位（`rel_single_axis_low_speed_envs`），同时保留完整常高速与零指令比例防止遗忘。
2. `source/rl_training/.../config/wheeled/deeprobotics_s10/rewards.py`：将 `joint_pos_penalty_turn_side` 放松门限降至 0.02；新增精细低速跟踪、同向位移进度、滑窗直线度/正交漂移抑制、零指令静立约束、低速迈步辅助与 0.4s 热惯性单关节 RMS 力矩软上限。
3. `source/rl_training/.../config/wheeled/deeprobotics_s10/rough_env_cfg.py`：保留官方全部 5 类越障地形（楼梯、方块、崎岖、上坡、下坡）并加入 20% 平地；补充腿部与轮毂静摩擦随机化；将 `stand_still` 改为三维指令模长判断（避免纯偏航被误判静站），下调 `rotation_gait_status / symmetry` 门限至 0.02。
4. `scripts/tools/init_s10_from_onnx.py` 与 `scripts/reinforcement_learning/rsl_rl/train.py`：实现官方 `policy.onnx` 无损热启动（`--init_onnx`）、独立 Critic 预热、分层学习率、标准差上限约束及命令标定教师引导锚定（`--calibrated_anchor`）。
5. `scripts/tools/export_onnx_fast.py`：增加 `--robot s10` 配置支持，导出原生 opset 18 的 `[1, 57] → [1, 16]` 模型并自动做 ONNXRuntime 数值一致性校验。

---

## 四、单命令完整复现步骤

### 环境配置
- 硬件：NVIDIA RTX 4090 D (24 GB)，Ubuntu 22.04
- 软件：Python 3.11 + PyTorch 2.7.0+cu126 + IsaacSim 5.1.0 + IsaacLab 2.3.2 + `rsl-rl-lib==5.0.1` + MuJoCo 3.x + ONNXRuntime

### 1. 安装训练包

```bash
pip install -e source/rl_training
```

### 2. 从官方 `policy.onnx` 单阶段训练（4096 环境，约 11 分钟）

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

### 3. 导出原生 `[1, 57] -> [1, 16]` ONNX（可直接覆盖 `sdk_deploy`）

```bash
python scripts/tools/export_onnx_fast.py \
  --checkpoint_path logs/rsl_rl/deeprobotics_s10_rough/<run_dir>/model_316.pt \
  --robot s10 \
  --output_path policy.onnx \
  --no_metadata
```

---

## 五、四项官方验收标准仿真对照总览

| 官方验收项 | 官方原版 policy.onnx | 本 PR 方案 policy.onnx | 结论 |
| --- | --- | --- | --- |
| **1. 低速响应** | x 仅动 0.012 m/s；y 与 yaw 完全不动；30 项扰动通过 **0/30** | 三轴 0.05 全部稳定同向响应（x: +0.047、y: +0.035 且偏航仅 **2.6°/10s**、yaw: +0.030）；扰动通过 **30/30（0 跌倒）**；静立漂移减少 **90%** | ✅ 仿真达标 |
| **2. 越障能力** | IsaacLab 5 类地形基准；MuJoCo 赛道 0.50 / 0.80 推进 6.34 / 13.42 m | IsaacLab 5 类地形存活与距离持平或更优；MuJoCo 赛道 0.50 领先 **+33%**（8.43 m）、0.80 穿门直达 **13.65 m**（0 跌倒） | ✅ 仿真达标 |
| **3. 行走步态** | 常速前进与负向旋转平稳；低速横移/旋转死区 | 常速步态与原版一致（x=0.50、yaw=-0.50 逐帧贴合）；低速迈步流畅笔直，下方 7 组动图可直接审阅 | ✅ 仿真达标 |
| **4. 关节发热** | 常速 x=0.50 16 关节均值 2.81 Nm；高难越障均方力矩 595.3 | 常速 x=0.50 均值降至 **2.73 Nm**、高难越障降至 **591.2**（均低于原版）；低速全 16 关节均 ≤ 9.16 Nm 无热点 | ✅ 仿真达标 |
| **接口兼容** | 原生 `[1, 57] → [1, 16]` Gemm+Elu | **不修改 sdk_deploy 任何代码**，图结构 100% 一致，可直接替换上机 | ✅ 零侵入 |

> 注：以上全部数据来自 IsaacLab + MuJoCo 跨引擎仿真验证，尚未在 S10 真机上实测，后续实机低速响应、越障、步态与关节温度测试待云深处团队协助核验。

---

## 六、4 张核心量化对比图

### 1. 全速域 13 点扫速单调性（0.02 → 0.80）
![全速域扫速对比](https://raw.githubusercontent.com/ZzxArthur/rl_training/deliverables/s10-low-speed/deliverables/figures/fig1_speed_sweep.png)

### 2. 低速单轴 0.05 闭环轨迹与正交漂移（10s）
![低速轨迹对比](https://raw.githubusercontent.com/ZzxArthur/rl_training/deliverables/s10-low-speed/deliverables/figures/fig3_low_speed_trajectories.png)

### 3. 30 项 Sim2Real 扰动压力测试（30/30 vs 0/30）
![30项扰动压力测试](https://raw.githubusercontent.com/ZzxArthur/rl_training/deliverables/s10-low-speed/deliverables/figures/fig4_stress_robustness_30.png)

### 4. 全部 16 个具名关节逐关节 RMS 力矩与均值线（发热代理指标）
![16关节RMS力矩对比](https://raw.githubusercontent.com/ZzxArthur/rl_training/deliverables/s10-low-speed/deliverables/figures/fig2_joint_heating_16.png)

---

## 七、7 组原版 vs 本方案并排动态仿真对比（左：官方原版 Factory，右：本方案 Final）

### 1) 低速前进 vx = +0.05 m/s
![vx=+0.05 动图对比](https://raw.githubusercontent.com/ZzxArthur/rl_training/deliverables/s10-low-speed/deliverables/media/compare_x_0.05.gif)

### 2) 低速横移 vy = +0.05 m/s（10s 偏航仅 +2.6°）
![vy=+0.05 动图对比](https://raw.githubusercontent.com/ZzxArthur/rl_training/deliverables/s10-low-speed/deliverables/media/compare_y_0.05.gif)

### 3) 低速原地旋转 wz = +0.05 rad/s
![wz=+0.05 动图对比](https://raw.githubusercontent.com/ZzxArthur/rl_training/deliverables/s10-low-speed/deliverables/media/compare_yaw_0.05.gif)

### 4) 常速前进 vx = +0.50 m/s（发热低于原版）
![vx=+0.50 动图对比](https://raw.githubusercontent.com/ZzxArthur/rl_training/deliverables/s10-low-speed/deliverables/media/compare_x_0.50.gif)

### 5) 常速横移 vy = +0.30 m/s（精准跟踪 0.299 m/s）
![vy=+0.30 动图对比](https://raw.githubusercontent.com/ZzxArthur/rl_training/deliverables/s10-low-speed/deliverables/media/compare_y_0.30.gif)

### 6) 常速负向旋转 wz = -0.50 rad/s（逐帧贴合原版）
![wz=-0.50 动图对比](https://raw.githubusercontent.com/ZzxArthur/rl_training/deliverables/s10-low-speed/deliverables/media/compare_yaw_-0.50.gif)

### 7) S10_track.xml 障碍赛道 vx = +0.80 m/s（完整爬坡穿过门洞直达 1 号航点 13.65 m）
![障碍赛道动图对比](https://raw.githubusercontent.com/ZzxArthur/rl_training/deliverables/s10-low-speed/deliverables/media/compare_track_vx080.gif)
