# feat(s10): optimize low-speed velocity response on native 57->16 ONNX interface

关联悬赏帖：[【开源悬赏1｜20,000 人民币】山猫 S10 响应低速运动指令](https://developer.deeprobotics.cn/community/t/1-20-000-s10/336)

## 1. 问题根因定位

对官方 `Rough-Deeprobotics-S10-v0` 训练配置与原版 `sdk_deploy` `policy.onnx` 的系统性拆解定位到三个叠加根因：
1. **指令死区清零**：`commands.py` 中 `small_cmd_zero_threshold = 0.2`，导致大量 `|v| < 0.2` 的常规指令被直接清零，策略在训练分布中几乎从未学习过 `0.03–0.15` 单轴低速步态。
2. **低速惩罚门限过高**：原版 `stand_still` 及 `hipx/hipy/knee` 姿态保持惩罚门限位于 `0.1`，且 `rotation_gait_status` / `rotation_gait_symmetry` 步态激励仅在 `|wz| > 0.1` 生效；在 `0.05` 指令下，原地不动反而比迈步获得更高回报。
3. **跨引擎非保守优化遗忘风险**：直接从随机初始化或无约束 RL 强推低速容易破坏原版在复杂越障、中常速横移/旋转步态及 16 关节热平衡上的优异表现。

## 2. 核心改动（仅 6 个文件，零侵入 `sdk_deploy`）

- **`source/rl_training/.../mdp/commands.py`**：
  - 开放可配置的 `small_cmd_zero_threshold`（S10 降至 `0.02`）；
  - 新增 `rel_single_axis_low_speed_envs` 单轴对数均匀低速采样槽位（`x/y/yaw` 覆盖 `[0.025, 0.20/0.22/0.28]`），与常速/高速及零指令槽位解耦，防止灾难性遗忘。
- **`source/rl_training/.../config/wheeled/deeprobotics_s10/rewards.py`**：
  - 降低 `joint_pos_penalty_turn_side` 转向/横移放松门限至 `0.02`；
  - 新增零基线扣除精细跟踪项（`track_lin_vel_xy_fine_exp`、`track_ang_vel_z_fine_exp`）、有界同向进度激励（`low_speed_direction_progress`）、EMA 直线度奖励与正交漂移抑制（`low_speed_straight_bonus`、`low_speed_orth_drift_penalty`）、零指令静立约束（`zero_cmd_vel_penalty`）、低速迈步辅助（`low_speed_lateral_yaw_step_assist`）及基于 0.4s 热惯性 EMA 的单关节均方根力矩软上限（`joint_torque_thermal_hinge`）。
- **`source/rl_training/.../config/wheeled/deeprobotics_s10/rough_env_cfg.py`**：
  - 保留官方全部 5 类越障地形（楼梯、随机方块、崎岖地形、上坡、下坡）并加入 20% 平地瓷砖以兼顾室内平地低速响应；
  - 补充贴近真机的腿部/轮毂静摩擦随机化（`randomize_leg_joint_friction` / `randomize_wheel_joint_friction`）；
  - 将 `stand_still` 切换为三维指令模长检测（`stand_still_without_cmd`），避免纯低速偏航被误判为静站；下调 `rotation_gait_status/symmetry` 触发门限至 `0.02`。
- **`scripts/tools/init_s10_from_onnx.py` & `scripts/reinforcement_learning/rsl_rl/train.py`**：
  - 实现官方 `policy.onnx -> RSL-RL Actor` 无损热启动（`--init_onnx`，往返 ONNXRuntime 数值误差 `< 1e-5`）、独立 Critic 预热（`--critic_warmup_iters`）、分层学习率（`--actor_lr / --input_layer_lr_mult / --critic_lr`）与标准差上限约束（`--max_std`）；
  - 实现**命令标定教师引导 DAgger-in-PPO（`--calibrated_anchor`）**：在真实闭环 5 类越障 + 平地滚动状态下，把原版策略本身具备的高质量低热/直线阈值步态蒸馏到低速指令区间，同时在中高速越障与常规工况严格锚定原版策略，彻底避免单关节过热、横移偏航漂移与负向旋转退化。
- **`scripts/tools/export_onnx_fast.py`**：
  - 增加 `--robot s10` 配置支持（原生 `opset 18`、`obs: [1, 57] -> actions: [1, 16]` 4 层 `Gemm+Elu`），导出时自动执行 ONNXRuntime 往返数值校验（`< 1e-4`）。

## 3. 单命令完整复现步骤

### 环境版本
- GPU：NVIDIA RTX 4090 D (24 GB)
- Python 3.11 + PyTorch 2.7.0+cu126 + IsaacSim 5.1.0 + IsaacLab 2.3.2 + `rsl-rl-lib==5.0.1` + MuJoCo + ONNXRuntime

### 1) 安装训练包
```bash
pip install -e source/rl_training
```

### 2) 从官方 `policy.onnx` 单阶段实训（4096 并行环境，约 11 分钟）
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

### 3) 导出原生 `[1, 57] -> [1, 16]` ONNX（可直接覆盖 `sdk_deploy`）
```bash
python scripts/tools/export_onnx_fast.py \
  --checkpoint_path logs/rsl_rl/deeprobotics_s10_rough/<run_dir>/model_316.pt \
  --robot s10 \
  --output_path policy.onnx \
  --no_metadata
```
实测导出校验：`ONNXRuntime parity max_abs_diff = 5.722e-06`，冻结产物 SHA256：`1e929ffb997e9c924b15a9c2a27e49d96debb2ef69bcfd1f4e3da6b1c504252e`。

## 4. 关键仿真验收结果摘要（同初态、同参数对照官方原版）

| 验收维度 | 核心指标 | 官方原版 `policy.onnx` | 本 PR 方案 (`policy.onnx`) |
| --- | --- | --- | --- |
| **1. 低速响应** | `x=+0.05` (10s / 10扰动) | `+0.012 m/s` (`0/10` 通过) | **`+0.0469 m/s` (`+0.470m`, `10/10` 通过, 0 跌倒)** |
| **1. 低速响应** | `y=+0.05` (10s / 10扰动) | `+0.000 m/s` (`0/10` 通过) | **`+0.0351 m/s` (`+0.359m`, 偏航仅 `+2.6°`, `10/10` 通过, 0 跌倒)** |
| **1. 低速响应** | `yaw=+0.05` (10s / 10扰动) | `-0.006 rad/s` (`0/10` 通过) | **`+0.0301 rad/s` (`+45.9°`, `10/10` 通过, 0 跌倒)** |
| **1. 静立与全速域** | `[0,0,0]` 10s 漂移 / 三轴扫速 | `-16.0 cm` / Y≤0.20、Yaw≤0.30 死区 | **`-1.64 cm`（减漂 90%）/ X·Y 1:1 严格单调无死区** |
| **2. 越障能力** | IsaacLab 5 类地形 (`vx=0.60 / 1.00`) | 存活 `100.0%/99.6%`, 均值 `4.57m/7.85m` | **存活 `99.6%/99.2%`, 均值 `4.66m/7.77m` (`vx=1.00` 力矩/动作率均更优)** |
| **2. 越障能力** | MuJoCo `S10_track.xml` (`0.50/0.80/1.00`) | 0 跌倒, `6.34 / 13.42 / 6.50 m` | **0 跌倒, `8.43 / 13.65 / 6.48 m`（`0.50` 多走 33% 且降热 36.5%，`0.80` 穿门抵达 1 号航点）** |
| **3. 行走步态** | `x=0.50 / yaw=-0.50 / y=0.30` | `ar=0.009 / 0.309 / 0.385 (仅0.15m/s)` | **`ar=0.009 / 0.315 / 0.627 (精准0.299m/s)`，7 组并排视频核查平顺** |
| **4. 关节发热** | 16 关节逐关节 RMS (`x=0.50 / y=0.05 / yaw=0.05`) | `x0.50: 180.5 (max 6.66 Nm)` | **`x0.50: 175.5 (max 6.34 Nm)` 更低；`y/yaw 0.05` 全关节 `≤9.16 Nm` 无局部热点** |
| **工程契约** | `sdk_deploy` 改动 / ONNX 审计 | 原生 `[1,57]->[1,16]` `Gemm+Elu` | **0 行修改 `sdk_deploy`，结构 100% 一致，13,000 次压力输入 0 NaN/Inf，CPU 中位 22.5 μs** |

> 注：以上数据均来自 IsaacLab + MuJoCo 跨引擎仿真验证，尚未在 S10 真机上实测；PR 与交付包已明确列出待实机核验清单。
