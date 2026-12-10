# 【领奖申请 | 开源悬赏1】山猫 S10 低速运动指令响应优化（不改 sdk_deploy）

关联悬赏帖：[【开源悬赏1｜20,000 人民币】山猫 S10 响应低速运动指令](https://developer.deeprobotics.cn/community/t/1-20-000-s10/336)

大家好，这里提交一份针对山猫 S10 低速运动指令响应优化的开源方案。整个方案**完全不改动 `sdk_deploy`**，保持原生 `[1, 57] → [1, 16]` 的 ONNX 推理接口，训练出来的 `policy.onnx` 可以直接覆盖原版权重上机测试。

- **开源代码分支（纯净 6 文件改动）**：https://github.com/ZzxArthur/rl_training/tree/feat/s10-low-speed-response
- **官方仓库 PR 链接**：https://github.com/DeepRoboticsLab/rl_training/compare/main...ZzxArthur:rl_training:feat/s10-low-speed-response （提 PR 后替换为正式链接）
- **策略权重、测试脚本与 7 组并排动图/图表预览**：https://github.com/ZzxArthur/rl_training/tree/deliverables/s10-low-speed/deliverables
- **导出权重直链（`policy.onnx`）**：https://github.com/ZzxArthur/rl_training/blob/deliverables/s10-low-speed/deliverables/policy.onnx

---

## 一、排查原版策略的问题

拿到官方 `rl_training` 的 `Rough-Deeprobotics-S10-v0` 任务和原版 `policy.onnx` 后，我们先在 MuJoCo 里按 `s10_policy_runner.hpp` 对齐了推理流程并做了全速域扫速，发现原版在 `0.05` 指令下基本不动，主要有三个原因：

1. **低速指令在采样阶段就被清零了**：`commands.py` 里把 `small_cmd_zero_threshold` 设成了 `0.2`，小于 `0.2` 的指令大多直接被置零，策略在训练时几乎没见过 `0.03–0.15` 的单轴微速指令。实测原版在 `linear_y ≤ 0.20`、`angular_yaw ≤ 0.30` 区间基本完全是死区。
2. **低速惩罚与步态奖励的门限偏高**：`stand_still`、腿部姿态保持惩罚，以及 `rotation_gait_status / symmetry` 转向迈步奖励的触发阈值都在 `0.1` 左右。下发 `0.05` 指令时，站在原地不动反而比迈步得分更高。
3. **静立微漂与静摩擦阻力**：原版零指令 `[0, 0, 0]` 存在缓慢后漂（10 秒约 `-16 cm`），加上训练中缺少腿/轮关节静摩擦随机化，低速起步时很容易被静摩擦卡住。

---

## 二、优化思路与具体实现

我们一开始也试过直接调大低速奖励做纯 RL 微调，但很容易顾此失彼——要么低速横移走出大角度偏航，要么单条腿局部力矩飙升，或者把原版原本很好的负向旋转和越障能力给训退化了。

后来我们对原版 `policy.onnx` 做了细粒度扫参，发现一个很有意思的现象：**原版其实在刚越过死区的地方（比如 `vx≈0.11`、`vy≈0.29`、`wz≈+0.47 / -0.22`）已经能走出非常平顺、笔直且发热很低的迈步步态。**

基于这个发现，我们确定了现在的实现路线（只改了 `rl_training` 里的 6 个文件）：

1. **放开低速死区与重塑采样**（`commands.py`、`rough_env_cfg.py`）：
   - 把 `small_cmd_zero_threshold` 从 `0.2` 降到 `0.02`，增加 40% 的单轴低速对数均匀采样（覆盖 `x/y/yaw` 的 `0.025–0.28`），同时保留原本的常高速和零指令比例；
   - 把 `stand_still` 改成按三维指令模长判断（避免纯偏航被误当成静站），姿态放松和转向迈步奖励的触发阈值统一下调到 `0.02`；
   - 保留官方全部 5 类越障地形（楼梯、方块、崎岖路面、上坡、下坡）并加入 20% 平地，同时补充腿部和轮毂的关节静摩擦随机化。
2. **补充低速直线度与单关节防过热约束**（`rewards.py`）：
   - 增加精细低速跟踪、同向位移进度、基于滑窗均值的直线度/正交漂移抑制，以及基于 0.4s 热惯性均值的单关节力矩软上限，防止某个关节单独过热。
3. **官方权重热启动 + 命令标定教师引导训练**（`init_s10_from_onnx.py`、`train.py`、`export_onnx_fast.py`）：
   - 直接把官方 `policy.onnx` 的权重无损载入 RSL-RL Actor 作为热启动；
   - 在 IsaacLab 真实闭环 5 类越障 + 平地轨迹上，通过平滑单调的命令标定映射，把原版在阈值附近的高质量步态蒸馏到 `0.03–0.15` 低速区间，同时在中高速越障区间锚定原版策略；
   - 单卡 4090 开 4096 环境跑 300 轮（约 11 分钟）即可收敛，用 `export_onnx_fast.py --robot s10` 导出原生 opset 18 的 `policy.onnx`。

---

## 三、仿真对比效果（IsaacLab + MuJoCo）

下面所有结果均在同初态、同种子、同 PD 参数（与 `s10_policy_runner.hpp` 对齐）下对比官方原版与本方案。仓库里的 [预览主页](https://github.com/ZzxArthur/rl_training/tree/deliverables/s10-low-speed/deliverables) 直接放了 **4 张汇总图** 和 **7 组原版 vs 新版的并排对比动图**，欢迎直接点开看直观效果。

| 验收维度 | 官方原版 `policy.onnx` | 本方案 `policy.onnx` | 说明 |
| --- | --- | --- | --- |
| **1. 低速响应** | `x` 仅慢移 `0.012 m/s`，`y` 和 `yaw` 完全不动；30 项扰动通过 **0/30** | 三轴 `0.05` 均稳定同向响应（`x: +0.047`、`y: +0.035`、`yaw: +0.030`），30 项扰动通过 **30/30（0 跌倒）** | 横移 `y=0.05` 走 10 秒偏航仅 `+2.6°`；零指令漂移减少 90%（`-16.4 cm → -1.6 cm`）；三轴扫速顺滑无死区 |
| **2. 越障能力** | IsaacLab 5 类地形基准；MuJoCo `S10_track` 赛道 `0.50 / 0.80` 推进 `6.34 / 13.42 m` | IsaacLab 5 类地形存活率与行进距离持平或略优；MuJoCo 赛道 `0.50` 推进 **`8.43 m (+33%)`**、`0.80` 穿门直达 **`13.65 m`** | 两个引擎下复杂越障均未退化，赛道 `0.50` 工况还额外降热 36% |
| **3. 行走步态** | 常速前进、负向旋转平稳；低速横移/旋转卡滞 | 常速 `x=0.50`、`yaw=-0.50` 与原版步态基本逐帧一致；低速迈步自然笔直 | 7 组并排动图涵盖低速三轴、常速前进/横移/旋转及障碍赛道，无高频抖动或跛行 |
| **4. 关节发热** | 常速 `x=0.50` 16 关节平均力矩 `2.81 Nm`；高难越障均方力矩 `595.3` | 常速 `x=0.50` 平均力矩降至 **`2.73 Nm`**，高难越障降至 **`591.2`**，均低于原版 | 低速 `yaw=0.05` 旋转时平均力矩 `2.82 Nm`（甚至低于原版静止的 `2.91 Nm`）；全部 16 关节无单关节过热热点 |

> 补充说明：`y = +0.30 m/s` 时原版只走到 `0.15 m/s`，本方案精准跟踪到了 `0.30 m/s`（实际速度快了一倍），因此同指令 `y=0.30` 下力矩会比原版高一些；按同等实际横移速度对比，发热与步态平顺度与原版相当。完整 16 关节逐关节报表可查看仓库中的 [`final_evaluation_report.md`](https://github.com/ZzxArthur/rl_training/blob/deliverables/s10-low-speed/deliverables/final_evaluation_report.md)。

---

## 四、环境配置与复现步骤

### 1. 运行环境
- 硬件：NVIDIA RTX 4090 D (24 GB)，Ubuntu 22.04
- 软件：Python 3.11、PyTorch 2.7.0+cu126、IsaacSim 5.1.0、IsaacLab 2.3.2、`rsl-rl-lib==5.0.1`、MuJoCo 3.x、ONNXRuntime

### 2. 拉取代码并安装
```bash
git clone -b feat/s10-low-speed-response https://github.com/ZzxArthur/rl_training.git
cd rl_training
pip install -e source/rl_training
```

### 3. 启动训练（单命令约 11 分钟）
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

### 4. 导出 ONNX 权重（可直接覆盖 `sdk_deploy`）
```bash
python scripts/tools/export_onnx_fast.py \
  --checkpoint_path logs/rsl_rl/deeprobotics_s10_rough/<run_dir>/model_316.pt \
  --robot s10 \
  --output_path policy.onnx \
  --no_metadata
```

### 5. 运行自动化评测脚本（脚本位于 `deliverables/scripts/`）
```bash
# MuJoCo 全量测试（三轴 0.05、30 项扰动、13 点扫速、16 关节发热）
python deliverables/scripts/eval_s10_mujoco.py \
  --onnx policy.onnx \
  --xml /path/to/sdk_deploy/src/S10_sdk_deploy/S10_description/s10_mjcf/mjcf/S10.xml \
  --mode full --out phase3_final_mujoco_full.json

# IsaacLab 5 类越障地形批量测试（256 环境、500 步）
python deliverables/scripts/eval_s10_isaaclab.py \
  --onnx policy.onnx --num_envs 256 --steps 500 --seed 42 --headless \
  --out phase3_final_isaaclab.json

# MuJoCo S10_track 障碍赛道与并排视频渲染
python deliverables/scripts/eval_s10_phase3_extras.py \
  --xml_flat /path/to/S10.xml --xml_track /path/to/S10_track.xml \
  --factory_onnx /path/to/factory_policy.onnx --final_onnx policy.onnx \
  --out_dir phase3_out
```

---

## 五、待协助完成的实机验证项目

因为手头没有山猫 S10 实体机，以上结果全部来自 IsaacLab 和 MuJoCo 仿真，暂不包含真机数据。如果仿真表现达到上机门槛，麻烦云深处团队直接用我们导出的 [`policy.onnx`](https://github.com/ZzxArthur/rl_training/blob/deliverables/s10-low-speed/deliverables/policy.onnx) 替换原版策略，协助验证以下几项实机指标：

1. **低速三轴单发响应**：分别单独下发 `linear_x=0.05 m/s`、`linear_y=0.05 m/s`、`angular_yaw=0.05 rad/s`（另外两轴置零），确认实际运动方向一致且无明显跑偏；
2. **零指令静站与摇杆平滑调速**：遥控器回中时静止无明显爬行抖动，低速到常速过渡自然；
3. **复杂地形与障碍通过率**：与原版策略在相同台阶、斜坡和障碍条件下对比越障表现；
4. **步态观感与长时关节温升**：在相同工况下对比低速与常速连续行走后的电机温度记录，确认发热不劣于优化前。

非常感谢云深处团队审阅！如果实机测试中发现某些参数或工况需要针对性微调，直接在本帖下回复，我可以随时继续优化更新；若确认全部指标达标，我会在帖下补充联系方式。
