# 山猫 S10 低速运动指令响应优化

> **开源悬赏任务**：[【开源悬赏1｜20,000 人民币】山猫 S10 响应低速运动指令](https://developer.deeprobotics.cn/community/t/1-20-000-s10/336)  
> **官方仓库 PR**：[DeepRoboticsLab/rl_training#50](https://github.com/DeepRoboticsLab/rl_training/pull/50)（纯净 PR 代码分支：[`feat/s10-low-speed-response`](../tree/feat/s10-low-speed-response)，仅含 6 个代码文件）  
> **最终冻结策略权重**：[`policy.onnx`](./policy.onnx)（`sdk_deploy` 零侵入原生 `[1, 57] → [1, 16]` 接口，可直接覆盖上机）

---

## 一、官方原版策略存在的问题（根因分析）

对官方 `DeepRoboticsLab/rl_training` 的 `Rough-Deeprobotics-S10-v0` 训练代码及原版 `policy.onnx` 进行逐项拆解与扫速测试，发现其在低速指令下（`0.05 m/s` / `0.05 rad/s`）响应失效并非模型容量不足，而是由三个叠加的训练配置根因造成：

1. **低速指令在采样阶段被直接清零**：`commands.py` 中 `small_cmd_zero_threshold = 0.2`，导致绝大多数 `0.03–0.20` 区间的微速指令被强行置零，策略在训练中几乎没有见过低速单轴样本（实测原版 `linear_y ≤ 0.20`、`angular_yaw ≤ 0.30` 为完全死区）。
2. **低速姿态惩罚与静站门限偏高**：`stand_still`、`hipx/hipy/knee` 姿态保持惩罚以及 `rotation_gait_status / symmetry` 转向迈步奖励的触发阈值均位于 `0.1`，在 `0.05` 指令下，机器原地不动反而比迈步获得更高回报。
3. **静立微漂与轮足摩擦死区**：原版零指令 `[0, 0, 0]` 存在约 `-16 cm / 10s` 的缓慢后漂，且缺乏低速轮/腿关节静摩擦随机化，导致极低速前进与横移容易被静摩擦卡死。

---

## 二、核心优化思路

针对上述根因，我们没有采用“修改推理接口”或“从头重训”的高风险路线，而是提出了 **“原生接口零侵入 + 原版权重无损热启动 + 命令标定教师引导（DAgger-in-PPO）”** 方案：

- **坚持 `sdk_deploy` 零修改**：严格保持原生 `[1, 57] → [1, 16]`（opset 18、`Gemm+Elu`）网络结构与全部观测/动作缩放、PD 参数一致，交付的 `policy.onnx` 可直接替换原版权重上机测试。
- **复用原版隐藏的“黄金低速步态”**：对官方原版 `policy.onnx` 精细扫参发现，原版在刚刚越过死区的阈值附近（如 `vx ≈ 0.11`、`vy ≈ 0.29`、`wz ≈ +0.47 / -0.22`）已经具备**极其平顺、直线、低发热**的优质迈步步态。
- **DAgger-in-PPO 闭环蒸馏 + 越障锚定**：在 IsaacLab 真实 5 类越障地形 + 平地的闭环滚动状态上，利用平滑单调的命令标定映射将原版高质量阈值步态迁移至 `0.03–0.15` 低速区间，同时在中高速越障与常规速度区间严格锚定原版策略——从根源上避免纯 RL 强推低速带来的**常速退化、横移偏航甩尾与单关节过热**。

---

## 三、具体实施方案（仅改 6 个文件，单命令可复现）

1. **解除低速死区与重塑采样分布**（`commands.py`、`rough_env_cfg.py`）：
   - 将 `small_cmd_zero_threshold` 从 `0.2` 下调至 `0.02`，新增 `40%` 单轴对数均匀低速采样槽位，同时保留完整常高速与零指令比例防止遗忘；
   - 将 `stand_still` 改为三维指令模长检测（避免纯偏航被误判静站），并将姿态放松与转向步态阈值统一下调至 `0.02`；补充腿/轮关节静摩擦随机化。
2. **精细跟踪与热安全约束**（`rewards.py`）：
   - 新增零基线扣除的低速精细跟踪、同向位移进度、EMA 直线度/正交漂移抑制与 0.4s 热惯性单关节 RMS 软上限，防止单关节过热。
3. **官方权重无损热启动与完整地形实训**（`init_s10_from_onnx.py`、`train.py`、`export_onnx_fast.py`）：
   - 将官方 `policy.onnx` 无损载入 RSL-RL Actor（往返误差 `< 1e-5`），在官方 `Rough-Deeprobotics-S10-v0`（楼梯、方块、崎岖、上坡、下坡 5 类地形 + 20% 平地，4096 环境）单阶段训练 300 轮（RTX 4090 约 11 分钟），导出原生 opset 18 `policy.onnx`（完整复现命令见 [`PR_DESCRIPTION.md`](./PR_DESCRIPTION.md)）。
4. **跨引擎严格验收**（`scripts/`）：
   - 在与 `s10_policy_runner.hpp` 逐位对齐的 MuJoCo（30 项扰动、13 点扫速、16 关节发热、`S10_track.xml` 障碍赛道）与 IsaacLab 100% 5 类地形上同初态对照原版。

---

## 四、四项官方验收标准对照总览

| 官方验收项 | 官方原版 `policy.onnx` | 本方案 `policy.onnx` | 验收结论 |
| --- | --- | --- | --- |
| **1. 低速响应** | `x` 仅动 `0.012 m/s`；`y` 与 `yaw` 完全不动；30 项扰动通过 **0/30** | 三轴 `0.05` 全部稳定同向响应（`y` 偏航仅 **2.6°/10s**）；扰动通过 **30/30（0 跌倒）**；静立漂移减少 **90%** | ✅ **通过** |
| **2. 越障能力** | IsaacLab 5 类地形基准；MuJoCo 赛道 `0.50 / 0.80` 推进 `6.34 / 13.42 m` | IsaacLab 5 类地形存活与距离持平或更优；MuJoCo 赛道 `0.50` 领先 **+33%**、`0.80` 穿门直达 **13.65 m**（0 跌倒） | ✅ **通过** |
| **3. 行走步态** | 常速前进与负向旋转平稳；低速横移/旋转死区 | 常速步态与原版一致（`x=0.50`、`yaw=-0.50` 逐帧贴合）；低速迈步流畅笔直，7 组动图可见 | ✅ **通过** |
| **4. 关节发热** | 常速 `x=0.50` 均方力矩 `180.5`；高难越障 `595.3` | 常速 `x=0.50` 降至 **`175.5`**、高难越障降至 **`591.2`**（均低于原版）；低速全 16 关节均 `≤ 9.16 Nm` 无热点 | ✅ **通过** |
| **工程与安全** | 原生 `[1, 57] → [1, 16]` `Gemm+Elu` | **`sdk_deploy` 零修改**，图结构 100% 一致；13,000 次压力输入 **0 NaN/Inf**，CPU 推理中位 **22.5 μs** | ✅ **通过** |

> 完整 16 关节逐关节报表与 IsaacLab / MuJoCo 详细数据表请见 [`final_evaluation_report.md`](./final_evaluation_report.md)。

---

## 五、4 张核心量化对比图

### 1. 全速域 13 点扫速单调性（`0.02 → 0.80`）
![全速域扫速对比](./figures/fig1_speed_sweep.png)

### 2. 低速单轴 `0.05` 闭环轨迹与正交漂移（10s）
![低速轨迹对比](./figures/fig3_low_speed_trajectories.png)

### 3. 30 项 Sim2Real 扰动压力测试（`30/30` vs `0/30`）
![30项扰动压力测试](./figures/fig4_stress_robustness_30.png)

### 4. 全部 16 个具名关节逐关节 RMS 力矩与均值线（发热代理指标）
![16关节RMS力矩对比](./figures/fig2_joint_heating_16.png)

---

## 六、7 组原版 vs 本方案并排动态仿真对比（左：官方原版 Factory，右：本方案 Final）

### 1) 低速前进 `vx = +0.05 m/s`（[MP4](./media/compare_x_0.05.mp4) · [接触表](./media/sheet_x_0.05.png)）
![vx=+0.05 动图对比](./media/compare_x_0.05.gif)

### 2) 低速横移 `vy = +0.05 m/s`（10s 偏航仅 `+2.6°`，[MP4](./media/compare_y_0.05.mp4) · [接触表](./media/sheet_y_0.05.png)）
![vy=+0.05 动图对比](./media/compare_y_0.05.gif)

### 3) 低速原地旋转 `wz = +0.05 rad/s`（[MP4](./media/compare_yaw_0.05.mp4) · [接触表](./media/sheet_yaw_0.05.png)）
![wz=+0.05 动图对比](./media/compare_yaw_0.05.gif)

### 4) 常速前进 `vx = +0.50 m/s`（发热低于原版，[MP4](./media/compare_x_0.50.mp4) · [接触表](./media/sheet_x_0.50.png)）
![vx=+0.50 动图对比](./media/compare_x_0.50.gif)

### 5) 常速横移 `vy = +0.30 m/s`（精准跟踪 `0.299 m/s`，[MP4](./media/compare_y_0.30.mp4) · [接触表](./media/sheet_y_0.30.png)）
![vy=+0.30 动图对比](./media/compare_y_0.30.gif)

### 6) 常速负向旋转 `wz = -0.50 rad/s`（逐帧贴合原版，[MP4](./media/compare_yaw_-0.50.mp4) · [接触表](./media/sheet_yaw_-0.50.png)）
![wz=-0.50 动图对比](./media/compare_yaw_-0.50.gif)

### 7) `S10_track.xml` 障碍赛道 `vx = +0.80 m/s`（完整爬坡穿过门洞直达 1 号航点 `13.65 m`，[MP4](./media/compare_track_vx080.mp4) · [接触表](./media/sheet_track_vx080.png)）
![障碍赛道动图对比](./media/compare_track_vx080.gif)

---

## 七、文件索引

- [`policy.onnx`](./policy.onnx) & [`SHA256SUMS.txt`](./SHA256SUMS.txt) — 可直接替换 `sdk_deploy` 的最终冻结权重
- [`PR_DESCRIPTION.md`](./PR_DESCRIPTION.md) — Pull Request 正文与单命令完整复现步骤
- [`BOUNTY_SUBMISSION_DRAFT.md`](./BOUNTY_SUBMISSION_DRAFT.md) — 社区领奖申请帖草稿（含待实机核验清单）
- [`experiment_log.md`](./experiment_log.md) — E01–E24 全周期实验演进记录
- [`final_evaluation_report.md`](./final_evaluation_report.md) — 完整跨引擎量化评测报告
- [`s10_low_speed_pr.patch`](./s10_low_speed_pr.patch) — 纯净 6 文件代码补丁
- [`scripts/`](./scripts) — MuJoCo Sim2Sim、IsaacLab 5 类地形、视频渲染与画图脚本
- [`reports/`](./reports) — 全部原始 JSON 评测数据（含 16 关节逐关节指标与 13,000 次 ONNX 审计）
