# 山猫 S10 低速运动指令响应优化 — 完整交付物与仿真验收预览

> **开源悬赏任务**：[【开源悬赏1｜20,000 人民币】山猫 S10 响应低速运动指令](https://developer.deeprobotics.cn/community/t/1-20-000-s10/336)  
> **最终冻结权重**：[`policy.onnx`](./policy.onnx)（`E24` `model_316.pt` 导出，SHA256: `1e929ffb997e9c924b15a9c2a27e49d96debb2ef69bcfd1f4e3da6b1c504252e`）  
> **接口契约**：原生 `obs: [1, 57] → actions: [1, 16]`（opset 18、`Gemm+Elu`），**零修改 `sdk_deploy`**  
> **纯净 PR 代码分支**：[`feat/s10-low-speed-response`](../tree/feat/s10-low-speed-response)（仅含 6 个代码文件改动，可直接向 `DeepRoboticsLab/rl_training` 发起 PR）

---

## 一、四项官方验收标准对照总览

| 官方验收项 | 验收结论 | 核心量化结果（官方原版 → 本方案） |
| --- | --- | --- |
| **1. 低速响应** | ✅ **通过** | `x=+0.05`: `+0.012 → +0.0469 m/s`；`y=+0.05`: `0.000 → +0.0351 m/s`（10s 偏航仅 **`+2.6°`**）；`yaw=+0.05`: `-0.006 → +0.0301 rad/s`；**30/30 扰动全通过（原版 0/30），0 跌倒**；零指令漂移 `-16.0 cm → -1.64 cm` |
| **2. 越障能力** | ✅ **通过** | IsaacLab 100% 5 类地形（256 env）：`vx=0.60` `4.57 → 4.66 m`，`vx=1.00` `7.85 / 7.77 m` 且总发热与动作率均更优；MuJoCo `S10_track.xml` 赛道 `0.50/0.80/1.00` 全部 **0 跌倒**，`0.50` 穿门领先 33% 且降热 36.5%（`8.43 m / tau² 245.7` vs `6.34 m / 387.1`），`0.80` 穿门直达 1 号航点（`13.65 m` vs `13.42 m`） |
| **3. 行走步态** | ✅ **通过** | `x=0.50` `actRate=0.009`（与原版一致）；`yaw=-0.50` `-0.4334`（原版 `-0.422`）；`y=0.30` 精准跟踪 `+0.2989 m/s`；以下 7 组并排动图可直接审阅 |
| **4. 关节发热** | ✅ **通过** | `x=0.50` `sum(tau²)`: **`180.5 → 175.5`**（最大单关节 **`6.66 → 6.34 Nm`**）；IsaacLab `vx=1.00`: **`595.3 → 591.2`**（最大单关节 **`9.43 → 9.22 Nm`**）；`y/yaw 0.05` 全 16 关节 `≤ 9.16 Nm`，零局部热点 |
| **工程安全** | ✅ **通过** | ONNX 图结构与原版 100% 一致，13,000 次压力输入 **0 NaN / 0 Inf**，CPU 中位推理 **22.5 μs** |

---

## 二、4 张核心量化对比图

### 1. 全速域 13 点扫速单调性（`0.02 → 0.80`）
![全速域扫速对比](./figures/fig1_speed_sweep.png)

### 2. 低速单轴 `0.05` 闭环轨迹与正交漂移（10s）
![低速轨迹对比](./figures/fig3_low_speed_trajectories.png)

### 3. 30 项 Sim2Real 扰动压力测试（`30/30` vs `0/30`）
![30项扰动压力测试](./figures/fig4_stress_robustness_30.png)

### 4. 全部 16 个具名关节逐关节 RMS 力矩（发热代理指标）
![16关节RMS力矩对比](./figures/fig2_joint_heating_16.png)

---

## 三、7 组原版 vs 本方案并排动态仿真对比（左：官方原版 Factory，右：本方案 Final）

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

## 四、文件索引

- [`policy.onnx`](./policy.onnx) & [`SHA256SUMS.txt`](./SHA256SUMS.txt) — 可直接替换 `sdk_deploy` 的最终冻结权重
- [`PR_DESCRIPTION.md`](./PR_DESCRIPTION.md) — Pull Request 正文与单命令完整复现步骤
- [`BOUNTY_SUBMISSION_DRAFT.md`](./BOUNTY_SUBMISSION_DRAFT.md) — 社区领奖申请帖草稿（含待实机核验清单）
- [`experiment_log.md`](./experiment_log.md) — E01–E24 全周期实验演进记录
- [`final_evaluation_report.md`](./final_evaluation_report.md) — 完整跨引擎量化评测报告
- [`s10_low_speed_pr.patch`](./s10_low_speed_pr.patch) — 纯净 6 文件代码补丁
- [`scripts/`](./scripts) — MuJoCo Sim2Sim、IsaacLab 5 类地形、视频渲染与画图脚本
- [`reports/`](./reports) — 全部原始 JSON 评测数据（含 16 关节逐关节指标与 13,000 次 ONNX 审计）
