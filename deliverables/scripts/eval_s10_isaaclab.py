#!/usr/bin/env python3
"""
Deterministic IsaacLab 5-terrain obstacle-traversal & low-speed benchmark for Lynx S10.

Runs any [1, 57] -> [1, 16] ONNX policy (official factory baseline or fine-tuned candidate)
under identical seeds, terrain layout, and commands in `Rough-Deeprobotics-S10-v0`, measuring:
  - Obstacle traversal across all 5 official terrains (survival, progress distance, velocity tracking)
  - Low-speed single-axis response (x=0.05, y=0.05, yaw=0.05) on IsaacLab terrain
  - Joint heating proxies (sum(tau^2), per-joint RMS torque, mechanical power)
  - Gait smoothness (action_rate, roll/pitch RMS)
"""

import argparse
import hashlib
import json
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Evaluate S10 ONNX policy in IsaacLab 5-terrain rough env.")
parser.add_argument("--onnx", type=str, required=True, help="Path to ONNX policy.")
parser.add_argument("--out", type=str, required=True, help="Output JSON report path.")
parser.add_argument("--num_envs", type=int, default=256, help="Number of parallel evaluation envs.")
parser.add_argument("--seed", type=int, default=42, help="Deterministic seed.")
parser.add_argument("--steps", type=int, default=500, help="Policy steps per scenario (50Hz -> 500=10s).")
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
args_cli.headless = True
sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import carb
carb.logging.acquire_logging().set_level_threshold_for_source(
    "omni.usd", carb.logging.LogSettingBehavior.OVERRIDE, carb.logging.LEVEL_ERROR
)

import gymnasium as gym
import numpy as np
import onnx
from onnx import numpy_helper
import torch
import torch.nn as nn

import rl_training.tasks  # noqa: F401
from isaaclab_tasks.utils.parse_cfg import parse_env_cfg


def load_onnx_as_torch_mlp(onnx_path: str, device: torch.device) -> nn.Sequential:
    """Load [1, 57]->[1, 16] Gemm+Elu ONNX into a GPU PyTorch MLP for fast batched inference."""
    model = onnx.load(onnx_path)
    inits = {init.name: numpy_helper.to_array(init) for init in model.graph.initializer}
    modules: list[nn.Module] = []
    for node in model.graph.node:
        if node.op_type == "Gemm":
            w = inits[node.input[1]].astype(np.float32)
            trans_b = 0
            for attr in node.attribute:
                if attr.name == "transB":
                    trans_b = int(attr.i)
            if trans_b == 0:
                w = w.T
            b = inits[node.input[2]].astype(np.float32) if len(node.input) > 2 else np.zeros(w.shape[0], dtype=np.float32)
            lin = nn.Linear(w.shape[1], w.shape[0])
            with torch.no_grad():
                lin.weight.copy_(torch.from_numpy(w))
                lin.bias.copy_(torch.from_numpy(b))
            modules.append(lin)
        elif node.op_type == "Elu":
            modules.append(nn.ELU())
    net = nn.Sequential(*modules).to(device).eval()
    return net


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_scenario(env, net: nn.Sequential, cmd_xyz: tuple[float, float, float], steps: int, seed: int) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)

    obs_dict, _ = env.reset(seed=seed)
    unwrapped = env.unwrapped
    robot = unwrapped.scene["robot"]
    cmd_term = unwrapped.command_manager.get_term("base_velocity")
    num_envs = unwrapped.num_envs
    device = unwrapped.device

    fixed_cmd = torch.tensor(cmd_xyz, device=device, dtype=torch.float32).unsqueeze(0).repeat(num_envs, 1)

    def apply_fixed_cmd():
        cmd_term.vel_command_b[:] = fixed_cmd
        if hasattr(cmd_term, "is_standing_env"):
            cmd_term.is_standing_env[:] = (torch.linalg.norm(fixed_cmd, dim=1) < 1e-4)
        if hasattr(cmd_term, "is_heading_env"):
            cmd_term.is_heading_env[:] = False

    apply_fixed_cmd()
    # Recompute obs so step 0 sees the exact fixed command
    obs_dict = unwrapped.observation_manager.compute()

    start_pos = robot.data.root_pos_w[:, :2].clone()
    ever_failed = torch.zeros(num_envs, dtype=torch.bool, device=device)

    vx_sum = torch.zeros(num_envs, device=device)
    vy_sum = torch.zeros(num_envs, device=device)
    wz_sum = torch.zeros(num_envs, device=device)
    tau_sq_sum = torch.zeros((num_envs, robot.num_joints), device=device)
    power_sum = torch.zeros(num_envs, device=device)
    act_rate_sum = torch.zeros(num_envs, device=device)
    tilt_sq_sum = torch.zeros(num_envs, device=device)

    prev_action = torch.zeros((num_envs, 16), device=device)
    steady_start = int(0.2 * steps)
    steady_count = 0

    for t in range(steps):
        apply_fixed_cmd()
        policy_obs = obs_dict["policy"]
        # Overwrite command slice (indices 6:9) explicitly for exactness
        policy_obs = policy_obs.clone()
        policy_obs[:, 6:9] = fixed_cmd

        with torch.no_grad():
            action = net(policy_obs)

        obs_dict, _, terminated, truncated, _ = env.step(action)

        # Check bad orientation / fall (projected_gravity_b[:, 2] > -0.5 or terminated)
        pg = robot.data.projected_gravity_b
        bad_ori = pg[:, 2] > -0.5
        ever_failed |= (terminated | bad_ori)

        if t >= steady_start:
            vx_sum += robot.data.root_lin_vel_b[:, 0]
            vy_sum += robot.data.root_lin_vel_b[:, 1]
            wz_sum += robot.data.root_ang_vel_b[:, 2]
            tau = robot.data.applied_torque
            dq = robot.data.joint_vel
            tau_sq_sum += tau * tau
            power_sum += torch.sum(torch.abs(tau * dq), dim=1)
            act_rate_sum += torch.linalg.norm(action - prev_action, dim=1)
            tilt_sq_sum += pg[:, 0] ** 2 + pg[:, 1] ** 2
            steady_count += 1

        prev_action = action.clone()

    end_pos = robot.data.root_pos_w[:, :2]
    dist_traveled = torch.linalg.norm(end_pos - start_pos, dim=1)
    survived = ~ever_failed

    vx_mean = vx_sum / max(steady_count, 1)
    vy_mean = vy_sum / max(steady_count, 1)
    wz_mean = wz_sum / max(steady_count, 1)

    per_joint_rms = torch.sqrt(torch.mean(tau_sq_sum / max(steady_count, 1), dim=0))
    total_tau_sq = float(torch.mean(torch.sum(tau_sq_sum / max(steady_count, 1), dim=1)).item())
    joint_rms_dict = {
        str(name): float(per_joint_rms[i].item()) for i, name in enumerate(robot.joint_names)
    }

    return {
        "cmd": list(cmd_xyz),
        "num_envs": num_envs,
        "survived_count": int(survived.sum().item()),
        "survival_rate": float(survived.float().mean().item()),
        "failed_count": int(ever_failed.sum().item()),
        "mean_dist_m": float(dist_traveled.mean().item()),
        "completed_2m_count": int((survived & (dist_traveled >= 2.0)).sum().item()),
        "completed_4m_count": int((survived & (dist_traveled >= 4.0)).sum().item()),
        "mean_vx": float(vx_mean.mean().item()),
        "mean_vy": float(vy_mean.mean().item()),
        "mean_wz": float(wz_mean.mean().item()),
        "sum_tau_sq_mean": total_tau_sq,
        "max_joint_tau_rms": float(per_joint_rms.max().item()),
        "joint_tau_rms": joint_rms_dict,
        "mean_mech_power": float((power_sum / max(steady_count, 1)).mean().item()),
        "action_rate_mean": float((act_rate_sum / max(steady_count, 1)).mean().item()),
        "tilt_rms": float(torch.sqrt((tilt_sq_sum / max(steady_count, 1)).mean()).item()),
    }


def main():
    env_cfg = parse_env_cfg("Rough-Deeprobotics-S10-v0", device="cuda:0", num_envs=args_cli.num_envs)
    env_cfg.seed = args_cli.seed
    # Force 100% official 5-terrain rough mix (0% flat) so obstacle comparison vs factory is 100% fair
    sub_terrains = env_cfg.scene.terrain.terrain_generator.sub_terrains
    sub_terrains.pop("flat", None)
    sub_terrains["pyramid_stairs"].proportion = 0.1
    sub_terrains["boxes"].proportion = 0.1
    sub_terrains["random_rough"].proportion = 0.4
    sub_terrains["hf_pyramid_slope"].proportion = 0.2
    sub_terrains["hf_pyramid_slope_inv"].proportion = 0.2
    env_cfg.events.randomize_rigid_body_material.params["static_friction_range"] = [0.2, 1.2]
    env_cfg.events.randomize_rigid_body_material.params["dynamic_friction_range"] = [0.2, 1.2]
    if hasattr(env_cfg.events, "randomize_leg_joint_friction"):
        env_cfg.events.randomize_leg_joint_friction = None
    if hasattr(env_cfg.events, "randomize_wheel_joint_friction"):
        env_cfg.events.randomize_wheel_joint_friction = None
    env_cfg.observations.policy.enable_corruption = False
    # Disable random interval pushes & command resampling for deterministic paired comparison
    if hasattr(env_cfg.events, "randomize_push_robot"):
        env_cfg.events.randomize_push_robot = None
    env_cfg.commands.base_velocity.resampling_time_range = (1000.0, 1000.0)

    env = gym.make("Rough-Deeprobotics-S10-v0", cfg=env_cfg)
    net = load_onnx_as_torch_mlp(args_cli.onnx, env.unwrapped.device)

    scenarios = {
        "rough_obstacle_vx_0.60": (0.60, 0.0, 0.0),
        "rough_obstacle_vx_1.00": (1.00, 0.0, 0.0),
        "rough_low_vx_0.05": (0.05, 0.0, 0.0),
        "rough_low_vy_0.05": (0.0, 0.05, 0.0),
        "rough_low_wz_0.05": (0.0, 0.0, 0.05),
        "rough_zero": (0.0, 0.0, 0.0),
    }

    report = {
        "onnx_path": os.path.abspath(args_cli.onnx),
        "onnx_sha256": sha256_file(args_cli.onnx),
        "num_envs": args_cli.num_envs,
        "seed": args_cli.seed,
        "steps": args_cli.steps,
        "scenarios": {},
    }

    print("\n================ ISAACLAB 5-TERRAIN BENCHMARK ================")
    for name, cmd in scenarios.items():
        res = run_scenario(env, net, cmd, args_cli.steps, args_cli.seed)
        report["scenarios"][name] = res
        print(
            f"  {name:24s} | surv={res['survived_count']}/{res['num_envs']} ({res['survival_rate']*100:.1f}%) "
            f"| dist={res['mean_dist_m']:.2f}m (>2m:{res['completed_2m_count']} >4m:{res['completed_4m_count']}) "
            f"| v=({res['mean_vx']:+.3f},{res['mean_vy']:+.3f},{res['mean_wz']:+.3f}) "
            f"| tau2={res['sum_tau_sq_mean']:.1f} maxRMS={res['max_joint_tau_rms']:.2f} actR={res['action_rate_mean']:.3f}"
        )

    os.makedirs(os.path.dirname(os.path.abspath(args_cli.out)), exist_ok=True)
    with open(args_cli.out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"[INFO] Saved report to {args_cli.out}")

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
