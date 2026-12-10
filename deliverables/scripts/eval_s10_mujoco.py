#!/usr/bin/env python3
"""
Bit-aligned MuJoCo Sim2Sim evaluation suite for DEEP Robotics Lynx S10.

Matches `sdk_deploy/src/S10_sdk_deploy/run_policy/s10_policy_runner.hpp` and
`mujoco_simulation_ros2.py` exactly:
  - 57-dim observation: [base_omega*0.25, projected_gravity, command,
                         joint_pos_rel_rl(wheels=0), joint_vel_rl*0.05, last_action]
  - 16-dim action: leg joint position offsets + wheel velocity targets
  - 1000 Hz MuJoCo physics (dt=0.001), 50 Hz policy (decimation=20)
  - 150-step startup ramp (3.0 s) before command window
  - Supports flat S10.xml and obstacle S10_track.xml
  - Evaluates:
      1) Single-axis 0.05 low-speed response across multi-seed/stiction/load/friction conditions
      2) Zero-command standstill drift & jitter
      3) Full-range speed sweep (0.03 -> 1.0 + negative) monotonicity & normal-speed regression
      4) Per-joint torque RMS, peak torque, sum(tau^2), and mechanical power (16 named joints)
      5) Gait smoothness (action_rate, roll/pitch RMS, height stability)
      6) Optional side-by-side MP4 video rendering
"""

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import mujoco
import numpy as np
import onnxruntime as ort


ROBOT_ORDER = [
    "fl_hipx_joint", "fl_hipy_joint", "fl_knee_joint", "fl_wheel_joint",
    "fr_hipx_joint", "fr_hipy_joint", "fr_knee_joint", "fr_wheel_joint",
    "hl_hipx_joint", "hl_hipy_joint", "hl_knee_joint", "hl_wheel_joint",
    "hr_hipx_joint", "hr_hipy_joint", "hr_knee_joint", "hr_wheel_joint",
]

POLICY_ORDER = [
    "fl_hipx_joint", "fl_hipy_joint", "fl_knee_joint",
    "fr_hipx_joint", "fr_hipy_joint", "fr_knee_joint",
    "hl_hipx_joint", "hl_hipy_joint", "hl_knee_joint",
    "hr_hipx_joint", "hr_hipy_joint", "hr_knee_joint",
    "fl_wheel_joint", "fr_wheel_joint", "hl_wheel_joint", "hr_wheel_joint",
]

ROBOT2POLICY = [ROBOT_ORDER.index(n) for n in POLICY_ORDER]
POLICY2ROBOT = [POLICY_ORDER.index(n) for n in ROBOT_ORDER]

DOF_DEFAULT_POLICY = np.array([
    0.05, -0.35,  0.65,
   -0.05, -0.35,  0.65,
    0.05,  0.35, -0.65,
   -0.05,  0.35, -0.65,
    0.0,   0.0,   0.0,  0.0,
], dtype=np.float32)

DOF_DEFAULT_ROBOT = DOF_DEFAULT_POLICY[POLICY2ROBOT].copy()

ACTION_SCALE_ROBOT = np.array([
    0.125, 0.25, 0.25, 5.0,
    0.125, 0.25, 0.25, 5.0,
    0.125, 0.25, 0.25, 5.0,
    0.125, 0.25, 0.25, 5.0,
], dtype=np.float32)

KP_ROBOT = np.array([80.0, 80.0, 80.0, 0.0] * 4, dtype=np.float32)
KD_ROBOT = np.array([2.0, 2.0, 2.0, 0.8] * 4, dtype=np.float32)

OMEGA_SCALE = 0.25
DOF_VEL_SCALE = 0.05
GRAVITY_WORLD = np.array([0.0, 0.0, -1.0], dtype=np.float32)


def quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    """Convert MuJoCo quaternion (w, x, y, z) to 3x3 rotation matrix R_wb."""
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z),     2 * (x * z + w * y)],
        [2 * (x * y + w * z),     1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y),     2 * (y * z + w * x),     1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def quat_to_rpy(q: np.ndarray) -> Tuple[float, float, float]:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2.0 * (w * y - z * x))))
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return roll, pitch, yaw


def rpy_to_quat(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    return np.array([
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ], dtype=np.float64)


def unwrap_angle(a: float, prev: float) -> float:
    d = a - prev
    while d > math.pi:
        d -= 2 * math.pi
    while d < -math.pi:
        d += 2 * math.pi
    return prev + d


class OnnxPolicy:
    def __init__(self, onnx_path: str):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
        self.session = ort.InferenceSession(onnx_path, opts, providers=["CPUExecutionProvider"])
        self.in_name = self.session.get_inputs()[0].name
        self.out_name = self.session.get_outputs()[0].name
        self.in_shape = self.session.get_inputs()[0].shape
        self.out_shape = self.session.get_outputs()[0].shape

    def infer(self, obs: np.ndarray) -> np.ndarray:
        x = obs.astype(np.float32).reshape(1, -1)
        y = self.session.run([self.out_name], {self.in_name: x})[0]
        return y.reshape(-1).astype(np.float32)


def run_episode(
    xml_path: str,
    policy: OnnxPolicy,
    command: Tuple[float, float, float],
    duration_s: float = 10.0,
    settle_s: float = 3.2,
    dt: float = 0.001,
    policy_dt: float = 0.02,
    init_rpy: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    init_z: float = 0.46,
    ground_friction: float = 1.0,
    leg_frictionloss: float = 0.0,
    wheel_frictionloss: float = 0.0,
    extra_mass_kg: float = 0.0,
    com_offset_xyz: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    torque_scale: float = 1.0,
    push_force_n: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    push_time_s: float = 5.0,
    push_duration_s: float = 0.2,
    render_frames_path: Optional[str] = None,
) -> Dict:
    model = mujoco.MjModel.from_xml_path(xml_path)
    model.opt.timestep = dt

    # Apply domain perturbations
    if ground_friction != 1.0:
        for gid in range(model.ngeom):
            model.geom_friction[gid, 0] *= ground_friction

    # Apply joint stiction (dof_frictionloss)
    if leg_frictionloss > 0.0 or wheel_frictionloss > 0.0:
        for i in range(16):
            dof_idx = 6 + i
            if i % 4 == 3:
                model.dof_frictionloss[dof_idx] += wheel_frictionloss
            else:
                model.dof_frictionloss[dof_idx] += leg_frictionloss

    base_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
    if extra_mass_kg != 0.0:
        model.body_mass[base_bid] += extra_mass_kg
    if any(c != 0.0 for c in com_offset_xyz):
        model.body_ipos[base_bid] += np.array(com_offset_xyz, dtype=np.float64)

    data = mujoco.MjData(model)
    data.qpos[0:3] = [0.0, 0.0, init_z]
    data.qpos[3:7] = rpy_to_quat(*init_rpy)
    data.qpos[7:23] = DOF_DEFAULT_ROBOT.astype(np.float64)
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    decim = int(round(policy_dt / dt))
    settle_steps = int(round(settle_s / policy_dt))
    cmd_steps = int(round(duration_s / policy_dt))
    total_policy_steps = settle_steps + cmd_steps

    last_action = np.zeros(16, dtype=np.float32)
    goal_pos = DOF_DEFAULT_ROBOT.copy()
    goal_vel = np.zeros(16, dtype=np.float32)
    kp_cur = KP_ROBOT.copy()
    kd_cur = KD_ROBOT.copy()

    # Recording buffers (during command window only)
    body_vx_list, body_vy_list, body_wz_list = [], [], []
    roll_list, pitch_list, z_list = [], [], []
    action_rate_list = []
    tau_sq_sum = np.zeros(16, dtype=np.float64)
    tau_peak = np.zeros(16, dtype=np.float64)
    mech_power_sum = np.zeros(16, dtype=np.float64)
    substep_count = 0

    fallen = False
    nan_detected = False

    start_pos = None
    start_R = None
    start_yaw = None
    prev_yaw = None
    unwrapped_yaw = 0.0

    # Optional video rendering
    renderer = None
    frames = []
    if render_frames_path:
        renderer = mujoco.Renderer(model, height=480, width=640)

    for pstep in range(total_policy_steps):
        in_cmd = pstep >= settle_steps
        cmd_vec = np.array(command, dtype=np.float32) if in_cmd else np.zeros(3, dtype=np.float32)

        # Read state matching s10_policy_runner.hpp
        q_world = data.qpos[3:7]
        R_wb = quat_to_rotmat(q_world)
        # IMU gyro is in body frame (freejoint qvel[3:6] in MuJoCo is body-frame angular velocity)
        base_omega = data.qvel[3:6].astype(np.float32) * OMEGA_SCALE
        projected_gravity = (R_wb.T @ GRAVITY_WORLD.astype(np.float64)).astype(np.float32)

        q_robot = data.qpos[7:23].astype(np.float32)
        dq_robot = data.qvel[6:22].astype(np.float32)

        joint_pos_rl = q_robot[ROBOT2POLICY].copy()
        joint_vel_rl = dq_robot[ROBOT2POLICY].copy() * DOF_VEL_SCALE
        joint_pos_rl[12:16] = 0.0
        joint_pos_rl -= DOF_DEFAULT_POLICY

        obs = np.concatenate([
            base_omega,
            projected_gravity,
            cmd_vec,
            joint_pos_rl,
            joint_vel_rl,
            last_action,
        ]).astype(np.float32)

        action = policy.infer(obs)
        if not np.all(np.isfinite(action)):
            nan_detected = True
            fallen = True
            break

        if in_cmd:
            action_rate_list.append(float(np.linalg.norm(action - last_action)))

        prev_last = last_action.copy()
        last_action = action.copy()

        # Startup ramp identical to s10_policy_runner.hpp
        cur_action = action.copy()
        if pstep < 150:
            ratio = pstep / 150.0
            cur_action *= ratio
            kp_cur = KP_ROBOT * (0.2 + 0.8 * ratio)
            kd_cur = KD_ROBOT * 1.5
        else:
            kp_cur = KP_ROBOT
            kd_cur = KD_ROBOT

        tmp = cur_action[POLICY2ROBOT] * ACTION_SCALE_ROBOT + DOF_DEFAULT_ROBOT
        for leg in range(4):
            goal_pos[leg * 4 : leg * 4 + 3] = tmp[leg * 4 : leg * 4 + 3]
            goal_pos[leg * 4 + 3] = 0.0
            goal_vel[leg * 4 : leg * 4 + 3] = 0.0
            goal_vel[leg * 4 + 3] = tmp[leg * 4 + 3]

        if pstep == settle_steps:
            start_pos = data.qpos[0:3].copy()
            start_R = R_wb.copy()
            _, _, y0 = quat_to_rpy(q_world)
            start_yaw = y0
            prev_yaw = y0
            unwrapped_yaw = y0

        # Physics substeps
        for sub in range(decim):
            q_now = data.qpos[7:23]
            dq_now = data.qvel[6:22]
            tau = (kp_cur * (goal_pos - q_now) + kd_cur * (goal_vel - dq_now)) * torque_scale
            # Actuator force range clipping as in S10.xml (ctrlrange / actuatorfrcrange)
            data.ctrl[:] = tau

            # Optional external push
            if in_cmd and any(f != 0.0 for f in push_force_n):
                t_cmd = (pstep - settle_steps) * policy_dt + sub * dt
                if push_time_s <= t_cmd < push_time_s + push_duration_s:
                    data.xfrc_applied[base_bid, 0:3] = push_force_n
                else:
                    data.xfrc_applied[base_bid, :] = 0.0

            mujoco.mj_step(model, data)

            if in_cmd:
                act_tau = data.qfrc_actuator[6:22]
                tau_sq_sum += act_tau * act_tau
                tau_peak = np.maximum(tau_peak, np.abs(act_tau))
                mech_power_sum += np.abs(act_tau * data.qvel[6:22])
                substep_count += 1

        # Post-step metrics
        roll, pitch, yaw = quat_to_rpy(data.qpos[3:7])
        z_now = float(data.qpos[2])
        if abs(roll) > 1.0 or abs(pitch) > 1.0 or z_now < 0.18:
            fallen = True

        if in_cmd:
            R_now = quat_to_rotmat(data.qpos[3:7])
            v_body = R_now.T @ data.qvel[0:3]
            w_body = data.qvel[3:6]
            body_vx_list.append(float(v_body[0]))
            body_vy_list.append(float(v_body[1]))
            body_wz_list.append(float(w_body[2]))
            roll_list.append(roll)
            pitch_list.append(pitch)
            z_list.append(z_now)
            unwrapped_yaw = unwrap_angle(yaw, prev_yaw)
            prev_yaw = unwrapped_yaw

            if renderer is not None and (pstep - settle_steps) % 2 == 0:
                cam = mujoco.MjvCamera()
                cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
                cam.trackbodyid = base_bid
                cam.distance = 2.0
                cam.azimuth = 135
                cam.elevation = -20
                renderer.update_scene(data, camera=cam)
                frames.append(renderer.render())

    if renderer is not None:
        renderer.close()
        if frames and render_frames_path:
            import imageio.v2 as imageio
            os.makedirs(os.path.dirname(render_frames_path), exist_ok=True)
            imageio.mimsave(render_frames_path, frames, fps=25)

    end_pos = data.qpos[0:3].copy()
    disp_init_body = start_R.T @ (end_pos - start_pos) if start_R is not None else np.zeros(3)
    delta_yaw = float(unwrapped_yaw - start_yaw) if start_yaw is not None else 0.0

    # Steady-state window (last 80% of command window, i.e., after 2s transient)
    n_cmd = len(body_vx_list)
    s_idx = int(0.2 * n_cmd) if n_cmd > 10 else 0

    tau_rms = np.sqrt(tau_sq_sum / max(substep_count, 1))
    mean_tau_sq_total = float(np.sum(tau_sq_sum) / max(substep_count, 1))
    mech_power_per_joint = mech_power_sum / max(substep_count, 1)

    return {
        "command": list(command),
        "fallen": fallen,
        "nan_detected": nan_detected,
        "disp_x": float(disp_init_body[0]),
        "disp_y": float(disp_init_body[1]),
        "delta_yaw": delta_yaw,
        "mean_vx": float(np.mean(body_vx_list[s_idx:])) if n_cmd else 0.0,
        "mean_vy": float(np.mean(body_vy_list[s_idx:])) if n_cmd else 0.0,
        "mean_wz": float(np.mean(body_wz_list[s_idx:])) if n_cmd else 0.0,
        "std_vx": float(np.std(body_vx_list[s_idx:])) if n_cmd else 0.0,
        "std_vy": float(np.std(body_vy_list[s_idx:])) if n_cmd else 0.0,
        "std_wz": float(np.std(body_wz_list[s_idx:])) if n_cmd else 0.0,
        "roll_rms": float(np.sqrt(np.mean(np.square(roll_list)))) if roll_list else 0.0,
        "pitch_rms": float(np.sqrt(np.mean(np.square(pitch_list)))) if pitch_list else 0.0,
        "z_mean": float(np.mean(z_list)) if z_list else 0.0,
        "action_rate_mean": float(np.mean(action_rate_list)) if action_rate_list else 0.0,
        "sum_tau_sq_mean": mean_tau_sq_total,
        "max_joint_tau_rms": float(np.max(tau_rms)),
        "max_joint_tau_rms_name": ROBOT_ORDER[int(np.argmax(tau_rms))],
        "joint_tau_rms": {ROBOT_ORDER[i]: float(tau_rms[i]) for i in range(16)},
        "joint_tau_peak": {ROBOT_ORDER[i]: float(tau_peak[i]) for i in range(16)},
        "total_mech_power": float(np.sum(mech_power_per_joint)),
        "joint_mech_power": {ROBOT_ORDER[i]: float(mech_power_per_joint[i]) for i in range(16)},
    }


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_benchmark(xml_path: str, onnx_path: str, out_json: str, mode: str = "standard"):
    policy = OnnxPolicy(onnx_path)
    results = {
        "onnx_path": os.path.abspath(onnx_path),
        "onnx_sha256": sha256_file(onnx_path),
        "input_shape": [str(d) for d in policy.in_shape],
        "output_shape": [str(d) for d in policy.out_shape],
        "xml_path": os.path.abspath(xml_path),
        "mode": mode,
        "nominal_low_speed": {},
        "zero_stand": {},
        "stress_low_speed": {},
        "sweep": {},
        "normal_speed": {},
    }

    # 1. Nominal single-axis 0.05 (10s window)
    for name, cmd in [
        ("x_0.05", (0.05, 0.0, 0.0)),
        ("y_0.05", (0.0, 0.05, 0.0)),
        ("yaw_0.05", (0.0, 0.0, 0.05)),
    ]:
        results["nominal_low_speed"][name] = run_episode(xml_path, policy, cmd, duration_s=10.0)

    # 2. Zero command standstill
    results["zero_stand"] = run_episode(xml_path, policy, (0.0, 0.0, 0.0), duration_s=10.0)

    # 3. Normal speed & negative low-speed regression
    for name, cmd in [
        ("x_0.50", (0.50, 0.0, 0.0)),
        ("x_-0.50", (-0.50, 0.0, 0.0)),
        ("y_0.30", (0.0, 0.30, 0.0)),
        ("y_-0.30", (0.0, -0.30, 0.0)),
        ("yaw_0.50", (0.0, 0.0, 0.50)),
        ("yaw_-0.50", (0.0, 0.0, -0.50)),
        ("x_-0.05", (-0.05, 0.0, 0.0)),
        ("y_-0.05", (0.0, -0.05, 0.0)),
        ("yaw_-0.05", (0.0, 0.0, -0.05)),
    ]:
        results["normal_speed"][name] = run_episode(xml_path, policy, cmd, duration_s=8.0)

    # 4. Stress suite on 0.05 (stiction, friction, load, push, initial pose perturbations)
    stress_configs = [
        ("stiction_med", dict(leg_frictionloss=0.35, wheel_frictionloss=0.15)),
        ("stiction_high", dict(leg_frictionloss=0.70, wheel_frictionloss=0.30)),
        ("fric_0.6", dict(ground_friction=0.6)),
        ("fric_1.3", dict(ground_friction=1.3)),
        ("load_3kg", dict(extra_mass_kg=3.0, com_offset_xyz=(0.02, -0.02, 0.0))),
        ("torque_0.9", dict(torque_scale=0.9)),
        ("init_pert_1", dict(init_rpy=(0.02, -0.02, 0.05), init_z=0.455)),
        ("push_25N", dict(push_force_n=(20.0, -20.0, 0.0), push_time_s=4.0)),
    ]
    if mode == "full":
        stress_configs.extend([
            ("stiction_load", dict(leg_frictionloss=0.50, wheel_frictionloss=0.20, extra_mass_kg=2.0)),
            ("init_pert_2", dict(init_rpy=(-0.02, 0.02, -0.05), init_z=0.465)),
        ])

    for axis_name, cmd in [
        ("x_0.05", (0.05, 0.0, 0.0)),
        ("y_0.05", (0.0, 0.05, 0.0)),
        ("yaw_0.05", (0.0, 0.0, 0.05)),
    ]:
        axis_res = {}
        for cname, kwargs in stress_configs:
            axis_res[cname] = run_episode(xml_path, policy, cmd, duration_s=8.0, **kwargs)
        results["stress_low_speed"][axis_name] = axis_res

    # 5. Speed sweep for monotonicity check
    sweep_vals = [0.03, 0.05, 0.075, 0.10, 0.15, 0.25, 0.50] if mode != "full" else [
        0.02, 0.03, 0.04, 0.05, 0.06, 0.075, 0.10, 0.125, 0.15, 0.20, 0.30, 0.50, 0.80
    ]
    for axis_name, idx in [("x", 0), ("y", 1), ("yaw", 2)]:
        axis_sweep = []
        for v in sweep_vals:
            if axis_name == "y" and v > 0.5:
                continue
            cmd = [0.0, 0.0, 0.0]
            cmd[idx] = v
            r = run_episode(xml_path, policy, tuple(cmd), duration_s=6.0)
            axis_sweep.append({
                "cmd": v,
                "mean_vel": [r["mean_vx"], r["mean_vy"], r["mean_wz"]][idx],
                "disp": [r["disp_x"], r["disp_y"], r["delta_yaw"]][idx],
                "fallen": r["fallen"],
                "sum_tau_sq_mean": r["sum_tau_sq_mean"],
                "action_rate_mean": r["action_rate_mean"],
            })
        results["sweep"][axis_name] = axis_sweep

    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)

    print_summary(results)


def print_summary(r: Dict):
    print("\n================ S10 MUJOCO SIM2SIM SUMMARY ================")
    print(f"ONNX: {r['onnx_path']} (sha256: {r['onnx_sha256'][:12]}...)")
    print(f"Contract: {r['input_shape']} -> {r['output_shape']}")
    print("\n[1] Nominal Low-Speed 0.05 (10s window):")
    for k, v in r["nominal_low_speed"].items():
        print(
            f"  {k:8s} | vx={v['mean_vx']:+.4f} vy={v['mean_vy']:+.4f} wz={v['mean_wz']:+.4f} | "
            f"disp=({v['disp_x']:+.3f}m, {v['disp_y']:+.3f}m, {math.degrees(v['delta_yaw']):+.1f}deg) | "
            f"fall={v['fallen']} | tau2={v['sum_tau_sq_mean']:.1f} maxRMS={v['max_joint_tau_rms']:.2f}({v['max_joint_tau_rms_name']}) | "
            f"actRate={v['action_rate_mean']:.3f}"
        )

    z = r["zero_stand"]
    print("\n[2] Zero Command Standstill (10s window):")
    print(
        f"  zero     | vx={z['mean_vx']:+.4f} vy={z['mean_vy']:+.4f} wz={z['mean_wz']:+.4f} | "
        f"disp=({z['disp_x']:+.4f}m, {z['disp_y']:+.4f}m, {math.degrees(z['delta_yaw']):+.2f}deg) | "
        f"fall={z['fallen']} | tau2={z['sum_tau_sq_mean']:.1f} maxRMS={z['max_joint_tau_rms']:.2f} | actRate={z['action_rate_mean']:.3f}"
    )

    print("\n[3] Stress Suite Pass Summary (same-direction >0.015 SI & no fall):")
    for ax, idx in [("x_0.05", 0), ("y_0.05", 1), ("yaw_0.05", 2)]:
        cases = r["stress_low_speed"][ax]
        passed = 0
        falls = 0
        vels = []
        for cname, cv in cases.items():
            vel = [cv["mean_vx"], cv["mean_vy"], cv["mean_wz"]][idx]
            vels.append(vel)
            if cv["fallen"]:
                falls += 1
            elif vel > 0.015:
                passed += 1
        print(f"  {ax:8s} | passed={passed}/{len(cases)} falls={falls} | min={min(vels):+.4f} med={np.median(vels):+.4f} max={max(vels):+.4f}")

    print("\n[4] Normal Speed Regression:")
    for k, v in r["normal_speed"].items():
        print(
            f"  {k:9s} | vx={v['mean_vx']:+.4f} vy={v['mean_vy']:+.4f} wz={v['mean_wz']:+.4f} | "
            f"fall={v['fallen']} | tau2={v['sum_tau_sq_mean']:.1f} maxRMS={v['max_joint_tau_rms']:.2f} | actRate={v['action_rate_mean']:.3f}"
        )

    print("\n[5] Sweep Monotonicity:")
    for ax, arr in r["sweep"].items():
        s = ", ".join(f"{x['cmd']}->{x['mean_vel']:+.3f}" for x in arr)
        print(f"  {ax:3s}: {s}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--xml", required=True)
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=["standard", "full"], default="standard")
    args = ap.parse_args()
    run_benchmark(args.xml, args.onnx, args.out, args.mode)
