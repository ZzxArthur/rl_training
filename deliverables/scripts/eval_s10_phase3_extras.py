#!/usr/bin/env python3
"""
Phase 3 Gates 3C (S10_track.xml obstacles), 3D (side-by-side videos/GIFs/contact sheets &
trajectory capture), and 3E (sdk_deploy ONNX engineering & numerical safety audit).
"""

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import imageio.v2 as imageio
import mujoco
import numpy as np
import onnx
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageFont

# Reuse exact bit-aligned S10 constants from eval_s10_mujoco.py
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_s10_mujoco import (
    ACTION_SCALE_ROBOT,
    DOF_DEFAULT_POLICY,
    DOF_DEFAULT_ROBOT,
    GRAVITY_WORLD,
    KD_ROBOT,
    KP_ROBOT,
    OMEGA_SCALE,
    DOF_VEL_SCALE,
    POLICY2ROBOT,
    ROBOT2POLICY,
    ROBOT_ORDER,
    OnnxPolicy,
    quat_to_rotmat,
    quat_to_rpy,
    rpy_to_quat,
    sha256_file,
    unwrap_angle,
)


def rollout_s10(
    xml_path: str,
    policy: OnnxPolicy,
    command: Tuple[float, float, float],
    duration_s: float = 10.0,
    settle_s: float = 3.2,
    init_pos: Tuple[float, float, float] = (0.0, 0.0, 0.46),
    init_rpy: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    render: bool = False,
    render_fps: int = 25,
    width: int = 480,
    height: int = 360,
    cam_distance: float = 1.9,
    cam_azimuth: float = 135.0,
    cam_elevation: float = -20.0,
    record_traj: bool = False,
) -> Tuple[Dict, List[np.ndarray], Optional[Dict]]:
    model = mujoco.MjModel.from_xml_path(xml_path)
    dt = 0.001
    policy_dt = 0.02
    model.opt.timestep = dt
    data = mujoco.MjData(model)

    data.qpos[0:3] = np.array(init_pos, dtype=np.float64)
    data.qpos[3:7] = rpy_to_quat(*init_rpy)
    data.qpos[7:23] = DOF_DEFAULT_ROBOT.astype(np.float64)
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    renderer = None
    cam = None
    if render:
        renderer = mujoco.Renderer(model, height=height, width=width)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.distance = cam_distance
        cam.azimuth = cam_azimuth
        cam.elevation = cam_elevation

    decimation = int(round(policy_dt / dt))
    settle_steps = int(round(settle_s / policy_dt))
    cmd_steps = int(round(duration_s / policy_dt))
    total_steps = settle_steps + cmd_steps
    render_stride = max(1, int(round((1.0 / policy_dt) / render_fps)))

    last_action = np.zeros(16, dtype=np.float32)
    action_policy = np.zeros(16, dtype=np.float32)
    fallen = False
    nan_detected = False

    start_pos = None
    start_yaw = None
    start_rot = None
    prev_yaw = quat_to_rpy(data.qpos[3:7])[2]
    unwrapped_yaw = prev_yaw

    body_vx_list, body_vy_list, body_wz_list = [], [], []
    roll_list, pitch_list, z_list, action_rate_list = [], [], [], []
    tau_sq_sum = np.zeros(16, dtype=np.float64)
    tau_peak = np.zeros(16, dtype=np.float64)
    mech_power_sum = np.zeros(16, dtype=np.float64)
    substep_count = 0
    max_z = float(data.qpos[2])

    frames: List[np.ndarray] = []
    traj = (
        {"t": [], "disp_x": [], "disp_y": [], "delta_yaw_deg": [], "vx": [], "vy": [], "wz": [], "z": [], "roll_deg": [], "pitch_deg": [], "tau2": []}
        if record_traj
        else None
    )

    for step in range(total_steps):
        in_cmd = step >= settle_steps
        cmd_vec = np.array(command if in_cmd else (0.0, 0.0, 0.0), dtype=np.float32)

        q = data.qpos[3:7]
        R_wb = quat_to_rotmat(q)
        base_omega = data.qvel[3:6].astype(np.float32)
        proj_grav = (R_wb.T @ GRAVITY_WORLD).astype(np.float32)

        q_robot = data.qpos[7:23].astype(np.float32)
        dq_robot = data.qvel[6:22].astype(np.float32)
        q_policy = q_robot[ROBOT2POLICY]
        dq_policy = dq_robot[ROBOT2POLICY]

        pos_rel = q_policy - DOF_DEFAULT_POLICY
        pos_rel[12:16] = 0.0

        obs = np.concatenate([
            base_omega * OMEGA_SCALE,
            proj_grav,
            cmd_vec,
            pos_rel,
            dq_policy * DOF_VEL_SCALE,
            last_action,
        ]).astype(np.float32)

        raw_action = policy.infer(obs)
        if not np.all(np.isfinite(raw_action)):
            nan_detected = True
            raw_action = np.zeros(16, dtype=np.float32)

        if in_cmd:
            action_rate_list.append(float(np.linalg.norm(raw_action - last_action)))

        last_action = raw_action.copy()
        action_policy = raw_action.copy()
        action_robot = action_policy[POLICY2ROBOT]
        action_scaled = action_robot * ACTION_SCALE_ROBOT

        if step == settle_steps:
            start_pos = data.qpos[0:3].copy()
            _, _, y0 = quat_to_rpy(data.qpos[3:7])
            start_yaw = unwrapped_yaw
            cy, sy = math.cos(y0), math.sin(y0)
            start_rot = np.array([[cy, sy], [-sy, cy]], dtype=np.float64)

        step_tau_sq = 0.0
        for _ in range(decimation):
            q_r = data.qpos[7:23].astype(np.float32)
            dq_r = data.qvel[6:22].astype(np.float32)

            q_des = DOF_DEFAULT_ROBOT + action_scaled
            dq_des = np.zeros(16, dtype=np.float32)
            for wi in (3, 7, 11, 15):
                q_des[wi] = 0.0
                dq_des[wi] = action_scaled[wi]

            tau = KP_ROBOT * (q_des - q_r) + KD_ROBOT * (dq_des - dq_r)
            data.ctrl[:16] = tau.astype(np.float64)
            mujoco.mj_step(model, data)

            if in_cmd:
                tau_act = data.actuator_force[:16]
                dq_act = data.qvel[6:22]
                tau_sq_sum += tau_act * tau_act
                tau_peak = np.maximum(tau_peak, np.abs(tau_act))
                mech_power_sum += np.abs(tau_act * dq_act)
                step_tau_sq += float(np.sum(tau_act * tau_act))
                substep_count += 1

        roll, pitch, yaw = quat_to_rpy(data.qpos[3:7])
        unwrapped_yaw = unwrap_angle(yaw, prev_yaw)
        prev_yaw = unwrapped_yaw
        max_z = max(max_z, float(data.qpos[2]))

        if in_cmd:
            R_wb_now = quat_to_rotmat(data.qpos[3:7])
            v_body = R_wb_now.T @ data.qvel[0:3]
            body_vx_list.append(float(v_body[0]))
            body_vy_list.append(float(v_body[1]))
            body_wz_list.append(float(data.qvel[5]))
            roll_list.append(roll)
            pitch_list.append(pitch)
            z_list.append(float(data.qpos[2]))

            disp_w = data.qpos[0:2] - start_pos[0:2]
            disp_b = start_rot @ disp_w
            dyaw = float(unwrapped_yaw - start_yaw)

            if record_traj:
                t_cmd = (step - settle_steps) * policy_dt
                traj["t"].append(round(t_cmd, 3))
                traj["disp_x"].append(float(disp_b[0]))
                traj["disp_y"].append(float(disp_b[1]))
                traj["delta_yaw_deg"].append(math.degrees(dyaw))
                traj["vx"].append(float(v_body[0]))
                traj["vy"].append(float(v_body[1]))
                traj["wz"].append(float(data.qvel[5]))
                traj["z"].append(float(data.qpos[2]))
                traj["roll_deg"].append(math.degrees(roll))
                traj["pitch_deg"].append(math.degrees(pitch))
                traj["tau2"].append(step_tau_sq / decimation)

            if render and ((step - settle_steps) % render_stride == 0):
                cam.lookat[0] = float(data.qpos[0])
                cam.lookat[1] = float(data.qpos[1])
                cam.lookat[2] = float(data.qpos[2]) - 0.05
                renderer.update_scene(data, camera=cam)
                frame = renderer.render().copy()
                frames.append(frame)

            if abs(roll) > 1.25 or abs(pitch) > 1.25:
                fallen = True
                if not render:
                    break

    if renderer is not None:
        renderer.close()

    disp_world = data.qpos[0:3] - start_pos if start_pos is not None else np.zeros(3)
    disp_b = start_rot @ disp_world[0:2] if start_rot is not None else np.zeros(2)
    delta_yaw = float(unwrapped_yaw - start_yaw) if start_yaw is not None else 0.0
    n_cmd = len(body_vx_list)
    s_idx = int(0.2 * n_cmd) if n_cmd > 10 else 0
    tau_rms = np.sqrt(tau_sq_sum / max(substep_count, 1))

    metrics = {
        "command": list(command),
        "fallen": fallen,
        "nan_detected": nan_detected,
        "disp_x": float(disp_b[0]),
        "disp_y": float(disp_b[1]),
        "disp_z": float(disp_world[2]),
        "max_z": float(max_z),
        "euclid_dist_xy": float(np.linalg.norm(disp_world[0:2])),
        "delta_yaw_deg": math.degrees(delta_yaw),
        "mean_vx": float(np.mean(body_vx_list[s_idx:])) if n_cmd else 0.0,
        "mean_vy": float(np.mean(body_vy_list[s_idx:])) if n_cmd else 0.0,
        "mean_wz": float(np.mean(body_wz_list[s_idx:])) if n_cmd else 0.0,
        "roll_rms_deg": math.degrees(float(np.sqrt(np.mean(np.square(roll_list))))) if roll_list else 0.0,
        "pitch_rms_deg": math.degrees(float(np.sqrt(np.mean(np.square(pitch_list))))) if pitch_list else 0.0,
        "action_rate_mean": float(np.mean(action_rate_list)) if action_rate_list else 0.0,
        "sum_tau_sq_mean": float(np.sum(tau_sq_sum) / max(substep_count, 1)),
        "max_joint_tau_rms": float(np.max(tau_rms)),
        "max_joint_tau_rms_name": ROBOT_ORDER[int(np.argmax(tau_rms))],
        "joint_tau_rms": {ROBOT_ORDER[i]: float(tau_rms[i]) for i in range(16)},
        "total_mech_power": float(np.sum(mech_power_sum / max(substep_count, 1))),
    }
    return metrics, frames, traj


def annotate_side_by_side(
    left_frames: List[np.ndarray],
    right_frames: List[np.ndarray],
    title: str,
    left_label: str,
    right_label: str,
    left_traj: Optional[Dict],
    right_traj: Optional[Dict],
    fps: int,
    mp4_path: str,
    gif_path: str,
    sheet_path: str,
):
    n = min(len(left_frames), len(right_frames))
    if n == 0:
        return
    h, w, _ = left_frames[0].shape
    banner_h = 44
    out_w = w * 2 + 4
    out_h = h + banner_h

    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 14)
        font_sm = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 13)
    except Exception:
        font = ImageFont.load_default()
        font_sm = font

    composed = []
    stride_traj = max(1, int(round(50 / fps)))
    for i in range(n):
        canvas = Image.new("RGB", (out_w, out_h), (20, 24, 30))
        canvas.paste(Image.fromarray(left_frames[i]), (0, banner_h))
        canvas.paste(Image.fromarray(right_frames[i]), (w + 4, banner_h))
        draw = ImageDraw.Draw(canvas)
        # Divider line
        draw.rectangle([w, banner_h, w + 3, out_h], fill=(230, 230, 230))
        t_sec = i / float(fps)
        draw.text((10, 6), f"{title}   |   t = {t_sec:.2f}s", fill=(255, 255, 255), font=font)

        ti = min(i * stride_traj, len(left_traj["t"]) - 1) if left_traj and left_traj["t"] else None
        if ti is not None:
            l_info = (
                f"{left_label}  dx={left_traj['disp_x'][ti]:+.2f}m dy={left_traj['disp_y'][ti]:+.2f}m "
                f"yaw={left_traj['delta_yaw_deg'][ti]:+.1f}deg"
            )
            r_info = (
                f"{right_label}  dx={right_traj['disp_x'][ti]:+.2f}m dy={right_traj['disp_y'][ti]:+.2f}m "
                f"yaw={right_traj['delta_yaw_deg'][ti]:+.1f}deg"
            )
        else:
            l_info = left_label
            r_info = right_label
        draw.text((10, 25), l_info, fill=(255, 190, 120), font=font_sm)
        draw.text((w + 14, 25), r_info, fill=(130, 245, 160), font=font_sm)
        composed.append(np.asarray(canvas))

    os.makedirs(os.path.dirname(mp4_path), exist_ok=True)
    imageio.mimsave(mp4_path, composed, fps=fps, macro_block_size=1)

    # Downsampled GIF (10 fps, compact)
    gif_step = max(1, int(round(fps / 10)))
    gif_frames = [
        np.asarray(Image.fromarray(f).resize((int(out_w * 0.65), int(out_h * 0.65)), Image.Resampling.BILINEAR))
        for f in composed[::gif_step]
    ]
    imageio.mimsave(gif_path, gif_frames, fps=10, loop=0)

    # 4-frame contact sheet (0%, 33%, 66%, 99%) for fast visual audit
    idxs = [0, n // 3, (2 * n) // 3, n - 1]
    sheet = Image.new("RGB", (out_w, out_h * len(idxs)), (15, 15, 15))
    for r_i, fi in enumerate(idxs):
        sheet.paste(Image.fromarray(composed[fi]), (0, r_i * out_h))
    sheet.save(sheet_path)


def run_engineering_audit(factory_onnx: str, final_onnx: str) -> Dict:
    def inspect_model(path: str) -> Dict:
        m = onnx.load(path)
        onnx.checker.check_model(m)
        sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        inp = sess.get_inputs()[0]
        out = sess.get_outputs()[0]

        ops = [n.op_type for n in m.graph.node]
        opsets = [(o.domain, o.version) for o in m.opset_import]

        rng = np.random.default_rng(2026)
        tests = [
            ("gaussian_10k", rng.standard_normal((10000, 57)).astype(np.float32)),
            ("extreme_2k", rng.uniform(-10.0, 10.0, size=(2000, 57)).astype(np.float32)),
            ("near_zero_1k", rng.uniform(-1e-4, 1e-4, size=(1000, 57)).astype(np.float32)),
        ]
        nan_count = 0
        inf_count = 0
        max_abs_out = 0.0
        for _, arr in tests:
            for row in arr:
                y = sess.run([out.name], {inp.name: row.reshape(1, 57)})[0]
                nan_count += int(np.isnan(y).sum())
                inf_count += int(np.isinf(y).sum())
                max_abs_out = max(max_abs_out, float(np.max(np.abs(y))))

        # Latency benchmark (5,000 single-sample calls on CPU)
        sample = np.zeros((1, 57), dtype=np.float32)
        for _ in range(100):
            sess.run([out.name], {inp.name: sample})
        lat_us = []
        for _ in range(5000):
            t0 = time.perf_counter()
            sess.run([out.name], {inp.name: sample})
            lat_us.append((time.perf_counter() - t0) * 1e6)

        return {
            "path": os.path.abspath(path),
            "size_bytes": os.path.getsize(path),
            "sha256": sha256_file(path),
            "ir_version": int(m.ir_version),
            "opset_imports": opsets,
            "input_name": inp.name,
            "input_shape": [str(d) for d in inp.shape],
            "input_dtype": inp.type,
            "output_name": out.name,
            "output_shape": [str(d) for d in out.shape],
            "output_dtype": out.type,
            "node_ops": ops,
            "nan_count_13k": nan_count,
            "inf_count_13k": inf_count,
            "max_abs_output_13k": max_abs_out,
            "cpu_latency_us_median": float(np.median(lat_us)),
            "cpu_latency_us_p99": float(np.percentile(lat_us, 99)),
        }

    fac = inspect_model(factory_onnx)
    fin = inspect_model(final_onnx)
    contract_match = (
        fac["input_name"] == fin["input_name"]
        and fac["output_name"] == fin["output_name"]
        and fac["input_shape"] == fin["input_shape"]
        and fac["output_shape"] == fin["output_shape"]
        and fac["input_dtype"] == fin["input_dtype"]
        and fac["output_dtype"] == fin["output_dtype"]
        and fac["node_ops"] == fin["node_ops"]
        and fin["nan_count_13k"] == 0
        and fin["inf_count_13k"] == 0
    )
    return {
        "contract_exact_match": contract_match,
        "factory": fac,
        "final": fin,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xml_flat", required=True)
    ap.add_argument("--xml_track", required=True)
    ap.add_argument("--factory_onnx", required=True)
    ap.add_argument("--final_onnx", required=True)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    media_dir = os.path.join(args.out_dir, "media")
    os.makedirs(media_dir, exist_ok=True)

    fac_pol = OnnxPolicy(args.factory_onnx)
    fin_pol = OnnxPolicy(args.final_onnx)

    # ---------------- Gate 3E: Engineering Contract & Numerical Safety ----------------
    print("=== [Gate 3E] ONNX Engineering Contract & Numerical Safety Audit ===", flush=True)
    audit = run_engineering_audit(args.factory_onnx, args.final_onnx)
    with open(os.path.join(args.out_dir, "phase3_engineering_audit.json"), "w") as f:
        json.dump(audit, f, indent=2)
    print(
        f"  contract_exact_match={audit['contract_exact_match']} | "
        f"ops={audit['final']['node_ops']} | "
        f"NaN/Inf={audit['final']['nan_count_13k']}/{audit['final']['inf_count_13k']} | "
        f"CPU latency med={audit['final']['cpu_latency_us_median']:.1f}us p99={audit['final']['cpu_latency_us_p99']:.1f}us",
        flush=True,
    )

    # ---------------- Gate 3C: MuJoCo S10_track.xml Obstacle Course ----------------
    print("\n=== [Gate 3C] MuJoCo S10_track.xml Obstacle Course Comparison ===", flush=True)
    # Track segment 000 climbs the ramp from (0,-1.725) to (-0.7125,11.655); x=-0.15 aligns with the unobstructed doorway center [-0.75, +0.50]
    track_init_pos = (-0.15, -1.725, 0.46)
    track_yaw = math.atan2(11.6550 - (-1.7250), -0.7125 - 0.0)
    track_results = {"init_pos": list(track_init_pos), "init_yaw_rad": track_yaw, "cases": {}}
    for vx in [0.50, 0.80, 1.00]:
        cname = f"track_vx_{vx:.2f}"
        render_this = abs(vx - 0.80) < 1e-6
        m_fac, f_fac, t_fac = rollout_s10(
            args.xml_track, fac_pol, (vx, 0.0, 0.0), duration_s=18.0,
            init_pos=track_init_pos, init_rpy=(0.0, 0.0, track_yaw),
            render=render_this, render_fps=25, cam_distance=2.8, cam_azimuth=55.0, cam_elevation=-22.0,
            record_traj=render_this,
        )
        m_fin, f_fin, t_fin = rollout_s10(
            args.xml_track, fin_pol, (vx, 0.0, 0.0), duration_s=18.0,
            init_pos=track_init_pos, init_rpy=(0.0, 0.0, track_yaw),
            render=render_this, render_fps=25, cam_distance=2.8, cam_azimuth=55.0, cam_elevation=-22.0,
            record_traj=render_this,
        )
        track_results["cases"][cname] = {"factory": m_fac, "final": m_fin}
        print(
            f"  {cname:13s} | FACTORY: fall={m_fac['fallen']} dist={m_fac['euclid_dist_xy']:.2f}m dz={m_fac['disp_z']:+.2f}m maxZ={m_fac['max_z']:.2f} tau2={m_fac['sum_tau_sq_mean']:.1f} maxRMS={m_fac['max_joint_tau_rms']:.2f} | "
            f"FINAL: fall={m_fin['fallen']} dist={m_fin['euclid_dist_xy']:.2f}m dz={m_fin['disp_z']:+.2f}m maxZ={m_fin['max_z']:.2f} tau2={m_fin['sum_tau_sq_mean']:.1f} maxRMS={m_fin['max_joint_tau_rms']:.2f}",
            flush=True,
        )
        if render_this:
            annotate_side_by_side(
                f_fac, f_fin,
                title=f"S10 Obstacle Track (vx={vx:.2f} m/s)",
                left_label="Factory",
                right_label="Ours (Final)",
                left_traj=t_fac,
                right_traj=t_fin,
                fps=25,
                mp4_path=os.path.join(media_dir, "compare_track_vx080.mp4"),
                gif_path=os.path.join(media_dir, "compare_track_vx080.gif"),
                sheet_path=os.path.join(media_dir, "sheet_track_vx080.png"),
            )
    with open(os.path.join(args.out_dir, "phase3_track_comparison.json"), "w") as f:
        json.dump(track_results, f, indent=2)

    # ---------------- Gate 3D: Side-by-Side Low-Speed & Normal-Speed Videos + Trajectories ----------------
    print("\n=== [Gate 3D] Rendering Side-by-Side Videos, GIFs, Contact Sheets & Trajectories ===", flush=True)
    trajs = {}
    video_specs = [
        ("x_0.05",    (0.05, 0.0, 0.0),  10.0, 1.9, 130.0, -18.0, "Low-Speed Forward (vx = +0.05 m/s)"),
        ("y_0.05",    (0.0, 0.05, 0.0),  10.0, 1.9, 165.0, -20.0, "Low-Speed Lateral (vy = +0.05 m/s)"),
        ("yaw_0.05",  (0.0, 0.0, 0.05),  10.0, 2.0, 135.0, -38.0, "Low-Speed Yaw (wz = +0.05 rad/s)"),
        ("x_0.50",    (0.50, 0.0, 0.0),   8.0, 2.2, 120.0, -18.0, "Normal Speed Forward (vx = +0.50 m/s)"),
        ("y_0.30",    (0.0, 0.30, 0.0),   8.0, 2.2, 165.0, -20.0, "Normal Speed Lateral (vy = +0.30 m/s)"),
        ("yaw_-0.50", (0.0, 0.0, -0.50),  8.0, 2.2, 135.0, -38.0, "Normal Speed Yaw (wz = -0.50 rad/s)"),
    ]
    for name, cmd, dur, dist, az, el, title in video_specs:
        m_fac, f_fac, t_fac = rollout_s10(
            args.xml_flat, fac_pol, cmd, duration_s=dur,
            render=True, render_fps=25, cam_distance=dist, cam_azimuth=az, cam_elevation=el, record_traj=True,
        )
        m_fin, f_fin, t_fin = rollout_s10(
            args.xml_flat, fin_pol, cmd, duration_s=dur,
            render=True, render_fps=25, cam_distance=dist, cam_azimuth=az, cam_elevation=el, record_traj=True,
        )
        trajs[name] = {"factory": t_fac, "final": t_fin}
        annotate_side_by_side(
            f_fac, f_fin,
            title=title,
            left_label="Factory",
            right_label="Ours (Final)",
            left_traj=t_fac,
            right_traj=t_fin,
            fps=25,
            mp4_path=os.path.join(media_dir, f"compare_{name}.mp4"),
            gif_path=os.path.join(media_dir, f"compare_{name}.gif"),
            sheet_path=os.path.join(media_dir, f"sheet_{name}.png"),
        )
        print(f"  Rendered {name}: {len(f_fin)} frames -> media/compare_{name}.{{mp4,gif}} & sheet_{name}.png", flush=True)

    with open(os.path.join(args.out_dir, "phase3_trajectories.json"), "w") as f:
        json.dump(trajs, f)
    print("ALL PHASE 3 EXTRAS COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
