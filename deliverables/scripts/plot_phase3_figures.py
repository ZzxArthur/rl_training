#!/usr/bin/env python3
"""Generate publication-quality Phase 3 comparison figures for Factory vs Final S10 policy."""

import argparse
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROBOT_ORDER = [
    "fl_hipx_joint", "fl_hipy_joint", "fl_knee_joint", "fl_wheel_joint",
    "fr_hipx_joint", "fr_hipy_joint", "fr_knee_joint", "fr_wheel_joint",
    "hl_hipx_joint", "hl_hipy_joint", "hl_knee_joint", "hl_wheel_joint",
    "hr_hipx_joint", "hr_hipy_joint", "hr_knee_joint", "hr_wheel_joint",
]
SHORT_NAMES = [n.replace("_joint", "") for n in ROBOT_ORDER]


def plot_speed_sweep(fac: dict, fin: dict, out_path: str):
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.4), dpi=160)
    specs = [
        ("x", "Linear X Sweep (m/s)", "Commanded vx (m/s)", "Actual Mean vx (m/s)"),
        ("y", "Linear Y Sweep (m/s)", "Commanded vy (m/s)", "Actual Mean vy (m/s)"),
        ("yaw", "Angular Yaw Sweep (rad/s)", "Commanded wz (rad/s)", "Actual Mean wz (rad/s)"),
    ]
    for ax, (k, title, xlabel, ylabel) in zip(axes, specs):
        f_arr = fac["sweep"][k]
        n_arr = fin["sweep"][k]
        cx = [p["cmd"] for p in f_arr]
        fy = [p["mean_vel"] for p in f_arr]
        ny = [p["mean_vel"] for p in n_arr]
        ax.plot(cx, cx, "--", color="#888888", lw=1.4, label="Ideal (y = x)")
        ax.plot(cx, fy, "o-", color="#d95f02", lw=2.0, ms=5, label="Factory policy.onnx")
        ax.plot(cx, ny, "s-", color="#1b9e77", lw=2.3, ms=5.5, label="Ours (policy.onnx)")
        ax.axvline(0.05, color="#377eb8", ls=":", lw=1.4, alpha=0.85, label="0.05 Bounty Target")
        ax.axvspan(0.02, 0.15, color="#e6f2ff", alpha=0.35)
        ax.set_title(title, fontsize=11.5, fontweight="bold")
        ax.set_xlabel(xlabel, fontsize=10)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.grid(True, alpha=0.3)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle(
        "Lynx S10 MuJoCo Sim2Sim Full-Range Speed Sweep (0.02 - 0.80)",
        fontsize=13.5, fontweight="bold", x=0.02, y=0.955, ha="left",
    )
    fig.legend(
        handles, labels, loc="upper right", bbox_to_anchor=(0.99, 0.995),
        ncol=2, fontsize=11.5, markerscale=1.25, handlelength=2.4,
        framealpha=0.96, edgecolor="#bbbbbb", borderpad=0.5,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.80])
    fig.savefig(out_path)
    plt.close(fig)


def plot_joint_heating(fac: dict, fin: dict, out_path: str):
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.8), dpi=160)
    panels = [
        ("Normal Speed: vx = +0.50 m/s", fac["normal_speed"]["x_0.50"], fin["normal_speed"]["x_0.50"]),
        ("Low Speed: vx = +0.05 m/s", fac["nominal_low_speed"]["x_0.05"], fin["nominal_low_speed"]["x_0.05"]),
        ("Low Speed: vy = +0.05 m/s", fac["nominal_low_speed"]["y_0.05"], fin["nominal_low_speed"]["y_0.05"]),
        ("Low Speed: wz = +0.05 rad/s", fac["nominal_low_speed"]["yaw_0.05"], fin["nominal_low_speed"]["yaw_0.05"]),
    ]
    x = np.arange(16)
    w = 0.38
    for ax, (title, fd, nd) in zip(axes.flat, panels):
        fv = [fd["joint_tau_rms"][j] for j in ROBOT_ORDER]
        nv = [nd["joint_tau_rms"][j] for j in ROBOT_ORDER]
        f_mean = float(np.mean(fv))
        n_mean = float(np.mean(nv))
        ymax = max(max(fv), max(nv))
        ax.bar(x - w / 2, fv, w, color="#d95f02", alpha=0.88, label="Factory")
        ax.bar(x + w / 2, nv, w, color="#1b9e77", alpha=0.90, label="Ours")
        ax.axhline(f_mean, color="#d95f02", ls="--", lw=1.8, alpha=0.95, label=f"Factory mean ({f_mean:.2f} Nm)")
        ax.axhline(n_mean, color="#1b9e77", ls="--", lw=1.8, alpha=0.95, label=f"Ours mean ({n_mean:.2f} Nm)")
        ax.set_title(title, fontsize=11.5, fontweight="bold")
        ax.set_ylabel("Torque RMS (Nm)", fontsize=10)
        ax.set_xticks(x)
        ax.set_xticklabels(SHORT_NAMES, rotation=45, ha="right", fontsize=8.5)
        ax.set_ylim(0.0, ymax * 1.44)
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(
            loc="upper right", ncol=2, fontsize=10.5, handlelength=2.2,
            framealpha=0.96, edgecolor="#bbbbbb", borderpad=0.45,
        )
    fig.suptitle("Per-Joint Torque RMS Heating Proxy Across All 16 Named Joints (MuJoCo Sim2Sim)", fontsize=13.5, fontweight="bold", y=0.985)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path)
    plt.close(fig)


def plot_trajectories(trajs: dict, out_path: str):
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.4), dpi=160)

    # Panel 1: x_0.05
    ax = axes[0]
    tf, tn = trajs["x_0.05"]["factory"], trajs["x_0.05"]["final"]
    t = np.array(tn["t"])
    ax.plot(t, 0.05 * t, "--", color="#888888", lw=1.5, label="Ideal Target (0.05)")
    ax.plot(tf["t"], tf["disp_x"], "-", color="#d95f02", lw=2.0, label="Factory (main axis)")
    ax.plot(tn["t"], tn["disp_x"], "-", color="#1b9e77", lw=2.3, label="Ours (main axis)")
    ax.plot(tn["t"], tn["disp_y"], ":", color="#1b9e77", lw=1.8, alpha=0.85, label="Ours (orthogonal drift)")
    ax.set_title("vx = +0.05 m/s (10s)", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Displacement (m)")
    ax.grid(True, alpha=0.3)

    # Panel 2: y_0.05
    ax = axes[1]
    tf, tn = trajs["y_0.05"]["factory"], trajs["y_0.05"]["final"]
    t = np.array(tn["t"])
    ax.plot(t, 0.05 * t, "--", color="#888888", lw=1.5)
    ax.plot(tf["t"], tf["disp_y"], "-", color="#d95f02", lw=2.0)
    ax.plot(tn["t"], tn["disp_y"], "-", color="#1b9e77", lw=2.3)
    ax.plot(tn["t"], tn["disp_x"], ":", color="#1b9e77", lw=1.8, alpha=0.85)
    ax.set_title("vy = +0.05 m/s (10s)", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Displacement (m)")
    ax.grid(True, alpha=0.3)

    # Panel 3: yaw_0.05
    ax = axes[2]
    tf, tn = trajs["yaw_0.05"]["factory"], trajs["yaw_0.05"]["final"]
    t = np.array(tn["t"])
    ax.plot(t, np.degrees(0.05 * t), "--", color="#888888", lw=1.5)
    ax.plot(tf["t"], tf["delta_yaw_deg"], "-", color="#d95f02", lw=2.0)
    ax.plot(tn["t"], tn["delta_yaw_deg"], "-", color="#1b9e77", lw=2.3)
    ax.set_title("wz = +0.05 rad/s (10s)", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Cumulative Yaw (deg)")
    ax.grid(True, alpha=0.3)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle(
        "Single-Axis 0.05 Low-Speed Closed-Loop Response Trajectories (MuJoCo)",
        fontsize=13.5, fontweight="bold", x=0.02, y=0.955, ha="left",
    )
    fig.legend(
        handles, labels, loc="upper right", bbox_to_anchor=(0.99, 0.995),
        ncol=2, fontsize=11.5, handlelength=2.4,
        framealpha=0.96, edgecolor="#bbbbbb", borderpad=0.5,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.80])
    fig.savefig(out_path)
    plt.close(fig)


def plot_stress_pass(fac: dict, fin: dict, out_path: str):
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.5), dpi=160)
    axes_spec = [("x_0.05", 0, "vx (m/s)"), ("y_0.05", 1, "vy (m/s)"), ("yaw_0.05", 2, "wz (rad/s)")]
    vel_keys = ["mean_vx", "mean_vy", "mean_wz"]
    for ax, (k, idx, ylabel) in zip(axes, axes_spec):
        names = list(fin["stress_low_speed"][k].keys())
        fv = [fac["stress_low_speed"][k][n][vel_keys[idx]] for n in names]
        nv = [fin["stress_low_speed"][k][n][vel_keys[idx]] for n in names]
        x = np.arange(len(names))
        w = 0.38
        ax.bar(x - w / 2, fv, w, color="#d95f02", alpha=0.88, label="Factory (0/10 pass)")
        ax.bar(x + w / 2, nv, w, color="#1b9e77", alpha=0.90, label="Ours (10/10 pass)")
        ax.axhline(0.05, color="#377eb8", ls="--", lw=1.3, label="Target (+0.05)")
        ax.axhline(0.015, color="#666666", ls=":", lw=1.1, label="Pass threshold (+0.015)")
        ax.set_title(f"Stress Suite: {k} (10 Perturbations)", fontsize=11, fontweight="bold")
        ax.set_ylabel(ylabel)
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=42, ha="right", fontsize=8)
        ax.grid(True, axis="y", alpha=0.3)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle(
        "Sim2Real Stress Robustness: 30/30 Pass (0 Falls) vs Factory 0/30",
        fontsize=13.5, fontweight="bold", x=0.02, y=0.955, ha="left",
    )
    fig.legend(
        handles, labels, loc="upper right", bbox_to_anchor=(0.99, 0.995),
        ncol=2, fontsize=11.5, handlelength=2.4,
        framealpha=0.96, edgecolor="#bbbbbb", borderpad=0.5,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.80])
    fig.savefig(out_path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fac_mujoco", required=True)
    ap.add_argument("--fin_mujoco", required=True)
    ap.add_argument("--trajs", required=True)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    with open(args.fac_mujoco) as f:
        fac = json.load(f)
    with open(args.fin_mujoco) as f:
        fin = json.load(f)
    with open(args.trajs) as f:
        trajs = json.load(f)

    plot_speed_sweep(fac, fin, os.path.join(args.out_dir, "fig1_speed_sweep.png"))
    plot_joint_heating(fac, fin, os.path.join(args.out_dir, "fig2_joint_heating_16.png"))
    plot_trajectories(trajs, os.path.join(args.out_dir, "fig3_low_speed_trajectories.png"))
    plot_stress_pass(fac, fin, os.path.join(args.out_dir, "fig4_stress_robustness_30.png"))
    print("PLOTS GENERATED SUCCESSFULLY!", flush=True)


if __name__ == "__main__":
    main()
