"""Gate G1: Open-loop demo action replay to verify dataset-simulator joint consistency."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import h5py
import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from act.sim.env import make_env

# 12 non-gripper arm joint indices: left arm 0..5, right arm 7..12 (grippers are 6 and 13).
ARM_JOINT_INDICES = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
JOINT_NAMES = [
    "left_waist",
    "left_shoulder",
    "left_elbow",
    "left_forearm_roll",
    "left_wrist_angle",
    "left_wrist_rotate",
    "left_gripper",
    "right_waist",
    "right_shoulder",
    "right_elbow",
    "right_forearm_roll",
    "right_wrist_angle",
    "right_wrist_rotate",
    "right_gripper",
]


def replay_episode(
    h5_path: Path,
    task: str,
    episode_idx: int,
    out_dir: Path,
    seed: int = 0,
) -> dict:
    """Replay recorded actions open-loop in the simulator and compare joints and video."""
    out_dir.mkdir(parents=True, exist_ok=True)
    with h5py.File(h5_path, "r") as h5:
        grp = h5[f"episode_{episode_idx:03d}"]
        ds_images = grp["images"][:]
        ds_qpos = grp["qpos"][:].astype(np.float32)
        ds_actions = grp["action"][:].astype(np.float32)
        fps = int(h5.attrs.get("fps", 50))

    T = ds_actions.shape[0]
    env = make_env(task, max_steps=T)
    sim_qpos = np.zeros_like(ds_qpos)
    side_by_side_frames: list[np.ndarray] = []

    try:
        obs, _ = env.reset(seed=seed)
        for t in range(T):
            sim_qpos[t] = np.asarray(obs["agent_pos"], dtype=np.float32)
            sim_img = obs["pixels"]["top"]
            side_by_side_frames.append(np.concatenate([ds_images[t], sim_img], axis=1))
            obs, _, _, _, _ = env.step(ds_actions[t])
    finally:
        env.close()

    abs_err = np.abs(sim_qpos - ds_qpos)
    arm_mae = float(abs_err[:, ARM_JOINT_INDICES].mean())
    arm_max = float(abs_err[:, ARM_JOINT_INDICES].max())
    gripper_mae = float(abs_err[:, [6, 13]].mean())

    video_path = out_dir / f"{task}_ep{episode_idx:03d}_replay.mp4"
    imageio.mimsave(video_path, side_by_side_frames, fps=fps, macro_block_size=1)

    fig, axes = plt.subplots(7, 2, figsize=(13, 15), sharex=True)
    steps = np.arange(T)
    for dim in range(14):
        ax = axes[dim % 7, dim // 7]
        ax.plot(steps, ds_qpos[:, dim], label="recorded qpos", linewidth=1.3)
        ax.plot(steps, sim_qpos[:, dim], "--", label="sim agent_pos", linewidth=1.2)
        ax.set_title(f"{JOINT_NAMES[dim]} (MAE={abs_err[:, dim].mean():.4f})", fontsize=9)
        ax.grid(True, alpha=0.3)
        if dim == 0:
            ax.legend(fontsize=8)
    fig.suptitle(
        f"Gate G1 Replay ({task} ep {episode_idx}) — Arm MAE: {arm_mae:.5f} rad (target < 0.05)"
    )
    fig.tight_layout()
    plot_path = out_dir / f"{task}_ep{episode_idx:03d}_joints.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)

    return {
        "task": task,
        "episode_idx": episode_idx,
        "steps": T,
        "arm_mae_rad": arm_mae,
        "arm_max_rad": arm_max,
        "gripper_mae": gripper_mae,
        "video_path": str(video_path),
        "plot_path": str(plot_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Gate G1 open-loop demo replay check.")
    parser.add_argument(
        "--h5",
        type=Path,
        default=REPO_ROOT / "data" / "aloha_sim_transfer_cube_scripted.h5",
    )
    parser.add_argument("--task", type=str, default="transfer_cube")
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs" / "g1")
    args = parser.parse_args()

    res = replay_episode(
        h5_path=args.h5,
        task=args.task,
        episode_idx=args.episode,
        out_dir=args.out_dir,
        seed=args.seed,
    )
    status = "PASS" if res["arm_mae_rad"] < 0.05 else "FAIL"
    print(
        f"[G1 {status}] task={res['task']} ep={res['episode_idx']} steps={res['steps']} "
        f"arm_mae={res['arm_mae_rad']:.6f} rad (max={res['arm_max_rad']:.6f}) "
        f"gripper_mae={res['gripper_mae']:.6f} video={res['video_path']} plot={res['plot_path']}"
    )
    if status != "PASS":
        sys.exit(1)


if __name__ == "__main__":
    main()
