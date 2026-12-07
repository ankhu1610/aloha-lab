"""Gate G3 offline check: plot predicted vs true actions for an episode."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from act.data.normalize import normalize, unnormalize
from act.model.act_policy import ACTPolicy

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


@torch.no_grad()
def plot_episode_predictions(
    ckpt_path: Path,
    h5_path: Path,
    episode_idx: int,
    out_path: Path,
    device: torch.device,
) -> dict[str, float]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    policy = ACTPolicy.from_config(ckpt["config"]).to(device)
    policy.load_state_dict(ckpt["model_state_dict"])
    policy.eval()
    stats = {k: np.asarray(v, dtype=np.float32) for k, v in ckpt["stats"].items()}
    k = policy.chunk_size

    with h5py.File(h5_path, "r") as h5:
        grp = h5[f"episode_{episode_idx:03d}"]
        images = grp["images"][:]
        qpos = grp["qpos"][:].astype(np.float32)
        actions = grp["action"][:].astype(np.float32)

    T = actions.shape[0]
    pred_chunks_unnorm = np.zeros_like(actions)
    pred_chunks_norm = np.zeros_like(actions)
    true_norm = normalize(actions, stats["action_mean"], stats["action_std"])

    # Mode-A stitched chunks across the episode (query at 0, k, 2k, ...)
    for t0 in range(0, T, k):
        img_t = torch.from_numpy(np.ascontiguousarray(images[t0])).permute(2, 0, 1).unsqueeze(0).to(device)
        qpos_n = normalize(qpos[t0], stats["qpos_mean"], stats["qpos_std"])
        qpos_t = torch.from_numpy(qpos_n).unsqueeze(0).to(device=device, dtype=torch.float32)
        chunk_n = policy.predict_chunk(img_t, qpos_t).squeeze(0).cpu().numpy()
        chunk_u = unnormalize(chunk_n, stats["action_mean"], stats["action_std"])
        end_t = min(t0 + k, T)
        pred_chunks_norm[t0:end_t] = chunk_n[: end_t - t0]
        pred_chunks_unnorm[t0:end_t] = chunk_u[: end_t - t0]

    chunk_norm_l1 = float(np.abs(pred_chunks_norm - true_norm).mean())
    chunk_unnorm_l1 = float(np.abs(pred_chunks_unnorm - actions).mean())

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(7, 2, figsize=(13, 15), sharex=True)
    steps = np.arange(T)
    for dim in range(14):
        ax = axes[dim % 7, dim // 7]
        ax.plot(steps, actions[:, dim], label="true action", linewidth=1.3)
        ax.plot(steps, pred_chunks_unnorm[:, dim], "--", label="pred chunk (z=0)", linewidth=1.2)
        ax.set_title(
            f"{JOINT_NAMES[dim]} (L1={np.abs(pred_chunks_unnorm[:, dim] - actions[:, dim]).mean():.4f})",
            fontsize=9,
        )
        ax.grid(True, alpha=0.3)
        if dim == 0:
            ax.legend(fontsize=8)
    fig.suptitle(
        f"Offline Action Fit (ep {episode_idx}) — Norm L1={chunk_norm_l1:.4f}, Raw L1={chunk_unnorm_l1:.4f}"
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return {"norm_l1": chunk_norm_l1, "raw_l1": chunk_unnorm_l1}


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot predicted vs true actions for an episode.")
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--h5", type=Path, required=True)
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    res = plot_episode_predictions(
        ckpt_path=args.ckpt,
        h5_path=args.h5,
        episode_idx=args.episode,
        out_path=args.out,
        device=torch.device(args.device),
    )
    print(res)


if __name__ == "__main__":
    main()
