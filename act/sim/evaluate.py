"""Shared seeded simulator evaluation harness."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import subprocess
import time
from typing import Any

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from act.sim.env import make_env
from act.sim.runners import ChunkRunner, EnsembleRunner


def wilson_ci(successes: int, total: int, z: float = 1.959963984540054) -> list[float]:
    """Compute the 95% Wilson score confidence interval for a binomial proportion."""
    if total <= 0:
        return [0.0, 0.0]
    p = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half_width = (z / denom) * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)
    return [max(0.0, center - half_width), min(1.0, center + half_width)]


def _get_git_commit(repo_root: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip() or "unknown"
    except Exception:
        return "uncommitted"


def _annotate_frame(frame: np.ndarray, stage: int, max_stage: int, step: int) -> np.ndarray:
    img = Image.fromarray(frame)
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()
    text = f"step:{step:03d} stage:{stage} max:{max_stage}"
    draw.rectangle([6, 6, 178, 26], fill=(0, 0, 0))
    draw.text((10, 10), text, fill=(255, 255, 255), font=font)
    return np.asarray(img, dtype=np.uint8)


def evaluate(
    policy: Any,
    stats: dict[str, np.ndarray],
    task: str,
    out_dir: Path,
    mode: str = "ensemble",
    episodes: int = 50,
    seed_start: int = 1000,
    max_steps: int = 400,
    ensemble_m: float = 0.01,
    save_videos: int = 5,
    camera: str = "top",
    device: torch.device | None = None,
    checkpoint_path: str = "",
    config: dict[str, Any] | None = None,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Run seeded evaluation episodes in gym-aloha and save JSON, CSV, and MP4 artifacts."""
    if mode not in ("chunk", "ensemble"):
        raise ValueError(f"Unsupported mode {mode!r}; expected 'chunk' or 'ensemble'")

    if device is None:
        device = next(policy.parameters()).device if hasattr(policy, "parameters") else torch.device("cpu")

    if hasattr(policy, "eval"):
        policy.eval()

    out_dir = Path(out_dir)
    videos_dir = out_dir / "videos"
    out_dir.mkdir(parents=True, exist_ok=True)
    if save_videos > 0:
        videos_dir.mkdir(parents=True, exist_ok=True)

    runner: ChunkRunner | EnsembleRunner
    if mode == "chunk":
        runner = ChunkRunner(policy=policy, stats=stats, device=device, camera=camera)
    else:
        runner = EnsembleRunner(
            policy=policy,
            stats=stats,
            device=device,
            ensemble_m=ensemble_m,
            max_steps=max_steps,
            camera=camera,
        )

    env = make_env(task, max_steps=max_steps)
    episode_rows: list[dict[str, Any]] = []
    all_step_times_ms: list[float] = []

    try:
        with torch.no_grad():
            for ep_idx in range(episodes):
                seed = seed_start + ep_idx
                obs, _ = env.reset(seed=seed)
                runner.reset()

                record_video = ep_idx < save_videos
                frames: list[np.ndarray] = []
                max_stage = 0
                ep_times_ms: list[float] = []
                steps_run = 0

                if record_video:
                    frames.append(_annotate_frame(obs["pixels"][camera], 0, 0, 0))

                for step_idx in range(max_steps):
                    t0 = time.perf_counter()
                    action = runner.act(obs)
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    ep_times_ms.append(dt_ms)
                    all_step_times_ms.append(dt_ms)

                    obs, reward, terminated, truncated, _ = env.step(action)
                    stage = int(reward)
                    if stage > max_stage:
                        max_stage = stage
                    steps_run = step_idx + 1

                    if record_video:
                        frames.append(
                            _annotate_frame(obs["pixels"][camera], stage, max_stage, steps_run)
                        )

                    if stage >= 4 or terminated or truncated:
                        break

                success = int(max_stage >= 4)
                mean_ep_ms = float(np.mean(ep_times_ms)) if ep_times_ms else 0.0
                episode_rows.append(
                    {
                        "seed": seed,
                        "success": success,
                        "max_stage": max_stage,
                        "steps": steps_run,
                        "mean_ms_per_step": round(mean_ep_ms, 4),
                    }
                )

                if record_video:
                    video_path = videos_dir / f"ep_{ep_idx:03d}.mp4"
                    imageio.mimsave(video_path, frames, fps=50, macro_block_size=1)
    finally:
        env.close()

    csv_path = out_dir / "episodes.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["seed", "success", "max_stage", "steps", "mean_ms_per_step"]
        )
        writer.writeheader()
        writer.writerows(episode_rows)

    n_success = sum(r["success"] for r in episode_rows)
    success_rate = n_success / episodes if episodes > 0 else 0.0
    stage_reached_rate = {
        str(s): (sum(1 for r in episode_rows if r["max_stage"] >= s) / episodes if episodes > 0 else 0.0)
        for s in (1, 2, 3, 4)
    }
    mean_max_stage = float(np.mean([r["max_stage"] for r in episode_rows])) if episode_rows else 0.0
    mean_ms = float(np.mean(all_step_times_ms)) if all_step_times_ms else 0.0

    summary: dict[str, Any] = {
        "task": task,
        "checkpoint": str(checkpoint_path),
        "git_commit": _get_git_commit(repo_root or Path(__file__).resolve().parents[2]),
        "mode": mode,
        "episodes": episodes,
        "seed_start": seed_start,
        "success_rate": success_rate,
        "success_ci95": wilson_ci(n_success, episodes),
        "mean_max_stage": mean_max_stage,
        "stage_reached_rate": stage_reached_rate,
        "mean_ms_per_step": mean_ms,
        "config": config or {},
    }

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
