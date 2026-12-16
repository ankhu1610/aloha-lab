"""CLI entrypoint for seeded gym-aloha policy evaluation."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from act.model.act_policy import ACTPolicy
from act.sim.evaluate import evaluate


def _identity_stats(dim: int = 14) -> dict[str, np.ndarray]:
    return {
        "qpos_mean": np.zeros(dim, dtype=np.float32),
        "qpos_std": np.ones(dim, dtype=np.float32),
        "action_mean": np.zeros(dim, dtype=np.float32),
        "action_std": np.ones(dim, dtype=np.float32),
    }


def load_checkpoint_policy(
    ckpt_path: Path, device: torch.device
) -> tuple[ACTPolicy, dict[str, np.ndarray], dict[str, Any]]:
    """Load an ACTPolicy, normalization stats, and config dict from a checkpoint file."""
    ckpt = torch.load(ckpt_path.resolve(), map_location=device, weights_only=False)
    cfg = ckpt["config"]
    policy = ACTPolicy.from_config(cfg).to(device)
    policy.load_state_dict(ckpt["model_state_dict"])
    policy.eval()
    stats = {k: np.asarray(v, dtype=np.float32) for k, v in ckpt["stats"].items()}
    return policy, stats, cfg


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate an ACT checkpoint in gym-aloha.")
    parser.add_argument("--ckpt", type=Path, default=None, help="Path to model checkpoint (.pt).")
    parser.add_argument(
        "--random-init",
        action="store_true",
        help="Evaluate a randomly initialized ACTPolicy (for Gate G2 pipeline test).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "act_default.yaml",
        help="Fallback config when --random-init is used.",
    )
    parser.add_argument(
        "--task",
        type=str,
        default=None,
        help="Task name (transfer_cube, insertion, or cube_in_bowl).",
    )
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--seed-start", type=int, default=1000)
    parser.add_argument("--mode", choices=["chunk", "ensemble"], default="ensemble")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--ensemble-m", type=float, default=None)
    parser.add_argument("--videos", type=int, default=5)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    if not args.random_init and args.ckpt is None:
        parser.error("Provide --ckpt <path> or --random-init")

    device = torch.device(args.device)

    if args.random_init:
        cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        cfg_model = dict(cfg)
        cfg_model["model"] = dict(cfg["model"])
        cfg_model["model"]["pretrained_backbone"] = False
        policy = ACTPolicy.from_config(cfg_model).to(device)
        stats = _identity_stats()
        ckpt_label = "random_init"
        run_root = REPO_ROOT / "outputs" / "g2"
    else:
        ckpt_path = args.ckpt.resolve()
        policy, stats, cfg = load_checkpoint_policy(ckpt_path, device)
        ckpt_label = str(args.ckpt)
        # Checkpoint lives at outputs/runs/<run>/ckpt/<name>.pt -> place eval under outputs/runs/<run>/
        run_root = ckpt_path.parent.parent if ckpt_path.parent.name == "ckpt" else ckpt_path.parent

    task = args.task or cfg.get("task", "transfer_cube")
    sim_cfg = cfg.get("sim_eval", {})
    max_steps = args.max_steps if args.max_steps is not None else int(sim_cfg.get("max_steps", 400))
    ensemble_m = (
        args.ensemble_m
        if args.ensemble_m is not None
        else float(sim_cfg.get("ensemble_m", 0.01))
    )
    camera = cfg.get("camera", "top")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = args.out_dir or (run_root / f"eval_{args.mode}_{timestamp}")

    summary = evaluate(
        policy=policy,
        stats=stats,
        task=task,
        out_dir=out_dir,
        mode=args.mode,
        episodes=args.episodes,
        seed_start=args.seed_start,
        max_steps=max_steps,
        ensemble_m=ensemble_m,
        save_videos=args.videos,
        camera=camera,
        device=device,
        checkpoint_path=ckpt_label,
        config=cfg,
        repo_root=REPO_ROOT,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
