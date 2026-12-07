"""Step 9 / Gate G6: Evaluate LeRobot's pretrained ACT checkpoint through our harness."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from act.sim.evaluate import evaluate


def _identity_stats(dim: int = 14) -> dict[str, np.ndarray]:
    return {
        "qpos_mean": np.zeros(dim, dtype=np.float32),
        "qpos_std": np.ones(dim, dtype=np.float32),
        "action_mean": np.zeros(dim, dtype=np.float32),
        "action_std": np.ones(dim, dtype=np.float32),
    }


class LeRobotReferencePolicy:
    """Adapter exposing LeRobot's pretrained ACT + pre/postprocessors via ``predict_chunk``."""

    def __init__(self, model_id: str, device: torch.device, camera: str = "top") -> None:
        from lerobot.policies.act.modeling_act import ACTPolicy as LeRobotACTPolicy
        from lerobot.processor import load_pretrained_policy_processors

        self.model_id = model_id
        self.device = device
        self.camera = camera
        self.policy = LeRobotACTPolicy.from_pretrained(model_id).to(device).eval()
        self.chunk_size = int(self.policy.config.chunk_size)
        self.action_dim = int(self.policy.config.output_features["action"].shape[0])

        device_str = str(device)
        self.preprocessor, self.postprocessor = load_pretrained_policy_processors(
            model_id,
            preprocessor_overrides={"device_processor": {"device": device_str}},
            postprocessor_overrides={"device_processor": {"device": device_str}},
        )

    def eval(self) -> "LeRobotReferencePolicy":
        self.policy.eval()
        return self

    @torch.no_grad()
    def predict_chunk(self, image: torch.Tensor, qpos: torch.Tensor) -> torch.Tensor:
        """Convert uint8 RGB ``(1,3,H,W)`` and raw ``(1,14)`` qpos into un-normalized ``(1,k,14)``."""
        img_01 = image.to(dtype=torch.float32) / 255.0
        obs = {
            f"observation.images.{self.camera}": img_01,
            "observation.state": qpos.to(dtype=torch.float32),
        }
        batch = self.preprocessor(obs)
        chunk_norm = self.policy.predict_action_chunk(batch)
        chunk_unnorm = self.postprocessor(chunk_norm[0])
        return chunk_unnorm.unsqueeze(0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate LeRobot pretrained ACT through our harness.")
    parser.add_argument(
        "--model-id",
        type=str,
        default="lerobot/act_aloha_sim_transfer_cube_human",
        help="Hugging Face LeRobot ACT model id.",
    )
    parser.add_argument("--task", type=str, default="transfer_cube", choices=["transfer_cube", "insertion"])
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--seed-start", type=int, default=1000)
    parser.add_argument("--mode", choices=["chunk", "ensemble"], default="ensemble")
    parser.add_argument("--max-steps", type=int, default=400)
    parser.add_argument("--ensemble-m", type=float, default=0.01)
    parser.add_argument("--videos", type=int, default=5)
    parser.add_argument("--camera", type=str, default="top")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    ref_policy = LeRobotReferencePolicy(args.model_id, device=device, camera=args.camera)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_name = args.model_id.split("/")[-1]
    out_dir = args.out_dir or (
        REPO_ROOT / "outputs" / "reference" / safe_name / f"eval_{args.mode}_{timestamp}"
    )

    summary = evaluate(
        policy=ref_policy,
        stats=_identity_stats(ref_policy.action_dim),
        task=args.task,
        out_dir=out_dir,
        mode=args.mode,
        episodes=args.episodes,
        seed_start=args.seed_start,
        max_steps=args.max_steps,
        ensemble_m=args.ensemble_m,
        save_videos=args.videos,
        camera=args.camera,
        device=device,
        checkpoint_path=args.model_id,
        config={"model_id": args.model_id, "reference": "lerobot"},
        repo_root=REPO_ROOT,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
