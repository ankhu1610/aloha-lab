"""Gate G0: Environment smoke test for Transfer Cube and Insertion."""

from pathlib import Path
import sys

import imageio.v2 as imageio
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from act.sim.env import TASK_ENV_IDS, make_env


def run_smoke_test(output_dir: Path, max_steps: int = 400, seed: int = 0) -> None:
    """Reset each task, hold the initial pose for max_steps, and save MP4 videos."""
    output_dir.mkdir(parents=True, exist_ok=True)

    for task in TASK_ENV_IDS:
        env = make_env(task, max_steps=max_steps)
        try:
            obs, _ = env.reset(seed=seed)
            img0 = obs["pixels"]["top"]
            qpos0 = obs["agent_pos"]
            assert img0.shape == (480, 640, 3), f"Unexpected image shape: {img0.shape}"
            assert img0.dtype == np.uint8, f"Unexpected image dtype: {img0.dtype}"
            assert qpos0.shape == (14,), f"Unexpected agent_pos shape: {qpos0.shape}"

            hold_action = np.asarray(qpos0, dtype=np.float32).copy()
            frames = [img0]
            rewards: list[float] = []

            for step_idx in range(max_steps):
                obs, reward, terminated, truncated, _ = env.step(hold_action)
                rewards.append(float(reward))
                frames.append(obs["pixels"]["top"])
                if step_idx < max_steps - 1 and (terminated or truncated):
                    raise RuntimeError(
                        f"Task {task} ended early at step {step_idx} "
                        f"(terminated={terminated}, truncated={truncated})"
                    )

            video_path = output_dir / f"{task}.mp4"
            imageio.mimsave(video_path, frames, fps=50, macro_block_size=1)
            max_reward = max(rewards)
            min_reward = min(rewards)
            assert min_reward == 0.0 and max_reward == 0.0, (
                f"Expected zero reward holding start pose, got [{min_reward}, {max_reward}]"
            )
            print(
                f"[G0 PASS] task={task} image={img0.shape}/{img0.dtype} "
                f"agent_pos={qpos0.shape} steps={len(rewards)} "
                f"reward_range=[{min_reward}, {max_reward}] video={video_path}"
            )
        finally:
            env.close()


if __name__ == "__main__":
    run_smoke_test(REPO_ROOT / "outputs" / "g0")
