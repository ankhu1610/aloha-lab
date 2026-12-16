"""Record scripted demonstrations via EE rollout + joint-env replay to HDF5."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import h5py
import numpy as np
from gym_aloha.constants import FPS, normalize_puppet_gripper_position
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from act.data.dataset import ChunkDataset
from act.data.download import save_data_check
from act.data.normalize import compute_stats, save_stats
from act.sim.env import make_env
from act.tasks.envs import make_ee_env
from act.tasks.scripted import CubeInBowlScriptedPolicy


def _build_ee_policy(task: str):
    if task == "cube_in_bowl":
        return CubeInBowlScriptedPolicy()
    raise ValueError(f"Unsupported scripted demo task: {task!r}")


def _rollout_ee_joint_trajectory(task: str, seed: int, max_steps: int) -> tuple[np.ndarray, bool, int]:
    ee_env = make_ee_env(task, seed=seed)
    ts = ee_env.reset()
    policy = _build_ee_policy(task)
    actions: list[np.ndarray] = []
    max_reward = 0
    for _ in range(max_steps):
        ee_action = policy(ts)
        ts = ee_env.step(ee_action)
        r = int(ts.reward or 0)
        if r > max_reward:
            max_reward = r
        qpos = np.asarray(ts.observation["qpos"], dtype=np.float32).copy()
        g_ctrl = np.asarray(ts.observation["gripper_ctrl"], dtype=np.float64)
        qpos[6] = np.float32(normalize_puppet_gripper_position(g_ctrl[0]))
        qpos[13] = np.float32(normalize_puppet_gripper_position(g_ctrl[2]))
        actions.append(qpos)
    return np.stack(actions, axis=0), (max_reward == 4), max_reward


def _replay_in_joint_env(
    gym_env,
    joint_traj: np.ndarray,
    seed: int,
) -> tuple[bool, int, dict[str, np.ndarray]]:
    obs, _ = gym_env.reset(seed=seed)
    imgs: list[np.ndarray] = []
    qpos_list: list[np.ndarray] = []
    act_list: list[np.ndarray] = []
    max_reward = 0
    is_success = False

    for t in range(len(joint_traj)):
        imgs.append(np.asarray(obs["pixels"]["top"], dtype=np.uint8).copy())
        qpos_list.append(np.asarray(obs["agent_pos"], dtype=np.float32).copy())
        act = np.asarray(joint_traj[t], dtype=np.float32).copy()
        act_list.append(act)

        obs, reward, terminated, truncated, info = gym_env.step(act)
        r = int(reward)
        if r > max_reward:
            max_reward = r
        if info.get("is_success", False):
            is_success = True
        if terminated or truncated:
            break

    episode = {
        "images": np.stack(imgs, axis=0).astype(np.uint8),
        "qpos": np.stack(qpos_list, axis=0).astype(np.float32),
        "action": np.stack(act_list, axis=0).astype(np.float32),
    }
    return is_success, max_reward, episode


def record_demos(
    task: str,
    out_path: Path,
    num_episodes: int = 50,
    seed_start: int = 0,
    max_steps: int = 400,
    max_attempts: int = 200,
    check_dir: Path | None = None,
) -> dict:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".h5.tmp")
    gym_env = make_env(task, max_steps=max_steps)

    ee_attempts = 0
    ee_successes = 0
    replay_attempts = 0
    replay_successes = 0
    failed_seeds: list[dict] = []
    kept_seeds: list[int] = []
    lengths: list[int] = []
    total_frames = 0

    try:
        with h5py.File(tmp_path, "w") as h5:
            h5.attrs["fps"] = int(FPS)
            h5.attrs["source_repo"] = f"scripted/{task}"

            pbar = tqdm(total=num_episodes, desc=f"Recording {task}", unit="ep")
            seed = seed_start
            while replay_successes < num_episodes and ee_attempts < max_attempts:
                ee_attempts += 1
                joint_traj, ee_ok, ee_max_r = _rollout_ee_joint_trajectory(task, seed, max_steps)
                if ee_ok:
                    ee_successes += 1

                replay_attempts += 1
                ok, rep_max_r, ep_data = _replay_in_joint_env(gym_env, joint_traj, seed)

                if ok:
                    ep_idx = replay_successes
                    grp = h5.create_group(f"episode_{ep_idx:03d}")
                    grp.create_dataset(
                        "images",
                        data=ep_data["images"],
                        dtype=np.uint8,
                        chunks=(1, 480, 640, 3),
                        compression="lzf",
                    )
                    grp.create_dataset("qpos", data=ep_data["qpos"], dtype=np.float32)
                    grp.create_dataset("action", data=ep_data["action"], dtype=np.float32)

                    ep_len = int(ep_data["action"].shape[0])
                    lengths.append(ep_len)
                    total_frames += ep_len
                    kept_seeds.append(seed)
                    replay_successes += 1
                    pbar.update(1)
                else:
                    failed_seeds.append(
                        {"seed": seed, "ee_max_stage": ee_max_r, "replay_max_stage": rep_max_r}
                    )

                seed += 1
            pbar.close()

            if replay_successes < num_episodes:
                raise RuntimeError(
                    f"Only collected {replay_successes}/{num_episodes} successful replays "
                    f"after {ee_attempts} attempts"
                )

            h5.attrs["num_episodes"] = replay_successes
            h5.attrs["total_frames"] = total_frames
            h5.attrs["episode_lengths"] = np.asarray(lengths, dtype=np.int64)

        tmp_path.replace(out_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    finally:
        gym_env.close()

    stats = compute_stats(out_path, list(range(num_episodes)))
    stats_path = out_path.with_suffix(".stats.json")
    save_stats(stats, stats_path)

    ds = ChunkDataset(out_path, list(range(num_episodes)), chunk_size=100, stats=stats)
    sample = ds[0]

    data_check = save_data_check(out_path, check_dir) if check_dir is not None else None

    return {
        "task": task,
        "h5_path": str(out_path),
        "stats_path": str(stats_path),
        "num_episodes": num_episodes,
        "ee_attempts": ee_attempts,
        "ee_successes": ee_successes,
        "ee_success_rate": ee_successes / max(1, ee_attempts),
        "replay_attempts": replay_attempts,
        "replay_successes": replay_successes,
        "replay_success_rate": replay_successes / max(1, replay_attempts),
        "total_frames": total_frames,
        "min_length": int(min(lengths)),
        "max_length": int(max(lengths)),
        "mean_length": float(np.mean(lengths)),
        "kept_seeds": kept_seeds,
        "failed_seeds": failed_seeds,
        "dataset_samples": len(ds),
        "sample_shapes": {k: list(v.shape) for k, v in sample.items()},
        "qpos_mean": stats["qpos_mean"].round(4).tolist(),
        "qpos_std": stats["qpos_std"].round(4).tolist(),
        "action_mean": stats["action_mean"].round(4).tolist(),
        "action_std": stats["action_std"].round(4).tolist(),
        "data_check": data_check,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Record scripted ALOHA demonstrations to HDF5.")
    parser.add_argument("--task", type=str, required=True, help="Task name (e.g. cube_in_bowl).")
    parser.add_argument("--num-episodes", type=int, default=50)
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=400)
    parser.add_argument("--max-attempts", type=int, default=200)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--check-dir", type=Path, default=REPO_ROOT / "outputs" / "data_check")
    args = parser.parse_args()

    out_path = args.out or (REPO_ROOT / "data" / f"{args.task}_scripted.h5")
    summary = record_demos(
        task=args.task,
        out_path=out_path,
        num_episodes=args.num_episodes,
        seed_start=args.seed_start,
        max_steps=args.max_steps,
        max_attempts=args.max_attempts,
        check_dir=args.check_dir,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
