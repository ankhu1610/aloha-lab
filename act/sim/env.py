"""Gym-Aloha environment factory."""

import gymnasium as gym
import gym_aloha  # noqa: F401 - registers gym_aloha environments

TASK_ENV_IDS: dict[str, str] = {
    "transfer_cube": "gym_aloha/AlohaTransferCube-v0",
    "insertion": "gym_aloha/AlohaInsertion-v0",
}


def make_env(task: str, max_steps: int = 400) -> gym.Env:
    """Create a gym-aloha simulation environment for the given task.

    Args:
        task: Task name, either ``"transfer_cube"`` or ``"insertion"``.
        max_steps: Maximum episode length before truncation.

    Returns:
        Configured Gymnasium environment with ``pixels_agent_pos`` observations.
    """
    if task not in TASK_ENV_IDS:
        valid = ", ".join(sorted(TASK_ENV_IDS))
        raise ValueError(f"Unknown task {task!r}. Expected one of: {valid}")
    return gym.make(
        TASK_ENV_IDS[task],
        obs_type="pixels_agent_pos",
        max_episode_steps=max_steps,
    )
