"""Gymnasium environment wrapper and registration for custom ACT tasks."""

from __future__ import annotations

import gymnasium as gym
from gymnasium import spaces
from gymnasium.envs.registration import register
import numpy as np
from dm_control import mujoco
from dm_control.rl import control
from gym_aloha.constants import ACTIONS, DT, JOINTS

from act.tasks.cube_in_bowl import (
    TASKS_ASSETS_DIR,
    CubeInBowlEndEffectorTask,
    CubeInBowlTask,
    sample_cube_in_bowl_pose,
)


class CustomAlohaEnv(gym.Env):
    """Gymnasium environment matching gym-aloha's observation/action interface."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 50}

    def __init__(
        self,
        task: str,
        obs_type: str = "pixels_agent_pos",
        render_mode: str = "rgb_array",
        observation_width: int = 640,
        observation_height: int = 480,
    ) -> None:
        super().__init__()
        self.task = task
        self.obs_type = obs_type
        self.render_mode = render_mode
        self.observation_width = observation_width
        self.observation_height = observation_height

        self._env = self._make_env_task(task)

        if obs_type == "pixels":
            self.observation_space = spaces.Dict(
                {
                    "top": spaces.Box(
                        low=0, high=255, shape=(observation_height, observation_width, 3), dtype=np.uint8
                    )
                }
            )
        elif obs_type == "pixels_agent_pos":
            self.observation_space = spaces.Dict(
                {
                    "pixels": spaces.Dict(
                        {
                            "top": spaces.Box(
                                low=0,
                                high=255,
                                shape=(observation_height, observation_width, 3),
                                dtype=np.uint8,
                            )
                        }
                    ),
                    "agent_pos": spaces.Box(
                        low=-1000.0, high=1000.0, shape=(len(JOINTS),), dtype=np.float64
                    ),
                }
            )
        else:
            raise ValueError(f"Unsupported obs_type {obs_type!r}")

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(len(ACTIONS),), dtype=np.float32)

    def _make_env_task(self, task_name: str) -> control.Environment:
        if task_name == "cube_in_bowl":
            xml_path = TASKS_ASSETS_DIR / "cube_in_bowl.xml"
            physics = mujoco.Physics.from_xml_path(str(xml_path))
            task_obj = CubeInBowlTask()
        else:
            raise NotImplementedError(f"Unknown custom task {task_name!r}")

        return control.Environment(
            physics,
            task_obj,
            time_limit=float("inf"),
            control_timestep=DT,
            n_sub_steps=None,
            flat_observation=False,
        )

    def _format_raw_obs(self, raw_obs: dict) -> dict:
        if self.obs_type == "pixels":
            return {"top": raw_obs["images"]["top"].copy()}
        return {
            "pixels": {"top": raw_obs["images"]["top"].copy()},
            "agent_pos": raw_obs["qpos"],
        }

    def reset(self, seed: int | None = None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._env.task.random.seed(seed)
            self._env.task._random = np.random.RandomState(seed)

        if self.task == "cube_in_bowl":
            cube_pose, bowl_pose = sample_cube_in_bowl_pose(seed=seed)
            self._env.task.set_pose(cube_pose, bowl_pose)
        else:
            raise ValueError(self.task)

        ts = self._env.reset()
        obs = self._format_raw_obs(ts.observation)
        return obs, {"is_success": False}

    def step(self, action: np.ndarray):
        assert action.ndim == 1
        _, reward, _, raw_obs = self._env.step(action)
        terminated = bool(reward == 4)
        info = {"is_success": terminated}
        return self._format_raw_obs(raw_obs), reward, terminated, False, info

    def render(self) -> np.ndarray:
        return self._env.physics.render(
            height=self.observation_height, width=self.observation_width, camera_id="top"
        )

    def close(self) -> None:
        pass


def make_ee_env(task_name: str, seed: int | None = None) -> control.Environment:
    """Create a dm_control end-effector environment for scripted demonstration generation."""
    if task_name == "cube_in_bowl":
        xml_path = TASKS_ASSETS_DIR / "cube_in_bowl_ee.xml"
        physics = mujoco.Physics.from_xml_path(str(xml_path))
        task_obj = CubeInBowlEndEffectorTask()
        if seed is not None:
            task_obj.random.seed(seed)
            cube_pose, bowl_pose = sample_cube_in_bowl_pose(seed=seed)
            task_obj.set_pose(cube_pose, bowl_pose)
    else:
        raise NotImplementedError(f"Unknown EE task {task_name!r}")

    return control.Environment(
        physics,
        task_obj,
        time_limit=float("inf"),
        control_timestep=DT,
        n_sub_steps=None,
        flat_observation=False,
    )


def register_custom_envs() -> None:
    if "act_tasks/CubeInBowl-v0" not in gym.envs.registry:
        register(
            id="act_tasks/CubeInBowl-v0",
            entry_point="act.tasks.envs:CustomAlohaEnv",
            kwargs={"task": "cube_in_bowl"},
        )


register_custom_envs()
