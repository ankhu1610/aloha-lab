"""Cube into Bowl task definitions (joint-controlled and end-effector)."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
from dm_control.suite import base
from gym_aloha.constants import (
    PUPPET_GRIPPER_POSITION_CLOSE,
    START_ARM_POSE,
)
from gym_aloha.tasks.sim import BimanualViperXTask
from gym_aloha.tasks.sim_end_effector import BimanualViperXEndEffectorTask

TASKS_ASSETS_DIR = Path(__file__).resolve().parent / "assets"

CUBE_HALF_SIZE = 0.02
BOWL_INNER_HALF = 0.05
BOWL_WALL_TOP_Z = 0.045


def sample_cube_in_bowl_pose(
    seed: int | None = None, rng: np.random.RandomState | None = None
) -> Tuple[np.ndarray, np.ndarray]:
    """Sample seeded cube and bowl poses on the table at least 12 cm apart."""
    if rng is None:
        rng = np.random.RandomState(seed)

    while True:
        cube_x = float(rng.uniform(0.05, 0.20))
        cube_y = float(rng.uniform(0.40, 0.50))
        bowl_x = float(rng.uniform(0.05, 0.20))
        bowl_y = float(rng.uniform(0.55, 0.65))
        if np.hypot(cube_x - bowl_x, cube_y - bowl_y) >= 0.12:
            break

    cube_pose = np.array([cube_x, cube_y, CUBE_HALF_SIZE, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    bowl_pose = np.array([bowl_x, bowl_y, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return cube_pose, bowl_pose


def _all_contact_pairs(physics: base.Physics) -> set[tuple[str, str]]:
    pairs: set[tuple[str, str]] = set()
    for i_contact in range(physics.data.ncon):
        id_geom_1 = physics.data.contact[i_contact].geom1
        id_geom_2 = physics.data.contact[i_contact].geom2
        name_1 = physics.model.id2name(id_geom_1, "geom")
        name_2 = physics.model.id2name(id_geom_2, "geom")
        if name_1 and name_2:
            pairs.add((name_1, name_2))
            pairs.add((name_2, name_1))
    return pairs


def compute_cube_in_bowl_reward(physics: base.Physics) -> int:
    """Compute stage 0..4 reward for Cube into Bowl."""
    pairs = _all_contact_pairs(physics)

    touch_right_gripper = (
        ("red_box", "vx300s_right/10_right_gripper_finger") in pairs
        or ("red_box", "vx300s_right/10_left_gripper_finger") in pairs
    )
    touch_left_gripper = (
        ("red_box", "vx300s_left/10_right_gripper_finger") in pairs
        or ("red_box", "vx300s_left/10_left_gripper_finger") in pairs
    )
    touch_either_gripper = touch_right_gripper or touch_left_gripper
    touch_table = ("red_box", "table") in pairs
    touch_bowl_floor = ("red_box", "bowl_floor") in pairs

    cube_pos = physics.named.data.xpos["box"]
    bowl_pos = physics.named.data.xpos["bowl"]
    bowl_rot = physics.named.data.xmat["bowl"].reshape(3, 3)
    local_pos = bowl_rot.T @ (cube_pos - bowl_pos)

    in_bowl_footprint = abs(float(local_pos[0])) < BOWL_INNER_HALF and abs(float(local_pos[1])) < BOWL_INNER_HALF
    above_bowl_walls = float(local_pos[2]) > BOWL_WALL_TOP_Z

    reward = 0
    if touch_right_gripper:
        reward = 1
    if touch_right_gripper and not touch_table and not touch_bowl_floor:
        reward = 2
    if in_bowl_footprint and above_bowl_walls:
        reward = 3
    if touch_bowl_floor and not touch_either_gripper and in_bowl_footprint:
        reward = 4
    return reward


def _set_joint_pose(physics: base.Physics, joint_name: str, pose7: np.ndarray) -> None:
    jnt_id = physics.model.name2id(joint_name, "joint")
    adr = int(physics.model.jnt_qposadr[jnt_id])
    np.copyto(physics.data.qpos[adr : adr + 7], pose7)


class CubeInBowlTask(BimanualViperXTask):
    """Joint-controlled Cube into Bowl task."""

    def __init__(self, random=None) -> None:
        super().__init__(random=random)
        self.max_reward = 4
        self._pending_poses: tuple[np.ndarray, np.ndarray] | None = None

    def set_pose(self, cube_pose: np.ndarray, bowl_pose: np.ndarray) -> None:
        self._pending_poses = (np.asarray(cube_pose, dtype=np.float64), np.asarray(bowl_pose, dtype=np.float64))

    def initialize_episode(self, physics: base.Physics) -> None:
        with physics.reset_context():
            physics.named.data.qpos[:16] = START_ARM_POSE
            np.copyto(physics.data.ctrl, START_ARM_POSE)
            if self._pending_poses is None:
                cube_pose, bowl_pose = sample_cube_in_bowl_pose(rng=self.random)
            else:
                cube_pose, bowl_pose = self._pending_poses
            _set_joint_pose(physics, "red_box_joint", cube_pose)
            _set_joint_pose(physics, "blue_bowl_joint", bowl_pose)
        super().initialize_episode(physics)

    @staticmethod
    def get_env_state(physics: base.Physics) -> np.ndarray:
        return physics.data.qpos.copy()[16:]

    def get_reward(self, physics: base.Physics) -> int:
        return compute_cube_in_bowl_reward(physics)


class CubeInBowlEndEffectorTask(BimanualViperXEndEffectorTask):
    """Mocap end-effector Cube into Bowl task for scripted demonstrations."""

    def __init__(self, random=None) -> None:
        super().__init__(random=random)
        self.max_reward = 4
        self._pending_poses: tuple[np.ndarray, np.ndarray] | None = None

    def set_pose(self, cube_pose: np.ndarray, bowl_pose: np.ndarray) -> None:
        self._pending_poses = (np.asarray(cube_pose, dtype=np.float64), np.asarray(bowl_pose, dtype=np.float64))

    def initialize_robots(self, physics: base.Physics) -> None:
        physics.named.data.qpos[:16] = START_ARM_POSE
        physics.forward()
        np.copyto(physics.data.mocap_pos[0], physics.named.data.xpos["vx300s_left/gripper_link"])
        np.copyto(physics.data.mocap_quat[0], physics.named.data.xquat["vx300s_left/gripper_link"])
        np.copyto(physics.data.mocap_pos[1], physics.named.data.xpos["vx300s_right/gripper_link"])
        np.copyto(physics.data.mocap_quat[1], physics.named.data.xquat["vx300s_right/gripper_link"])

        close_gripper_control = np.array(
            [
                PUPPET_GRIPPER_POSITION_CLOSE,
                -PUPPET_GRIPPER_POSITION_CLOSE,
                PUPPET_GRIPPER_POSITION_CLOSE,
                -PUPPET_GRIPPER_POSITION_CLOSE,
            ]
        )
        np.copyto(physics.data.ctrl, close_gripper_control)

    def initialize_episode(self, physics: base.Physics) -> None:
        with physics.reset_context():
            self.initialize_robots(physics)
            if self._pending_poses is None:
                cube_pose, bowl_pose = sample_cube_in_bowl_pose(rng=self.random)
            else:
                cube_pose, bowl_pose = self._pending_poses
            _set_joint_pose(physics, "red_box_joint", cube_pose)
            _set_joint_pose(physics, "blue_bowl_joint", bowl_pose)
        super().initialize_episode(physics)

    @staticmethod
    def get_env_state(physics: base.Physics) -> np.ndarray:
        return physics.data.qpos.copy()[16:]

    def get_reward(self, physics: base.Physics) -> int:
        return compute_cube_in_bowl_reward(physics)
