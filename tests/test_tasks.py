"""Unit tests for custom tasks (Cube into Bowl)."""

import numpy as np

from act.sim.env import make_env
from act.tasks.cube_in_bowl import compute_cube_in_bowl_reward, sample_cube_in_bowl_pose


def _set_joint_pose(physics, joint_name: str, pos: list[float], quat: tuple[float, ...] = (1.0, 0.0, 0.0, 0.0)) -> None:
    jnt_id = physics.model.name2id(joint_name, "joint")
    adr = int(physics.model.jnt_qposadr[jnt_id])
    physics.data.qpos[adr : adr + 7] = [*pos, *quat]


def test_cube_in_bowl_seeded_reset_distance() -> None:
    for seed in range(5):
        cube_pose, bowl_pose = sample_cube_in_bowl_pose(seed=seed)
        dist = float(np.hypot(cube_pose[0] - bowl_pose[0], cube_pose[1] - bowl_pose[1]))
        assert 0.05 <= cube_pose[0] <= 0.20 and 0.40 <= cube_pose[1] <= 0.50
        assert 0.05 <= bowl_pose[0] <= 0.20 and 0.55 <= bowl_pose[1] <= 0.65
        assert dist >= 0.12


def test_cube_in_bowl_reward_stages_0_to_4() -> None:
    env = make_env("cube_in_bowl", max_steps=400)
    try:
        env.reset(seed=0)
        p = env.unwrapped._env.physics

        # Stage 0: cube and bowl resting on table apart
        _set_joint_pose(p, "red_box_joint", [0.12, 0.45, 0.0195])
        _set_joint_pose(p, "blue_bowl_joint", [0.12, 0.60, 0.0])
        p.forward()
        assert compute_cube_in_bowl_reward(p) == 0

        # Stage 1: cube on table touching right gripper finger
        p.data.qpos[8:14] = [0.0, 0.35, 0.45, 0.0, 0.70, 0.0]
        p.forward()
        rf = p.named.data.geom_xpos["vx300s_right/10_right_gripper_finger"].copy()
        _set_joint_pose(p, "red_box_joint", [rf[0] - 0.015, 0.50, 0.0195])
        p.forward()
        assert compute_cube_in_bowl_reward(p) == 1

        # Stage 2: cube lifted off table, touching right gripper finger
        p.data.qpos[8:14] = [0.0, -0.96, 1.16, 0.0, -0.3, 0.0]
        p.forward()
        rf_up = p.named.data.geom_xpos["vx300s_right/10_right_gripper_finger"].copy()
        _set_joint_pose(p, "red_box_joint", [rf_up[0] - 0.03, rf_up[1] - 0.015, rf_up[2]])
        p.forward()
        assert compute_cube_in_bowl_reward(p) == 2

        # Stage 3: cube inside bowl footprint above top of bowl walls
        _set_joint_pose(p, "blue_bowl_joint", [0.12, 0.60, 0.0])
        _set_joint_pose(p, "red_box_joint", [0.12, 0.60, 0.08])
        p.forward()
        assert compute_cube_in_bowl_reward(p) == 3

        # Stage 4: cube resting on bowl_floor inside bowl and released
        _set_joint_pose(p, "red_box_joint", [0.12, 0.60, 0.024])
        p.forward()
        assert compute_cube_in_bowl_reward(p) == 4
    finally:
        env.close()
