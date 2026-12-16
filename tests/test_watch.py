"""Unit tests for watch_policy helpers (Part A)."""

import numpy as np
import pytest

from act.sim.env import make_env
from act.sim.watch import (
    HoldRunner,
    annotate_grid,
    apply_cube_xy,
    apply_push_force,
    build_camera_grid,
    get_physics,
    parse_push_force,
    patch_mujoco_renderer,
    resolve_body_id,
)


def test_hold_runner_returns_initial_pose() -> None:
    runner = HoldRunner()
    runner.reset()
    obs0 = {"agent_pos": np.arange(14, dtype=np.float64)}
    a0 = runner.act(obs0)
    obs1 = {"agent_pos": np.ones(14, dtype=np.float64) * 99.0}
    a1 = runner.act(obs1)
    assert a0.dtype == np.float32
    assert np.allclose(a0, np.arange(14, dtype=np.float32))
    assert np.allclose(a1, a0)


def test_parse_push_force_variants() -> None:
    assert parse_push_force(None) is None
    assert np.allclose(parse_push_force([0.6]), [0.6, 0.0, 0.0])
    assert np.allclose(parse_push_force([0.6, -0.2]), [0.6, -0.2, 0.0])
    assert np.allclose(parse_push_force([0.1, 0.2, 0.3]), [0.1, 0.2, 0.3])
    with pytest.raises(ValueError):
        parse_push_force([1.0, 2.0, 3.0, 4.0])


def test_build_camera_grid_and_annotate() -> None:
    frames = {
        "top": np.full((480, 640, 3), 10, dtype=np.uint8),
        "angle": np.full((480, 640, 3), 20, dtype=np.uint8),
        "left_wrist": np.full((480, 640, 3), 30, dtype=np.uint8),
        "right_wrist": np.full((480, 640, 3), 40, dtype=np.uint8),
    }
    grid = build_camera_grid(frames, ["top", "angle", "left_wrist", "right_wrist"])
    assert grid.shape == (960, 1280, 3)
    assert grid.dtype == np.uint8

    hud = annotate_grid(
        grid=grid,
        step=12,
        max_steps=400,
        stage=4,
        max_stage=4,
        policy_ms=6.5,
        seed=1000,
        mode_label="ensemble",
        push_active=True,
    )
    assert hud.shape == (1008, 1280, 3)
    assert hud.dtype == np.uint8


def test_apply_cube_xy_and_push_force_in_sim() -> None:
    env = make_env("transfer_cube", max_steps=50)
    try:
        env.reset(seed=1000)
        obs = apply_cube_xy(env, -0.05, 0.48)
        physics = get_physics(env)
        assert np.allclose(physics.data.qpos[-7:-5], [-0.05, 0.48], atol=1e-6)
        assert obs["pixels"]["top"].shape == (480, 640, 3)

        body_id = resolve_body_id(physics, "box")
        force = np.array([0.6, 0.0, 0.0], dtype=np.float64)
        assert not apply_push_force(physics, body_id, 9, 10, 5, force)
        assert np.allclose(physics.data.xfrc_applied[body_id], 0.0)
        assert apply_push_force(physics, body_id, 10, 10, 5, force)
        assert np.allclose(physics.data.xfrc_applied[body_id, :3], force)
        assert not apply_push_force(physics, body_id, 15, 10, 5, force)
        assert np.allclose(physics.data.xfrc_applied[body_id], 0.0)
    finally:
        env.close()


def test_patch_mujoco_renderer_renders_top() -> None:
    env = make_env("transfer_cube", max_steps=10)
    cleanup = patch_mujoco_renderer(env)
    try:
        obs, _ = env.reset(seed=1000)
        img = obs["pixels"]["top"]
        assert img.shape == (480, 640, 3)
        assert img.dtype == np.uint8
        assert img.mean() > 1.0
    finally:
        cleanup()
        env.close()
