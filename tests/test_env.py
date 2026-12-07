"""Unit tests for gym-aloha environment wrapper."""

import numpy as np
import pytest

from act.sim.env import make_env


def test_make_env_invalid_task_raises() -> None:
    with pytest.raises(ValueError, match="Unknown task"):
        make_env("unknown_task")


@pytest.mark.parametrize("task", ["transfer_cube", "insertion"])
def test_make_env_reset_shapes(task: str) -> None:
    env = make_env(task, max_steps=400)
    try:
        obs, info = env.reset(seed=0)
        assert isinstance(info, dict)
        assert obs["pixels"]["top"].shape == (480, 640, 3)
        assert obs["pixels"]["top"].dtype == np.uint8
        assert obs["agent_pos"].shape == (14,)
    finally:
        env.close()
