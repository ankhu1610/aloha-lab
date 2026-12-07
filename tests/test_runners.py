"""Unit tests for ChunkRunner, EnsembleRunner, and wilson_ci (Step 5)."""

import math

import numpy as np
import torch

from act.sim.evaluate import wilson_ci
from act.sim.runners import ChunkRunner, EnsembleRunner


def _identity_stats() -> dict[str, np.ndarray]:
    return {
        "qpos_mean": np.zeros(14, dtype=np.float32),
        "qpos_std": np.ones(14, dtype=np.float32),
        "action_mean": np.zeros(14, dtype=np.float32),
        "action_std": np.ones(14, dtype=np.float32),
    }


def _dummy_obs() -> dict:
    return {
        "pixels": {"top": np.zeros((480, 640, 3), dtype=np.uint8)},
        "agent_pos": np.zeros(14, dtype=np.float32),
    }


class _ConstPolicy:
    chunk_size = 5
    action_dim = 14

    def __init__(self, value: float) -> None:
        self.value = value

    def predict_chunk(self, image: torch.Tensor, qpos: torch.Tensor) -> torch.Tensor:
        return torch.full((image.shape[0], self.chunk_size, self.action_dim), self.value)


class _StepPolicy:
    chunk_size = 5
    action_dim = 14

    def __init__(self) -> None:
        self.calls = 0

    def predict_chunk(self, image: torch.Tensor, qpos: torch.Tensor) -> torch.Tensor:
        val = float(self.calls)
        self.calls += 1
        return torch.full((image.shape[0], self.chunk_size, self.action_dim), val)


def test_ensemble_runner_constant_policy() -> None:
    runner = EnsembleRunner(
        policy=_ConstPolicy(0.42),
        stats=_identity_stats(),
        device=torch.device("cpu"),
        ensemble_m=0.01,
        max_steps=10,
        chunk_size=5,
    )
    runner.reset()
    obs = _dummy_obs()
    for _ in range(7):
        action = runner.act(obs)
        assert action.shape == (14,)
        assert action.dtype == np.float32
        assert np.allclose(action, 0.42, atol=1e-6)


def test_ensemble_runner_weighted_average_at_t2() -> None:
    m = 0.01
    runner = EnsembleRunner(
        policy=_StepPolicy(),
        stats=_identity_stats(),
        device=torch.device("cpu"),
        ensemble_m=m,
        max_steps=10,
        chunk_size=5,
    )
    runner.reset()
    obs = _dummy_obs()

    a0 = runner.act(obs)
    a1 = runner.act(obs)
    a2 = runner.act(obs)

    assert np.allclose(a0, 0.0, atol=1e-6)
    expected_t1 = (0.0 * 1.0 + 1.0 * math.exp(-m)) / (1.0 + math.exp(-m))
    assert np.allclose(a1, expected_t1, atol=1e-6)

    w0, w1, w2 = 1.0, math.exp(-m), math.exp(-2 * m)
    expected_t2 = (0.0 * w0 + 1.0 * w1 + 2.0 * w2) / (w0 + w1 + w2)
    assert np.allclose(a2, expected_t2, atol=1e-6)


def test_chunk_runner_queries_every_k_steps() -> None:
    pol = _StepPolicy()
    runner = ChunkRunner(policy=pol, stats=_identity_stats(), device=torch.device("cpu"))
    runner.reset()
    obs = _dummy_obs()

    # chunk_size is 5: first 5 steps use query 0, step 5 uses query 1
    outs = [runner.act(obs)[0] for _ in range(6)]
    assert pol.calls == 2
    assert outs[:5] == [0.0] * 5
    assert outs[5] == 1.0


def test_wilson_ci_bounds() -> None:
    lo, hi = wilson_ci(0, 50)
    assert lo == 0.0 and 0.0 < hi < 0.1
    lo_mid, hi_mid = wilson_ci(25, 50)
    assert 0.35 < lo_mid < 0.5 < hi_mid < 0.65
