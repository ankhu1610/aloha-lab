"""Unit tests for normalization and stats serialization."""

from pathlib import Path

import h5py
import numpy as np
import torch

from act.data.normalize import compute_stats, load_stats, normalize, save_stats, unnormalize


def test_normalize_unnormalize_round_trip_numpy_and_torch() -> None:
    rng = np.random.default_rng(42)
    x_np = rng.normal(size=(5, 14)).astype(np.float32)
    mean = rng.normal(size=(14,)).astype(np.float32)
    std = np.clip(rng.uniform(0.05, 2.0, size=(14,)), 0.01, None).astype(np.float32)

    z_np = normalize(x_np, mean, std)
    rec_np = unnormalize(z_np, mean, std)
    assert np.allclose(x_np, rec_np, atol=1e-5)

    x_t = torch.from_numpy(x_np)
    z_t = normalize(x_t, mean, std)
    rec_t = unnormalize(z_t, mean, std)
    assert torch.allclose(x_t, rec_t, atol=1e-5)


def test_compute_stats_clips_std_and_save_load(tmp_path: Path) -> None:
    h5_path = tmp_path / "toy.h5"
    with h5py.File(h5_path, "w") as h5:
        for ep in range(2):
            grp = h5.create_group(f"episode_{ep:03d}")
            qpos = np.ones((10, 14), dtype=np.float32) * (ep + 1)
            qpos[:, 0] = 3.14  # zero variance along dim 0
            action = np.arange(140, dtype=np.float32).reshape(10, 14) + ep
            grp.create_dataset("qpos", data=qpos)
            grp.create_dataset("action", data=action)

    stats = compute_stats(h5_path, [0, 1])
    assert stats["qpos_std"][0] == np.float32(0.01)
    assert np.all(stats["qpos_std"] >= 0.01)
    assert np.all(stats["action_std"] >= 0.01)

    stats_path = save_stats(stats, tmp_path / "stats.json")
    loaded = load_stats(stats_path)
    for key in stats:
        assert np.allclose(stats[key], loaded[key])
