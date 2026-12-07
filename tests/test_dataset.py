"""Unit tests for ChunkDataset (Step 3)."""

from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader

from act.data.dataset import ChunkDataset
from act.data.normalize import compute_stats, unnormalize


def _make_toy_h5(path: Path, lengths: list[int]) -> None:
    rng = np.random.default_rng(123)
    with h5py.File(path, "w") as h5:
        for ep_id, T in enumerate(lengths):
            grp = h5.create_group(f"episode_{ep_id:03d}")
            images = rng.integers(0, 256, size=(T, 480, 640, 3), dtype=np.uint8)
            qpos = np.linspace(0.0, 1.0, T * 14, dtype=np.float32).reshape(T, 14) + ep_id
            action = np.linspace(-1.0, 2.0, T * 14, dtype=np.float32).reshape(T, 14) + ep_id
            grp.create_dataset("images", data=images)
            grp.create_dataset("qpos", data=qpos)
            grp.create_dataset("action", data=action)


def test_chunk_dataset_shapes_dtypes_and_padding(tmp_path: Path) -> None:
    h5_path = tmp_path / "toy.h5"
    _make_toy_h5(h5_path, [10, 15])
    stats = compute_stats(h5_path, [0, 1])
    chunk_size = 8

    ds = ChunkDataset(h5_path, episode_ids=[0, 1], chunk_size=chunk_size, stats=stats)
    assert len(ds) == 25

    # First frame of episode 0: no padding
    s0 = ds[0]
    assert s0["image"].shape == (3, 480, 640)
    assert s0["image"].dtype == torch.uint8
    assert s0["qpos"].shape == (14,)
    assert s0["qpos"].dtype == torch.float32
    assert s0["actions"].shape == (chunk_size, 14)
    assert s0["actions"].dtype == torch.float32
    assert s0["is_pad"].shape == (chunk_size,)
    assert s0["is_pad"].dtype == torch.bool
    assert not s0["is_pad"].any()

    # Last frame of episode 0 (index 9): k - 1 padded entries repeating last action
    s_last = ds[9]
    assert s_last["is_pad"].sum().item() == chunk_size - 1
    assert not s_last["is_pad"][0].item()
    assert s_last["is_pad"][1:].all().item()

    with h5py.File(h5_path, "r") as h5:
        true_last_action = h5["episode_000/action"][-1].astype(np.float32)
        true_qpos = h5["episode_000/qpos"][-1].astype(np.float32)

    rec_actions = unnormalize(
        s_last["actions"].numpy(), stats["action_mean"], stats["action_std"]
    )
    rec_qpos = unnormalize(s_last["qpos"].numpy(), stats["qpos_mean"], stats["qpos_std"])
    assert np.allclose(rec_qpos, true_qpos, atol=1e-5)
    for step in range(chunk_size):
        assert np.allclose(rec_actions[step], true_last_action, atol=1e-5)


def test_chunk_dataset_multiworker_dataloader(tmp_path: Path) -> None:
    h5_path = tmp_path / "toy_workers.h5"
    _make_toy_h5(h5_path, [6, 6])
    stats = compute_stats(h5_path, [0, 1])
    ds = ChunkDataset(h5_path, episode_ids=[0, 1], chunk_size=4, stats=stats)

    loader = DataLoader(ds, batch_size=4, shuffle=False, num_workers=2)
    batches = list(loader)
    assert len(batches) == 3
    assert batches[0]["image"].shape == (4, 3, 480, 640)
    assert batches[0]["actions"].shape == (4, 4, 14)
