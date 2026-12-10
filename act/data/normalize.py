"""Dataset statistics computation, serialization, and normalization helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Union

import numpy as np
import torch

if TYPE_CHECKING:
    import h5py

ArrayLike = Union[np.ndarray, torch.Tensor]


def compute_stats(
    h5_or_path: Union["h5py.File", str, Path],
    episode_ids: list[int],
    min_std: float = 0.01,
) -> dict[str, np.ndarray]:
    """Compute per-dimension mean and clipped std for qpos and action over episodes.

    Args:
        h5_or_path: Open HDF5 dataset file or path to it.
        episode_ids: List of integer episode indices to include.
        min_std: Minimum allowed standard deviation (clipped from below).

    Returns:
        Dictionary with ``qpos_mean``, ``qpos_std``, ``action_mean``, ``action_std``
        as float32 numpy arrays of shape ``(14,)``.
    """
    if not episode_ids:
        raise ValueError("episode_ids must be non-empty")

    close_after = False
    if isinstance(h5_or_path, (str, Path)):
        import h5py

        h5 = h5py.File(h5_or_path, "r")
        close_after = True
    else:
        h5 = h5_or_path

    try:
        qpos_list: list[np.ndarray] = []
        action_list: list[np.ndarray] = []
        for ep_id in episode_ids:
            grp = h5[f"episode_{ep_id:03d}"]
            qpos_list.append(grp["qpos"][:].astype(np.float64))
            action_list.append(grp["action"][:].astype(np.float64))

        all_qpos = np.concatenate(qpos_list, axis=0)
        all_action = np.concatenate(action_list, axis=0)

        qpos_mean = all_qpos.mean(axis=0).astype(np.float32)
        qpos_std = np.clip(all_qpos.std(axis=0), min_std, None).astype(np.float32)
        action_mean = all_action.mean(axis=0).astype(np.float32)
        action_std = np.clip(all_action.std(axis=0), min_std, None).astype(np.float32)
    finally:
        if close_after:
            h5.close()

    return {
        "qpos_mean": qpos_mean,
        "qpos_std": qpos_std,
        "action_mean": action_mean,
        "action_std": action_std,
    }


def save_stats(stats: dict[str, np.ndarray], path: Union[str, Path]) -> Path:
    """Save normalization stats dictionary to JSON."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {k: np.asarray(v, dtype=np.float32).tolist() for k, v in stats.items()}
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out_path


def load_stats(path: Union[str, Path]) -> dict[str, np.ndarray]:
    """Load normalization stats dictionary from JSON."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return {k: np.asarray(v, dtype=np.float32) for k, v in payload.items()}


def normalize(x: ArrayLike, mean: ArrayLike, std: ArrayLike) -> ArrayLike:
    """Standardize ``x`` using ``(x - mean) / std``."""
    if isinstance(x, torch.Tensor):
        mean_t = torch.as_tensor(mean, device=x.device, dtype=x.dtype)
        std_t = torch.as_tensor(std, device=x.device, dtype=x.dtype)
        return (x - mean_t) / std_t
    mean_np = np.asarray(mean, dtype=np.float32)
    std_np = np.asarray(std, dtype=np.float32)
    return (np.asarray(x, dtype=np.float32) - mean_np) / std_np


def unnormalize(x: ArrayLike, mean: ArrayLike, std: ArrayLike) -> ArrayLike:
    """Invert standardization using ``x * std + mean``."""
    if isinstance(x, torch.Tensor):
        mean_t = torch.as_tensor(mean, device=x.device, dtype=x.dtype)
        std_t = torch.as_tensor(std, device=x.device, dtype=x.dtype)
        return x * std_t + mean_t
    mean_np = np.asarray(mean, dtype=np.float32)
    std_np = np.asarray(std, dtype=np.float32)
    return np.asarray(x, dtype=np.float32) * std_np + mean_np
