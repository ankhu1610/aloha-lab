"""PyTorch Dataset for ACT action-chunk training."""

from __future__ import annotations

from pathlib import Path
from typing import Union

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from act.data.normalize import normalize


class ChunkDataset(Dataset):
    """Lazily reads HDF5 episodes and yields normalized observation-action chunks.

    Each sample ``i`` corresponds to a timestep ``t`` in one of ``episode_ids`` and
    returns:
      - ``image``: ``uint8`` tensor of shape ``(3, 480, 640)`` (RGB, CHW)
      - ``qpos``: ``float32`` tensor of shape ``(14,)`` (normalized)
      - ``actions``: ``float32`` tensor of shape ``(chunk_size, 14)`` (normalized,
        padded past the episode end by repeating the last action)
      - ``is_pad``: ``bool`` tensor of shape ``(chunk_size,)`` (``True`` where padded)
    """

    def __init__(
        self,
        h5_path: Union[str, Path],
        episode_ids: list[int],
        chunk_size: int,
        stats: dict[str, np.ndarray],
    ) -> None:
        self.h5_path = str(h5_path)
        self.episode_ids = [int(e) for e in episode_ids]
        self.chunk_size = int(chunk_size)
        self.stats = {k: np.asarray(v, dtype=np.float32) for k, v in stats.items()}
        self._h5: h5py.File | None = None

        self.episode_lengths: dict[int, int] = {}
        self.index_map: list[tuple[int, int]] = []

        # Read only episode lengths in __init__ and close immediately so DataLoader workers
        # open their own HDF5 handle lazily after spawn/fork.
        with h5py.File(self.h5_path, "r") as h5:
            for ep_id in self.episode_ids:
                ep_len = int(h5[f"episode_{ep_id:03d}"]["action"].shape[0])
                self.episode_lengths[ep_id] = ep_len
                for t in range(ep_len):
                    self.index_map.append((ep_id, t))

    def _get_h5(self) -> h5py.File:
        if self._h5 is None:
            self._h5 = h5py.File(self.h5_path, "r")
        return self._h5

    def __del__(self) -> None:
        if getattr(self, "_h5", None) is not None:
            try:
                self._h5.close()
            except Exception:
                pass
            self._h5 = None

    def __len__(self) -> int:
        return len(self.index_map)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        ep_id, t = self.index_map[index]
        ep_len = self.episode_lengths[ep_id]
        grp = self._get_h5()[f"episode_{ep_id:03d}"]

        img_hwc = grp["images"][t]
        image = torch.from_numpy(np.ascontiguousarray(img_hwc)).permute(2, 0, 1).contiguous()

        qpos_raw = grp["qpos"][t].astype(np.float32)
        qpos_norm = normalize(qpos_raw, self.stats["qpos_mean"], self.stats["qpos_std"])

        end_t = min(t + self.chunk_size, ep_len)
        valid_len = end_t - t
        actions_slice = grp["action"][t:end_t].astype(np.float32)

        if valid_len < self.chunk_size:
            pad_count = self.chunk_size - valid_len
            pad_block = np.repeat(actions_slice[-1:], pad_count, axis=0)
            actions_raw = np.concatenate([actions_slice, pad_block], axis=0)
            is_pad_np = np.zeros(self.chunk_size, dtype=bool)
            is_pad_np[valid_len:] = True
        else:
            actions_raw = actions_slice
            is_pad_np = np.zeros(self.chunk_size, dtype=bool)

        actions_norm = normalize(
            actions_raw, self.stats["action_mean"], self.stats["action_std"]
        )

        return {
            "image": image,
            "qpos": torch.from_numpy(qpos_norm),
            "actions": torch.from_numpy(actions_norm),
            "is_pad": torch.from_numpy(is_pad_np),
        }
