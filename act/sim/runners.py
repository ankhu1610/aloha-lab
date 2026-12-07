"""Inference runners for ACT policy rollout in gym-aloha."""

from __future__ import annotations

from typing import Any, Protocol

import numpy as np
import torch

from act.data.normalize import normalize, unnormalize


class ChunkPolicy(Protocol):
    """Minimal protocol required by simulator runners."""

    def predict_chunk(self, image: torch.Tensor, qpos: torch.Tensor) -> torch.Tensor:
        ...


def _prepare_inputs(
    obs: dict[str, Any],
    stats: dict[str, np.ndarray],
    device: torch.device,
    camera: str = "top",
) -> tuple[torch.Tensor, torch.Tensor]:
    img_hwc = obs["pixels"][camera]
    img_t = (
        torch.from_numpy(np.ascontiguousarray(img_hwc))
        .permute(2, 0, 1)
        .unsqueeze(0)
        .to(device=device, non_blocking=True)
    )
    qpos_norm = normalize(
        np.asarray(obs["agent_pos"], dtype=np.float32),
        stats["qpos_mean"],
        stats["qpos_std"],
    )
    qpos_t = torch.from_numpy(qpos_norm).unsqueeze(0).to(device=device, dtype=torch.float32)
    return img_t, qpos_t


class ChunkRunner:
    """Mode A runner: query the policy every ``k`` steps and execute open-loop."""

    def __init__(
        self,
        policy: ChunkPolicy,
        stats: dict[str, np.ndarray],
        device: torch.device,
        camera: str = "top",
    ) -> None:
        self.policy = policy
        self.stats = {k: np.asarray(v, dtype=np.float32) for k, v in stats.items()}
        self.device = device
        self.camera = camera
        self._chunk: np.ndarray | None = None
        self._chunk_idx: int = 0

    def reset(self) -> None:
        """Reset buffered action chunk at episode start."""
        self._chunk = None
        self._chunk_idx = 0

    @torch.no_grad()
    def act(self, obs: dict[str, Any]) -> np.ndarray:
        """Select a 14-dim un-normalized action for the current observation."""
        if self._chunk is None or self._chunk_idx >= self._chunk.shape[0]:
            img_t, qpos_t = _prepare_inputs(obs, self.stats, self.device, self.camera)
            pred_norm = self.policy.predict_chunk(img_t, qpos_t)
            pred_np = pred_norm.squeeze(0).detach().cpu().numpy().astype(np.float32)
            self._chunk = unnormalize(
                pred_np, self.stats["action_mean"], self.stats["action_std"]
            ).astype(np.float32)
            self._chunk_idx = 0

        action = self._chunk[self._chunk_idx]
        self._chunk_idx += 1
        return action


class EnsembleRunner:
    """Mode B runner: query every step and combine overlapping predictions with exp(-m*i)."""

    def __init__(
        self,
        policy: ChunkPolicy,
        stats: dict[str, np.ndarray],
        device: torch.device,
        ensemble_m: float = 0.01,
        max_steps: int = 400,
        chunk_size: int = 100,
        action_dim: int = 14,
        camera: str = "top",
    ) -> None:
        self.policy = policy
        self.stats = {k: np.asarray(v, dtype=np.float32) for k, v in stats.items()}
        self.device = device
        self.ensemble_m = float(ensemble_m)
        self.max_steps = int(max_steps)
        self.chunk_size = int(getattr(policy, "chunk_size", chunk_size))
        self.action_dim = int(getattr(policy, "action_dim", action_dim))
        self.camera = camera

        self._t: int = 0
        self._buffer: np.ndarray | None = None
        self._valid: np.ndarray | None = None

    def reset(self) -> None:
        """Reset step counter and prediction history buffer."""
        self._t = 0
        self._buffer = np.zeros(
            (self.max_steps, self.max_steps + self.chunk_size, self.action_dim),
            dtype=np.float32,
        )
        self._valid = np.zeros(
            (self.max_steps, self.max_steps + self.chunk_size), dtype=bool
        )

    def _ensure_capacity(self, t: int, chunk_len: int) -> None:
        if self._buffer is None or self._valid is None:
            self.reset()
        assert self._buffer is not None and self._valid is not None
        rows_needed = t + 1
        cols_needed = t + chunk_len
        cur_rows, cur_cols, _ = self._buffer.shape
        if rows_needed > cur_rows or cols_needed > cur_cols:
            new_rows = max(cur_rows, rows_needed + 64)
            new_cols = max(cur_cols, cols_needed + self.chunk_size)
            new_buf = np.zeros((new_rows, new_cols, self.action_dim), dtype=np.float32)
            new_val = np.zeros((new_rows, new_cols), dtype=bool)
            new_buf[:cur_rows, :cur_cols] = self._buffer
            new_val[:cur_rows, :cur_cols] = self._valid
            self._buffer = new_buf
            self._valid = new_val

    @torch.no_grad()
    def act(self, obs: dict[str, Any]) -> np.ndarray:
        """Query the policy and return the exponentially weighted action for step ``t``."""
        img_t, qpos_t = _prepare_inputs(obs, self.stats, self.device, self.camera)
        pred_norm = self.policy.predict_chunk(img_t, qpos_t)
        pred_np = pred_norm.squeeze(0).detach().cpu().numpy().astype(np.float32)
        chunk = unnormalize(
            pred_np, self.stats["action_mean"], self.stats["action_std"]
        ).astype(np.float32)

        t = self._t
        k = chunk.shape[0]
        self._ensure_capacity(t, k)
        assert self._buffer is not None and self._valid is not None

        self._buffer[t, t : t + k] = chunk
        self._valid[t, t : t + k] = True

        # Rows 0..t that contain a prediction for step t, ordered oldest (i=0) to newest.
        mask = self._valid[: t + 1, t]
        actions_for_step = self._buffer[: t + 1, t][mask]
        indices = np.arange(actions_for_step.shape[0], dtype=np.float64)
        weights = np.exp(-self.ensemble_m * indices)
        weights = (weights / weights.sum())[:, None]

        action = (actions_for_step.astype(np.float64) * weights).sum(axis=0).astype(
            np.float32
        )
        self._t += 1
        return action
