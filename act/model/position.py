"""1D and 2D sinusoidal positional embeddings."""

from __future__ import annotations

import math

import torch
from torch import nn


def sinusoidal_1d_embeddings(
    seq_len: int,
    hidden_dim: int,
    temperature: float = 10000.0,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Create fixed 1D sinusoidal positional embeddings of shape ``(1, seq_len, hidden_dim)``."""
    if hidden_dim % 2 != 0:
        raise ValueError(f"hidden_dim must be even, got {hidden_dim}")

    positions = torch.arange(seq_len, device=device, dtype=torch.float32).unsqueeze(1)
    dim_idx = torch.arange(0, hidden_dim, 2, device=device, dtype=torch.float32)
    div_term = torch.exp(dim_idx * (-math.log(temperature) / hidden_dim))

    pe = torch.zeros(seq_len, hidden_dim, device=device, dtype=torch.float32)
    pe[:, 0::2] = torch.sin(positions * div_term)
    pe[:, 1::2] = torch.cos(positions * div_term)
    return pe.unsqueeze(0).to(dtype=dtype)


class PositionEmbeddingSine2D(nn.Module):
    """Fixed 2D sinusoidal positional embedding for spatial feature maps (DETR style).

    Produces embeddings of shape ``(B, hidden_dim, H, W)`` where half of the channels
    encode the vertical (y) coordinate and half encode the horizontal (x) coordinate.
    """

    def __init__(
        self,
        hidden_dim: int,
        temperature: float = 10000.0,
        normalize: bool = True,
        scale: float = 2.0 * math.pi,
    ) -> None:
        super().__init__()
        if hidden_dim % 2 != 0:
            raise ValueError(f"hidden_dim must be even, got {hidden_dim}")
        self.num_pos_feats = hidden_dim // 2
        self.temperature = temperature
        self.normalize = normalize
        self.scale = scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute 2D positional embedding matching spatial shape of ``x`` ``(B, C, H, W)``."""
        b, _, h, w = x.shape
        device = x.device

        y_embed = (
            torch.arange(1, h + 1, device=device, dtype=torch.float32)
            .view(1, h, 1)
            .expand(b, h, w)
        )
        x_embed = (
            torch.arange(1, w + 1, device=device, dtype=torch.float32)
            .view(1, 1, w)
            .expand(b, h, w)
        )

        if self.normalize:
            eps = 1e-6
            y_embed = y_embed / (y_embed[:, -1:, :] + eps) * self.scale
            x_embed = x_embed / (x_embed[:, :, -1:] + eps) * self.scale

        dim_t = torch.arange(self.num_pos_feats, device=device, dtype=torch.float32)
        dim_t = self.temperature ** (2 * (dim_t // 2) / self.num_pos_feats)

        pos_x = x_embed[:, :, :, None] / dim_t
        pos_y = y_embed[:, :, :, None] / dim_t

        pos_x = torch.stack(
            (pos_x[:, :, :, 0::2].sin(), pos_x[:, :, :, 1::2].cos()), dim=4
        ).flatten(3)
        pos_y = torch.stack(
            (pos_y[:, :, :, 0::2].sin(), pos_y[:, :, :, 1::2].cos()), dim=4
        ).flatten(3)

        pos = torch.cat((pos_y, pos_x), dim=3).permute(0, 3, 1, 2).contiguous()
        return pos.to(dtype=x.dtype)
