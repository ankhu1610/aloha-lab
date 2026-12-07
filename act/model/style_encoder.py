"""CVAE style encoder for ACT training."""

from __future__ import annotations

import torch
from torch import nn

from act.model.position import sinusoidal_1d_embeddings
from act.model.transformer import DETREncoder


class StyleEncoder(nn.Module):
    """Encodes ``(qpos, action_chunk)`` into a Gaussian latent distribution ``(mu, logvar)``."""

    def __init__(
        self,
        chunk_size: int = 100,
        state_dim: int = 14,
        action_dim: int = 14,
        hidden_dim: int = 512,
        latent_dim: int = 32,
        n_heads: int = 8,
        dim_feedforward: int = 3200,
        num_layers: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.chunk_size = chunk_size
        self.latent_dim = latent_dim

        self.cls_embed = nn.Embedding(1, hidden_dim)
        self.joints_proj = nn.Linear(state_dim, hidden_dim)
        self.action_proj = nn.Linear(action_dim, hidden_dim)
        self.encoder = DETREncoder(
            num_layers=num_layers,
            hidden_dim=hidden_dim,
            n_heads=n_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
        )
        self.latent_proj = nn.Linear(hidden_dim, 2 * latent_dim)

        self.register_buffer(
            "pos_table",
            sinusoidal_1d_embeddings(chunk_size + 2, hidden_dim),
            persistent=False,
        )
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        for name, param in self.named_parameters():
            if "cls_embed" in name:
                continue
            if param.dim() > 1:
                nn.init.xavier_uniform_(param)

    def forward(
        self,
        qpos: torch.Tensor,
        actions: torch.Tensor,
        is_pad: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode demonstration chunk and sample latent ``z`` via reparameterization.

        Args:
            qpos: Normalized joint positions ``(B, 14)``.
            actions: Normalized target action chunk ``(B, k, 14)``.
            is_pad: Optional boolean padding mask ``(B, k)`` where ``True`` marks padded steps.

        Returns:
            Tuple ``(mu, logvar, z)`` each of shape ``(B, latent_dim)``.
        """
        bsz, seq_k, _ = actions.shape
        cls_tok = self.cls_embed.weight.unsqueeze(0).expand(bsz, -1, -1)
        joints_tok = self.joints_proj(qpos).unsqueeze(1)
        action_tok = self.action_proj(actions)

        seq = torch.cat([cls_tok, joints_tok, action_tok], dim=1)
        pos = self.pos_table[:, : seq_k + 2, :].to(dtype=seq.dtype, device=seq.device)

        if is_pad is not None:
            prefix_pad = torch.zeros(bsz, 2, dtype=torch.bool, device=is_pad.device)
            key_padding_mask = torch.cat([prefix_pad, is_pad.to(dtype=torch.bool)], dim=1)
        else:
            key_padding_mask = None

        enc_out = self.encoder(seq, pos=pos, src_key_padding_mask=key_padding_mask)
        cls_out = enc_out[:, 0, :]
        latent_params = self.latent_proj(cls_out)
        mu = latent_params[:, : self.latent_dim]
        logvar = latent_params[:, self.latent_dim :]

        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        z = mu + std * eps
        return mu, logvar, z
