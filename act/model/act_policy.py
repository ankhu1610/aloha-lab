"""ACTPolicy: Action Chunking with Transformers."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from act.model.backbone import ResNet18Backbone
from act.model.style_encoder import StyleEncoder
from act.model.transformer import PolicyTransformer


class ACTPolicy(nn.Module):
    """Action Chunking with Transformers (CVAE + ResNet18 + Transformer encoder-decoder)."""

    def __init__(
        self,
        chunk_size: int = 100,
        state_dim: int = 14,
        action_dim: int = 14,
        hidden_dim: int = 512,
        n_heads: int = 8,
        dim_feedforward: int = 3200,
        enc_layers: int = 4,
        dec_layers: int = 1,
        style_enc_layers: int = 4,
        latent_dim: int = 32,
        dropout: float = 0.1,
        use_cvae: bool = True,
        pretrained_backbone: bool = True,
    ) -> None:
        super().__init__()
        self.chunk_size = chunk_size
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.use_cvae = use_cvae

        self.backbone = ResNet18Backbone(
            hidden_dim=hidden_dim, pretrained=pretrained_backbone
        )
        self.style_encoder = (
            StyleEncoder(
                chunk_size=chunk_size,
                state_dim=state_dim,
                action_dim=action_dim,
                hidden_dim=hidden_dim,
                latent_dim=latent_dim,
                n_heads=n_heads,
                dim_feedforward=dim_feedforward,
                num_layers=style_enc_layers,
                dropout=dropout,
            )
            if use_cvae
            else None
        )
        self.joints_proj = nn.Linear(state_dim, hidden_dim)
        self.latent_proj = nn.Linear(latent_dim, hidden_dim)
        self.transformer = PolicyTransformer(
            chunk_size=chunk_size,
            hidden_dim=hidden_dim,
            n_heads=n_heads,
            dim_feedforward=dim_feedforward,
            enc_layers=enc_layers,
            dec_layers=dec_layers,
            dropout=dropout,
        )
        self.action_head = nn.Linear(hidden_dim, action_dim)

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> "ACTPolicy":
        """Construct ``ACTPolicy`` from a loaded YAML configuration dictionary."""
        m = cfg["model"]
        return cls(
            chunk_size=int(m["chunk_size"]),
            state_dim=int(m.get("state_dim", 14)),
            action_dim=int(m.get("action_dim", 14)),
            hidden_dim=int(m["hidden_dim"]),
            n_heads=int(m["n_heads"]),
            dim_feedforward=int(m["dim_feedforward"]),
            enc_layers=int(m["enc_layers"]),
            dec_layers=int(m["dec_layers"]),
            style_enc_layers=int(m["style_enc_layers"]),
            latent_dim=int(m["latent_dim"]),
            dropout=float(m["dropout"]),
            use_cvae=bool(m["use_cvae"]),
            pretrained_backbone=bool(m["pretrained_backbone"]),
        )

    def forward(
        self,
        image: torch.Tensor,
        qpos: torch.Tensor,
        actions: torch.Tensor | None = None,
        is_pad: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Training / inference forward pass.

        Args:
            image: ``uint8`` RGB tensor ``(B, 3, H, W)`` or float in ``[0, 1]``.
            qpos: Normalized joint positions ``(B, 14)``.
            actions: Normalized action chunk ``(B, k, 14)`` during training.
            is_pad: Boolean padding mask ``(B, k)`` during training.

        Returns:
            ``(a_hat, mu, logvar)`` where ``a_hat`` has shape ``(B, k, 14)`` and
            ``mu``, ``logvar`` have shape ``(B, latent_dim)`` (or ``None`` if no CVAE/actions).
        """
        bsz = qpos.shape[0]
        if self.use_cvae and actions is not None and self.style_encoder is not None:
            mu, logvar, z = self.style_encoder(qpos, actions, is_pad)
        else:
            mu, logvar = None, None
            z = torch.zeros(bsz, self.latent_dim, device=qpos.device, dtype=qpos.dtype)

        img_tokens, img_pos = self.backbone(image)
        joints_token = self.joints_proj(qpos).unsqueeze(1)
        latent_token = self.latent_proj(z).unsqueeze(1)

        decoded = self.transformer(img_tokens, img_pos, joints_token, latent_token)
        a_hat = self.action_head(decoded)
        return a_hat, mu, logvar

    @torch.no_grad()
    def predict_chunk(self, image: torch.Tensor, qpos: torch.Tensor) -> torch.Tensor:
        """Inference with ``z = 0``. Returns normalized actions ``(B, k, 14)``."""
        a_hat, _, _ = self.forward(image, qpos, actions=None, is_pad=None)
        return a_hat
