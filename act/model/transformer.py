"""DETR-style Transformer encoder and decoder blocks for ACT."""

from __future__ import annotations

import torch
from torch import nn


class DETREncoderLayer(nn.Module):
    """Post-norm Transformer encoder layer adding positional embeddings to Q and K."""

    def __init__(
        self,
        hidden_dim: int = 512,
        n_heads: int = 8,
        dim_feedforward: int = 3200,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.self_attn = nn.MultiheadAttention(
            hidden_dim, n_heads, dropout=dropout, batch_first=True
        )
        self.linear1 = nn.Linear(hidden_dim, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.activation = nn.ReLU()

    def forward(
        self,
        src: torch.Tensor,
        pos: torch.Tensor | None = None,
        src_key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        q = src if pos is None else src + pos
        k = q
        attn_out, _ = self.self_attn(
            q, k, value=src, key_padding_mask=src_key_padding_mask, need_weights=False
        )
        src = self.norm1(src + self.dropout1(attn_out))
        ff_out = self.linear2(self.dropout(self.activation(self.linear1(src))))
        src = self.norm2(src + self.dropout2(ff_out))
        return src


class DETREncoder(nn.Module):
    """Stack of DETR-style Transformer encoder layers."""

    def __init__(
        self,
        num_layers: int,
        hidden_dim: int = 512,
        n_heads: int = 8,
        dim_feedforward: int = 3200,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [
                DETREncoderLayer(
                    hidden_dim=hidden_dim,
                    n_heads=n_heads,
                    dim_feedforward=dim_feedforward,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )

    def forward(
        self,
        src: torch.Tensor,
        pos: torch.Tensor | None = None,
        src_key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        out = src
        for layer in self.layers:
            out = layer(out, pos=pos, src_key_padding_mask=src_key_padding_mask)
        return out


class DETRDecoderLayer(nn.Module):
    """Post-norm Transformer decoder layer with query positional embeddings in Q/K."""

    def __init__(
        self,
        hidden_dim: int = 512,
        n_heads: int = 8,
        dim_feedforward: int = 3200,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.self_attn = nn.MultiheadAttention(
            hidden_dim, n_heads, dropout=dropout, batch_first=True
        )
        self.cross_attn = nn.MultiheadAttention(
            hidden_dim, n_heads, dropout=dropout, batch_first=True
        )
        self.linear1 = nn.Linear(hidden_dim, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.norm3 = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)
        self.activation = nn.ReLU()

    def forward(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
        query_pos: torch.Tensor,
        memory_pos: torch.Tensor,
    ) -> torch.Tensor:
        q = tgt + query_pos
        k = q
        self_out, _ = self.self_attn(q, k, value=tgt, need_weights=False)
        tgt = self.norm1(tgt + self.dropout1(self_out))

        cross_out, _ = self.cross_attn(
            query=tgt + query_pos,
            key=memory + memory_pos,
            value=memory,
            need_weights=False,
        )
        tgt = self.norm2(tgt + self.dropout2(cross_out))

        ff_out = self.linear2(self.dropout(self.activation(self.linear1(tgt))))
        tgt = self.norm3(tgt + self.dropout3(ff_out))
        return tgt


class PolicyTransformer(nn.Module):
    """Policy encoder-decoder mapping visual, joint, and latent tokens to action embeddings."""

    def __init__(
        self,
        chunk_size: int = 100,
        hidden_dim: int = 512,
        n_heads: int = 8,
        dim_feedforward: int = 3200,
        enc_layers: int = 4,
        dec_layers: int = 1,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.chunk_size = chunk_size
        self.hidden_dim = hidden_dim

        self.encoder = DETREncoder(
            num_layers=enc_layers,
            hidden_dim=hidden_dim,
            n_heads=n_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
        )
        self.decoder_layers = nn.ModuleList(
            [
                DETRDecoderLayer(
                    hidden_dim=hidden_dim,
                    n_heads=n_heads,
                    dim_feedforward=dim_feedforward,
                    dropout=dropout,
                )
                for _ in range(dec_layers)
            ]
        )
        self.decoder_norm = nn.LayerNorm(hidden_dim)
        self.query_embed = nn.Embedding(chunk_size, hidden_dim)
        self.extra_pos_embed = nn.Embedding(2, hidden_dim)  # [latent, joints]

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        for name, param in self.named_parameters():
            if "embed" in name:
                continue
            if param.dim() > 1:
                nn.init.xavier_uniform_(param)

    def forward(
        self,
        img_tokens: torch.Tensor,
        img_pos: torch.Tensor,
        joints_token: torch.Tensor,
        latent_token: torch.Tensor,
    ) -> torch.Tensor:
        """Encode multimodal context and decode ``chunk_size`` action token features.

        Args:
            img_tokens: ``(B, N_img, hidden_dim)``
            img_pos: ``(B, N_img, hidden_dim)``
            joints_token: ``(B, 1, hidden_dim)``
            latent_token: ``(B, 1, hidden_dim)``

        Returns:
            Decoded action embeddings of shape ``(B, chunk_size, hidden_dim)``.
        """
        bsz = img_tokens.shape[0]
        extra_pos = self.extra_pos_embed.weight.unsqueeze(0).expand(bsz, -1, -1)

        src = torch.cat([latent_token, joints_token, img_tokens], dim=1)
        pos = torch.cat([extra_pos, img_pos], dim=1)
        memory = self.encoder(src, pos=pos)

        query_pos = self.query_embed.weight.unsqueeze(0).expand(bsz, -1, -1)
        tgt = torch.zeros_like(query_pos)
        for layer in self.decoder_layers:
            tgt = layer(tgt, memory, query_pos=query_pos, memory_pos=pos)
        return self.decoder_norm(tgt)
