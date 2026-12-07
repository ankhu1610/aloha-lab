"""Loss functions for ACT training: masked L1 reconstruction and CVAE KL."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def masked_l1_loss(
    a_hat: torch.Tensor,
    actions: torch.Tensor,
    is_pad: torch.Tensor,
) -> torch.Tensor:
    """Compute L1 loss averaged over all non-padded scalar action entries."""
    valid_mask = (~is_pad.to(dtype=torch.bool)).unsqueeze(-1).to(dtype=a_hat.dtype)
    elem_l1 = F.l1_loss(a_hat.float(), actions.float(), reduction="none") * valid_mask.float()
    denom = (valid_mask.sum() * a_hat.shape[-1]).clamp(min=1.0)
    return elem_l1.sum() / denom


def kl_divergence_loss(
    mu: torch.Tensor | None,
    logvar: torch.Tensor | None,
) -> torch.Tensor:
    """Compute D_KL(N(mu, var) || N(0, I)) summed over latent dims and averaged over batch."""
    if mu is None or logvar is None:
        raise ValueError("mu and logvar must both be provided to compute KL divergence")
    mu_f = mu.float()
    logvar_f = logvar.float()
    kl_per_sample = -0.5 * torch.sum(
        1.0 + logvar_f - mu_f.pow(2) - logvar_f.exp(), dim=-1
    )
    return kl_per_sample.mean()


def compute_act_loss(
    a_hat: torch.Tensor,
    actions: torch.Tensor,
    is_pad: torch.Tensor,
    mu: torch.Tensor | None,
    logvar: torch.Tensor | None,
    kl_weight: float = 10.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(total_loss, l1_loss, kl_loss)`` for ACT."""
    l1 = masked_l1_loss(a_hat, actions, is_pad)
    if mu is not None and logvar is not None:
        kl = kl_divergence_loss(mu, logvar)
    else:
        kl = torch.zeros((), device=a_hat.device, dtype=torch.float32)
    total = l1 + float(kl_weight) * kl
    return total, l1, kl
