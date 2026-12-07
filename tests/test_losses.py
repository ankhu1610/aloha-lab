"""Unit tests for ACT masked L1 and KL divergence losses (Step 6)."""

import torch

from act.train.losses import compute_act_loss, kl_divergence_loss, masked_l1_loss


def test_masked_l1_ignores_padded_steps() -> None:
    a_hat = torch.zeros(2, 4, 14)
    actions = torch.ones(2, 4, 14)
    # Give padded positions huge errors; masked_l1_loss must ignore them.
    actions[:, 2:, :] = 1000.0
    is_pad = torch.tensor(
        [
            [False, False, True, True],
            [False, False, True, True],
        ]
    )
    loss = masked_l1_loss(a_hat, actions, is_pad)
    assert torch.isclose(loss, torch.tensor(1.0), atol=1e-6)


def test_kl_divergence_zero_for_standard_normal() -> None:
    mu = torch.zeros(4, 32)
    logvar = torch.zeros(4, 32)
    kl = kl_divergence_loss(mu, logvar)
    assert torch.isclose(kl, torch.tensor(0.0), atol=1e-6)

    # Check sum over latent dims (32), mean over batch
    mu_ones = torch.ones(4, 32)
    kl_ones = kl_divergence_loss(mu_ones, logvar)
    # 0.5 * sum(1^2) over 32 dims = 16.0
    assert torch.isclose(kl_ones, torch.tensor(16.0), atol=1e-5)


def test_compute_act_loss_without_cvae() -> None:
    a_hat = torch.zeros(2, 5, 14)
    actions = torch.full((2, 5, 14), 0.5)
    is_pad = torch.zeros(2, 5, dtype=torch.bool)
    total, l1, kl = compute_act_loss(a_hat, actions, is_pad, None, None, kl_weight=10.0)
    assert torch.isclose(l1, torch.tensor(0.5), atol=1e-6)
    assert torch.isclose(kl, torch.tensor(0.0), atol=1e-6)
    assert torch.isclose(total, l1, atol=1e-6)
