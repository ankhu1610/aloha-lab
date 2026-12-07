"""Unit tests for positional embeddings and ACTPolicy (Step 4)."""

import torch

from act.model.act_policy import ACTPolicy
from act.model.backbone import FrozenBatchNorm2d
from act.model.position import PositionEmbeddingSine2D, sinusoidal_1d_embeddings


def test_positional_embeddings_shapes_and_values() -> None:
    pe1 = sinusoidal_1d_embeddings(102, 512)
    assert pe1.shape == (1, 102, 512)
    assert torch.isfinite(pe1).all()

    pos2d = PositionEmbeddingSine2D(hidden_dim=512)
    feat = torch.zeros(2, 512, 15, 20)
    pe2 = pos2d(feat)
    assert pe2.shape == (2, 512, 15, 20)
    assert torch.isfinite(pe2).all()
    assert not torch.allclose(pe2[:, :, 0, 0], pe2[:, :, 14, 19])


def test_act_policy_shapes_determinism_and_gradients() -> None:
    policy = ACTPolicy(pretrained_backbone=False)
    total_params = sum(p.numel() for p in policy.parameters())
    trainable_params = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    print(f"ACTPolicy params: total={total_params:,}, trainable={trainable_params:,}")
    assert total_params > 40_000_000

    bsz, k = 2, 100
    image = torch.randint(0, 256, (bsz, 3, 480, 640), dtype=torch.uint8)
    qpos = torch.randn(bsz, 14)
    actions = torch.randn(bsz, k, 14)
    is_pad = torch.zeros(bsz, k, dtype=torch.bool)
    is_pad[:, -5:] = True

    # Snapshot frozen BN buffers before forward in train mode
    bn_buffers_before = {
        name: (m.running_mean.clone(), m.running_var.clone())
        for name, m in policy.named_modules()
        if isinstance(m, FrozenBatchNorm2d)
    }
    assert len(bn_buffers_before) > 0

    policy.train()
    a_hat, mu, logvar = policy(image, qpos, actions, is_pad)
    assert a_hat.shape == (bsz, k, 14)
    assert mu is not None and mu.shape == (bsz, 32)
    assert logvar is not None and logvar.shape == (bsz, 32)

    # Verify frozen BatchNorm stats did not update
    for name, m in policy.named_modules():
        if isinstance(m, FrozenBatchNorm2d):
            rm_before, rv_before = bn_buffers_before[name]
            assert torch.equal(m.running_mean, rm_before)
            assert torch.equal(m.running_var, rv_before)

    # Verify gradients reach every trainable parameter
    loss = a_hat.abs().mean() + 0.1 * (mu.pow(2).mean() + logvar.pow(2).mean())
    loss.backward()
    missing_grad = [
        name for name, p in policy.named_parameters() if p.requires_grad and p.grad is None
    ]
    assert missing_grad == [], f"Parameters without gradients: {missing_grad}"

    # Verify predict_chunk is deterministic in eval mode
    policy.eval()
    chunk1 = policy.predict_chunk(image, qpos)
    chunk2 = policy.predict_chunk(image, qpos)
    assert chunk1.shape == (bsz, k, 14)
    assert torch.equal(chunk1, chunk2)

    # Verify forward without actions returns mu=None, logvar=None
    a_inf, mu_inf, logvar_inf = policy(image, qpos)
    assert a_inf.shape == (bsz, k, 14)
    assert mu_inf is None and logvar_inf is None

    # Verify use_cvae=False
    policy_no_cvae = ACTPolicy(use_cvae=False, pretrained_backbone=False)
    a_nc, mu_nc, logvar_nc = policy_no_cvae(image, qpos, actions, is_pad)
    assert a_nc.shape == (bsz, k, 14)
    assert mu_nc is None and logvar_nc is None
