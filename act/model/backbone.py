"""ResNet18 visual backbone with frozen BatchNorm and 1x1 channel projection."""

from __future__ import annotations

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from act.model.position import PositionEmbeddingSine2D


class FrozenBatchNorm2d(nn.Module):
    """BatchNorm2d with fixed affine parameters and running statistics stored as buffers."""

    def __init__(self, num_features: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.register_buffer("weight", torch.ones(num_features))
        self.register_buffer("bias", torch.zeros(num_features))
        self.register_buffer("running_mean", torch.zeros(num_features))
        self.register_buffer("running_var", torch.ones(num_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight.reshape(1, -1, 1, 1)
        b = self.bias.reshape(1, -1, 1, 1)
        rm = self.running_mean.reshape(1, -1, 1, 1)
        rv = self.running_var.reshape(1, -1, 1, 1)
        scale = w * (rv + self.eps).rsqrt()
        bias = b - rm * scale
        return x * scale + bias


def _replace_batchnorm_with_frozen(module: nn.Module) -> nn.Module:
    for name, child in module.named_children():
        if isinstance(child, nn.BatchNorm2d):
            frozen = FrozenBatchNorm2d(child.num_features, eps=child.eps)
            with torch.no_grad():
                frozen.weight.copy_(child.weight)
                frozen.bias.copy_(child.bias)
                frozen.running_mean.copy_(child.running_mean)
                frozen.running_var.copy_(child.running_var)
            setattr(module, name, frozen)
        else:
            _replace_batchnorm_with_frozen(child)
    return module


class ResNet18Backbone(nn.Module):
    """ImageNet-normalized ResNet18 ``layer4`` extractor + 1x1 projection + 2D sine pos."""

    IMAGENET_MEAN = (0.485, 0.456, 0.406)
    IMAGENET_STD = (0.229, 0.224, 0.225)

    def __init__(self, hidden_dim: int = 512, pretrained: bool = True) -> None:
        super().__init__()
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        net = resnet18(weights=weights)
        _replace_batchnorm_with_frozen(net)

        # Keep only conv1..layer4 so avgpool/fc leave no unused parameters.
        self.stem_and_stages = nn.Sequential(
            net.conv1,
            net.bn1,
            net.relu,
            net.maxpool,
            net.layer1,
            net.layer2,
            net.layer3,
            net.layer4,
        )
        self.proj = nn.Conv2d(512, hidden_dim, kernel_size=1)
        self.pos_embed = PositionEmbeddingSine2D(hidden_dim)

        self.register_buffer(
            "img_mean",
            torch.tensor(self.IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1),
        )
        self.register_buffer(
            "img_std",
            torch.tensor(self.IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1),
        )

    def _preprocess(self, image: torch.Tensor) -> torch.Tensor:
        if image.dtype == torch.uint8:
            x = image.to(dtype=torch.float32) / 255.0
        else:
            x = image.to(dtype=torch.float32)
        return (x - self.img_mean) / self.img_std

    def forward(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract flattened visual tokens and 2D positional embeddings.

        Args:
            image: RGB image tensor ``(B, 3, H, W)`` (uint8 in ``[0, 255]`` or float in ``[0, 1]``).

        Returns:
            Tuple ``(tokens, pos)``, each of shape ``(B, H_feat * W_feat, hidden_dim)``.
        """
        x = self._preprocess(image)
        feat = self.stem_and_stages(x)
        proj = self.proj(feat)
        pos_2d = self.pos_embed(proj)

        tokens = proj.flatten(2).transpose(1, 2).contiguous()
        pos = pos_2d.flatten(2).transpose(1, 2).contiguous()
        return tokens, pos
