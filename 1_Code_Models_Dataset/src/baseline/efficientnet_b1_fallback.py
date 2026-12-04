"""
Pure-PyTorch EfficientNet-B1 feature extractor with the *same module tree and
state_dict keys* as ``torchvision.models.efficientnet_b1().features``.

Used only when torchvision is not installed (e.g. a CPU laptop that has torch but
not torchvision). It cannot download ImageNet weights, so it is meant for loading
trained WFDENet / WFDENet-Plus checkpoints (inference, evaluation, live demo).
Training from scratch should still use torchvision's ImageNet-pretrained weights.

Architecture follows torchvision/models/efficientnet.py (B1: width 1.0, depth 1.1,
BatchNorm eps=1e-5, SiLU, squeeze-excitation with squeeze = in_channels // 4).
Loading a checkpoint with ``strict=True`` verifies the structure key-by-key.
"""

import math
from typing import List

import torch
import torch.nn as nn


class Conv2dNormActivation(nn.Sequential):
    """Conv -> BN -> (SiLU). Indexed 0/1/2 exactly like torchvision.ops.Conv2dNormActivation."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, stride: int = 1,
                 groups: int = 1, activation: bool = True):
        layers = [
            nn.Conv2d(in_ch, out_ch, kernel_size, stride, padding=(kernel_size - 1) // 2,
                      groups=groups, bias=False),
            nn.BatchNorm2d(out_ch),
        ]
        if activation:
            layers.append(nn.SiLU(inplace=True))
        super().__init__(*layers)


class SqueezeExcitation(nn.Module):
    def __init__(self, in_ch: int, squeeze_ch: int):
        super().__init__()
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(in_ch, squeeze_ch, 1)
        self.fc2 = nn.Conv2d(squeeze_ch, in_ch, 1)
        self.activation = nn.SiLU(inplace=True)
        self.scale_activation = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = self.scale_activation(self.fc2(self.activation(self.fc1(self.avgpool(x)))))
        return s * x


class MBConv(nn.Module):
    def __init__(self, expand_ratio: int, kernel: int, stride: int, in_ch: int, out_ch: int):
        super().__init__()
        self.use_res_connect = stride == 1 and in_ch == out_ch
        expanded = in_ch * expand_ratio  # all B1 values are already multiples of 8
        layers: List[nn.Module] = []
        if expanded != in_ch:
            layers.append(Conv2dNormActivation(in_ch, expanded, kernel_size=1))
        layers.append(Conv2dNormActivation(expanded, expanded, kernel_size=kernel, stride=stride, groups=expanded))
        layers.append(SqueezeExcitation(expanded, max(1, in_ch // 4)))
        layers.append(Conv2dNormActivation(expanded, out_ch, kernel_size=1, activation=False))
        self.block = nn.Sequential(*layers)
        # torchvision's StochasticDepth is the identity at inference time and has no parameters.

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.block(x)
        if self.use_res_connect:
            out = out + x
        return out


# (expand_ratio, kernel, stride, in_ch, out_ch, num_layers) for EfficientNet-B0;
# B1 multiplies num_layers by depth_mult=1.1 (ceil), width_mult=1.0.
_B0_SETTING = [
    (1, 3, 1, 32, 16, 1),
    (6, 3, 2, 16, 24, 2),
    (6, 5, 2, 24, 40, 2),
    (6, 3, 2, 40, 80, 3),
    (6, 5, 1, 80, 112, 3),
    (6, 5, 2, 112, 192, 4),
    (6, 3, 1, 192, 320, 1),
]


def efficientnet_b1_features(depth_mult: float = 1.1) -> nn.Sequential:
    layers: List[nn.Module] = [Conv2dNormActivation(3, 32, kernel_size=3, stride=2)]
    for expand, kernel, stride, in_ch, out_ch, n in _B0_SETTING:
        stage = []
        for i in range(int(math.ceil(n * depth_mult))):
            stage.append(MBConv(expand, kernel, stride if i == 0 else 1, in_ch if i == 0 else out_ch, out_ch))
        layers.append(nn.Sequential(*stage))
    layers.append(Conv2dNormActivation(320, 1280, kernel_size=1))
    return nn.Sequential(*layers)
