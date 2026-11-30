"""Faithful PyTorch port of the official TensorFlow GaoFen-7 HMSM-Net.

The tensor layout is NCHW/NCDHW internally.  The official repository uses
NHWC/NDHWC, but all operations and published parameter values are preserved.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Dict, List, Tuple

import torch
from torch import Tensor, nn
import torch.nn.functional as F


BN_EPS = 1.0e-3
BN_MOMENTUM = 0.01  # Keras momentum=0.99 means a 0.01 update in PyTorch terms.


class ConvBN2d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel: int,
                 stride: int = 1, dilation: int = 1, activation: bool = True):
        super().__init__()
        self.kernel = kernel
        self.stride = stride
        self.dilation = dilation
        padding = dilation * (kernel // 2) if stride == 1 else 0
        self.conv = nn.Conv2d(in_channels, out_channels, kernel, stride=stride,
                              padding=padding, dilation=dilation, bias=False)
        self.bn = nn.BatchNorm2d(out_channels, eps=BN_EPS, momentum=BN_MOMENTUM)
        self.activation = nn.ReLU(inplace=False) if activation else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        if self.stride > 1:
            x = tensorflow_same_pad(x, self.kernel, self.stride, self.dilation, dimensions=2)
        return self.activation(self.bn(self.conv(x)))


def tensorflow_same_pad(x: Tensor, kernel: int, stride: int, dilation: int,
                        dimensions: int) -> Tensor:
    """Apply TensorFlow SAME padding, including its asymmetric stride>1 case."""
    effective_kernel = (kernel - 1) * dilation + 1
    pads = []
    for size in reversed(x.shape[-dimensions:]):
        output = (size + stride - 1) // stride
        total = max((output - 1) * stride + effective_kernel - size, 0)
        before = total // 2
        pads.extend((before, total - before))
    return F.pad(x, tuple(pads))


class BasicBlock(nn.Module):
    def __init__(self, channels: int, dilation: int):
        super().__init__()
        self.conv1 = ConvBN2d(channels, channels, 3, dilation=dilation, activation=True)
        self.conv2 = ConvBN2d(channels, channels, 3, dilation=dilation, activation=False)
        self.relu = nn.ReLU(inplace=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.relu(self.conv2(self.conv1(x)) + x)


class PoolBranch(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, pool_size: int):
        super().__init__()
        self.pool = nn.AvgPool2d(pool_size, stride=pool_size)
        self.conv = nn.Conv2d(in_channels, out_channels, 1, bias=True)

    def forward(self, x: Tensor) -> Tensor:
        return self.conv(self.pool(x))


class FeatureExtraction(nn.Module):
    def __init__(self, in_channels: int = 1, filters: int = 16):
        super().__init__()
        self.conv0_1 = ConvBN2d(in_channels, filters, 5, stride=2)
        self.conv0_2 = ConvBN2d(filters, 2 * filters, 5, stride=2)
        dilations = [1] * 4 + [2] * 2 + [4] * 2 + [1] * 2
        self.blocks = nn.ModuleList([BasicBlock(2 * filters, d) for d in dilations])
        self.branches = nn.ModuleList([
            PoolBranch(2 * filters, filters, 1),
            PoolBranch(2 * filters, filters, 2),
            PoolBranch(2 * filters, filters, 4),
        ])

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        x = self.conv0_2(self.conv0_1(x))
        for block in self.blocks:
            x = block(x)
        return tuple(branch(x) for branch in self.branches)


def cost_concatenation(left: Tensor, right: Tensor, min_disp: int,
                       max_disp: int) -> Tensor:
    """Build the official concatenation volume as N,C,D,H,W."""
    if left.shape != right.shape:
        raise ValueError(f"Feature shapes differ: {left.shape} versus {right.shape}")
    width = left.shape[-1]
    if width <= max(abs(min_disp), abs(max_disp - 1)):
        raise ValueError(
            f"Feature width {width} is too small for [{min_disp}, {max_disp}); "
            "use inputs at least 128 pixels wide for the published disparity range"
        )
    slices: List[Tensor] = []
    for disparity in range(min_disp, max_disp):
        if disparity < 0:
            paired = torch.cat((left[..., :disparity], right[..., -disparity:]), dim=1)
            paired = F.pad(paired, (0, -disparity, 0, 0))
        elif disparity > 0:
            paired = torch.cat((left[..., disparity:], right[..., :-disparity]), dim=1)
            paired = F.pad(paired, (disparity, 0, 0, 0))
        else:
            paired = torch.cat((left, right), dim=1)
        slices.append(paired)
    return torch.stack(slices, dim=2)


class ConvBN3d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel: int,
                 stride: int = 1, transpose: bool = False):
        super().__init__()
        self.kernel = kernel
        self.stride = stride
        self.transpose = transpose
        if transpose:
            self.conv = nn.ConvTranspose3d(in_channels, out_channels, kernel,
                                           stride=stride, padding=1, bias=False)
        else:
            self.conv = nn.Conv3d(in_channels, out_channels, kernel, stride=stride,
                                  padding=kernel // 2 if stride == 1 else 0, bias=False)
        self.bn = nn.BatchNorm3d(out_channels, eps=BN_EPS, momentum=BN_MOMENTUM)
        self.activation = nn.LeakyReLU(negative_slope=0.2, inplace=False)

    def forward(self, x: Tensor) -> Tensor:
        if self.stride > 1 and not self.transpose:
            x = tensorflow_same_pad(x, self.kernel, self.stride, 1, dimensions=3)
        return self.activation(self.bn(self.conv(x)))


class Hourglass(nn.Module):
    def __init__(self, in_channels: int = 32, filters: int = 16):
        super().__init__()
        self.layers = nn.ModuleList([
            ConvBN3d(in_channels, filters, 3),
            ConvBN3d(filters, filters, 3),
            ConvBN3d(filters, 2 * filters, 3, stride=2),
            ConvBN3d(2 * filters, 2 * filters, 3),
            ConvBN3d(2 * filters, 2 * filters, 3, stride=2),
            ConvBN3d(2 * filters, 2 * filters, 3),
            ConvBN3d(2 * filters, 2 * filters, 4, stride=2, transpose=True),
            ConvBN3d(2 * filters, filters, 4, stride=2, transpose=True),
        ])

    def forward(self, x: Tensor) -> Tensor:
        x1 = self.layers[1](self.layers[0](x))
        x2 = self.layers[3](self.layers[2](x1))
        x3 = self.layers[5](self.layers[4](x2))
        x4 = self.layers[6](x3) + x2
        return self.layers[7](x4) + x1


class FeatureFusion(nn.Module):
    def __init__(self, channels: int = 16):
        super().__init__()
        self.fc1 = nn.Linear(channels, channels, bias=True)
        self.fc2 = nn.Linear(channels, channels, bias=True)

    def forward(self, lower: Tensor, higher: Tensor) -> Tensor:
        lower = F.interpolate(lower, scale_factor=2.0, mode="nearest")
        if lower.shape != higher.shape:
            raise ValueError(f"Fusion shapes differ: {lower.shape} versus {higher.shape}")
        gate = torch.sigmoid(self.fc2(F.relu(self.fc1((lower + higher).mean((2, 3, 4))))))
        gate = gate[:, :, None, None, None]
        return lower * gate + higher * (1.0 - gate)


class Estimation(nn.Module):
    def __init__(self, min_disp: int, max_disp: int, channels: int = 16):
        super().__init__()
        self.min_disp = int(min_disp)
        self.max_disp = int(max_disp)
        self.conv = nn.Conv3d(channels, 1, 3, padding=1, bias=True)
        self.register_buffer(
            "candidates",
            torch.arange(self.min_disp, self.max_disp, dtype=torch.float32),
            persistent=False,
        )

    def forward(self, x: Tensor) -> Tensor:
        costs = self.conv(x).squeeze(1)
        if costs.shape[1] != self.candidates.numel():
            raise ValueError(f"Expected {self.candidates.numel()} disparity planes, got {costs.shape[1]}")
        probabilities = torch.softmax(-costs, dim=1)
        return (probabilities * self.candidates[None, :, None, None]).sum(1, keepdim=True)


class Refinement(nn.Module):
    def __init__(self, image_channels: int = 1, filters: int = 32):
        super().__init__()
        dilations = [1, 1, 2, 3, 1]
        inputs = 1 + 3 * image_channels
        layers = []
        for index, dilation in enumerate(dilations):
            layers.append(ConvBN2d(inputs if index == 0 else filters, filters, 3,
                                   dilation=dilation, activation=False))
            # Keras LeakyReLU() defaults to alpha=0.3 in TensorFlow 2.5.
            layers[-1].activation = nn.LeakyReLU(negative_slope=0.3, inplace=False)
        self.layers = nn.ModuleList(layers)
        self.final = nn.Conv2d(filters, 1, 3, padding=1, bias=True)

    def forward(self, disparity: Tensor, left: Tensor, gx: Tensor, gy: Tensor) -> Tensor:
        scale = left.shape[-2] / disparity.shape[-2]
        disparity = F.interpolate(disparity, size=left.shape[-2:], mode="bilinear", align_corners=False)
        disparity = disparity * scale
        x = torch.cat((disparity, left, gx, gy), dim=1)
        for layer in self.layers:
            x = layer(x)
        return disparity + self.final(x)


class HMSMNet(nn.Module):
    """GaoFen-7 HMSM-Net with the official fixed disparity range by default."""

    def __init__(self, image_channels: int = 1, min_disp: int = -112,
                 max_disp: int = 16, filters: int = 16):
        super().__init__()
        if min_disp % 16 or max_disp % 16:
            raise ValueError("min_disp and max_disp must both be divisible by 16")
        if max_disp <= min_disp:
            raise ValueError("max_disp must be greater than min_disp")
        if (max_disp - min_disp) % 64:
            raise ValueError("Disparity span must be divisible by 64 for the 3D hourglass")
        self.image_channels = image_channels
        self.min_disp = int(min_disp)
        self.max_disp = int(max_disp)
        self.feature = FeatureExtraction(image_channels, filters)
        # Raw concatenation volumes contain 2*filters channels.  A fusion is a
        # weighted sum of aggregated volumes and therefore has filters channels.
        self.hourglasses = nn.ModuleList(
            [Hourglass(2 * filters, filters) for _ in range(3)]
            + [Hourglass(filters, filters) for _ in range(2)]
        )
        self.fusions = nn.ModuleList([FeatureFusion(filters), FeatureFusion(filters)])
        self.estimators = nn.ModuleList([
            Estimation(min_disp // 16, max_disp // 16, filters),
            Estimation(min_disp // 8, max_disp // 8, filters),
            Estimation(min_disp // 4, max_disp // 4, filters),
        ])
        self.refinement = Refinement(image_channels, filters=2 * filters)

    def forward(self, left: Tensor, right: Tensor, gx: Tensor, gy: Tensor,
                return_intermediates: bool = False):
        if left.ndim != 4 or left.shape != right.shape or left.shape != gx.shape or left.shape != gy.shape:
            raise ValueError("left, right, gx and gy must be equal-shape NCHW tensors")
        if left.shape[-2] % 64 or left.shape[-1] % 64:
            raise ValueError(f"Input height and width must be divisible by 64, got {left.shape[-2:]}")

        left_features = self.feature(left)
        right_features = self.feature(right)
        ranges = [
            (self.min_disp // 4, self.max_disp // 4),
            (self.min_disp // 8, self.max_disp // 8),
            (self.min_disp // 16, self.max_disp // 16),
        ]
        costs = [
            cost_concatenation(l, r, *disp_range)
            for l, r, disp_range in zip(left_features, right_features, ranges)
        ]
        aggregated = [self.hourglasses[i](costs[i]) for i in range(3)]
        disparity2 = self.estimators[0](aggregated[2])
        fusion1 = self.fusions[0](aggregated[2], aggregated[1])
        aggregated1 = self.hourglasses[3](fusion1)
        disparity1 = self.estimators[1](aggregated1)
        fusion0 = self.fusions[1](aggregated1, aggregated[0])
        aggregated0 = self.hourglasses[4](fusion0)
        disparity0 = self.estimators[2](aggregated0)
        final = self.refinement(disparity0, left, gx, gy)
        outputs = (disparity2, disparity1, disparity0, final)
        if not return_intermediates:
            return outputs
        debug: Dict[str, Tensor] = OrderedDict()
        for side, features in (("left", left_features), ("right", right_features)):
            for level, value in enumerate(features):
                debug[f"{side}_feature{level}"] = value
        for level, value in enumerate(costs):
            debug[f"cost{level}"] = value
        for level, value in enumerate(aggregated):
            debug[f"aggregated{level}"] = value
        debug.update({
            "fusion1": fusion1,
            "aggregated_fusion1": aggregated1,
            "fusion0": fusion0,
            "aggregated_fusion0": aggregated0,
            "disparity2": disparity2,
            "disparity1": disparity1,
            "disparity0": disparity0,
            "final": final,
        })
        return outputs, debug

    def l2_regularization(self) -> Tensor:
        total = next(self.parameters()).new_zeros(())
        for module in self.modules():
            if isinstance(module, (nn.Conv2d, nn.Conv3d, nn.ConvTranspose3d, nn.Linear)):
                total = total + module.weight.square().sum()
        return total * 1.0e-5
