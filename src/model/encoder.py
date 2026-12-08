"""Shared multi-scale CNN encoder used by the trainable SCOPE perception model."""

from __future__ import annotations

from typing import Dict, Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class ConvBNAct(nn.Module):
    """Convolution, batch normalization, and SiLU activation."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        groups: int = 1,
        activation: bool = True,
    ) -> None:
        super().__init__()
        padding = kernel_size // 2
        layers = [
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size,
                stride=stride,
                padding=padding,
                groups=groups,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
        ]
        if activation:
            layers.append(nn.SiLU(inplace=True))
        self.block = nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        return self.block(x)


class CSPBottleneck(nn.Module):
    """Small CSP-style residual block."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        hidden = max(channels // 2, 8)
        self.reduce = ConvBNAct(channels, hidden, kernel_size=1)
        self.spatial = ConvBNAct(hidden, hidden, kernel_size=3, groups=hidden)
        self.expand = ConvBNAct(
            hidden, channels, kernel_size=1, activation=False
        )
        self.activation = nn.SiLU(inplace=True)

    def forward(self, x: Tensor) -> Tensor:
        return self.activation(x + self.expand(self.spatial(self.reduce(x))))


class CSPBlock(nn.Module):
    """Split-transform-concatenate block with a compact channel path."""

    def __init__(self, in_channels: int, out_channels: int, repeats: int = 1) -> None:
        super().__init__()
        hidden = max(out_channels // 2, 8)
        self.project = ConvBNAct(in_channels, 2 * hidden, kernel_size=1)
        self.blocks = nn.ModuleList(CSPBottleneck(hidden) for _ in range(repeats))
        self.merge = ConvBNAct(
            (2 + repeats) * hidden, out_channels, kernel_size=1
        )

    def forward(self, x: Tensor) -> Tensor:
        first, current = self.project(x).chunk(2, dim=1)
        features = [first, current]
        for block in self.blocks:
            current = block(current)
            features.append(current)
        return self.merge(torch.cat(features, dim=1))


class SharedMultiScaleCNNEncoder(nn.Module):
    """CSP-inspired CNN trunk with a lightweight top-down feature pyramid.

    Input:
        ``image``: ``[B, 3, H, W]``.

    Output:
        A dictionary containing ``p2`` through ``p5``. All pyramid levels have
        ``fpn_channels`` channels and strides 4, 8, 16, and 32 respectively.
        ``p2`` can be omitted for a smaller deployment model.

    This implementation is self-contained and does not import Ultralytics.
    It is a compact starting point; loading a pretrained YOLO checkpoint
    requires an explicit backbone adapter or a compatible checkpoint.
    """

    def __init__(
        self,
        in_channels: int = 3,
        stage_channels: Sequence[int] = (32, 64, 128, 192),
        fpn_channels: int = 96,
        csp_repeats: int = 1,
        include_p2: bool = True,
    ) -> None:
        super().__init__()
        if len(stage_channels) != 4:
            raise ValueError("stage_channels must contain four values for P2-P5.")
        if any(channel <= 0 for channel in stage_channels):
            raise ValueError("All stage channel counts must be positive.")
        if fpn_channels <= 0:
            raise ValueError("fpn_channels must be positive.")

        c2, c3, c4, c5 = stage_channels
        stem_channels = max(c2 // 2, 16)
        self.include_p2 = include_p2
        self.fpn_channels = fpn_channels

        self.stem = ConvBNAct(in_channels, stem_channels, kernel_size=3, stride=2)
        self.stage2 = self._make_stage(stem_channels, c2, csp_repeats)
        self.stage3 = self._make_stage(c2, c3, csp_repeats)
        self.stage4 = self._make_stage(c3, c4, csp_repeats)
        self.stage5 = self._make_stage(c4, c5, csp_repeats)

        stage_input_channels = {"p2": c2, "p3": c3, "p4": c4, "p5": c5}
        self.lateral = nn.ModuleDict(
            {
                name: ConvBNAct(channels, fpn_channels, kernel_size=1)
                for name, channels in stage_input_channels.items()
            }
        )
        self.smooth = nn.ModuleDict(
            {
                name: ConvBNAct(fpn_channels, fpn_channels, kernel_size=3)
                for name in stage_input_channels
            }
        )

    @staticmethod
    def _make_stage(
        in_channels: int, out_channels: int, repeats: int
    ) -> nn.Sequential:
        return nn.Sequential(
            ConvBNAct(in_channels, out_channels, kernel_size=3, stride=2),
            CSPBlock(out_channels, out_channels, repeats=repeats),
        )

    @staticmethod
    def _upsample_like(source: Tensor, reference: Tensor) -> Tensor:
        return F.interpolate(
            source, size=reference.shape[-2:], mode="bilinear", align_corners=False
        )

    def forward(self, image: Tensor) -> Dict[str, Tensor]:
        if image.ndim != 4:
            raise ValueError(f"Expected image [B,C,H,W], received {tuple(image.shape)}")

        x = self.stem(image)
        raw_p2 = self.stage2(x)
        raw_p3 = self.stage3(raw_p2)
        raw_p4 = self.stage4(raw_p3)
        raw_p5 = self.stage5(raw_p4)

        p5 = self.lateral["p5"](raw_p5)
        p4 = self.lateral["p4"](raw_p4) + self._upsample_like(p5, raw_p4)
        p3 = self.lateral["p3"](raw_p3) + self._upsample_like(p4, raw_p3)
        p2 = self.lateral["p2"](raw_p2) + self._upsample_like(p3, raw_p2)

        pyramid = {
            "p3": self.smooth["p3"](p3),
            "p4": self.smooth["p4"](p4),
            "p5": self.smooth["p5"](p5),
        }
        if self.include_p2:
            pyramid["p2"] = self.smooth["p2"](p2)
        return pyramid
