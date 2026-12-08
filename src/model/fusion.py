"""Lightweight temporal and cross-task feature fusion."""

from __future__ import annotations

from typing import Dict, Mapping, Optional

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .encoder import ConvBNAct


class TemporalFeatureFusion(nn.Module):
    """Confidence-gated fusion of current P3/P4 with aligned memory features."""

    def __init__(self, channels: int, max_displacement: float = 2.0) -> None:
        super().__init__()
        self.max_displacement = max(max_displacement, 1.0)
        self.gates = nn.ModuleDict(
            {
                level: nn.Conv2d(2 * channels + 3, channels, kernel_size=1)
                for level in ("p3", "p4")
            }
        )
        self.motion_projections = nn.ModuleDict(
            {
                level: ConvBNAct(3, channels, kernel_size=1)
                for level in ("p3", "p4")
            }
        )

    def forward(
        self,
        pyramid: Mapping[str, Tensor],
        aligned_memory: Mapping[str, Tensor],
        backward_flow_cells: Tensor,
        visibility: Tensor,
    ) -> Dict[str, Tensor]:
        fused = dict(pyramid)
        p3_height, p3_width = pyramid["p3"].shape[-2:]

        for level in ("p3", "p4"):
            if level not in aligned_memory:
                continue
            current = pyramid[level]
            previous = aligned_memory[level]
            size = current.shape[-2:]

            flow = F.interpolate(
                backward_flow_cells,
                size=size,
                mode="bilinear",
                align_corners=False,
            )
            # Convert P3-cell displacement to the current feature-grid units.
            scale = flow.new_tensor(
                [size[1] / float(p3_width), size[0] / float(p3_height)]
            ).view(1, 2, 1, 1)
            flow = flow * scale
            flow = flow / self.max_displacement
            visible = F.interpolate(
                visibility, size=size, mode="bilinear", align_corners=False
            )

            motion_cue = torch.cat((flow, visible), dim=1)
            gate = torch.sigmoid(
                self.gates[level](
                    torch.cat((current, previous, motion_cue), dim=1)
                )
            )
            fused[level] = (
                current
                + gate * previous
                + self.motion_projections[level](motion_cue)
            )
        return fused


class CrossTaskFeatureFusion(nn.Module):
    """Selective semantic-depth feature exchange at P3/P4."""

    def __init__(
        self,
        channels: int,
        levels: tuple[str, ...] = ("p2", "p3", "p4", "p5"),
        exchange_levels: tuple[str, ...] = ("p3", "p4"),
    ) -> None:
        super().__init__()
        self.levels = levels
        self.exchange_levels = set(exchange_levels)
        self.semantic_adapters = nn.ModuleDict(
            {level: ConvBNAct(channels, channels, kernel_size=1) for level in levels}
        )
        self.depth_adapters = nn.ModuleDict(
            {level: ConvBNAct(channels, channels, kernel_size=1) for level in levels}
        )
        self.semantic_gates = nn.ModuleDict(
            {
                level: nn.Conv2d(2 * channels, channels, kernel_size=1)
                for level in exchange_levels
            }
        )
        self.depth_gates = nn.ModuleDict(
            {
                level: nn.Conv2d(2 * channels, channels, kernel_size=1)
                for level in exchange_levels
            }
        )

    def forward(self, pyramid: Mapping[str, Tensor]) -> Dict[str, Dict[str, Tensor]]:
        semantic: Dict[str, Tensor] = {}
        depth: Dict[str, Tensor] = {}

        for level in self.levels:
            if level not in pyramid:
                continue
            semantic_base = self.semantic_adapters[level](pyramid[level])
            depth_base = self.depth_adapters[level](pyramid[level])

            if level in self.exchange_levels:
                joined = torch.cat((semantic_base, depth_base), dim=1)
                semantic_gate = torch.sigmoid(self.semantic_gates[level](joined))
                depth_gate = torch.sigmoid(self.depth_gates[level](joined))
                semantic[level] = semantic_base + semantic_gate * depth_base
                depth[level] = depth_base + depth_gate * semantic_base
            else:
                semantic[level] = semantic_base
                depth[level] = depth_base

        return {"semseg": semantic, "depth": depth}
