"""Trainable semantic, depth, and phase prediction heads."""

from __future__ import annotations

from typing import Dict, Mapping, Tuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .encoder import ConvBNAct
from ..phase_labels import NUM_PHASES

LOG_VARIANCE_LIMIT = 3.0


class PyramidDecoder(nn.Module):
    """Fuse available feature-pyramid levels and predict dense output maps."""

    def __init__(
        self,
        channels: int,
        output_channels: int,
        hidden_channels: int = 64,
        levels: Tuple[str, ...] = ("p2", "p3", "p4", "p5"),
    ) -> None:
        super().__init__()
        self.levels = levels
        self.projections = nn.ModuleDict(
            {level: ConvBNAct(channels, hidden_channels, kernel_size=1) for level in levels}
        )
        self.refine = nn.Sequential(
            ConvBNAct(hidden_channels, hidden_channels, kernel_size=3),
            ConvBNAct(hidden_channels, hidden_channels, kernel_size=3),
        )
        self.output = nn.Conv2d(hidden_channels, output_channels, kernel_size=1)

    def forward(
        self, features: Mapping[str, Tensor], output_size: Tuple[int, int]
    ) -> Tensor:
        available = [level for level in self.levels if level in features]
        if not available:
            raise ValueError("No compatible pyramid levels were provided.")
        target_size = features.get("p2", features[available[0]]).shape[-2:]

        projected = []
        for level in available:
            value = self.projections[level](features[level])
            if value.shape[-2:] != target_size:
                value = F.interpolate(
                    value, size=target_size, mode="bilinear", align_corners=False
                )
            projected.append(value)

        fused = torch.stack(projected, dim=0).mean(dim=0)
        dense = self.output(self.refine(fused))
        if dense.shape[-2:] != output_size:
            dense = F.interpolate(
                dense, size=output_size, mode="bilinear", align_corners=False
            )
        return dense


class SemanticSegmentationHead(nn.Module):
    """Semantic logits plus a per-pixel log-variance estimate."""

    def __init__(self, channels: int, num_classes: int) -> None:
        super().__init__()
        if num_classes <= 1:
            raise ValueError("num_classes must be greater than one.")
        self.num_classes = num_classes
        self.decoder = PyramidDecoder(channels, output_channels=num_classes + 1)

    def forward(
        self, features: Mapping[str, Tensor], output_size: Tuple[int, int]
    ) -> Dict[str, Tensor]:
        raw = self.decoder(features, output_size)
        raw_log_variance = raw[:, self.num_classes :]
        log_variance = LOG_VARIANCE_LIMIT * torch.tanh(
            raw_log_variance / LOG_VARIANCE_LIMIT
        )
        return {
            "logits": raw[:, : self.num_classes],
            "log_variance": log_variance,
        }


class DepthUncertaintyHead(nn.Module):
    """Positive depth prediction and per-pixel uncertainty."""

    def __init__(self, channels: int, minimum_depth: float = 1e-4) -> None:
        super().__init__()
        self.minimum_depth = minimum_depth
        self.decoder = PyramidDecoder(channels, output_channels=2)

    def forward(
        self, features: Mapping[str, Tensor], output_size: Tuple[int, int]
    ) -> Dict[str, Tensor]:
        raw = self.decoder(features, output_size)
        raw_log_variance = raw[:, 1:2]
        log_variance = LOG_VARIANCE_LIMIT * torch.tanh(
            raw_log_variance / LOG_VARIANCE_LIMIT
        )
        return {
            "depth": F.softplus(raw[:, :1]) + self.minimum_depth,
            "log_variance": log_variance,
        }


class PhaseRecognitionHead(nn.Module):
    """Low-cost clip-state classifier over pooled P5 and memory features."""

    def __init__(
        self, channels: int, num_phases: int = NUM_PHASES, hidden_channels: int = 128
    ) -> None:
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(2 * channels, hidden_channels),
            nn.LayerNorm(hidden_channels),
            nn.SiLU(inplace=True),
            nn.Dropout(p=0.1),
            nn.Linear(hidden_channels, num_phases),
        )

    def forward(self, p5: Tensor, memory_context: Tensor) -> Tensor:
        p5_vector = F.adaptive_avg_pool2d(p5, 1).flatten(1)
        memory_vector = F.adaptive_avg_pool2d(memory_context, 1).flatten(1)
        return self.classifier(torch.cat((p5_vector, memory_vector), dim=1))
