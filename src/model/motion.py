"""Motion estimation from shared CNN features (no standalone RAFT encoder)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .encoder import ConvBNAct


@dataclass
class MotionPrediction:
    """Motion tensors for one adjacent-frame pair.

    ``backward_flow_cells`` is a sampling displacement: at each current P3
    location, it points to the location to sample from the previous P3 feature.
    Its units are P3 feature cells. ``backward_flow_pixels`` has the same
    spatial resolution but is expressed in input-image pixels.
    """

    backward_flow_cells: Tensor
    backward_flow_pixels: Tensor
    visibility_logits: Tensor
    visibility: Tensor
    correlation: Tensor


def local_correlation(
    current: Tensor, previous: Tensor, radius: int
) -> Tensor:
    """Compute a compact local cost volume around each P3 location.

    Returns ``[B, (2r+1)^2, H, W]``. This reuses the shared encoder features;
    it does not run a second image encoder.
    """

    if current.shape != previous.shape:
        raise ValueError(
            "Current and previous feature tensors must have the same shape: "
            f"{tuple(current.shape)} != {tuple(previous.shape)}"
        )
    if radius < 0:
        raise ValueError("radius cannot be negative.")

    batch, channels, height, width = current.shape
    current_norm = F.normalize(current, p=2, dim=1, eps=1e-6)
    previous_norm = F.normalize(previous, p=2, dim=1, eps=1e-6)
    kernel = 2 * radius + 1
    patches = F.unfold(previous_norm, kernel_size=kernel, padding=radius)
    patches = patches.reshape(batch, channels, kernel * kernel, height * width)
    current_flat = current_norm.reshape(batch, channels, 1, height * width)
    correlation = (current_flat * patches).sum(dim=1)
    return correlation.reshape(batch, kernel * kernel, height, width)


class SharedFeatureMotionHead(nn.Module):
    """Predict low-resolution backward flow and visibility from P3 features."""

    def __init__(
        self,
        channels: int,
        radius: int = 2,
        hidden_channels: int = 96,
        feature_stride: int = 8,
    ) -> None:
        super().__init__()
        if channels <= 0 or hidden_channels <= 0:
            raise ValueError("channels and hidden_channels must be positive.")
        if feature_stride <= 0:
            raise ValueError("feature_stride must be positive.")

        self.radius = radius
        self.feature_stride = feature_stride
        correlation_channels = (2 * radius + 1) ** 2
        self.refine = nn.Sequential(
            ConvBNAct(2 * channels + correlation_channels, hidden_channels, 3),
            ConvBNAct(hidden_channels, hidden_channels, 3, groups=hidden_channels),
            ConvBNAct(hidden_channels, hidden_channels, 1),
            nn.Conv2d(hidden_channels, 3, kernel_size=3, padding=1),
        )

    def forward(
        self, current: Tensor, previous: Optional[Tensor]
    ) -> MotionPrediction:
        batch, _, height, width = current.shape
        if previous is None:
            correlation = current.new_zeros(
                batch, (2 * self.radius + 1) ** 2, height, width
            )
            flow = current.new_zeros(batch, 2, height, width)
            visibility_logits = current.new_full((batch, 1, height, width), -8.0)
        else:
            correlation = local_correlation(current, previous, self.radius)
            raw = self.refine(
                torch.cat((current, current - previous, correlation), dim=1)
            )
            flow = torch.tanh(raw[:, :2]) * float(max(self.radius, 1))
            visibility_logits = raw[:, 2:3]

        return MotionPrediction(
            backward_flow_cells=flow,
            backward_flow_pixels=flow * float(self.feature_stride),
            visibility_logits=visibility_logits,
            visibility=torch.sigmoid(visibility_logits),
            correlation=correlation,
        )
