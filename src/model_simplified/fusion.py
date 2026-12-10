"""P3-only temporal feature fusion for the simplified SCOPE model."""

from __future__ import annotations

from typing import Dict, Mapping

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..model.encoder import ConvBNAct


class TemporalFeatureFusion(nn.Module):
    """Confidence-gated fusion of current P3 and aligned previous P3 features."""

    def __init__(self, channels: int, max_displacement: float = 2.0) -> None:
        super().__init__()
        if channels <= 0:
            raise ValueError("channels must be positive.")
        if max_displacement <= 0:
            raise ValueError("max_displacement must be positive.")

        self.max_displacement = float(max_displacement)
        self.gate = nn.Conv2d(2 * channels + 3, channels, kernel_size=1)
        self.motion_projection = ConvBNAct(3, channels, kernel_size=1)

    def forward(
        self,
        pyramid: Mapping[str, Tensor],
        aligned_memory: Mapping[str, Tensor],
        backward_flow_cells: Tensor,
        visibility: Tensor,
    ) -> Dict[str, Tensor]:
        """Fuse P3 when an aligned previous feature is available.

        Flow is expressed in P3 cells. P4 and other pyramid levels are passed
        through unchanged and do not have a temporal feature-fusion path.
        """

        if "p3" not in pyramid:
            raise ValueError("The feature pyramid must contain 'p3'.")

        fused = dict(pyramid)
        if "p3" not in aligned_memory:
            return fused

        current = pyramid["p3"]
        previous = aligned_memory["p3"]
        if current.shape != previous.shape:
            raise ValueError(
                "Current and aligned previous P3 features must have matching "
                f"shapes, got {tuple(current.shape)} and {tuple(previous.shape)}."
            )

        flow = F.interpolate(
            backward_flow_cells,
            size=current.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        flow = flow / self.max_displacement
        visible = F.interpolate(
            visibility,
            size=current.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )

        motion_cue = torch.cat((flow, visible), dim=1)
        gate = torch.sigmoid(
            self.gate(torch.cat((current, previous, motion_cue), dim=1))
        )
        fused["p3"] = (
            current
            + gate * previous
            + self.motion_projection(motion_cue)
        )
        return fused
