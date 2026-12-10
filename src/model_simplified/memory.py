"""Compact temporal state and token memory for the simplified model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..model.memory import warp_with_backward_flow


@dataclass
class TemporalState:
    """Per-stream state; P4 is pooled into tokens rather than retained."""

    previous_p3: Optional[Tensor] = None
    visual_tokens: Optional[Tensor] = None
    displacement_tokens: Optional[Tensor] = None
    quality_tokens: Optional[Tensor] = None
    frames_seen: int = 0

    def detach(self) -> "TemporalState":
        """Detach state at a truncated-BPTT boundary or before deployment."""

        def detach_if_tensor(value: Optional[Tensor]) -> Optional[Tensor]:
            return value.detach() if value is not None else None

        return TemporalState(
            previous_p3=detach_if_tensor(self.previous_p3),
            visual_tokens=detach_if_tensor(self.visual_tokens),
            displacement_tokens=detach_if_tensor(self.displacement_tokens),
            quality_tokens=detach_if_tensor(self.quality_tokens),
            frames_seen=self.frames_seen,
        )


class TemporalMemoryBank(nn.Module):
    """Bounded visual-token memory with confidence-weighted attention.

    P4 is used to form compact visual tokens, but the full previous P4 map is
    not stored in ``TemporalState``.
    """

    def __init__(
        self,
        channels: int,
        token_grid: Tuple[int, int] = (2, 2),
        max_tokens: int = 64,
        num_heads: int = 4,
        p3_stride: int = 8,
    ) -> None:
        super().__init__()
        if channels <= 0:
            raise ValueError("channels must be positive.")
        if num_heads <= 0 or channels % num_heads != 0:
            raise ValueError("channels must be divisible by positive num_heads.")
        if max_tokens <= 0 or min(token_grid) <= 0:
            raise ValueError("max_tokens and token_grid values must be positive.")
        if p3_stride <= 0:
            raise ValueError("p3_stride must be positive.")

        self.channels = channels
        self.token_grid = token_grid
        self.max_tokens = max_tokens
        self.p3_stride = p3_stride
        self.displacement_projection = nn.Linear(2, channels, bias=False)
        self.attention = nn.MultiheadAttention(
            channels, num_heads=num_heads, batch_first=True
        )
        self.output_norm = nn.LayerNorm(channels)

    def read(self, current_p4: Tensor, state: Optional[TemporalState]) -> Tensor:
        """Read prior visual tokens into the current P4 feature grid."""

        if state is None or state.visual_tokens is None:
            return torch.zeros_like(current_p4)

        batch, channels, height, width = current_p4.shape
        if channels != self.channels:
            raise ValueError(
                f"Memory expected {self.channels} channels, received {channels}."
            )
        if state.visual_tokens.shape[0] != batch:
            raise ValueError("Memory tokens and current P4 batch sizes must match.")

        tokens = state.visual_tokens
        if state.displacement_tokens is not None:
            normalized_displacement = torch.tanh(
                state.displacement_tokens / float(self.p3_stride)
            )
            tokens = tokens + self.displacement_projection(normalized_displacement)
        if state.quality_tokens is not None:
            tokens = tokens * state.quality_tokens.clamp(0.0, 1.0)

        query = current_p4.flatten(2).transpose(1, 2)
        attended, _ = self.attention(
            query,
            tokens,
            tokens,
            need_weights=False,
        )
        attended = self.output_norm(attended)
        return attended.transpose(1, 2).reshape(batch, channels, height, width)

    def update(
        self,
        p3: Tensor,
        p4: Tensor,
        backward_flow_cells: Optional[Tensor],
        visibility: Optional[Tensor],
        previous_state: Optional[TemporalState],
    ) -> TemporalState:
        """Append compact P4 visual and P3 displacement tokens to the FIFO."""

        if p3.ndim != 4 or p4.ndim != 4:
            raise ValueError("p3 and p4 must both have shape [B,C,H,W].")
        if p3.shape[:2] != p4.shape[:2]:
            raise ValueError("p3 and p4 batch and channel dimensions must match.")
        if p4.shape[1] != self.channels:
            raise ValueError(
                f"Memory expected {self.channels} channels, received {p4.shape[1]}."
            )

        pooled_visual = F.adaptive_avg_pool2d(p4, self.token_grid)
        current_visual = pooled_visual.flatten(2).transpose(1, 2)
        token_count = current_visual.shape[1]

        if previous_state is None or previous_state.visual_tokens is None:
            old_visual = current_visual[:, :0]
            old_displacement = current_visual.new_zeros(
                current_visual.shape[0], 0, 2
            )
            old_quality = current_visual.new_zeros(
                current_visual.shape[0], 0, 1
            )
            current_quality = current_visual.new_ones(
                current_visual.shape[0], token_count, 1
            )
        else:
            old_visual = previous_state.visual_tokens
            old_displacement = previous_state.displacement_tokens
            old_quality = previous_state.quality_tokens
            if old_displacement is None:
                old_displacement = current_visual.new_zeros(
                    current_visual.shape[0], old_visual.shape[1], 2
                )
            if old_quality is None:
                old_quality = current_visual.new_ones(
                    current_visual.shape[0], old_visual.shape[1], 1
                )
            if visibility is None:
                current_quality = current_visual.new_ones(
                    current_visual.shape[0], token_count, 1
                )
            else:
                current_quality = F.adaptive_avg_pool2d(
                    visibility, self.token_grid
                ).flatten(2).transpose(1, 2)

        if backward_flow_cells is None:
            current_displacement = current_visual.new_zeros(
                current_visual.shape[0], token_count, 2
            )
        else:
            pooled_flow = F.adaptive_avg_pool2d(
                backward_flow_cells, self.token_grid
            )
            current_displacement = pooled_flow.flatten(2).transpose(1, 2)

        visual = torch.cat((old_visual, current_visual), dim=1)
        displacement = torch.cat((old_displacement, current_displacement), dim=1)
        quality = torch.cat((old_quality, current_quality), dim=1)
        visual = visual[:, -self.max_tokens :]
        displacement = displacement[:, -self.max_tokens :]
        quality = quality[:, -self.max_tokens :]

        return TemporalState(
            previous_p3=p3,
            visual_tokens=visual,
            displacement_tokens=displacement,
            quality_tokens=quality,
            frames_seen=1 if previous_state is None else previous_state.frames_seen + 1,
        )
