"""Composition of the simplified causal SCOPE perception model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..model.decoders import (
    DepthUncertaintyHead,
    PhaseRecognitionHead,
    SemanticSegmentationHead,
)
from ..model.encoder import SharedMultiScaleCNNEncoder
from ..model.motion import MotionPrediction, SharedFeatureMotionHead
from ..phase_labels import NUM_PHASES
from .fusion import TemporalFeatureFusion
from .memory import TemporalMemoryBank, TemporalState, warp_with_backward_flow


@dataclass(frozen=True)
class SCOPEModelConfig:
    num_classes: int
    num_phases: int = NUM_PHASES
    stage_channels: Tuple[int, int, int, int] = (32, 64, 128, 192)
    fpn_channels: int = 96
    csp_repeats: int = 1
    include_p2: bool = True
    correlation_radius: int = 2
    memory_token_grid: Tuple[int, int] = (2, 2)
    memory_max_tokens: int = 64
    memory_heads: int = 4


class SCOPEPerceptionModel(nn.Module):
    """Causal model with P3-only temporal fusion and separate task decoders.

    The encoder, motion head, token-memory context, and output contracts remain
    compatible with the original model. P4 is not flow-warped or temporally
    fused, and semantic/depth features do not exchange gated information.
    """

    def __init__(
        self,
        config: SCOPEModelConfig,
        encoder: Optional[nn.Module] = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.encoder = encoder or SharedMultiScaleCNNEncoder(
            stage_channels=config.stage_channels,
            fpn_channels=config.fpn_channels,
            csp_repeats=config.csp_repeats,
            include_p2=config.include_p2,
        )
        self.motion_head = SharedFeatureMotionHead(
            channels=config.fpn_channels,
            radius=config.correlation_radius,
            feature_stride=8,
        )
        self.memory_bank = TemporalMemoryBank(
            channels=config.fpn_channels,
            token_grid=config.memory_token_grid,
            max_tokens=config.memory_max_tokens,
            num_heads=config.memory_heads,
            p3_stride=8,
        )
        self.temporal_fusion = TemporalFeatureFusion(
            channels=config.fpn_channels,
            max_displacement=float(max(config.correlation_radius, 1)),
        )
        self.semantic_head = SemanticSegmentationHead(
            channels=config.fpn_channels,
            num_classes=config.num_classes,
        )
        self.depth_head = DepthUncertaintyHead(channels=config.fpn_channels)
        self.phase_head = PhaseRecognitionHead(
            channels=config.fpn_channels,
            num_phases=config.num_phases,
        )

    def forward(
        self,
        image: Tensor,
        state: Optional[TemporalState] = None,
        detach_state: bool = False,
    ) -> Tuple[Dict[str, Tensor], TemporalState]:
        if image.ndim != 4 or image.shape[1] != 3:
            raise ValueError("image must have shape [B, 3, H, W].")

        pyramid = self.encoder(image)
        for required in ("p3", "p4", "p5"):
            if required not in pyramid:
                raise ValueError(f"The encoder must return a '{required}' feature.")

        p3 = pyramid["p3"]
        p4 = pyramid["p4"]
        previous_p3 = state.previous_p3 if state is not None else None
        motion: MotionPrediction = self.motion_head(p3, previous_p3)

        memory_context = self.memory_bank.read(p4, state)
        aligned_memory: Dict[str, Tensor] = {}
        if previous_p3 is not None:
            aligned_memory["p3"] = warp_with_backward_flow(
                previous_p3, motion.backward_flow_cells
            )

        temporally_fused = self.temporal_fusion(
            pyramid,
            aligned_memory,
            motion.backward_flow_cells,
            motion.visibility,
        )
        output_size = image.shape[-2:]

        # Each task retains its own decoder; both consume the same fused pyramid.
        semantic = self.semantic_head(temporally_fused, output_size)
        depth = self.depth_head(temporally_fused, output_size)
        phase_logits = self.phase_head(temporally_fused["p5"], memory_context)

        flow_full = F.interpolate(
            motion.backward_flow_pixels,
            size=output_size,
            mode="bilinear",
            align_corners=False,
        )
        predictions = {
            "semseg_logits": semantic["logits"],
            "semseg_log_variance": semantic["log_variance"],
            "depth": depth["depth"],
            "depth_log_variance": depth["log_variance"],
            "flow_backward_cells": motion.backward_flow_cells,
            "flow_backward_pixels_lowres": motion.backward_flow_pixels,
            "flow_backward_pixels": flow_full,
            "flow_visibility_logits": motion.visibility_logits,
            "flow_visibility": motion.visibility,
            "phase_logits": phase_logits,
        }

        next_state = self.memory_bank.update(
            p3=p3,
            p4=p4,
            backward_flow_cells=motion.backward_flow_cells,
            visibility=motion.visibility,
            previous_state=state,
        )
        if detach_state:
            next_state = next_state.detach()
        return predictions, next_state

    def forward_clip(
        self,
        frames: Tensor,
        state: Optional[TemporalState] = None,
        detach_every: int = 0,
    ) -> Tuple[Dict[str, Tensor], TemporalState]:
        """Run a causal clip ``[B,T,3,H,W]`` with optional truncated BPTT."""

        if frames.ndim != 5 or frames.shape[2] != 3:
            raise ValueError("frames must have shape [B, T, 3, H, W].")
        if frames.shape[1] == 0:
            raise ValueError("frames must contain at least one time step.")
        if detach_every < 0:
            raise ValueError("detach_every cannot be negative.")

        clip_predictions = []
        for frame_index in range(frames.shape[1]):
            prediction, state = self(
                frames[:, frame_index],
                state=state,
                detach_state=False,
            )
            clip_predictions.append(prediction)
            if detach_every and (frame_index + 1) % detach_every == 0:
                state = state.detach()

        stacked = {
            key: torch.stack([prediction[key] for prediction in clip_predictions], dim=1)
            for key in clip_predictions[0]
        }
        if state is None:
            raise RuntimeError("Clip inference did not produce temporal state.")
        return stacked, state
