"""Shared batching, objectives, metrics, and checkpoint utilities."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import h5py
import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from src.model import SCOPEModelConfig, SCOPEPerceptionModel
from src.model.losses import (
    masked_smooth_l1,
    phase_classification_loss,
    relative_depth_loss,
    semantic_loss,
    visibility_loss,
)
from src.phase_labels import NUM_PHASES, PHASE_NAMES
from src.semantic_labels import (
    NUM_SEMANTIC_CLASSES,
    SEMANTIC_MAP_VERSION,
    SEMANTIC_NAMES,
)


DEFAULT_LOSS_WEIGHTS = {
    "semseg": 1.0,
    "depth": 0.25,
    "flow": 1.0,
    "visibility": 0.1,
    "phase": 0.5,
}


def parse_case_list(value: str) -> list[str]:
    cases = [item.strip() for item in value.split(",") if item.strip()]
    if not cases or len(cases) != len(set(cases)):
        raise ValueError("Case lists must be non-empty and contain no duplicates.")
    return cases


def iter_case_clips(
    stream,
    *,
    clip_length: int,
    max_frames: int | None = None,
    start_sec: float = 0.0,
):
    """Group a chronological case stream into bounded contiguous clips."""

    if clip_length <= 0:
        raise ValueError("clip_length must be positive.")
    buffered = []
    for frame in stream.iter_frames(max_frames=max_frames, start_sec=start_sec):
        buffered.append(frame)
        if len(buffered) == clip_length:
            yield buffered
            buffered = []
    if buffered:
        yield buffered


def iter_case_clip_batches(
    stream,
    *,
    clip_length: int,
    batch_size: int,
    max_frames: int | None = None,
    start_sec: float = 0.0,
):
    """Batch same-length clips from one case as independent sequences."""

    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")
    buffered: list[list[Any]] = []
    buffered_length: int | None = None
    for clip in iter_case_clips(
        stream,
        clip_length=clip_length,
        max_frames=max_frames,
        start_sec=start_sec,
    ):
        if buffered and len(clip) != buffered_length:
            yield buffered
            buffered = []
            buffered_length = None
        buffered.append(clip)
        buffered_length = len(clip)
        if len(buffered) == batch_size:
            yield buffered
            buffered = []
            buffered_length = None
    if buffered:
        yield buffered


def estimate_depth_scale(
    dataset_root: Path,
    cases: Sequence[str],
    samples_per_case: int = 5,
) -> float:
    """Estimate a train-split-only robust scale from sparse depth-H5 samples."""

    if samples_per_case <= 0:
        raise ValueError("samples_per_case must be positive.")
    sampled_values = []
    for case_name in cases:
        path = Path(dataset_root) / case_name / "depth" / "pgt_1hz.h5"
        if not path.is_file():
            raise FileNotFoundError(f"Depth PGT not found: {path}")
        try:
            with h5py.File(path, "r") as stream:
                chunks = stream.get("chunks")
                if chunks is None:
                    raise ValueError(f"No chunks group in {path}.")
                complete = sorted(
                    name
                    for name in chunks
                    if bool(chunks[name].attrs.get("complete", False))
                )
                if not complete:
                    raise ValueError(f"No complete depth chunks in {path}.")
                positions = np.linspace(
                    0, len(complete) - 1, num=min(samples_per_case, len(complete))
                ).round().astype(int)
                for position in sorted(set(int(value) for value in positions)):
                    group = chunks[complete[position]]
                    depth_dataset = group["depth"]
                    if depth_dataset.shape[0] == 0:
                        continue
                    frame_index = depth_dataset.shape[0] // 2
                    depth = np.asarray(depth_dataset[frame_index], dtype=np.float32)[
                        ::8, ::8
                    ]
                    valid_dataset = group.get("valid_pixels")
                    if valid_dataset is not None:
                        valid = np.asarray(valid_dataset[frame_index])[::8, ::8] > 0
                        depth = depth[valid]
                    depth = depth[np.isfinite(depth) & (depth > 0)]
                    if depth.size:
                        sampled_values.append(depth)
        except OSError as error:
            raise RuntimeError(
                f"Cannot read {path}; ensure depth PGT writers have closed it."
            ) from error

    if not sampled_values:
        raise ValueError("No valid positive depth values found in the training split.")
    scale = float(np.median(np.concatenate(sampled_values)))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError(f"Invalid estimated depth scale: {scale}")
    return scale


def pack_clip(
    frames: Sequence[Any],
    *,
    device: torch.device,
    image_size: int,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Convert streamed ``SupervisedFrame`` records to clip tensors."""

    if not frames:
        raise ValueError("Cannot pack an empty clip.")
    if image_size <= 0:
        raise ValueError("image_size must be positive.")
    batch_frames = np.stack(
        [np.asarray(frame.image_rgb, dtype=np.uint8) for frame in frames], axis=0
    )
    if batch_frames.shape[1:] != (image_size, image_size, 3):
        raise ValueError(
            f"Expected RGB frames [T,{image_size},{image_size},3], "
            f"got {batch_frames.shape}."
        )
    images = (
        torch.from_numpy(np.ascontiguousarray(batch_frames))
        .permute(0, 3, 1, 2)
        .to(device=device, dtype=torch.float32)
        .div_(255.0)
        .unsqueeze(0)
    )

    time = len(frames)
    flow_size = image_size // 8
    semseg = np.full((time, image_size, image_size), 255, dtype=np.int64)
    semseg_weight = np.zeros((time, image_size, image_size), dtype=np.float32)
    depth = np.zeros((time, 1, image_size, image_size), dtype=np.float32)
    depth_valid = np.zeros((time, 1, image_size, image_size), dtype=np.float32)
    flow = np.zeros((time, 2, flow_size, flow_size), dtype=np.float32)
    visibility = np.zeros((time, 1, flow_size, flow_size), dtype=np.float32)
    confidence = np.zeros((time, 1, flow_size, flow_size), dtype=np.float32)
    flow_pair_valid = np.zeros((time,), dtype=np.float32)

    for index, frame in enumerate(frames):
        if frame.semantic_target is not None:
            semseg[index] = np.asarray(frame.semantic_target, dtype=np.int64)
            semseg_weight[index] = (semseg[index] != 255).astype(np.float32)
        if frame.depth_target is not None:
            target = np.asarray(frame.depth_target, dtype=np.float32)
            if target.shape != (image_size, image_size):
                raise ValueError(
                    f"Depth target shape {target.shape} does not match "
                    f"{image_size}x{image_size}."
                )
            depth[index, 0] = target
            valid = (
                np.ones_like(target, dtype=np.float32)
                if frame.depth_valid is None
                else (np.asarray(frame.depth_valid) > 0).astype(np.float32)
            )
            depth_valid[index, 0] = valid * np.isfinite(target)
        if frame.flow_target is not None:
            target_flow = np.asarray(frame.flow_target, dtype=np.float32)
            if target_flow.shape != (2, flow_size, flow_size):
                raise ValueError(
                    f"Flow target shape {target_flow.shape} does not match "
                    f"(2,{flow_size},{flow_size})."
                )
            flow[index] = target_flow
            if frame.flow_visibility is None or frame.flow_confidence is None:
                raise ValueError("Flow targets require visibility and confidence.")
            visibility[index] = np.asarray(
                frame.flow_visibility, dtype=np.float32
            ).reshape(1, flow_size, flow_size)
            confidence[index] = np.asarray(
                frame.flow_confidence, dtype=np.float32
            ).reshape(1, flow_size, flow_size)
            flow_pair_valid[index] = 1.0

    targets = {
        "semseg": torch.from_numpy(semseg).to(device=device, dtype=torch.long),
        "semseg_weight": torch.from_numpy(semseg_weight).to(device=device),
        "depth": torch.from_numpy(depth).to(device=device),
        "depth_valid": torch.from_numpy(depth_valid).to(device=device),
        "flow": torch.from_numpy(flow).to(device=device),
        "flow_visibility": torch.from_numpy(visibility).to(device=device),
        "flow_confidence": torch.from_numpy(confidence).to(device=device),
        "flow_pair_valid": torch.from_numpy(flow_pair_valid).to(device=device),
        "phase_id": torch.tensor(
            [int(frame.phase_id) for frame in frames],
            device=device,
            dtype=torch.long,
        ),
        "phase_annotated": torch.tensor(
            [bool(frame.phase_annotated) for frame in frames],
            device=device,
            dtype=torch.bool,
        ),
    }
    return images, targets


def pack_clip_batch(
    clips: Sequence[Sequence[Any]],
    *,
    device: torch.device,
    image_size: int,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Pack equal-length clips into a batch of independent temporal streams."""

    if not clips:
        raise ValueError("Cannot pack an empty clip batch.")
    clip_lengths = {len(clip) for clip in clips}
    if 0 in clip_lengths:
        raise ValueError("Clips in a batch cannot be empty.")
    if len(clip_lengths) != 1:
        raise ValueError("All clips in a batch must have the same length.")

    cpu = torch.device("cpu")
    packed = [pack_clip(clip, device=cpu, image_size=image_size) for clip in clips]
    images = torch.cat([item[0] for item in packed], dim=0).to(device=device)
    target_names = packed[0][1].keys()
    targets = {
        name: torch.stack([item[1][name] for item in packed], dim=0).to(
            device=device
        )
        for name in target_names
    }
    return images, targets


def _flatten_clip_frames(value: Tensor, trailing_dimensions: int) -> Tensor:
    """Flatten optional batch/time axes while preserving the task dimensions."""

    if value.ndim < trailing_dimensions + 1:
        raise ValueError(
            f"Tensor rank {value.ndim} is too small to preserve "
            f"{trailing_dimensions} trailing dimensions."
        )
    return value.reshape(-1, *value.shape[-trailing_dimensions:])


def compute_multitask_losses(
    predictions: Mapping[str, Tensor],
    targets: Mapping[str, Tensor],
    *,
    depth_scale: float,
    loss_weights: Mapping[str, float] | None = None,
) -> dict[str, Tensor]:
    """Compute the same partial-supervision objective in training and evaluation."""

    if depth_scale <= 0:
        raise ValueError("depth_scale must be positive.")
    weights = dict(DEFAULT_LOSS_WEIGHTS)
    if loss_weights is not None:
        unknown = set(loss_weights) - set(weights)
        if unknown:
            raise ValueError(f"Unknown loss weights: {sorted(unknown)}")
        weights.update({key: float(value) for key, value in loss_weights.items()})

    semseg_logits = _flatten_clip_frames(
        predictions["semseg_logits"], trailing_dimensions=3
    )
    losses = {
        "semseg": semantic_loss(
            semseg_logits,
            _flatten_clip_frames(targets["semseg"], trailing_dimensions=2),
            pixel_weight=_flatten_clip_frames(
                targets["semseg_weight"], trailing_dimensions=2
            ),
            ignore_index=255,
            log_variance=_flatten_clip_frames(
                predictions["semseg_log_variance"], trailing_dimensions=3
            ),
        )
    }

    depth_prediction = _flatten_clip_frames(
        predictions["depth"], trailing_dimensions=3
    )
    depth_target = (
        _flatten_clip_frames(targets["depth"], trailing_dimensions=3)
        / float(depth_scale)
    )
    losses["depth"] = relative_depth_loss(
        depth_prediction,
        depth_target,
        _flatten_clip_frames(targets["depth_valid"], trailing_dimensions=3),
        log_variance=_flatten_clip_frames(
            predictions["depth_log_variance"], trailing_dimensions=3
        ),
    )

    flow_prediction = _flatten_clip_frames(
        predictions["flow_backward_pixels_lowres"], trailing_dimensions=3
    )
    flow_target = _flatten_clip_frames(targets["flow"], trailing_dimensions=3)
    flow_visibility = _flatten_clip_frames(
        targets["flow_visibility"], trailing_dimensions=3
    )
    flow_confidence = _flatten_clip_frames(
        targets["flow_confidence"], trailing_dimensions=3
    )
    flow_weight = flow_visibility * flow_confidence
    losses["flow"] = masked_smooth_l1(
        flow_prediction,
        flow_target,
        flow_weight,
    )
    losses["visibility"] = visibility_loss(
        _flatten_clip_frames(
            predictions["flow_visibility_logits"], trailing_dimensions=3
        ),
        flow_visibility,
        targets["flow_pair_valid"].reshape(-1),
    )
    phase_logits = predictions["phase_logits"].reshape(
        -1, predictions["phase_logits"].shape[-1]
    )
    losses["phase"] = phase_classification_loss(
        phase_logits, targets["phase_id"].reshape(-1)
    )

    losses["total"] = sum(
        losses[name] * weights[name] for name in DEFAULT_LOSS_WEIGHTS
    )
    return losses


def model_config_dict(config: SCOPEModelConfig) -> dict[str, Any]:
    return {
        "num_classes": config.num_classes,
        "num_phases": config.num_phases,
        "stage_channels": list(config.stage_channels),
        "fpn_channels": config.fpn_channels,
        "csp_repeats": config.csp_repeats,
        "include_p2": config.include_p2,
        "correlation_radius": config.correlation_radius,
        "memory_token_grid": list(config.memory_token_grid),
        "memory_max_tokens": config.memory_max_tokens,
        "memory_heads": config.memory_heads,
    }


def load_model_checkpoint(
    checkpoint_path: Path,
    device: torch.device,
) -> tuple[SCOPEPerceptionModel, dict[str, Any]]:
    checkpoint = torch.load(
        Path(checkpoint_path), map_location="cpu", weights_only=True
    )
    if not isinstance(checkpoint, dict) or "model_state" not in checkpoint:
        raise ValueError(f"Unsupported student checkpoint: {checkpoint_path}")
    if "semantic_names" in checkpoint and tuple(
        checkpoint["semantic_names"]
    ) != SEMANTIC_NAMES:
        raise ValueError("Checkpoint semantic class mapping differs from this code.")
    if checkpoint.get("semantic_map_version", SEMANTIC_MAP_VERSION) != SEMANTIC_MAP_VERSION:
        raise ValueError("Checkpoint semantic map version differs from this code.")
    if "phase_names" in checkpoint and tuple(checkpoint["phase_names"]) != PHASE_NAMES:
        raise ValueError("Checkpoint phase class mapping differs from this code.")
    raw_config = checkpoint.get("model_config")
    if not isinstance(raw_config, dict):
        raise ValueError("Checkpoint is missing model_config.")
    config_data = dict(raw_config)
    for name in ("stage_channels", "memory_token_grid"):
        if name in config_data:
            config_data[name] = tuple(config_data[name])
    model = SCOPEPerceptionModel(SCOPEModelConfig(**config_data))
    if model.config.num_classes != NUM_SEMANTIC_CLASSES:
        raise ValueError(
            f"Checkpoint has {model.config.num_classes} semantic outputs, but the "
            f"canonical map has {NUM_SEMANTIC_CLASSES} classes."
        )
    if model.config.num_phases != NUM_PHASES:
        raise ValueError(
            f"Checkpoint has {model.config.num_phases} phase outputs, but the "
            f"canonical map has {NUM_PHASES} classes."
        )
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.to(device).eval()
    return model, checkpoint


def validate_case_split(
    train_cases: Sequence[str],
    val_cases: Sequence[str] = (),
    test_cases: Sequence[str] = (),
) -> None:
    groups = {
        "train": set(train_cases),
        "validation": set(val_cases),
        "test": set(test_cases),
    }
    if not groups["train"]:
        raise ValueError("At least one training case is required.")
    for left, right in (
        ("train", "validation"),
        ("train", "test"),
        ("validation", "test"),
    ):
        overlap = groups[left] & groups[right]
        if overlap:
            raise ValueError(
                f"Case leakage between {left} and {right}: {sorted(overlap)}"
            )
