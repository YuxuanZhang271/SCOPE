"""Shared batching, objectives, metrics, and checkpoint utilities."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import h5py
import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import IterableDataset, get_worker_info

from src.data import CaseFrameStream
from src.model import SCOPEModelConfig, SCOPEPerceptionModel
from src.model_simplified import (
    SCOPEModelConfig as SimplifiedSCOPEModelConfig,
    SCOPEPerceptionModel as SimplifiedSCOPEPerceptionModel,
)
from src.model.losses import (
    masked_smooth_l1,
    phase_classification_loss,
    relative_depth_loss,
    semantic_loss,
    temporal_depth_consistency_loss,
    temporal_phase_consistency_loss,
    temporal_semantic_consistency_loss,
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
    "temporal_semseg": 0.0,
    "temporal_depth": 0.0,
    "temporal_phase": 0.0,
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


def estimate_phase_class_weights(
    dataset_root: Path,
    cases: Sequence[str],
    *,
    power: float = 0.5,
    max_weight: float = 4.0,
) -> list[float]:
    """Estimate capped inverse-frequency weights from training-case phase PGT."""

    if not cases:
        raise ValueError("At least one training case is required for phase weights.")
    if power < 0 or max_weight <= 0:
        raise ValueError("power must be nonnegative and max_weight positive.")

    counts = np.zeros(NUM_PHASES, dtype=np.float64)
    for case_name in cases:
        path = Path(dataset_root) / case_name / "temporal" / "phase_gt_v1.h5"
        try:
            with h5py.File(path, "r") as stream:
                chunks = stream.get("chunks")
                complete = (
                    [
                        chunks[name]
                        for name in sorted(chunks)
                        if bool(chunks[name].attrs.get("complete", False))
                    ]
                    if chunks is not None
                    else []
                )
                if complete:
                    for group in complete:
                        phase_ids = np.asarray(
                            group["phase_id"][()], dtype=np.int64
                        )
                        if np.any(
                            (phase_ids < 0) | (phase_ids >= NUM_PHASES)
                        ):
                            raise ValueError(
                                f"Invalid phase ID in {path}."
                            )
                        counts += np.bincount(
                            phase_ids,
                            minlength=NUM_PHASES,
                        )[:NUM_PHASES]
                else:
                    raw = stream.attrs.get("config_json", "{}")
                    if isinstance(raw, bytes):
                        raw = raw.decode("utf-8")
                    config = json.loads(str(raw))
                    intervals = config.get("phase_intervals", [])
                    covered_frames = np.zeros(NUM_PHASES, dtype=np.float64)
                    for interval in intervals:
                        phase_id = int(interval["phase_id"])
                        start = int(interval["start_frame"])
                        end = int(interval["end_frame"])
                        if not 0 <= phase_id < NUM_PHASES or end < start:
                            raise ValueError(f"Invalid phase interval in {path}.")
                        covered_frames[phase_id] += end - start + 1
                    source_fps = float(config.get("source_fps", 0.0))
                    target_fps = float(config.get("target_fps", 1.0))
                    image_count = int(config.get("image_count", 0))
                    total_source_frames = (
                        round(image_count * source_fps / target_fps)
                        if source_fps > 0 and target_fps > 0 and image_count > 0
                        else int(max(
                            (int(item["end_frame"]) for item in intervals),
                            default=-1,
                        ) + 1)
                    )
                    uncovered = max(
                        0.0, total_source_frames - float(covered_frames.sum())
                    )
                    counts += covered_frames
                    counts[0] += uncovered
        except OSError as error:
            raise RuntimeError(
                f"Cannot read {path}; ensure its writer has closed it."
            ) from error

    present = counts > 0
    if not present.any():
        raise ValueError("No valid phase targets found in the training cases.")
    weights = np.zeros(NUM_PHASES, dtype=np.float64)
    present_count = int(present.sum())
    weights[present] = (
        counts.sum() / (present_count * counts[present])
    ) ** float(power)
    weights[present] = np.clip(weights[present], 1.0 / max_weight, max_weight)
    weights[present] /= weights[present].mean()
    # Classes absent from the training split receive no gradient examples, but
    # retain unit weight for honest validation loss reporting.
    weights[~present] = 1.0
    return weights.astype(np.float32).tolist()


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


class CaseClipBatchDataset(IterableDataset):
    """CPU-side case/clip reader with worker and DDP batch sharding."""

    def __init__(
        self,
        case_order: Sequence[str],
        case_steps: Mapping[str, int],
        *,
        dataset_root: Path,
        video_root: Path,
        size: int,
        target_fps: int,
        resize_mode: str,
        clip_length: int,
        batch_size: int,
        max_frames: int | None,
        start_sec: float,
        allow_partial_flow: bool,
        decode_threads: int,
        global_batch_limit: int,
        dropped_global_batches: set[int],
        start_global_batch: int,
        rank: int,
        world_size: int,
    ) -> None:
        super().__init__()
        self.case_order = list(case_order)
        self.case_steps = dict(case_steps)
        self.dataset_root = Path(dataset_root)
        self.video_root = Path(video_root)
        self.size = size
        self.target_fps = target_fps
        self.resize_mode = resize_mode
        self.clip_length = clip_length
        self.batch_size = batch_size
        self.max_frames = max_frames
        self.start_sec = start_sec
        self.allow_partial_flow = allow_partial_flow
        self.decode_threads = decode_threads
        self.global_batch_limit = global_batch_limit
        self.dropped_global_batches = set(dropped_global_batches)
        self.start_global_batch = start_global_batch
        self.rank = rank
        self.world_size = world_size

        if self.start_global_batch < 0:
            raise ValueError("start_global_batch cannot be negative.")
        self.case_offsets: dict[str, int] = {}
        offset = 0
        for case_name in self.case_order:
            self.case_offsets[case_name] = offset
            offset += self.case_steps[case_name]
        self.total_global_batches = offset

    def __iter__(self) -> Iterator[tuple[str, int, Tensor, dict[str, Tensor]]]:
        worker = get_worker_info()
        if worker is None:
            worker_id = 0
            worker_count = 1
        else:
            worker_id = worker.id
            worker_count = worker.num_workers
        worker_cases = self.case_order[worker_id::worker_count]

        cpu = torch.device("cpu")
        for case_name in worker_cases:
            if self.case_offsets[case_name] >= self.global_batch_limit:
                break
            with CaseFrameStream(
                self.dataset_root,
                self.video_root,
                case_name,
                size=self.size,
                target_fps=self.target_fps,
                resize_mode=self.resize_mode,
                decode_threads=self.decode_threads,
                allow_partial_flow=self.allow_partial_flow,
            ) as stream:
                for case_batch_index, clips in enumerate(
                    iter_case_clip_batches(
                        stream,
                        clip_length=self.clip_length,
                        batch_size=self.batch_size,
                        max_frames=self.max_frames,
                        start_sec=self.start_sec,
                    )
                ):
                    global_batch_index = (
                        self.case_offsets[case_name] + case_batch_index
                    )
                    if global_batch_index >= self.global_batch_limit:
                        break
                    if global_batch_index < self.start_global_batch:
                        continue
                    if global_batch_index in self.dropped_global_batches:
                        continue
                    if global_batch_index % self.world_size != self.rank:
                        continue
                    images, targets = pack_clip_batch(
                        clips, device=cpu, image_size=self.size
                    )
                    yield case_name, global_batch_index, images, targets


def _flatten_clip_frames(value: Tensor, trailing_dimensions: int) -> Tensor:
    """Flatten optional batch/time axes while preserving the task dimensions."""

    if value.ndim < trailing_dimensions + 1:
        raise ValueError(
            f"Tensor rank {value.ndim} is too small to preserve "
            f"{trailing_dimensions} trailing dimensions."
        )
    return value.reshape(-1, *value.shape[-trailing_dimensions:])


def _ensure_batch_time(value: Tensor, trailing_dimensions: int) -> Tensor:
    """Return a clip tensor with explicit batch and time axes."""

    if value.ndim == trailing_dimensions + 1:
        return value.unsqueeze(0)
    if value.ndim != trailing_dimensions + 2:
        raise ValueError(
            f"Expected {trailing_dimensions + 1} or {trailing_dimensions + 2} "
            f"dimensions, received shape {tuple(value.shape)}."
        )
    return value


def _ddp_task_scales(
    local_counts: Mapping[str, Tensor], enabled: bool
) -> dict[str, Tensor]:
    """Scale masked-task means for DDP's rank-averaged gradient reduction."""

    names = tuple(local_counts)
    sample = next(iter(local_counts.values()))
    if (
        not enabled
        or not torch.distributed.is_available()
        or not torch.distributed.is_initialized()
    ):
        return {name: sample.new_ones(()) for name in names}

    counts = torch.stack(
        [local_counts[name].detach().to(dtype=torch.float32) for name in names]
    )
    global_counts = counts.clone()
    torch.distributed.all_reduce(
        global_counts, op=torch.distributed.ReduceOp.SUM
    )
    world_size = float(torch.distributed.get_world_size())
    return {
        name: torch.where(
            global_counts[index] > 0,
            counts[index] * world_size / global_counts[index].clamp_min(1.0),
            counts[index].new_zeros(()),
        )
        for index, name in enumerate(names)
    }


def compute_multitask_losses(
    predictions: Mapping[str, Tensor],
    targets: Mapping[str, Tensor],
    *,
    depth_scale: float,
    loss_weights: Mapping[str, float] | None = None,
    clip_start_has_previous: bool = False,
    distributed_normalization: bool = False,
    unannotated_transition_weight: float = 1.0,
    phase_class_weights: Sequence[float] | Tensor | None = None,
) -> dict[str, Tensor]:
    """Compute the same partial-supervision objective in training and evaluation."""

    if depth_scale <= 0:
        raise ValueError("depth_scale must be positive.")
    if not 0.0 <= unannotated_transition_weight <= 1.0:
        raise ValueError("unannotated_transition_weight must be in [0,1].")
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
    semseg_count = _flatten_clip_frames(
        targets["semseg_weight"], trailing_dimensions=2
    ).float().sum()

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
    depth_count = _flatten_clip_frames(
        targets["depth_valid"], trailing_dimensions=3
    ).float().sum()

    flow_prediction = _flatten_clip_frames(
        predictions["flow_backward_pixels_lowres"], trailing_dimensions=3
    )
    flow_target_sequence = _ensure_batch_time(targets["flow"], 3)
    flow_visibility_sequence = _ensure_batch_time(targets["flow_visibility"], 3)
    flow_confidence_sequence = _ensure_batch_time(targets["flow_confidence"], 3)
    pair_valid_sequence = targets["flow_pair_valid"]
    if pair_valid_sequence.ndim == 1:
        pair_valid_sequence = pair_valid_sequence.unsqueeze(0)
    if pair_valid_sequence.ndim != 2:
        raise ValueError("flow_pair_valid must have shape [T] or [B,T].")
    pair_valid_sequence = pair_valid_sequence.to(
        device=flow_prediction.device, dtype=flow_prediction.dtype
    ).clone()
    if pair_valid_sequence.shape[1] and not clip_start_has_previous:
        pair_valid_sequence[:, 0] = 0.0
    flow_target = flow_target_sequence.reshape(
        -1, *flow_target_sequence.shape[-3:]
    )
    flow_visibility = flow_visibility_sequence.reshape(
        -1, *flow_visibility_sequence.shape[-3:]
    )
    flow_confidence = flow_confidence_sequence.reshape(
        -1, *flow_confidence_sequence.shape[-3:]
    )
    pair_valid = pair_valid_sequence.reshape(-1)
    if pair_valid.numel() != flow_prediction.shape[0]:
        raise ValueError(
            "flow_pair_valid length must match the flattened clip-frame count."
        )
    pair_weight = pair_valid.view(-1, 1, 1, 1)
    flow_weight = flow_visibility * flow_confidence * pair_weight
    losses["flow"] = masked_smooth_l1(
        flow_prediction,
        flow_target,
        flow_weight,
    )
    flow_count = flow_weight.float().sum() * float(flow_prediction.shape[1])
    losses["visibility"] = visibility_loss(
        _flatten_clip_frames(
            predictions["flow_visibility_logits"], trailing_dimensions=3
        ),
        flow_visibility,
        pair_valid,
    )
    visibility_count = (
        pair_valid.float().sum()
        * float(
            predictions["flow_visibility_logits"].shape[-2]
            * predictions["flow_visibility_logits"].shape[-1]
        )
    )
    phase_logits_sequence = predictions["phase_logits"]
    if phase_logits_sequence.ndim == 2:
        phase_logits_sequence = phase_logits_sequence.unsqueeze(1)
    phase_logits = phase_logits_sequence.reshape(
        -1, phase_logits_sequence.shape[-1]
    )
    phase_target_sequence = targets["phase_id"]
    if phase_target_sequence.ndim == 1:
        phase_target_sequence = phase_target_sequence.unsqueeze(0)
    phase_target_sequence = phase_target_sequence.to(
        device=phase_logits.device, dtype=torch.long
    )
    phase_annotation_sequence = targets["phase_annotated"]
    if phase_annotation_sequence.ndim == 1:
        phase_annotation_sequence = phase_annotation_sequence.unsqueeze(0)
    phase_annotation_sequence = phase_annotation_sequence.to(
        device=phase_logits.device, dtype=torch.bool
    )
    phase_target_flat = phase_target_sequence.reshape(-1)
    phase_annotation_flat = phase_annotation_sequence.reshape(-1)
    phase_sample_weight = torch.ones_like(phase_target_flat, dtype=phase_logits.dtype)
    phase_sample_weight = torch.where(
        (phase_target_flat == 0) & ~phase_annotation_flat,
        phase_sample_weight.new_full((), unannotated_transition_weight),
        phase_sample_weight,
    )
    losses["phase"] = phase_classification_loss(
        phase_logits,
        phase_target_flat,
        sample_weight=phase_sample_weight,
        class_weight=(
            None
            if phase_class_weights is None
            else torch.as_tensor(
                phase_class_weights,
                device=phase_logits.device,
                dtype=phase_logits.dtype,
            )
        ),
    )

    phase_count = (phase_target_flat != 255).float().sum()

    predictions_sem_sequence = predictions["semseg_logits"]
    predictions_depth_sequence = predictions["depth"]
    if predictions_sem_sequence.ndim != 5:
        predictions_sem_sequence = predictions_sem_sequence.unsqueeze(1)
    if predictions_depth_sequence.ndim != 5:
        predictions_depth_sequence = predictions_depth_sequence.unsqueeze(1)
    temporal_pair_weight = (
        flow_visibility_sequence
        * flow_confidence_sequence
        * pair_valid_sequence[:, :, None, None, None]
    )
    if temporal_pair_weight.shape[1] > 1:
        temporal_spatial_count = temporal_pair_weight[:, 1:].float().sum()
    else:
        temporal_spatial_count = temporal_pair_weight.new_zeros((), dtype=torch.float32)
    losses["temporal_semseg"] = (
        temporal_semantic_consistency_loss(
            predictions_sem_sequence,
            flow_target_sequence,
            flow_visibility_sequence,
            flow_confidence_sequence,
            pair_valid_sequence,
        )
        if weights["temporal_semseg"] > 0
        else semseg_logits.new_zeros(())
    )
    losses["temporal_depth"] = (
        temporal_depth_consistency_loss(
            predictions_depth_sequence,
            flow_target_sequence,
            flow_visibility_sequence,
            flow_confidence_sequence,
            pair_valid_sequence,
        )
        if weights["temporal_depth"] > 0
        else depth_prediction.new_zeros(())
    )
    losses["temporal_phase"] = (
        temporal_phase_consistency_loss(
            phase_logits_sequence,
            phase_target_sequence,
            phase_annotation_sequence,
            unannotated_transition_weight=unannotated_transition_weight,
        )
        if weights["temporal_phase"] > 0
        else phase_logits.new_zeros(())
    )
    phase_pairs = (
        (phase_target_sequence[:, 1:] == phase_target_sequence[:, :-1])
        & (phase_target_sequence[:, 1:] != 255)
    )
    if phase_pairs.numel():
        phase_pair_weights = phase_pairs.to(dtype=phase_logits.dtype)
        unannotated_gap_pair = (phase_target_sequence[:, 1:] == 0) & ~(
            phase_annotation_sequence[:, 1:].bool()
            & phase_annotation_sequence[:, :-1].bool()
        )
        phase_pair_weights = phase_pair_weights * torch.where(
            unannotated_gap_pair,
            phase_pair_weights.new_full((), unannotated_transition_weight),
            phase_pair_weights.new_ones(()),
        )
        temporal_phase_count = phase_pairs.float().sum()
    else:
        temporal_phase_count = phase_logits.new_zeros((), dtype=torch.float32)

    task_scales = _ddp_task_scales(
        {
            "semseg": semseg_count,
            "depth": depth_count,
            "flow": flow_count,
            "visibility": visibility_count,
            "phase": phase_count,
            "temporal_semseg": temporal_spatial_count,
            "temporal_depth": temporal_spatial_count,
            "temporal_phase": temporal_phase_count,
        },
        distributed_normalization,
    )
    for name in DEFAULT_LOSS_WEIGHTS:
        losses[name] = losses[name] * task_scales[name]
    losses["total"] = sum(
        losses[name] * weights[name]
        for name in DEFAULT_LOSS_WEIGHTS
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
) -> tuple[nn.Module, dict[str, Any]]:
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
    model_variant = checkpoint.get("model_variant", "original")
    if model_variant == "original":
        config_class = SCOPEModelConfig
        model_class = SCOPEPerceptionModel
    elif model_variant == "simplified":
        config_class = SimplifiedSCOPEModelConfig
        model_class = SimplifiedSCOPEPerceptionModel
    else:
        raise ValueError(f"Unknown checkpoint model_variant: {model_variant!r}")
    model = model_class(config_class(**config_data))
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
