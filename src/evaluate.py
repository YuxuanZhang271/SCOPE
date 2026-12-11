"""Case-level evaluation for saved SCOPE student checkpoints."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from src.data import CaseFrameStream
from src.dataset_cases import validate_case_selection
from src.engine import (
    DEFAULT_LOSS_WEIGHTS,
    compute_multitask_losses,
    load_model_checkpoint,
    pack_clip,
    parse_case_list,
)
from src.preprocess.common import DEFAULT_DATASET_ROOT, DEFAULT_VIDEO_ROOT


def _update_confusion(confusion: np.ndarray, target, prediction, ignore: int = 255):
    target = np.asarray(target)
    prediction = np.asarray(prediction)
    valid = (
        (target != ignore)
        & (target >= 0)
        & (target < confusion.shape[0])
        & (prediction >= 0)
        & (prediction < confusion.shape[1])
    )
    if not valid.any():
        return
    encoded = target[valid].astype(np.int64) * confusion.shape[1]
    encoded += prediction[valid].astype(np.int64)
    confusion += np.bincount(
        encoded, minlength=confusion.shape[0] * confusion.shape[1]
    ).reshape(confusion.shape)


def _confusion_scores(confusion: np.ndarray, *, exclude_background: bool = False):
    diagonal = np.diag(confusion).astype(np.float64)
    union = confusion.sum(0) + confusion.sum(1) - diagonal
    iou = np.divide(
        diagonal,
        union,
        out=np.full_like(diagonal, np.nan),
        where=union > 0,
    )
    selected = iou[1:] if exclude_background else iou
    present = selected[np.isfinite(selected)]
    mean_iou = float(present.mean()) if present.size else float("nan")
    total = int(confusion.sum())
    accuracy = float(diagonal.sum() / total) if total else float("nan")
    f1_denominator = confusion.sum(0) + confusion.sum(1)
    f1 = np.divide(
        2.0 * diagonal,
        f1_denominator,
        out=np.full_like(diagonal, np.nan),
        where=f1_denominator > 0,
    )
    f1_present = f1[1:] if exclude_background else f1
    f1_present = f1_present[np.isfinite(f1_present)]
    macro_f1 = float(f1_present.mean()) if f1_present.size else float("nan")
    return mean_iou, accuracy, macro_f1


def evaluate_cases(
    model,
    cases: Sequence[str],
    *,
    dataset_root: Path = DEFAULT_DATASET_ROOT,
    video_root: Path = DEFAULT_VIDEO_ROOT,
    device: torch.device,
    size: int = 512,
    target_fps: int = 30,
    resize_mode: str = "stretch",
    clip_length: int = 8,
    max_frames: int | None = None,
    start_sec: float = 0.0,
    depth_scale: float,
    loss_weights: dict[str, float] | None = None,
    allow_partial_flow: bool = False,
    unannotated_transition_weight: float = 1.0,
    phase_class_weights: Sequence[float] | None = None,
) -> dict:
    if not cases:
        raise ValueError("At least one evaluation case is required.")
    validate_case_selection(
        dataset_root,
        cases,
        operation="evaluation",
        allow_partial_flow=allow_partial_flow,
    )
    if depth_scale <= 0:
        raise ValueError("depth_scale must be positive.")
    weights = dict(DEFAULT_LOSS_WEIGHTS)
    if loss_weights is not None:
        weights.update(loss_weights)

    num_classes = model.config.num_classes
    num_phases = model.config.num_phases
    case_results = {}
    case_task_loss_means: list[dict[str, float]] = []
    task_support_clips = {name: 0 for name in weights}
    total_semseg_confusion = np.zeros((num_classes, num_classes), dtype=np.int64)
    total_phase_confusion = np.zeros((num_phases, num_phases), dtype=np.int64)
    depth_abs_log_sum = 0.0
    depth_pixel_count = 0.0
    flow_epe_sum = 0.0
    flow_weight_sum = 0.0
    flow_pairs_with_targets = 0
    flow_pairs_expected = 0
    visibility_correct = 0
    visibility_count = 0
    total_frames = 0
    phase_annotated_count = 0

    model.eval()
    with torch.inference_mode():
        for case_name in cases:
            case_losses = {name: [] for name in weights}
            case_task_support = {name: 0 for name in weights}
            semseg_confusion = np.zeros(
                (num_classes, num_classes), dtype=np.int64
            )
            phase_confusion = np.zeros(
                (num_phases, num_phases), dtype=np.int64
            )
            case_frame_count = 0
            case_flow_epe_sum = 0.0
            case_flow_weight_sum = 0.0
            case_flow_pairs_with_targets = 0
            case_flow_pairs_expected = 0
            with CaseFrameStream(
                dataset_root,
                video_root,
                case_name,
                size=size,
                target_fps=target_fps,
                resize_mode=resize_mode,
                allow_partial_flow=allow_partial_flow,
            ) as stream:
                state = None
                for clip in _iter_clips(
                    stream,
                    clip_length=clip_length,
                    max_frames=max_frames,
                    start_sec=start_sec,
                ):
                    images, targets = pack_clip(
                        clip, device=device, image_size=size
                    )
                    clip_start_has_previous = (
                        state is not None and state.previous_p3 is not None
                    )
                    pair_valid = targets["flow_pair_valid"].clone()
                    if pair_valid.numel() and not clip_start_has_previous:
                        pair_valid[0] = 0.0
                    predictions, state = model.forward_clip(
                        images, state=state, detach_every=clip_length
                    )
                    losses = compute_multitask_losses(
                        predictions,
                        targets,
                        depth_scale=depth_scale,
                        loss_weights=weights,
                        clip_start_has_previous=clip_start_has_previous,
                        unannotated_transition_weight=unannotated_transition_weight,
                        phase_class_weights=phase_class_weights,
                    )
                    phase_target_for_support = targets["phase_id"]
                    stable_phase_pairs = (
                        (phase_target_for_support[1:] == phase_target_for_support[:-1])
                        & (phase_target_for_support[1:] != 255)
                    )
                    temporal_pair_weights = (
                        targets["flow_visibility"]
                        * targets["flow_confidence"]
                        * pair_valid.view(-1, 1, 1, 1)
                    )
                    active_tasks = {
                        "semseg": bool(targets["semseg_weight"].sum() > 0),
                        "depth": bool(targets["depth_valid"].sum() > 0),
                        "flow": bool(temporal_pair_weights.sum() > 0),
                        "visibility": bool(pair_valid.sum() > 0),
                        "phase": bool((phase_target_for_support != 255).any()),
                        "temporal_semseg": bool(
                            temporal_pair_weights[1:].sum() > 0
                        ),
                        "temporal_depth": bool(
                            temporal_pair_weights[1:].sum() > 0
                        ),
                        "temporal_phase": bool(stable_phase_pairs.any()),
                    }
                    for task_name, is_active in active_tasks.items():
                        if is_active:
                            case_losses[task_name].append(
                                float(losses[task_name].detach().cpu())
                            )
                            case_task_support[task_name] += 1

                    sem_logits = predictions["semseg_logits"].squeeze(0)
                    sem_prediction = sem_logits.argmax(dim=1).cpu().numpy()
                    sem_target = targets["semseg"].cpu().numpy()
                    _update_confusion(
                        semseg_confusion, sem_target, sem_prediction
                    )

                    phase_prediction = (
                        predictions["phase_logits"].squeeze(0).argmax(dim=1).cpu().numpy()
                    )
                    phase_target = targets["phase_id"].cpu().numpy()
                    _update_confusion(
                        phase_confusion, phase_target, phase_prediction
                    )

                    depth_prediction = (
                        predictions["depth"].squeeze(0).clamp_min(1e-6)
                    )
                    depth_target = (
                        targets["depth"] / float(depth_scale)
                    ).clamp_min(1e-6)
                    depth_valid = targets["depth_valid"] > 0
                    depth_log_error = (
                        depth_prediction.log() - depth_target.log()
                    ).abs()
                    depth_abs_log_sum += float(
                        (depth_log_error * depth_valid).sum().cpu()
                    )
                    depth_pixel_count += float(depth_valid.sum().cpu())

                    flow_prediction = (
                        predictions["flow_backward_pixels_lowres"].squeeze(0)
                    )
                    flow_pairs_with_targets += int(pair_valid.sum().cpu())
                    case_flow_pairs_with_targets += int(pair_valid.sum().cpu())
                    expected_pairs = max(
                        len(clip) - int(not clip_start_has_previous), 0
                    )
                    flow_pairs_expected += expected_pairs
                    case_flow_pairs_expected += expected_pairs
                    flow_error = torch.linalg.vector_norm(
                        flow_prediction - targets["flow"], dim=1, keepdim=True
                    )
                    flow_weights = (
                        targets["flow_visibility"] * targets["flow_confidence"]
                    )
                    flow_weights = flow_weights * pair_valid.view(-1, 1, 1, 1)
                    weighted_epe_sum = float((flow_error * flow_weights).sum().cpu())
                    weighted_count = float(flow_weights.sum().cpu())
                    flow_epe_sum += weighted_epe_sum
                    flow_weight_sum += weighted_count
                    case_flow_epe_sum += weighted_epe_sum
                    case_flow_weight_sum += weighted_count

                    pair_valid_mask = pair_valid.view(-1, 1, 1, 1) > 0
                    visibility_prediction = (
                        predictions["flow_visibility_logits"].squeeze(0) > 0
                    )
                    visibility_target = targets["flow_visibility"] > 0.5
                    visible_correct = (
                        (visibility_prediction == visibility_target)
                        & pair_valid_mask
                    )
                    visibility_correct += int(visible_correct.sum().cpu())
                    visibility_count += int(
                        pair_valid_mask.expand_as(visibility_target).sum().cpu()
                    )

                    total_frames += len(clip)
                    case_frame_count += len(clip)
                    phase_annotated_count += int(
                        targets["phase_annotated"].sum().cpu()
                    )

            if case_frame_count == 0:
                raise RuntimeError(f"No evaluation clips were processed for {case_name}.")
            case_loss_means = {
                name: (
                    float(np.mean(values)) if values else float("nan")
                )
                for name, values in case_losses.items()
            }
            case_loss_means["total"] = float(
                sum(
                    weights[name] * case_loss_means[name]
                    for name in weights
                    if np.isfinite(case_loss_means[name])
                )
            )
            sem_iou, sem_accuracy, sem_f1 = _confusion_scores(
                semseg_confusion, exclude_background=True
            )
            phase_iou, phase_accuracy, phase_f1 = _confusion_scores(
                phase_confusion
            )
            case_results[case_name] = {
                **case_loss_means,
                "frames": case_frame_count,
                "semseg_miou_fg": sem_iou,
                "semseg_accuracy": sem_accuracy,
                "semseg_macro_f1_fg": sem_f1,
                "phase_miou": phase_iou,
                "phase_accuracy": phase_accuracy,
                "phase_macro_f1": phase_f1,
                "flow_epe_px": (
                    case_flow_epe_sum / case_flow_weight_sum
                    if case_flow_weight_sum else float("nan")
                ),
                "flow_pairs_with_targets": case_flow_pairs_with_targets,
                "flow_pairs_expected": case_flow_pairs_expected,
                "flow_pair_coverage": (
                    case_flow_pairs_with_targets / case_flow_pairs_expected
                    if case_flow_pairs_expected else float("nan")
                ),
                **{
                    f"{name}_supervised_clips": count
                    for name, count in case_task_support.items()
                },
            }
            case_task_loss_means.append(case_loss_means)
            for name, count in case_task_support.items():
                task_support_clips[name] += count
            total_semseg_confusion += semseg_confusion
            total_phase_confusion += phase_confusion

    sem_iou, sem_accuracy, sem_f1 = _confusion_scores(
        total_semseg_confusion, exclude_background=True
    )
    phase_iou, phase_accuracy, phase_f1 = _confusion_scores(
        total_phase_confusion
    )
    mean_losses = {
        name: (
            float(
                np.mean(
                    [
                        row[name]
                        for row in case_task_loss_means
                        if np.isfinite(row[name])
                    ]
                )
            )
            if any(np.isfinite(row[name]) for row in case_task_loss_means)
            else float("nan")
        )
        for name in weights
    }
    mean_losses["total"] = float(
        sum(
            weights[name] * mean_losses[name]
            for name in weights
            if np.isfinite(mean_losses[name])
        )
    )
    return {
        **mean_losses,
        "semseg_miou_fg": sem_iou,
        "semseg_accuracy": sem_accuracy,
        "semseg_macro_f1_fg": sem_f1,
        "phase_miou": phase_iou,
        "phase_accuracy": phase_accuracy,
        "phase_macro_f1": phase_f1,
        "depth_abs_log_error": (
            depth_abs_log_sum / depth_pixel_count
            if depth_pixel_count else float("nan")
        ),
        "flow_epe_px": (
            flow_epe_sum / flow_weight_sum if flow_weight_sum else float("nan")
        ),
        "flow_pairs_with_targets": flow_pairs_with_targets,
        "flow_pairs_expected": flow_pairs_expected,
        "flow_pair_coverage": (
            flow_pairs_with_targets / flow_pairs_expected
            if flow_pairs_expected else float("nan")
        ),
        **{
            f"{name}_supervised_clips": count
            for name, count in task_support_clips.items()
        },
        "visibility_accuracy": (
            visibility_correct / visibility_count
            if visibility_count else float("nan")
        ),
        "frames": total_frames,
        "phase_annotated_frames": phase_annotated_count,
        "cases": case_results,
    }


def _iter_clips(
    stream,
    *,
    clip_length: int,
    max_frames: int | None,
    start_sec: float,
):
    buffer = []
    for frame in stream.iter_frames(max_frames=max_frames, start_sec=start_sec):
        buffer.append(frame)
        if len(buffer) == clip_length:
            yield buffer
            buffer = []
    if buffer:
        yield buffer


def _resolve_device(name: str) -> torch.device:
    device = torch.device(name)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable.")
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise RuntimeError(f"Requested {device}, but CUDA device is unavailable.")
    return device


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate a SCOPE student checkpoint.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--video-root", type=Path, default=DEFAULT_VIDEO_ROOT)
    parser.add_argument("--cases", default="S05")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--target-fps", type=int, default=30)
    parser.add_argument("--resize-mode", choices=("stretch", "center-crop", "letterbox"), default="stretch")
    parser.add_argument("--clip-length", type=int, default=8)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--start-sec", type=float, default=0.0)
    parser.add_argument(
        "--allow-partial-flow",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Use cases with incomplete flow PGT for other available tasks.",
    )
    parser.add_argument("--output-json", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.max_frames is not None and args.max_frames <= 0:
        raise SystemExit("--max-frames must be positive when supplied.")
    if args.start_sec < 0:
        raise SystemExit("--start-sec cannot be negative.")
    if args.clip_length <= 0:
        raise SystemExit("--clip-length must be positive.")
    cases = parse_case_list(args.cases)
    device = _resolve_device(args.device)
    model, checkpoint = load_model_checkpoint(args.checkpoint, device)
    expected_preprocessing = checkpoint.get("preprocessing", {})
    for key, actual in (
        ("size", args.size),
        ("target_fps", args.target_fps),
        ("resize_mode", args.resize_mode),
    ):
        expected = expected_preprocessing.get(key)
        if expected is not None and expected != actual:
            raise ValueError(
                f"Checkpoint preprocessing {key}={expected!r} does not match "
                f"requested {actual!r}."
            )
    result = evaluate_cases(
        model,
        cases,
        dataset_root=args.dataset_root,
        video_root=args.video_root,
        device=device,
        size=args.size,
        target_fps=args.target_fps,
        resize_mode=args.resize_mode,
        clip_length=args.clip_length,
        max_frames=args.max_frames,
        start_sec=args.start_sec,
        depth_scale=float(checkpoint["depth_scale"]),
        loss_weights=checkpoint.get("loss_weights"),
        allow_partial_flow=(
            bool(checkpoint.get("allow_partial_flow", False))
            if args.allow_partial_flow is None
            else args.allow_partial_flow
        ),
        unannotated_transition_weight=float(
            checkpoint.get("unannotated_transition_weight", 1.0)
        ),
        phase_class_weights=checkpoint.get("phase_class_weights"),
    )
    result["model_variant"] = checkpoint.get("model_variant", "original")
    rendered = json.dumps(result, indent=2, allow_nan=True)
    print(rendered)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(rendered + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
