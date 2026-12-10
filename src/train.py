"""Train SCOPE on chronological, partially supervised case streams."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch

from src.data import CaseFrameStream
from src.dataset_cases import validate_case_selection
from src.engine import (
    compute_multitask_losses,
    estimate_depth_scale,
    iter_case_clip_batches,
    model_config_dict,
    pack_clip_batch,
    parse_case_list,
    validate_case_split,
)
from src.model import SCOPEModelConfig, SCOPEPerceptionModel
from src.phase_labels import NUM_PHASES, PHASE_NAMES
from src.preprocess.common import (
    DEFAULT_DATASET_ROOT,
    DEFAULT_VIDEO_ROOT,
    video_metadata,
)
from src.semantic_labels import (
    NUM_SEMANTIC_CLASSES,
    SEMANTIC_MAP_VERSION,
    SEMANTIC_NAMES,
    write_or_validate_semantic_manifest,
)


TRAIN_LOSS_NAMES = ("semseg", "depth", "flow", "visibility", "phase", "total")
TRAIN_CSV_FIELDS = [
    "epoch",
    "global_step",
    "epoch_step",
    "window_steps",
    "batch_size",
    "train_clips",
    *(f"train_{name}" for name in TRAIN_LOSS_NAMES),
    "step_seconds_mean",
    "steps_per_second",
    "elapsed_seconds",
    "estimated_train_remaining_seconds",
    "learning_rate",
]
VAL_METRIC_NAMES = (
    "semseg",
    "depth",
    "flow",
    "visibility",
    "phase",
    "total",
    "semseg_miou_fg",
    "semseg_accuracy",
    "semseg_macro_f1_fg",
    "phase_miou",
    "phase_accuracy",
    "phase_macro_f1",
    "depth_abs_log_error",
    "flow_epe_px",
    "visibility_accuracy",
    "frames",
    "phase_annotated_frames",
)
VAL_CSV_FIELDS = [
    "validation_kind",
    "epoch",
    "global_step",
    "validation_seconds",
    "best_val_loss",
    "epochs_without_improvement",
    *(f"val_{name}" for name in VAL_METRIC_NAMES),
]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Train the SCOPE student on native-rate video clips. Dense "
            "semseg/depth targets are applied only where present."
        )
    )
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--video-root", type=Path, default=DEFAULT_VIDEO_ROOT)
    parser.add_argument(
        "--train-cases",
        default="S01,S02,S03,S04,S06,S08",
        help="Comma-separated case IDs; split by case, never by frame.",
    )
    parser.add_argument("--val-cases", default="S07")
    parser.add_argument("--test-cases", default="S05")
    parser.add_argument(
        "--epochs",
        type=int,
        default=100,
        help="Maximum epochs; validation early stopping may end training sooner.",
    )
    parser.add_argument(
        "--early-stopping-patience",
        type=int,
        default=3,
        help="Stop after this many consecutive full validation checks without improvement.",
    )
    parser.add_argument(
        "--early-stopping-min-delta",
        type=float,
        default=0.0,
        help="Minimum validation-loss decrease counted as an improvement.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Number of independent clips per optimizer step.",
    )
    parser.add_argument(
        "--val-every-steps",
        type=int,
        default=500,
        help="Run capped validation and update last.pt at this optimizer-step interval.",
    )
    parser.add_argument(
        "--log-every-steps",
        type=int,
        default=100,
        help="Write a rolling training-loss row to train_metrics.csv at this interval.",
    )
    parser.add_argument(
        "--periodic-val-frames",
        type=int,
        default=512,
        help="Frames per periodic validation per case; 0 means validate full cases.",
    )
    parser.add_argument(
        "--periodic-val-start-sec",
        type=float,
        default=0.0,
        help="Start time for periodic validation windows.",
    )
    parser.add_argument("--clip-length", type=int, default=8)
    parser.add_argument("--start-sec", type=float, default=0.0)
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional per-case cap for pilot runs; default processes full videos.",
    )
    parser.add_argument("--max-steps-per-epoch", type=int, default=None)
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--target-fps", type=int, default=30)
    parser.add_argument(
        "--resize-mode",
        choices=("stretch", "center-crop", "letterbox"),
        default="stretch",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--depth-scale", type=float, default=None)
    parser.add_argument("--semseg-weight", type=float, default=1.0)
    parser.add_argument("--depth-weight", type=float, default=0.25)
    parser.add_argument("--flow-weight", type=float, default=1.0)
    parser.add_argument("--visibility-weight", type=float, default=0.1)
    parser.add_argument("--phase-weight", type=float, default=0.5)
    parser.add_argument(
        "--run-name",
        default=None,
        help="Optional subdirectory name under --run-dir.",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=Path("./checkpoints/"),
    )
    parser.add_argument("--resume", type=Path, default=None)
    return parser


def _resolve_device(name: str) -> torch.device:
    device = torch.device(name)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable.")
        index = 0 if device.index is None else device.index
        if index >= torch.cuda.device_count():
            raise RuntimeError(
                f"Requested {device}, but only {torch.cuda.device_count()} "
                "CUDA device(s) are visible."
            )
        torch.cuda.set_device(index)
    return device


def _atomic_save(checkpoint: dict, path: Path) -> None:
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(checkpoint, temporary_path)
    temporary_path.replace(path)


def _append_csv_row(path: Path, fieldnames: list[str], row: dict) -> None:
    path = Path(path)
    needs_header = not path.is_file() or path.stat().st_size == 0
    with path.open("a", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
        if needs_header:
            writer.writeheader()
        writer.writerow({name: row.get(name) for name in fieldnames})
        stream.flush()


def _truncate_csv_after_step(
    path: Path,
    global_step: int,
    *,
    drop_full_validation_at_step: bool = False,
) -> None:
    """Remove log rows newer than a resumed checkpoint's saved update."""

    path = Path(path)
    if not path.is_file() or path.stat().st_size == 0:
        return
    with path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        fieldnames = reader.fieldnames
        if not fieldnames or "global_step" not in fieldnames:
            return
        rows = list(reader)
    kept_rows = []
    for row in rows:
        row_step = int(row["global_step"])
        if row_step > global_step:
            continue
        if (
            drop_full_validation_at_step
            and row_step == global_step
            and row.get("validation_kind") == "full"
        ):
            continue
        kept_rows.append(row)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(kept_rows)
        stream.flush()
    temporary_path.replace(path)


def _estimate_case_steps(
    case_name: str,
    *,
    video_root: Path,
    target_fps: int,
    start_sec: float,
    max_frames: int | None,
    clip_length: int,
    batch_size: int,
) -> int:
    """Estimate one case's optimizer steps without decoding its video."""

    start_target_index = int(round(start_sec * target_fps))
    metadata = video_metadata(Path(video_root) / f"{case_name}.mp4")
    frame_count = int(metadata["frame_count"])
    if frame_count <= 0:
        return 0
    source_fps = Fraction(str(metadata["fps"])).limit_denominator(100_000)
    # Match the sampler's nearest-source-frame rule, including half-up
    # rounding at the end of each constant-frame-rate video.
    target_count = math.ceil(
        Fraction(2 * frame_count - 1, 2) * target_fps / source_fps
    )
    selected_frames = max(0, target_count - start_target_index)
    if max_frames is not None:
        selected_frames = min(selected_frames, max_frames)
    full_clips, tail_frames = divmod(selected_frames, clip_length)
    steps = (full_clips + batch_size - 1) // batch_size
    return steps + int(bool(tail_frames))


def _estimate_epoch_steps(
    train_cases: list[str],
    *,
    video_root: Path,
    target_fps: int,
    start_sec: float,
    max_frames: int | None,
    clip_length: int,
    batch_size: int,
) -> int:
    """Estimate optimizer steps for all cases without decoding their videos."""

    return sum(
        _estimate_case_steps(
            case_name,
            video_root=video_root,
            target_fps=target_fps,
            start_sec=start_sec,
            max_frames=max_frames,
            clip_length=clip_length,
            batch_size=batch_size,
        )
        for case_name in train_cases
    )


def update_early_stopping(
    current_loss: float,
    best_loss: float,
    epochs_without_improvement: int,
    *,
    min_delta: float = 0.0,
) -> tuple[float, int, bool]:
    """Update full-validation-loss patience state for one completed epoch."""

    if not np.isfinite(current_loss):
        raise ValueError("Validation loss must be finite for early stopping.")
    if epochs_without_improvement < 0:
        raise ValueError("epochs_without_improvement cannot be negative.")
    if not np.isfinite(min_delta) or min_delta < 0:
        raise ValueError("min_delta must be finite and nonnegative.")
    if current_loss < best_loss - min_delta:
        return current_loss, 0, True
    return best_loss, epochs_without_improvement + 1, False


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.epochs <= 0 or args.clip_length <= 0 or args.batch_size <= 0:
        raise SystemExit(
            "--epochs, --clip-length, and --batch-size must be positive."
        )
    if args.val_every_steps <= 0 or args.log_every_steps <= 0:
        raise SystemExit("--val-every-steps and --log-every-steps must be positive.")
    if args.periodic_val_frames < 0:
        raise SystemExit("--periodic-val-frames cannot be negative.")
    if args.periodic_val_start_sec < 0:
        raise SystemExit("--periodic-val-start-sec cannot be negative.")
    if args.size <= 0 or args.target_fps <= 0:
        raise SystemExit("--size and --target-fps must be positive.")
    if args.early_stopping_patience <= 0:
        raise SystemExit("--early-stopping-patience must be positive.")
    if (
        not np.isfinite(args.early_stopping_min_delta)
        or args.early_stopping_min_delta < 0
    ):
        raise SystemExit(
            "--early-stopping-min-delta must be finite and nonnegative."
        )
    if args.max_frames is not None and args.max_frames <= 0:
        raise SystemExit("--max-frames must be positive when supplied.")
    if args.start_sec < 0:
        raise SystemExit("--start-sec cannot be negative.")
    if args.max_steps_per_epoch is not None and args.max_steps_per_epoch <= 0:
        raise SystemExit("--max-steps-per-epoch must be positive.")
    if args.learning_rate <= 0 or args.weight_decay < 0 or args.grad_clip <= 0:
        raise SystemExit("Invalid optimizer settings.")

    try:
        train_cases = parse_case_list(args.train_cases)
        val_cases = parse_case_list(args.val_cases) if args.val_cases else []
        test_cases = parse_case_list(args.test_cases) if args.test_cases else []
        validate_case_split(train_cases, val_cases, test_cases)
        validate_case_selection(
            args.dataset_root,
            train_cases + val_cases + test_cases,
            operation="training split",
        )
    except ValueError as error:
        raise SystemExit(str(error)) from error

    for case_name in train_cases + val_cases + test_cases:
        if not (args.dataset_root / case_name / "images").is_dir():
            raise SystemExit(f"Case/images not found: {args.dataset_root / case_name}")
        if not (args.video_root / f"{case_name}.mp4").is_file():
            raise SystemExit(f"Video not found: {args.video_root / f'{case_name}.mp4'}")
    write_or_validate_semantic_manifest(args.dataset_root)

    device = _resolve_device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    model_config = SCOPEModelConfig(num_classes=NUM_SEMANTIC_CLASSES)
    model = SCOPEPerceptionModel(model_config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    scaler = torch.amp.GradScaler(
        "cuda", enabled=args.amp and device.type == "cuda"
    )
    start_epoch = 0
    global_step = 0
    best_val_loss = float("inf")
    epochs_without_improvement = 0
    resume_state = None
    run_elapsed_before = 0.0
    resume_checkpoint = None
    if args.resume is not None:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=True)
        if checkpoint.get("model_config") != model_config_dict(model_config):
            raise ValueError("Resume checkpoint model_config does not match this run.")
        if tuple(checkpoint.get("semantic_names", ())) != SEMANTIC_NAMES:
            raise ValueError("Resume checkpoint semantic map does not match this run.")
        expected_preprocessing = checkpoint.get("preprocessing", {})
        requested_preprocessing = {
            "size": args.size,
            "target_fps": args.target_fps,
            "resize_mode": args.resize_mode,
        }
        for key, value in requested_preprocessing.items():
            saved_value = expected_preprocessing.get(key)
            if saved_value is not None and saved_value != value:
                raise ValueError(
                    f"Resume checkpoint preprocessing {key}={saved_value!r} "
                    f"does not match requested {value!r}."
                )
        epoch_complete = bool(checkpoint.get("epoch_complete", True))
        run_elapsed_before = float(
            checkpoint.get("run_elapsed_seconds", 0.0)
        )
        if not epoch_complete:
            if int(checkpoint.get("batch_size", args.batch_size)) != args.batch_size:
                raise ValueError(
                    "Batch size cannot change when resuming a partial epoch."
                )
            if int(checkpoint.get("clip_length", args.clip_length)) != args.clip_length:
                raise ValueError(
                    "Clip length cannot change when resuming a partial epoch."
                )
            if tuple(checkpoint.get("train_cases", ())) != tuple(train_cases):
                raise ValueError(
                    "Training cases cannot change when resuming a partial epoch."
                )
            resume_state = checkpoint.get("resume_state")
            if not isinstance(resume_state, dict):
                raise ValueError(
                    "Partial checkpoint is missing its resumable data cursor."
                )
            start_epoch = int(checkpoint.get("epoch", 0)) - 1
        else:
            start_epoch = int(checkpoint.get("epoch", 0))
        model.load_state_dict(checkpoint["model_state"], strict=True)
        if "optimizer_state" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state"])
        if "scaler_state" in checkpoint:
            scaler.load_state_dict(checkpoint["scaler_state"])
        global_step = int(checkpoint.get("global_step", 0))
        saved_best_val_loss = checkpoint.get("best_val_loss")
        if saved_best_val_loss is not None:
            best_val_loss = float(saved_best_val_loss)
            epochs_without_improvement = int(
                checkpoint.get("epochs_without_improvement", 0)
            )
        saved_patience = checkpoint.get("early_stopping_patience")
        if (
            saved_patience is not None
            and int(saved_patience) != args.early_stopping_patience
        ):
            raise ValueError(
                "Resume checkpoint early-stopping patience does not match this run."
            )
        saved_min_delta = checkpoint.get("early_stopping_min_delta")
        if (
            saved_min_delta is not None
            and float(saved_min_delta) != args.early_stopping_min_delta
        ):
            raise ValueError(
                "Resume checkpoint early-stopping min_delta does not match this run."
            )
        resume_settings = {
            "val_every_steps": args.val_every_steps,
            "log_every_steps": args.log_every_steps,
            "periodic_val_frames": args.periodic_val_frames,
            "periodic_val_start_sec": args.periodic_val_start_sec,
            "max_frames": args.max_frames,
            "max_steps_per_epoch": args.max_steps_per_epoch,
            "start_sec": args.start_sec,
        }
        for key, requested_value in resume_settings.items():
            saved_value = checkpoint.get(key)
            if saved_value is not None and saved_value != requested_value:
                raise ValueError(
                    f"Resume checkpoint {key}={saved_value!r} does not match "
                    f"requested {requested_value!r}."
                )
        resume_checkpoint = checkpoint

    depth_scale = (
        float(args.depth_scale)
        if args.depth_scale is not None
        else (
            float(resume_checkpoint["depth_scale"])
            if resume_checkpoint is not None
            else estimate_depth_scale(args.dataset_root, train_cases)
        )
    )
    if depth_scale <= 0:
        raise SystemExit("--depth-scale must be positive.")
    loss_weights = {
        "semseg": args.semseg_weight,
        "depth": args.depth_weight,
        "flow": args.flow_weight,
        "visibility": args.visibility_weight,
        "phase": args.phase_weight,
    }
    if any(value < 0 for value in loss_weights.values()):
        raise SystemExit("Loss weights must be nonnegative.")

    run_dir = Path(args.run_dir)
    if args.run_name:
        run_dir = run_dir / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    if resume_state is not None:
        _truncate_csv_after_step(
            run_dir / "train_metrics.csv", global_step
        )
        _truncate_csv_after_step(
            run_dir / "val_metrics.csv",
            global_step,
            drop_full_validation_at_step=True,
        )
    amp_enabled = args.amp and device.type == "cuda"
    from tqdm import tqdm

    case_steps = {
        case_name: _estimate_case_steps(
            case_name,
            video_root=args.video_root,
            target_fps=args.target_fps,
            start_sec=args.start_sec,
            max_frames=args.max_frames,
            clip_length=args.clip_length,
            batch_size=args.batch_size,
        )
        for case_name in train_cases
    }
    epoch_total_steps = sum(case_steps.values())
    if args.max_steps_per_epoch is not None:
        epoch_total_steps = min(epoch_total_steps, args.max_steps_per_epoch)
    if not val_cases:
        print("No validation cases supplied; early stopping is disabled.")

    def make_checkpoint(
        *,
        epoch_number: int,
        epoch_complete: bool,
        current_resume_state: dict | None,
        elapsed_seconds: float,
    ) -> dict:
        return {
            "format": "scope_student_checkpoint_v2",
            "epoch": epoch_number,
            "epoch_complete": epoch_complete,
            "resume_state": current_resume_state,
            "run_elapsed_seconds": elapsed_seconds,
            "global_step": global_step,
            "batch_size": args.batch_size,
            "clip_length": args.clip_length,
            "estimated_total_steps_per_epoch": epoch_total_steps,
            "val_every_steps": args.val_every_steps,
            "log_every_steps": args.log_every_steps,
            "periodic_val_frames": args.periodic_val_frames,
            "periodic_val_start_sec": args.periodic_val_start_sec,
            "max_frames": args.max_frames,
            "max_steps_per_epoch": args.max_steps_per_epoch,
            "start_sec": args.start_sec,
            "model_config": model_config_dict(model_config),
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scaler_state": scaler.state_dict(),
            "best_val_loss": best_val_loss if val_cases else None,
            "epochs_without_improvement": (
                epochs_without_improvement if val_cases else 0
            ),
            "early_stopping_patience": args.early_stopping_patience,
            "early_stopping_min_delta": args.early_stopping_min_delta,
            "depth_scale": depth_scale,
            "loss_weights": loss_weights,
            "train_cases": train_cases,
            "val_cases": val_cases,
            "test_cases": test_cases,
            "semantic_names": list(SEMANTIC_NAMES),
            "semantic_map_version": SEMANTIC_MAP_VERSION,
            "semantic_id_map": {
                str(class_id): class_id for class_id in range(NUM_SEMANTIC_CLASSES)
            },
            "phase_names": list(PHASE_NAMES),
            "preprocessing": {
                "size": args.size,
                "target_fps": args.target_fps,
                "resize_mode": args.resize_mode,
                "color_order": "RGB",
                "input_scale": "float32 [0,1]",
            },
        }

    def write_validation_row(
        *,
        kind: str,
        epoch_number: int,
        step: int,
        summary: dict,
        seconds: float,
    ) -> None:
        row = {
            "validation_kind": kind,
            "epoch": epoch_number,
            "global_step": step,
            "validation_seconds": round(seconds, 3),
            "best_val_loss": best_val_loss if val_cases else None,
            "epochs_without_improvement": (
                epochs_without_improvement if val_cases else None
            ),
        }
        row.update(
            {f"val_{name}": summary.get(name) for name in VAL_METRIC_NAMES}
        )
        _append_csv_row(run_dir / "val_metrics.csv", VAL_CSV_FIELDS, row)

    def write_train_window(
        *,
        epoch_number: int,
        epoch_step: int,
        window_loss_sums: dict[str, float],
        window_steps: int,
        window_clips: int,
        window_step_seconds: float,
        epoch_step_seconds: float,
        elapsed_seconds: float,
    ) -> None:
        if window_steps <= 0 or window_clips <= 0:
            return
        mean_step_seconds = window_step_seconds / window_steps
        remaining_steps = max(0, epoch_total_steps - epoch_step) + max(
            0, args.epochs - epoch_number
        ) * epoch_total_steps
        mean_epoch_step_seconds = epoch_step_seconds / max(epoch_step, 1)
        row = {
            "epoch": epoch_number,
            "global_step": global_step,
            "epoch_step": epoch_step,
            "window_steps": window_steps,
            "batch_size": args.batch_size,
            "train_clips": window_clips,
            "step_seconds_mean": round(mean_step_seconds, 4),
            "steps_per_second": round(
                window_steps / max(window_step_seconds, 1e-9), 4
            ),
            "elapsed_seconds": round(elapsed_seconds, 3),
            "estimated_train_remaining_seconds": round(
                remaining_steps * mean_epoch_step_seconds, 3
            ),
            "learning_rate": optimizer.param_groups[0]["lr"],
        }
        row.update(
            {
                f"train_{name}": window_loss_sums.get(name, 0.0) / window_clips
                for name in TRAIN_LOSS_NAMES
            }
        )
        _append_csv_row(run_dir / "train_metrics.csv", TRAIN_CSV_FIELDS, row)

    session_started = time.perf_counter()
    for epoch in range(start_epoch, args.epochs):
        continuing_partial_epoch = resume_state is not None and epoch == start_epoch
        saved_state = resume_state if continuing_partial_epoch else {}
        epoch_started = time.perf_counter()
        epoch_elapsed_before = float(saved_state.get("epoch_elapsed_seconds", 0.0))
        model.train()
        if continuing_partial_epoch:
            case_order = list(saved_state["case_order"])
        else:
            case_order = list(train_cases)
            random.Random(args.seed + epoch).shuffle(case_order)
        loss_sums = dict(saved_state.get("loss_sums", {}))
        step_count = int(saved_state.get("step_count", 0))
        clips_seen = int(saved_state.get("clips_seen", 0))
        step_time_sum = float(saved_state.get("step_time_sum", 0.0))
        periodic_validation_seconds = float(
            saved_state.get("periodic_validation_seconds", 0.0)
        )
        window_loss_sums = dict(saved_state.get("window_loss_sums", {}))
        window_steps = int(saved_state.get("window_steps", 0))
        window_clips = int(saved_state.get("window_clips", 0))
        window_step_seconds = float(saved_state.get("window_step_seconds", 0.0))
        resume_case_index = int(saved_state.get("next_case_index", 0))
        resume_batch_index = int(saved_state.get("next_batch_index", 0))
        last_step_end = time.perf_counter()
        progress = tqdm(
            total=epoch_total_steps,
            initial=step_count,
            desc=f"Epoch {epoch + 1}/{args.epochs}",
            unit="step",
            dynamic_ncols=True,
        )
        try:
            for case_index, case_name in enumerate(case_order):
                if case_index < resume_case_index:
                    continue
                if (
                    args.max_steps_per_epoch is not None
                    and step_count >= args.max_steps_per_epoch
                ):
                    break
                progress.set_description(
                    f"Epoch {epoch + 1}/{args.epochs} [{case_name}]"
                )
                with CaseFrameStream(
                    args.dataset_root,
                    args.video_root,
                    case_name,
                    size=args.size,
                    target_fps=args.target_fps,
                    resize_mode=args.resize_mode,
                ) as stream:
                    for case_batch_index, clip_batch in enumerate(
                        iter_case_clip_batches(
                        stream,
                        clip_length=args.clip_length,
                        batch_size=args.batch_size,
                        max_frames=args.max_frames,
                        start_sec=args.start_sec,
                        )
                    ):
                        if (
                            case_index == resume_case_index
                            and case_batch_index < resume_batch_index
                        ):
                            continue
                        if (
                            args.max_steps_per_epoch is not None
                            and step_count >= args.max_steps_per_epoch
                        ):
                            break
                        images, targets = pack_clip_batch(
                            clip_batch, device=device, image_size=args.size
                        )
                        optimizer.zero_grad(set_to_none=True)
                        with torch.autocast(
                            device_type=device.type,
                            dtype=torch.float16,
                            enabled=amp_enabled,
                        ):
                            predictions, _ = model.forward_clip(
                                images,
                                detach_every=args.clip_length,
                            )
                            losses = compute_multitask_losses(
                                predictions,
                                targets,
                                depth_scale=depth_scale,
                                loss_weights=loss_weights,
                            )
                        if not torch.isfinite(losses["total"]).item():
                            raise FloatingPointError(
                                f"Non-finite training loss at {case_name}, "
                                f"epoch {epoch + 1}, step {global_step}."
                            )
                        scaler.scale(losses["total"]).backward()
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(
                            model.parameters(), max_norm=args.grad_clip
                        )
                        scaler.step(optimizer)
                        scaler.update()

                        batch_clip_count = len(clip_batch)
                        for name, value in losses.items():
                            scalar = float(value.detach().cpu())
                            loss_sums[name] = (
                                loss_sums.get(name, 0.0)
                                + scalar * batch_clip_count
                            )
                            window_loss_sums[name] = (
                                window_loss_sums.get(name, 0.0)
                                + scalar * batch_clip_count
                            )
                        clips_seen += batch_clip_count
                        step_count += 1
                        window_steps += 1
                        window_clips += batch_clip_count
                        global_step += 1
                        step_end = time.perf_counter()
                        step_seconds = step_end - last_step_end
                        step_time_sum += step_seconds
                        window_step_seconds += step_seconds
                        last_step_end = step_end
                        progress.set_postfix(
                            global_step=global_step,
                            train_loss=f"{loss_sums['total'] / clips_seen:.4f}",
                            step_s=f"{step_seconds:.2f}",
                            lr=f"{optimizer.param_groups[0]['lr']:.2e}",
                            refresh=False,
                        )
                        progress.update(1)

                        elapsed_seconds = run_elapsed_before + (
                            time.perf_counter() - session_started
                        )
                        if global_step % args.log_every_steps == 0:
                            write_train_window(
                                epoch_number=epoch + 1,
                                epoch_step=step_count,
                                window_loss_sums=window_loss_sums,
                                window_steps=window_steps,
                                window_clips=window_clips,
                                window_step_seconds=window_step_seconds,
                                epoch_step_seconds=step_time_sum,
                                elapsed_seconds=elapsed_seconds,
                            )
                            window_loss_sums = {}
                            window_steps = 0
                            window_clips = 0
                            window_step_seconds = 0.0

                        next_case_index = case_index
                        next_batch_index = case_batch_index + 1
                        if next_batch_index >= case_steps[case_name]:
                            next_case_index += 1
                            next_batch_index = 0

                        if global_step % args.val_every_steps == 0:
                            partial_state = {
                                "case_order": case_order,
                                "next_case_index": next_case_index,
                                "next_batch_index": next_batch_index,
                                "loss_sums": loss_sums,
                                "step_count": step_count,
                                "clips_seen": clips_seen,
                                "step_time_sum": step_time_sum,
                                "epoch_elapsed_seconds": epoch_elapsed_before
                                + (time.perf_counter() - epoch_started),
                                "periodic_validation_seconds": (
                                    periodic_validation_seconds
                                ),
                                "window_loss_sums": window_loss_sums,
                                "window_steps": window_steps,
                                "window_clips": window_clips,
                                "window_step_seconds": window_step_seconds,
                            }
                            if val_cases:
                                periodic_frames = (
                                    None
                                    if args.periodic_val_frames == 0
                                    else args.periodic_val_frames
                                )
                                progress.write(
                                    f"Step {global_step}: periodic validation "
                                    f"({periodic_frames or 'full'} frames/case)."
                                )
                                from src.evaluate import evaluate_cases

                                model.eval()
                                validation_started = time.perf_counter()
                                try:
                                    periodic_summary = evaluate_cases(
                                        model,
                                        val_cases,
                                        dataset_root=args.dataset_root,
                                        video_root=args.video_root,
                                        device=device,
                                        size=args.size,
                                        target_fps=args.target_fps,
                                        resize_mode=args.resize_mode,
                                        clip_length=args.clip_length,
                                        max_frames=periodic_frames,
                                        start_sec=args.periodic_val_start_sec,
                                        depth_scale=depth_scale,
                                        loss_weights=loss_weights,
                                    )
                                finally:
                                    model.train()
                                periodic_seconds = (
                                    time.perf_counter() - validation_started
                                )
                                periodic_validation_seconds += periodic_seconds
                                write_validation_row(
                                    kind="periodic",
                                    epoch_number=epoch + 1,
                                    step=global_step,
                                    summary=periodic_summary,
                                    seconds=periodic_seconds,
                                )
                                progress.write(
                                    f"Step {global_step}: periodic "
                                    f"val_total={periodic_summary['total']:.6f} "
                                    f"({periodic_seconds:.1f}s)."
                                )
                                progress.set_postfix(
                                    global_step=global_step,
                                    train_loss=f"{loss_sums['total'] / clips_seen:.4f}",
                                    val_loss=f"{periodic_summary['total']:.4f}",
                                    lr=f"{optimizer.param_groups[0]['lr']:.2e}",
                                )
                                last_step_end = time.perf_counter()

                            partial_state["periodic_validation_seconds"] = (
                                periodic_validation_seconds
                            )
                            partial_state["epoch_elapsed_seconds"] = (
                                epoch_elapsed_before
                                + time.perf_counter()
                                - epoch_started
                            )
                            elapsed_at_checkpoint = run_elapsed_before + (
                                time.perf_counter() - session_started
                            )
                            _atomic_save(
                                make_checkpoint(
                                    epoch_number=epoch + 1,
                                    epoch_complete=False,
                                    current_resume_state=partial_state,
                                    elapsed_seconds=elapsed_at_checkpoint,
                                ),
                                run_dir / "last.pt",
                            )

                        if (
                            args.max_steps_per_epoch is not None
                            and step_count >= args.max_steps_per_epoch
                        ):
                            break
                    if (
                        args.max_steps_per_epoch is not None
                        and step_count >= args.max_steps_per_epoch
                    ):
                        break
        finally:
            progress.close()

        if step_count == 0:
            raise RuntimeError("No training clips were processed.")
        if window_steps:
            elapsed_seconds = run_elapsed_before + (
                time.perf_counter() - session_started
            )
            write_train_window(
                epoch_number=epoch + 1,
                epoch_step=step_count,
                window_loss_sums=window_loss_sums,
                window_steps=window_steps,
                window_clips=window_clips,
                window_step_seconds=window_step_seconds,
                epoch_step_seconds=step_time_sum,
                elapsed_seconds=elapsed_seconds,
            )
            window_loss_sums = {}
            window_steps = 0
            window_clips = 0
            window_step_seconds = 0.0

        train_seconds = step_time_sum
        train_summary = {
            f"train_{name}": value / clips_seen for name, value in loss_sums.items()
        }
        val_summary = {}
        full_validation_seconds = 0.0
        if val_cases:
            from src.evaluate import evaluate_cases

            model.eval()
            print(f"Epoch {epoch + 1}: full validation on {', '.join(val_cases)}...", flush=True)
            validation_started = time.perf_counter()
            try:
                val_summary = evaluate_cases(
                    model,
                    val_cases,
                    dataset_root=args.dataset_root,
                    video_root=args.video_root,
                    device=device,
                    size=args.size,
                    target_fps=args.target_fps,
                    resize_mode=args.resize_mode,
                    clip_length=args.clip_length,
                    max_frames=args.max_frames,
                    start_sec=args.start_sec,
                    depth_scale=depth_scale,
                    loss_weights=loss_weights,
                )
            finally:
                full_validation_seconds = (
                    time.perf_counter() - validation_started
                )
                model.train()

        improved = False
        should_stop = False
        if val_cases:
            val_loss = float(val_summary.get("total", float("inf")))
            if not np.isfinite(val_loss):
                raise FloatingPointError(
                    f"Non-finite validation loss at epoch {epoch + 1}."
                )
            (
                best_val_loss,
                epochs_without_improvement,
                improved,
            ) = update_early_stopping(
                val_loss,
                best_val_loss,
                epochs_without_improvement,
                min_delta=args.early_stopping_min_delta,
            )
            should_stop = (
                epochs_without_improvement >= args.early_stopping_patience
            )

        if val_cases:
            write_validation_row(
                kind="full",
                epoch_number=epoch + 1,
                step=global_step,
                summary=val_summary,
                seconds=full_validation_seconds,
            )

        epoch_seconds = epoch_elapsed_before + (
            time.perf_counter() - epoch_started
        )
        elapsed_seconds = run_elapsed_before + (
            time.perf_counter() - session_started
        )
        epochs_completed = epoch + 1
        epochs_remaining = (
            0 if should_stop else max(0, args.epochs - (epoch + 1))
        )
        estimated_remaining_seconds = (
            elapsed_seconds / epochs_completed * epochs_remaining
        )
        record = {
            "epoch": epoch + 1,
            "global_step": global_step,
            "train_steps": step_count,
            "estimated_steps_this_epoch": epoch_total_steps,
            "batch_size": args.batch_size,
            "train_clips": clips_seen,
            "depth_scale": depth_scale,
            "best_val_loss": best_val_loss if val_cases else None,
            "epochs_without_improvement": (
                epochs_without_improvement if val_cases else None
            ),
            "train_seconds": round(train_seconds, 3),
            "periodic_validation_seconds": round(
                periodic_validation_seconds, 3
            ),
            "full_validation_seconds": round(full_validation_seconds, 3),
            "validation_seconds": round(
                periodic_validation_seconds + full_validation_seconds, 3
            ),
            "epoch_seconds": round(epoch_seconds, 3),
            "step_seconds_mean": round(step_time_sum / step_count, 4),
            "steps_per_second": round(step_count / max(train_seconds, 1e-9), 4),
            "elapsed_seconds": round(elapsed_seconds, 3),
            "estimated_remaining_seconds": round(
                estimated_remaining_seconds, 3
            ),
            **train_summary,
            **{f"val_{key}": value for key, value in val_summary.items()},
        }
        final_elapsed_seconds = run_elapsed_before + (
            time.perf_counter() - session_started
        )
        checkpoint = make_checkpoint(
            epoch_number=epoch + 1,
            epoch_complete=True,
            current_resume_state=None,
            elapsed_seconds=final_elapsed_seconds,
        )
        _atomic_save(checkpoint, run_dir / "last.pt")
        if improved:
            _atomic_save(checkpoint, run_dir / "best.pt")
        with (run_dir / "metrics.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps(record, sort_keys=True) + "\n")
        print(json.dumps(record, sort_keys=True))
        if should_stop:
            print(
                "Early stopping after "
                f"{epochs_without_improvement} validation checks without "
                f"improvement; best val_total={best_val_loss:.6f}."
            )
            break
        resume_state = None

    print(f"Training finished. Checkpoints and metrics: {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
