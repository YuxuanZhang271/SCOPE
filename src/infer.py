"""Streaming SCOPE inference for an input video and trained checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from src.engine import load_model_checkpoint
from src.preprocess.common import ChunkedH5Writer, iter_video_samples, sha256_file, video_metadata


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the causal SCOPE model and save chunked HDF5 predictions."
    )
    parser.add_argument("--input-video", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--target-fps", type=int, default=30)
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--start-sec", type=float, default=0.0)
    parser.add_argument(
        "--resize-mode",
        choices=("stretch", "center-crop", "letterbox"),
        default="stretch",
    )
    parser.add_argument("--chunk-size", type=int, default=64)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--decode-threads", type=int, default=4)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Resume complete output chunks if the run manifest matches.",
    )
    return parser


def _resolve_device(name: str) -> torch.device:
    device = torch.device(name)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable.")
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise RuntimeError(f"Requested CUDA device {device} is unavailable.")
        torch.cuda.set_device(device)
    return device


def _prediction_row(predictions, sample, *, num_classes: int) -> dict:
    semantic_ids = predictions["semseg_logits"].argmax(dim=1)[0].cpu().numpy()
    id_dtype = np.uint8 if num_classes <= 256 else np.uint16
    semseg_id = semantic_ids.astype(id_dtype)
    depth = predictions["depth"][0, 0]
    flow = predictions["flow_backward_pixels_lowres"][0]
    visibility = predictions["flow_visibility"][0, 0]
    phase = predictions["phase_logits"].softmax(dim=1)[0]
    return {
        "target_index": np.asarray(sample.target_index, dtype=np.int64),
        "source_frame": np.asarray(sample.source_index, dtype=np.int64),
        "target_time_sec": np.asarray(sample.target_time, dtype=np.float64),
        "source_time_sec": np.asarray(sample.source_time, dtype=np.float64),
        "semseg_id": semseg_id,
        "depth": depth.float().cpu().numpy().astype(np.float16),
        "flow_backward_pixels": flow.float().cpu().numpy().astype(np.float16),
        "flow_visibility": np.rint(
            visibility.float().cpu().numpy().clip(0, 1) * 255
        ).astype(np.uint8),
        "phase_probabilities": phase.float().cpu().numpy().astype(np.float16),
        "image_name": np.asarray(
            f"{sample.source_index:08d}".encode("utf-8"), dtype="S32"
        ),
    }


def run_inference(args: argparse.Namespace) -> int:
    if not args.input_video.is_file():
        raise FileNotFoundError(f"Input video not found: {args.input_video}")
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")
    if args.target_fps <= 0 or args.size <= 0 or args.chunk_size <= 0:
        raise ValueError("target_fps, size, and chunk_size must be positive.")
    if args.start_sec < 0:
        raise ValueError("--start-sec cannot be negative.")
    if args.max_frames is not None and args.max_frames <= 0:
        raise ValueError("--max-frames must be positive when supplied.")
    if args.decode_threads <= 0:
        raise ValueError("--decode-threads must be positive.")
    if Path(args.output).suffix.lower() not in (".h5", ".hdf5"):
        raise ValueError("--output must end in .h5 or .hdf5.")

    device = _resolve_device(args.device)
    model, checkpoint = load_model_checkpoint(args.checkpoint, device)
    config = model.config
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
    metadata = video_metadata(args.input_video)
    run_config = {
        "format": "scope_student_video_predictions_v1",
        "checkpoint_sha256": sha256_file(args.checkpoint),
        "input_video": str(args.input_video),
        "source_fps": metadata["fps"],
        "target_fps": args.target_fps,
        "start_sec": args.start_sec,
        "input_size": args.size,
        "resize_mode": args.resize_mode,
        "color_order": "RGB",
        "input_scale": "float32 [0,1]",
        "num_classes": config.num_classes,
        "num_phases": config.num_phases,
        "model_variant": checkpoint.get("model_variant", "original"),
        "semantic_names": checkpoint.get("semantic_names", []),
        "phase_names": checkpoint.get("phase_names", []),
        "depth_scale": checkpoint.get("depth_scale"),
        "depth_representation": "dimensionless relative-depth ratio",
        "chunk_size": args.chunk_size,
        "max_frames": args.max_frames,
        "amp": bool(args.amp),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    model.eval()
    state = None
    rows = []
    chunk_index = 0
    frame_count = 0
    amp_enabled = args.amp and device.type == "cuda"

    def flush(writer, row_buffer):
        nonlocal chunk_index
        if not row_buffer:
            return
        if writer.is_complete(chunk_index):
            chunk_index += 1
            return
        arrays = {
            key: np.stack([row[key] for row in row_buffer], axis=0)
            for key in row_buffer[0]
        }
        writer.write_chunk(chunk_index, arrays)
        chunk_index += 1

    with ChunkedH5Writer(args.output, run_config, resume=args.resume) as writer:
        try:
            for sample in iter_video_samples(
                args.input_video,
                target_fps=args.target_fps,
                size=args.size,
                resize_mode=args.resize_mode,
                start_target_index=int(round(args.start_sec * args.target_fps)),
                max_frames=args.max_frames,
                decode_threads=args.decode_threads,
            ):
                rgb = cv2.cvtColor(sample.frame, cv2.COLOR_BGR2RGB)
                image = (
                    torch.from_numpy(np.ascontiguousarray(rgb))
                    .permute(2, 0, 1)
                    .unsqueeze(0)
                    .to(device=device, dtype=torch.float32)
                    .div_(255.0)
                )
                with torch.inference_mode(), torch.autocast(
                    device_type=device.type,
                    dtype=torch.float16,
                    enabled=amp_enabled,
                ):
                    predictions, state = model(image, state, detach_state=True)
                rows.append(
                    _prediction_row(
                        predictions,
                        sample,
                        num_classes=config.num_classes,
                    )
                )
                frame_count += 1
                if len(rows) >= args.chunk_size:
                    flush(writer, rows)
                    rows = []
            flush(writer, rows)
        finally:
            state = None

    print(
        f"Inference complete: {frame_count} frame(s) from "
        f"{args.input_video.name} -> {args.output}"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    return run_inference(build_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
