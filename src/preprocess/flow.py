"""Generate dense RAFT flow with forward/backward visibility and confidence."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from .common import (
    PROJECT_ROOT,
    ChunkedH5Writer,
    add_common_video_args,
    iter_video_samples,
    matching_video_cases,
    print_video_dry_run,
    sha256_file,
    video_metadata,
)


class _RAFTArguments(argparse.Namespace):
    """RAFT's older implementation tests membership on its args namespace."""

    def __contains__(self, key: str) -> bool:
        return hasattr(self, key)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Generate bidirectional RAFT PGT and confidence-filtered backward "
            "flow in Gastro28_scope/Sxx/flow/pgt_v1.h5."
        )
    )
    add_common_video_args(parser)
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=PROJECT_ROOT / "third_party/RAFT/models/raft-things.pth",
    )
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--batch-pairs", type=int, default=2)
    parser.add_argument(
        "--amp",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use RAFT mixed-precision inference on CUDA.",
    )
    parser.add_argument("--fb-abs-threshold", type=float, default=1.0)
    parser.add_argument("--fb-rel-threshold", type=float, default=0.05)
    parser.add_argument(
        "--photo-threshold",
        type=float,
        default=0.15,
        help="Normalized RGB warp-error scale used for the confidence weight.",
    )
    parser.add_argument("--visibility-fraction", type=float, default=0.95)
    parser.add_argument("--output-name", default="pgt_v1.h5")
    return parser


def _resolve_device(name: str, torch):
    device = torch.device(name)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable.")
        index = 0 if device.index is None else device.index
        if index >= torch.cuda.device_count():
            raise RuntimeError(
                f"Requested {device}, but only {torch.cuda.device_count()} CUDA "
                "device(s) are visible."
            )
        torch.cuda.set_device(index)
    return device


def _load_model(checkpoint: Path, device, amp: bool, torch):
    if not checkpoint.is_file():
        raise FileNotFoundError(f"RAFT checkpoint not found: {checkpoint}")
    raft_root = PROJECT_ROOT / "third_party/RAFT"
    core_path = str(raft_root / "core")
    if core_path not in sys.path:
        sys.path.insert(0, core_path)
    from raft import RAFT

    args = _RAFTArguments(
        small=False,
        mixed_precision=bool(amp and device.type == "cuda"),
        alternate_corr=False,
        dropout=0.0,
    )
    model = RAFT(args)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if state and all(key.startswith("module.") for key in state):
        state = {key[len("module.") :]: value for key, value in state.items()}
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    return model


def _tensor_frames(samples, device, torch):
    import cv2

    rgb = np.stack(
        [cv2.cvtColor(sample.frame, cv2.COLOR_BGR2RGB) for sample in samples]
    )
    return torch.from_numpy(np.ascontiguousarray(rgb)).permute(0, 3, 1, 2).to(
        device=device, dtype=torch.float32
    )


def _warp(field, displacement, torch):
    import torch.nn.functional as F

    batch, _, height, width = field.shape
    yy, xx = torch.meshgrid(
        torch.arange(height, device=field.device, dtype=torch.float32),
        torch.arange(width, device=field.device, dtype=torch.float32),
        indexing="ij",
    )
    x = xx.unsqueeze(0) + displacement[:, 0]
    y = yy.unsqueeze(0) + displacement[:, 1]
    in_bounds = (
        (x >= 0)
        & (x <= width - 1)
        & (y >= 0)
        & (y <= height - 1)
    ).unsqueeze(1)
    grid_x = 2.0 * x / max(width - 1, 1) - 1.0
    grid_y = 2.0 * y / max(height - 1, 1) - 1.0
    grid = torch.stack((grid_x, grid_y), dim=-1)
    warped = F.grid_sample(
        field,
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    )
    return warped, in_bounds


def _consistency_targets(
    forward,
    backward,
    previous_valid,
    current_valid,
    previous_rgb,
    current_rgb,
    *,
    output_grid: int,
    fb_abs_threshold: float,
    fb_rel_threshold: float,
    photo_threshold: float,
    visibility_fraction: float,
    torch,
):
    import torch.nn.functional as F

    warped_forward, in_bounds = _warp(forward, backward, torch)
    warped_previous_valid, _ = _warp(previous_valid, backward, torch)
    error = torch.linalg.vector_norm(backward + warped_forward, dim=1, keepdim=True)
    magnitude = (
        torch.linalg.vector_norm(backward, dim=1, keepdim=True)
        + torch.linalg.vector_norm(warped_forward, dim=1, keepdim=True)
    )
    threshold = fb_abs_threshold + fb_rel_threshold * magnitude
    valid = (
        in_bounds
        & (current_valid > 0.5)
        & (warped_previous_valid > 0.99)
    )
    visible = valid & (error <= threshold)
    fb_confidence = torch.exp(-error / threshold.clamp_min(1e-6))
    warped_previous_rgb, _ = _warp(previous_rgb / 255.0, backward, torch)
    photo_error = (warped_previous_rgb - current_rgb / 255.0).abs().mean(
        dim=1, keepdim=True
    )
    photo_confidence = torch.exp(-photo_error / max(photo_threshold, 1e-6))
    confidence = fb_confidence * photo_confidence * valid.float()

    # SCOPE predicts flow on P3 (input stride 8); vectors remain in input pixels.
    backward_low = F.interpolate(
        backward, size=(output_grid, output_grid), mode="bilinear",
        align_corners=False,
    )
    visible_fraction = F.interpolate(
        visible.float(), size=(output_grid, output_grid), mode="area"
    )
    confidence_low = F.interpolate(
        confidence, size=(output_grid, output_grid), mode="area"
    )
    return (
        backward_low.float().cpu().numpy().astype(np.float16),
        (visible_fraction >= visibility_fraction)
        .cpu()
        .numpy()
        .astype(np.uint8),
        np.rint(confidence_low.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8),
    )


def _infer_pairs(
    model,
    pairs,
    *,
    device,
    args,
    torch,
):
    previous = _tensor_frames([pair[0] for pair in pairs], device, torch)
    current = _tensor_frames([pair[1] for pair in pairs], device, torch)
    previous_valid = torch.from_numpy(
        np.stack([pair[0].valid_mask for pair in pairs])[:, None]
    ).to(device=device, dtype=torch.float32)
    current_valid = torch.from_numpy(
        np.stack([pair[1].valid_mask for pair in pairs])[:, None]
    ).to(device=device, dtype=torch.float32)

    # First half estimates previous->current; second half current->previous.
    image1 = torch.cat((previous, current), dim=0)
    image2 = torch.cat((current, previous), dim=0)
    with torch.inference_mode():
        _, flow_up = model(
            image1,
            image2,
            iters=args.iters,
            test_mode=True,
        )
    count = len(pairs)
    forward = flow_up[:count].float()
    backward = flow_up[count:].float()
    grid = args.size // 8
    flow, visibility, confidence = _consistency_targets(
        forward,
        backward,
        previous_valid,
        current_valid,
        previous,
        current,
        output_grid=grid,
        fb_abs_threshold=args.fb_abs_threshold,
        fb_rel_threshold=args.fb_rel_threshold,
        photo_threshold=args.photo_threshold,
        visibility_fraction=args.visibility_fraction,
        torch=torch,
    )
    return flow, visibility, confidence


def _run_case(args, case_name: str, video_path: Path, model, device, torch) -> None:
    import tqdm

    metadata = video_metadata(video_path)
    output_path = Path(args.dataset_root) / case_name / "flow" / args.output_name
    config = {
        "format": "raft_bidirectional_backward_flow_pgt_v1",
        "case": case_name,
        "checkpoint_sha256": sha256_file(args.checkpoint),
        "checkpoint_name": args.checkpoint.name,
        "input_size": args.size,
        "output_grid": args.size // 8,
        "resize_mode": args.resize_mode,
        "video_decoder": "ffmpeg",
        "deinterlace_filter": (
            "bwdif=mode=send_frame:parity=auto:deint=interlaced"
        ),
        "source_fps": metadata["fps"],
        "target_fps": args.target_fps,
        "iterations": args.iters,
        "amp": args.amp,
        "fb_abs_threshold": args.fb_abs_threshold,
        "fb_rel_threshold": args.fb_rel_threshold,
        "photo_threshold": args.photo_threshold,
        "visibility_fraction": args.visibility_fraction,
        "chunk_size": args.chunk_size,
        "max_frames": args.max_frames,
        "flow_direction": "current_to_previous",
        "flow_units": "input_pixels",
        "dtype": "float16",
    }

    print(
        f"[{case_name}] Flow PGT -> {output_path} "
        f"(source {metadata['fps']:g} FPS, target {args.target_fps} FPS)"
    )
    with ChunkedH5Writer(output_path, config, resume=args.resume) as writer:
        pair_chunk = []
        chunk_index = 0
        previous_sample = None
        total_frames = None
        if metadata["frame_count"] > 0:
            total_frames = int(
                np.ceil(
                    int(metadata["frame_count"])
                    * args.target_fps
                    / float(metadata["fps"])
                )
            )
            if args.max_frames is not None:
                total_frames = min(total_frames, args.max_frames)
        progress = tqdm.tqdm(
            total=total_frames,
            desc=f"{case_name} flow",
            unit="frame",
            dynamic_ncols=True,
        )

        def flush(pairs) -> None:
            nonlocal chunk_index
            if not pairs:
                return
            if writer.is_complete(chunk_index):
                print(f"[{case_name}] resume: skipped flow chunk {chunk_index:06d}")
                chunk_index += 1
                return

            flow_parts = []
            visibility_parts = []
            confidence_parts = []
            for start in range(0, len(pairs), args.batch_pairs):
                pair_batch = pairs[start : start + args.batch_pairs]
                flow, visibility, confidence = _infer_pairs(
                    model,
                    pair_batch,
                    device=device,
                    args=args,
                    torch=torch,
                )
                flow_parts.append(flow)
                visibility_parts.append(visibility)
                confidence_parts.append(confidence)
            arrays = {
                "backward_flow": np.concatenate(flow_parts, axis=0),
                "visibility": np.concatenate(visibility_parts, axis=0),
                "confidence": np.concatenate(confidence_parts, axis=0),
                "target_indices": np.asarray(
                    [
                        (previous.target_index, current.target_index)
                        for previous, current in pairs
                    ],
                    dtype=np.int64,
                ),
                "source_frames": np.asarray(
                    [
                        (previous.source_index, current.source_index)
                        for previous, current in pairs
                    ],
                    dtype=np.int64,
                ),
                "target_times_sec": np.asarray(
                    [
                        (previous.target_time, current.target_time)
                        for previous, current in pairs
                    ],
                    dtype=np.float64,
                ),
                "source_times_sec": np.asarray(
                    [
                        (previous.source_time, current.source_time)
                        for previous, current in pairs
                    ],
                    dtype=np.float64,
                ),
            }
            writer.write_chunk(chunk_index, arrays)
            chunk_index += 1

        try:
            for sample in iter_video_samples(
                video_path,
                target_fps=args.target_fps,
                size=args.size,
                resize_mode=args.resize_mode,
                max_frames=args.max_frames,
                decode_threads=args.cpu_threads,
            ):
                progress.update(1)
                if previous_sample is not None:
                    pair_chunk.append((previous_sample, sample))
                    if len(pair_chunk) >= args.chunk_size:
                        flush(pair_chunk)
                        pair_chunk = []
                previous_sample = sample
            flush(pair_chunk)
        finally:
            progress.close()


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.size % 8:
        raise SystemExit("--size must be divisible by 8 for RAFT and the SCOPE P3 grid.")
    if args.iters <= 0 or args.batch_pairs <= 0 or args.chunk_size <= 0:
        raise SystemExit("--iters, --batch-pairs, and --chunk-size must be positive.")
    if args.fb_abs_threshold < 0 or args.fb_rel_threshold < 0:
        raise SystemExit("Forward/backward thresholds cannot be negative.")
    if args.photo_threshold <= 0:
        raise SystemExit("--photo-threshold must be positive.")
    if not 0 <= args.visibility_fraction <= 1:
        raise SystemExit("--visibility-fraction must be between 0 and 1.")
    if Path(args.output_name).name != args.output_name:
        raise SystemExit("--output-name must be a filename, not a path.")
    if not args.checkpoint.is_file():
        raise SystemExit(f"RAFT checkpoint not found: {args.checkpoint}")

    cases, unmatched = matching_video_cases(
        args.dataset_root,
        args.video_root,
        case_name=args.case,
        start_case=args.start_case,
    )
    if args.dry_run:
        print_video_dry_run(
            cases,
            unmatched,
            args.dataset_root,
            args.target_fps,
            args.size,
            "flow",
            args.output_name,
            args.max_frames,
        )
        return 0

    import torch

    import cv2

    if args.cpu_threads <= 0:
        raise SystemExit("--cpu-threads must be positive.")
    cv2.setNumThreads(args.cpu_threads)
    torch.set_num_threads(args.cpu_threads)
    device = _resolve_device(args.device, torch)
    model = _load_model(args.checkpoint, device, args.amp, torch)
    if unmatched:
        print(
            "Skipping source videos without dataset case folders: "
            + ", ".join(unmatched)
        )
    for case_name, video_path in cases:
        _run_case(args, case_name, video_path, model, device, torch)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
