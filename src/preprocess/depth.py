"""Generate raw Depth Anything V2 pseudo-depth targets."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from .common import (
    DEFAULT_DATASET_ROOT,
    DEFAULT_VIDEO_ROOT,
    FrameSample,
    PROJECT_ROOT,
    ChunkedH5Writer,
    iter_image_samples,
    list_case_images,
    sha256_file,
    video_metadata,
)


ENCODER_CONFIGS = {
    "vits": {"encoder": "vits", "features": 64, "out_channels": [48, 96, 192, 384]},
    "vitb": {"encoder": "vitb", "features": 128, "out_channels": [96, 192, 384, 768]},
    "vitl": {
        "encoder": "vitl",
        "features": 256,
        "out_channels": [256, 512, 1024, 1024],
    },
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Generate raw relative-depth PGT from the stored 1 Hz JPGs. "
            "Outputs are stored in Gastro28_scope/Sxx/depth/pgt_1hz.h5."
        )
    )
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--video-root", type=Path, default=DEFAULT_VIDEO_ROOT)
    parser.add_argument("--case", default=None, help="Process only this case, e.g. S01.")
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument(
        "--resize-mode",
        choices=("stretch", "center-crop", "letterbox"),
        default="stretch",
        help="Must match the deployed camera preprocessing.",
    )
    parser.add_argument("--chunk-size", type=int, default=64)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Skip completed HDF5 chunks when the run configuration matches.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="List image counts and output paths without loading the teacher.",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--encoder", choices=tuple(ENCODER_CONFIGS), default="vitl")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=PROJECT_ROOT
        / "third_party/Depth-Anything-V2/checkpoints/depth_anything_v2_vitl.pth",
    )
    parser.add_argument(
        "--input-size",
        type=int,
        default=518,
        help="Depth Anything V2 internal input size; output is resized to --size.",
    )
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--output-name", default="pgt_1hz.h5")
    parser.add_argument(
        "--amp",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use CUDA FP16 autocast for inference.",
    )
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


def _load_model(encoder: str, checkpoint: Path, device, torch):
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Depth checkpoint not found: {checkpoint}")
    depth_root = PROJECT_ROOT / "third_party/Depth-Anything-V2"
    if str(depth_root) not in sys.path:
        sys.path.insert(0, str(depth_root))
    from depth_anything_v2.dpt import DepthAnythingV2

    model = DepthAnythingV2(**ENCODER_CONFIGS[encoder])
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    return model


def _infer_batch(
    model,
    frames: list[np.ndarray],
    *,
    device,
    input_size: int,
    output_size: int,
    amp: bool,
    torch,
) -> np.ndarray:
    """Run a same-shape batch and return unnormalized raw predictions."""
    import torch.nn.functional as F

    inputs = []
    for frame in frames:
        tensor, _ = model.image2tensor(frame, input_size)
        inputs.append(tensor.to(device))
    batch = torch.cat(inputs, dim=0)

    with torch.inference_mode():
        if amp and device.type == "cuda":
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                prediction = model(batch)
        else:
            prediction = model(batch)
        prediction = F.interpolate(
            prediction.unsqueeze(1),
            size=(output_size, output_size),
            mode="bilinear",
            align_corners=True,
        ).squeeze(1)

    return np.nan_to_num(
        prediction.float().cpu().numpy(), nan=0.0, posinf=0.0, neginf=0.0
    ).astype(np.float16)


def _run_case(args, case_name: str, video_path: Path, model, device, torch) -> None:
    import tqdm

    metadata = video_metadata(video_path)
    images = list_case_images(args.dataset_root, case_name)
    if args.max_frames is not None:
        images = images[: args.max_frames]
    output_path = (
        Path(args.dataset_root) / case_name / "depth" / args.output_name
    )
    config = {
        "format": "depth_anything_v2_raw_relative_depth_1hz_v1",
        "case": case_name,
        "checkpoint_sha256": sha256_file(args.checkpoint),
        "encoder": args.encoder,
        "input_size": args.input_size,
        "output_size": args.size,
        "resize_mode": args.resize_mode,
        "source_fps": metadata["fps"],
        "target_fps": 1.0,
        "input_source": "images/",
        "image_count": len(images),
        "chunk_size": args.chunk_size,
        "max_frames": args.max_frames,
        "dtype": "float16",
    }

    print(
        f"[{case_name}] Depth PGT -> {output_path} "
        f"({len(images)} stored 1 Hz image(s))"
    )
    with ChunkedH5Writer(output_path, config, resume=args.resume) as writer:
        batch_samples: list[FrameSample] = []
        chunk_index = 0

        def flush(samples: list[FrameSample]) -> None:
            nonlocal chunk_index
            if not samples:
                return
            if writer.is_complete(chunk_index):
                print(f"[{case_name}] resume: skipped depth chunk {chunk_index:06d}")
                chunk_index += 1
                return

            depth_parts = []
            for start in range(0, len(samples), args.batch_size):
                inference_frames = [
                    sample.frame for sample in samples[start : start + args.batch_size]
                ]
                depth_parts.append(
                    _infer_batch(
                        model,
                        inference_frames,
                        device=device,
                        input_size=args.input_size,
                        output_size=args.size,
                        amp=args.amp,
                        torch=torch,
                    )
                )
            depth = np.concatenate(depth_parts, axis=0)
            arrays = {
                "depth": depth,
                "target_index": np.asarray(
                    [sample.target_index for sample in samples], dtype=np.int64
                ),
                "source_frame": np.asarray(
                    [sample.source_index for sample in samples], dtype=np.int64
                ),
                "target_time_sec": np.asarray(
                    [sample.target_time for sample in samples], dtype=np.float64
                ),
                "source_time_sec": np.asarray(
                    [sample.source_time for sample in samples], dtype=np.float64
                ),
                "image_name": np.asarray(
                    [sample.image_name.encode("utf-8") for sample in samples],
                    dtype="S32",
                ),
            }
            if any(not np.all(sample.valid_mask) for sample in samples):
                arrays["valid_pixels"] = np.stack(
                    [sample.valid_mask for sample in samples]
                ).astype(np.uint8)
            writer.write_chunk(chunk_index, arrays)
            chunk_index += 1

        progress = tqdm.tqdm(
            total=len(images),
            desc=f"{case_name} depth",
            unit="frame",
            dynamic_ncols=True,
        )
        try:
            for sample in iter_image_samples(
                images,
                source_fps=float(metadata["fps"]),
                size=args.size,
                resize_mode=args.resize_mode,
                max_frames=args.max_frames,
                expected_rate_hz=1.0,
            ):
                batch_samples.append(sample)
                progress.update(1)
                if len(batch_samples) >= args.chunk_size:
                    flush(batch_samples)
                    batch_samples = []
            flush(batch_samples)
        finally:
            progress.close()


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.size % 8:
        raise SystemExit("--size must be divisible by 8 for the SCOPE input contract.")
    if args.batch_size <= 0 or args.chunk_size <= 0:
        raise SystemExit("--batch-size and --chunk-size must be positive.")
    if args.max_frames is not None and args.max_frames <= 0:
        raise SystemExit("--max-frames must be positive when supplied.")
    if Path(args.output_name).name != args.output_name:
        raise SystemExit("--output-name must be a filename, not a path.")
    if not args.checkpoint.is_file():
        raise SystemExit(f"Depth checkpoint not found: {args.checkpoint}")

    dataset_root = Path(args.dataset_root)
    video_root = Path(args.video_root)
    if not dataset_root.is_dir() or not video_root.is_dir():
        raise SystemExit("Dataset root or source-video root does not exist.")
    if args.case:
        case_dirs = [dataset_root / args.case]
        if not case_dirs[0].is_dir() or not (case_dirs[0] / "images").is_dir():
            raise SystemExit(f"Dataset case/images not found: {case_dirs[0]}")
    else:
        case_dirs = sorted(
            (
                path for path in dataset_root.iterdir()
                if path.is_dir() and (path / "images").is_dir()
            ),
            key=lambda path: path.name,
        )
    if not case_dirs:
        raise SystemExit(f"No per-case images found under {dataset_root}")

    video_by_case = {path.stem: path for path in video_root.glob("*.mp4")}
    missing_videos = [
        path.name for path in case_dirs if path.name not in video_by_case
    ]
    if missing_videos:
        raise SystemExit(
            "Source video missing for case(s): " + ", ".join(missing_videos)
        )
    cases = [(path.name, video_by_case[path.name]) for path in case_dirs]
    all_case_names = {
        path.name for path in dataset_root.iterdir()
        if path.is_dir() and (path / "images").is_dir()
    }
    unmatched = sorted(
        set(video_by_case) - all_case_names
    )

    if args.dry_run:
        if unmatched:
            print(
                "Skipping source videos without dataset case folders: "
                + ", ".join(unmatched)
            )
        print(f"Depth PGT dry run: {len(cases)} case(s), stored 1 Hz JPG inputs")
        for case_name, video_path in cases:
            image_count = len(list_case_images(dataset_root, case_name))
            if args.max_frames is not None:
                image_count = min(image_count, args.max_frames)
            metadata = video_metadata(video_path)
            output_path = dataset_root / case_name / "depth" / args.output_name
            print(
                f"  {case_name}: {image_count} image(s), "
                f"source {metadata['fps']:g} FPS -> {output_path}"
            )
        return 0

    import torch

    import cv2

    if args.cpu_threads <= 0:
        raise SystemExit("--cpu-threads must be positive.")
    cv2.setNumThreads(args.cpu_threads)
    torch.set_num_threads(args.cpu_threads)
    device = _resolve_device(args.device, torch)
    model = _load_model(args.encoder, args.checkpoint, device, torch)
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
