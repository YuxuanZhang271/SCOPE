"""Shared I/O, alignment, and HDF5 helpers for PGT preparation."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Iterator

import cv2
import h5py
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET_ROOT = Path(
    "/home/yuxuanzhang/Workspace/Datasets/Gastro28_scope"
)
DEFAULT_VIDEO_ROOT = Path(
    "/home/yuxuanzhang/Workspace/Datasets/002_S8a_videos"
)
PGT_FORMAT = "scope_pgt_chunked_v1"


@dataclass(frozen=True)
class FrameSample:
    """A target-rate frame with its source and target timeline coordinates."""

    target_index: int
    source_index: int
    target_time: float
    source_time: float
    frame: np.ndarray
    valid_mask: np.ndarray
    image_name: str | None = None


def sha256_file(path: Path, chunk_bytes: int = 4 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_bytes), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_dumps(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def matching_video_cases(
    dataset_root: Path,
    video_root: Path,
    case_name: str | None = None,
    start_case: str | None = None,
) -> tuple[list[tuple[str, Path]], list[str]]:
    """Return selected dataset cases with same-named MP4s and unmatched videos."""
    dataset_root = Path(dataset_root)
    video_root = Path(video_root)
    if not dataset_root.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_root}")
    if not video_root.is_dir():
        raise FileNotFoundError(f"Video directory not found: {video_root}")
    if case_name is not None and start_case is not None:
        raise ValueError("--case and --start-case cannot be combined.")

    all_case_dirs = sorted(
        (
            path for path in dataset_root.iterdir()
            if path.is_dir() and (path / "images").is_dir()
        ),
        key=lambda path: path.name,
    )
    all_case_names = {path.name for path in all_case_dirs}
    if case_name:
        case_dir = dataset_root / case_name
        if not case_dir.is_dir():
            raise FileNotFoundError(f"Dataset case not found: {case_dir}")
        case_dirs = [case_dir]
    elif start_case is not None:
        start_dir = dataset_root / start_case
        if start_case not in all_case_names:
            raise FileNotFoundError(
                f"Dataset start case/images not found: {start_dir}"
            )
        start_index = next(
            index
            for index, case_dir in enumerate(all_case_dirs)
            if case_dir.name == start_case
        )
        case_dirs = all_case_dirs[start_index:]
    else:
        case_dirs = all_case_dirs

    video_by_case = {path.stem: path for path in video_root.glob("*.mp4")}
    cases = [
        (case_dir.name, video_by_case[case_dir.name])
        for case_dir in case_dirs
        if case_dir.name in video_by_case
    ]
    missing_video = [
        case_dir.name for case_dir in case_dirs
        if case_dir.name not in video_by_case
    ]
    if missing_video:
        raise FileNotFoundError(
            "No same-named source MP4 for dataset case(s): "
            + ", ".join(missing_video)
        )

    unmatched = sorted(set(video_by_case) - all_case_names)
    return cases, unmatched


def video_metadata(video_path: Path) -> dict[str, float | int]:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ValueError(f"Unable to open video: {video_path}")
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"Invalid FPS reported for {video_path}: {fps}")
        nominal_fps = round(fps)
        if abs(fps - nominal_fps) < 0.01:
            fps = float(nominal_fps)
        return {
            "fps": fps,
            "frame_count": int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
            "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        }
    finally:
        capture.release()


def resize_frame(
    frame: np.ndarray,
    size: int = 512,
    mode: str = "stretch",
) -> tuple[np.ndarray, np.ndarray]:
    """Apply the shared square transform and return a pixel-validity mask."""
    if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("Expected a non-empty BGR frame with three channels.")
    if size <= 0:
        raise ValueError("size must be positive.")
    height, width = frame.shape[:2]

    if mode == "stretch":
        resized = cv2.resize(frame, (size, size), interpolation=cv2.INTER_LINEAR)
        valid = np.ones((size, size), dtype=np.uint8)
        return resized, valid

    if mode == "center-crop":
        side = min(height, width)
        top = (height - side) // 2
        left = (width - side) // 2
        crop = frame[top : top + side, left : left + side]
        resized = cv2.resize(crop, (size, size), interpolation=cv2.INTER_LINEAR)
        valid = np.ones((size, size), dtype=np.uint8)
        return resized, valid

    if mode == "letterbox":
        scale = min(size / width, size / height)
        new_width = max(1, min(size, int(round(width * scale))))
        new_height = max(1, min(size, int(round(height * scale))))
        resized = cv2.resize(
            frame, (new_width, new_height), interpolation=cv2.INTER_LINEAR
        )
        canvas = np.full((size, size, 3), 114, dtype=np.uint8)
        valid = np.zeros((size, size), dtype=np.uint8)
        left = (size - new_width) // 2
        top = (size - new_height) // 2
        canvas[top : top + new_height, left : left + new_width] = resized
        valid[top : top + new_height, left : left + new_width] = 1
        return canvas, valid

    raise ValueError(
        f"Unsupported resize mode {mode!r}; use stretch, center-crop, or letterbox."
    )


def _nearest_source_index(
    target_index: int, source_fps: float, target_fps: int
) -> int:
    source_rate = Fraction(str(source_fps)).limit_denominator(100_000)
    ratio = source_rate / target_fps
    numerator = target_index * ratio.numerator
    return (2 * numerator + ratio.denominator) // (2 * ratio.denominator)


def iter_video_samples(
    video_path: Path,
    *,
    target_fps: int = 30,
    size: int = 512,
    resize_mode: str = "stretch",
    start_target_index: int = 0,
    max_frames: int | None = None,
    decode_threads: int = 4,
) -> Iterator[FrameSample]:
    """Deinterlace safely, then sample nearest source frames at target FPS.

    Source indices/timestamps are retained. The source videos in this dataset
    are CFR at 30 or 50 FPS, and target_fps is expected not to exceed source FPS.
    FFmpeg's bwdif filter only deinterlaces frames marked interlaced and emits
    one progressive frame per source frame. This avoids OpenCV's swscale path,
    which can fail converting interlaced YUV frames directly to progressive BGR.
    """
    if target_fps <= 0:
        raise ValueError("target_fps must be positive.")
    if start_target_index < 0:
        raise ValueError("start_target_index cannot be negative.")
    if max_frames is not None and max_frames <= 0:
        raise ValueError("max_frames must be positive when supplied.")
    if decode_threads <= 0:
        raise ValueError("decode_threads must be positive.")

    metadata = video_metadata(video_path)
    source_fps = float(metadata["fps"])
    if source_fps + 1e-6 < target_fps:
        raise ValueError(
            f"Target rate {target_fps} FPS exceeds source rate "
            f"{source_fps:.4f} FPS for {video_path}."
        )
    width = int(metadata["width"])
    height = int(metadata["height"])
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid frame dimensions reported for {video_path}.")

    target_index = 0
    source_index = 0
    wanted_source_index = _nearest_source_index(
        target_index, source_fps, target_fps
    )

    emitted = 0
    frame_bytes = width * height * 3
    command = [
        "ffmpeg",
        "-hide_banner",
        "-nostdin",
        "-loglevel",
        "error",
        "-threads:v",
        str(decode_threads),
        "-i",
        str(video_path),
        "-map",
        "0:v:0",
        "-vf",
        "bwdif=mode=send_frame:parity=auto:deint=interlaced,format=bgr24",
        "-fps_mode",
        "passthrough",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "pipe:1",
    ]
    try:
        decoder = subprocess.Popen(command, stdout=subprocess.PIPE)
    except FileNotFoundError as error:
        raise RuntimeError(
            "The FFmpeg executable is required to decode video safely; "
            "install FFmpeg and ensure it is available on PATH."
        ) from error

    try:
        if decoder.stdout is None:
            raise RuntimeError("FFmpeg did not provide a decoded-frame stream.")
        while max_frames is None or emitted < max_frames:
            raw_frame = decoder.stdout.read(frame_bytes)
            if not raw_frame:
                return_code = decoder.wait()
                if return_code != 0:
                    raise RuntimeError(
                        f"FFmpeg failed to decode {video_path} "
                        f"(exit code {return_code})."
                    )
                break
            if len(raw_frame) != frame_bytes:
                return_code = decoder.wait()
                raise RuntimeError(
                    f"FFmpeg returned a truncated frame for {video_path}: "
                    f"{len(raw_frame)} of {frame_bytes} bytes "
                    f"(exit code {return_code})."
                )
            frame = np.frombuffer(raw_frame, dtype=np.uint8).reshape(
                height, width, 3
            )
            if source_index == wanted_source_index:
                if target_index >= start_target_index:
                    square, valid = resize_frame(frame, size, resize_mode)
                    yield FrameSample(
                        target_index=target_index,
                        source_index=source_index,
                        target_time=target_index / float(target_fps),
                        source_time=source_index / source_fps,
                        frame=square,
                        valid_mask=valid,
                    )
                    emitted += 1
                target_index += 1
                wanted_source_index = _nearest_source_index(
                    target_index, source_fps, target_fps
                )
            elif source_index > wanted_source_index:
                raise RuntimeError(
                    "Frame sampler skipped a requested source frame; "
                    "check source FPS metadata."
                )
            source_index += 1
    finally:
        if decoder.poll() is None:
            decoder.terminate()
            try:
                decoder.wait(timeout=5)
            except subprocess.TimeoutExpired:
                decoder.kill()
                decoder.wait()
        if decoder.stdout is not None:
            decoder.stdout.close()


def list_case_images(dataset_root: Path, case_name: str) -> list[Path]:
    image_dir = Path(dataset_root) / case_name / "images"
    if not image_dir.is_dir():
        raise FileNotFoundError(f"Image directory not found: {image_dir}")

    def frame_key(path: Path):
        return (0, int(path.stem)) if path.stem.isdigit() else (1, path.stem)

    images = sorted(image_dir.glob("*.jpg"), key=frame_key)
    if not images:
        raise FileNotFoundError(f"No JPG images found in {image_dir}")
    return images


def iter_image_samples(
    image_paths: list[Path],
    *,
    source_fps: float,
    size: int = 512,
    resize_mode: str = "stretch",
    max_frames: int | None = None,
    expected_rate_hz: float = 1.0,
    cadence_tolerance_sec: float = 0.05,
) -> Iterator[FrameSample]:
    """Prepare stored one-second JPG samples and preserve source timing."""
    if source_fps <= 0 or expected_rate_hz <= 0:
        raise ValueError("source_fps and expected_rate_hz must be positive.")
    if max_frames is not None and max_frames <= 0:
        raise ValueError("max_frames must be positive when supplied.")

    paths = image_paths if max_frames is None else image_paths[:max_frames]
    previous_time = None
    for sequence_index, path in enumerate(paths):
        if path.stem.isdigit():
            source_index = int(path.stem)
            source_time = source_index / source_fps
            target_index = int(round(source_time * expected_rate_hz))
            target_time = target_index / expected_rate_hz
            if abs(source_time - target_time) > cadence_tolerance_sec:
                raise ValueError(
                    f"{path.name} maps to {source_time:.3f}s, not on the "
                    f"{expected_rate_hz:g} Hz sampling grid."
                )
        else:
            target_index = sequence_index
            source_index = sequence_index
            source_time = sequence_index / expected_rate_hz
            target_time = source_time

        if previous_time is not None:
            interval = source_time - previous_time
            expected_interval = 1.0 / expected_rate_hz
            if abs(interval - expected_interval) > cadence_tolerance_sec:
                raise ValueError(
                    f"Stored images are not uniformly {expected_rate_hz:g} Hz "
                    f"near {path.name} (delta {interval:.3f}s)."
                )
        previous_time = source_time

        frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError(f"Unable to read image: {path}")
        square, valid = resize_frame(frame, size, resize_mode)
        yield FrameSample(
            target_index=target_index,
            source_index=source_index,
            target_time=target_time,
            source_time=source_time,
            frame=square,
            valid_mask=valid,
            image_name=path.name,
        )


class ChunkedH5Writer:
    """Resume-safe writer with one chunked HDF5 file per case and modality."""

    def __init__(
        self,
        path: Path,
        config: dict[str, Any],
        *,
        resume: bool = True,
    ) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.file = h5py.File(self.path, "a", libver="latest")
        self.resume = resume
        config_json = json_dumps(config)
        config_hash = hashlib.sha256(config_json.encode("utf-8")).hexdigest()
        stored_hash = self.file.attrs.get("config_sha256")
        if isinstance(stored_hash, bytes):
            stored_hash = stored_hash.decode("utf-8")
        if stored_hash is not None and stored_hash != config_hash:
            self.file.close()
            raise ValueError(
                f"Existing output {self.path} was made with different settings. "
                "Choose a new output file or move the old one aside."
            )
        if stored_hash is None:
            if "chunks" in self.file and len(self.file["chunks"]) > 0:
                self.file.close()
                raise ValueError(
                    f"Existing output {self.path} has chunks but no run manifest."
                )
            self.file.attrs["format"] = PGT_FORMAT
            self.file.attrs["config_json"] = config_json
            self.file.attrs["config_sha256"] = config_hash
            self.file.flush()
        self.chunks = self.file.require_group("chunks")

    def is_complete(self, chunk_index: int) -> bool:
        name = f"{chunk_index:06d}"
        if name not in self.chunks:
            return False
        group = self.chunks[name]
        if bool(group.attrs.get("complete", False)):
            if not self.resume:
                raise FileExistsError(
                    f"Chunk already exists: {self.path}::/chunks/{name} "
                    "(pass --resume to skip completed chunks)."
                )
            return True
        # A previous process may have stopped while writing this exact chunk.
        del self.chunks[name]
        self.file.flush()
        return False

    def write_chunk(self, chunk_index: int, arrays: dict[str, np.ndarray]) -> None:
        name = f"{chunk_index:06d}"
        if name in self.chunks:
            raise FileExistsError(
                f"Chunk already exists: {self.path}::/chunks/{name}"
            )
        group = self.chunks.create_group(name)
        group.attrs["complete"] = False
        for key, value in arrays.items():
            array = np.asarray(value)
            options: dict[str, Any] = {}
            if array.ndim > 0 and array.size > 0:
                options = {"compression": "lzf", "shuffle": True}
            group.create_dataset(key, data=array, **options)
        self.file.flush()
        group.attrs["complete"] = True
        self.file.flush()

    def read_chunk_array(self, chunk_index: int, key: str) -> np.ndarray:
        name = f"{chunk_index:06d}"
        if name not in self.chunks or not bool(
            self.chunks[name].attrs.get("complete", False)
        ):
            raise KeyError(f"Completed chunk {name} is not available in {self.path}.")
        return self.chunks[name][key][()]

    def close(self) -> None:
        if self.file:
            self.file.close()

    def __enter__(self) -> "ChunkedH5Writer":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()


def add_common_video_args(parser) -> None:
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--video-root", type=Path, default=DEFAULT_VIDEO_ROOT)
    case_group = parser.add_mutually_exclusive_group()
    case_group.add_argument(
        "--case", default=None, help="Process only this case, e.g. S09."
    )
    case_group.add_argument(
        "--start-case",
        default=None,
        help="Process this and all subsequent cases in sort order, e.g. S09.",
    )
    parser.add_argument("--target-fps", type=int, default=30)
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument(
        "--resize-mode",
        choices=("stretch", "center-crop", "letterbox"),
        default="stretch",
        help="Must match the deployed camera preprocessing.",
    )
    parser.add_argument("--chunk-size", type=int, default=64)
    parser.add_argument(
        "--cpu-threads",
        type=int,
        default=4,
        help="CPU thread budget for video decoding and OpenCV processing.",
    )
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
        help="List cases, timing, and output paths without loading a teacher.",
    )


def print_video_dry_run(
    cases: list[tuple[str, Path]],
    unmatched: list[str],
    dataset_root: Path,
    target_fps: int,
    size: int,
    modality: str,
    output_name: str = "pgt_v1.h5",
    max_frames: int | None = None,
) -> None:
    if unmatched:
        print(
            "Skipping source videos without dataset case folders: "
            + ", ".join(unmatched)
        )
    print(f"{modality} PGT dry run: {len(cases)} matched case(s)")
    for case_name, video_path in cases:
        metadata = video_metadata(video_path)
        count = int(metadata["frame_count"])
        fps = float(metadata["fps"])
        expected = (
            int(math.ceil(count * target_fps / fps))
            if count > 0 else "unknown"
        )
        if isinstance(expected, int) and max_frames is not None:
            expected = min(expected, max_frames)
        output = Path(dataset_root) / case_name / modality / output_name
        print(
            f"  {case_name}: {metadata['width']}x{metadata['height']} "
            f"@ {fps:g} FPS, ~{expected} target frames -> {output}"
        )
