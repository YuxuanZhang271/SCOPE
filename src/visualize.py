"""Render synchronized SCOPE semseg/depth/flow/phase outputs as a demo video."""

from __future__ import annotations

import argparse
import bisect
import json
import math
from pathlib import Path

import cv2
import h5py
import numpy as np

from src.preprocess.common import (
    DEFAULT_DATASET_ROOT,
    DEFAULT_VIDEO_ROOT,
    PROJECT_ROOT,
    iter_video_samples,
    list_case_images,
    resize_frame,
    video_metadata,
)
from src.phase_labels import PHASE_NAMES as PHASE_NAME_FALLBACK


class H5IndexedReader:
    """Look up one target-frame array from the chunk groups written by PGT tools."""

    def __init__(
        self,
        path: Path,
        *,
        data_keys: tuple[str, ...],
        index_key: str,
        index_column: int | None = None,
    ) -> None:
        self.path = Path(path)
        try:
            self.file = h5py.File(self.path, "r")
        except OSError as error:
            raise RuntimeError(
                f"Cannot open {self.path}. If its PGT job is still running, wait "
                "for that job to finish before visualizing."
            ) from error
        if "chunks" not in self.file:
            self.file.close()
            raise ValueError(f"No chunk groups found in {self.path}.")

        config_text = self.file.attrs.get("config_json", "{}")
        if isinstance(config_text, bytes):
            config_text = config_text.decode("utf-8")
        self.config = json.loads(str(config_text))
        self.data_keys = data_keys
        self.index_map: dict[int, tuple[str, int]] = {}
        self.cached_group: str | None = None
        self.cached_data: dict[str, np.ndarray] = {}

        chunks = self.file["chunks"]
        for group_name in sorted(chunks.keys()):
            group = chunks[group_name]
            if not bool(group.attrs.get("complete", False)):
                continue
            if index_key not in group:
                continue
            indices = np.asarray(group[index_key][()])
            if index_column is not None:
                indices = indices[:, index_column]
            else:
                indices = indices.reshape(-1)
            for offset, frame_index in enumerate(indices):
                self.index_map[int(frame_index)] = (group_name, offset)

    def get(self, target_index: int) -> dict[str, np.ndarray] | None:
        location = self.index_map.get(int(target_index))
        if location is None:
            return None
        group_name, offset = location
        if group_name != self.cached_group:
            group = self.file["chunks"][group_name]
            self.cached_data = {
                key: np.asarray(group[key][()])
                for key in self.data_keys
                if key in group
            }
            self.cached_group = group_name
        return {
            key: value[offset]
            for key, value in self.cached_data.items()
        }

    def close(self) -> None:
        if self.file:
            self.file.close()


def _read_phase_series(path: Path):
    if not path.is_file():
        return None
    try:
        with h5py.File(path, "r") as stream:
            config_text = stream.attrs.get("config_json", "{}")
            if isinstance(config_text, bytes):
                config_text = config_text.decode("utf-8")
            config = json.loads(str(config_text))
            names = tuple(config.get("phase_names", PHASE_NAME_FALLBACK))
            times = []
            probabilities = []
            if "chunks" not in stream:
                return None
            for group_name in sorted(stream["chunks"].keys()):
                group = stream["chunks"][group_name]
                if not bool(group.attrs.get("complete", False)):
                    continue
                if "phase_probabilities" not in group:
                    continue
                times.append(np.asarray(group["source_time_sec"][()]))
                probabilities.append(
                    np.asarray(group["phase_probabilities"][()], dtype=np.float32)
                )
    except OSError as error:
        raise RuntimeError(
            f"Cannot read {path}. If its PGT job is still running, wait for it "
            "to finish before visualizing."
        ) from error
    if not probabilities:
        return None
    all_times = np.concatenate(times)
    all_probabilities = np.concatenate(probabilities)
    order = np.argsort(all_times)
    return all_times[order], all_probabilities[order], names


def _black_tile(width: int, height: int | None = None) -> np.ndarray:
    height = width if height is None else height
    return np.zeros((height, width, 3), dtype=np.uint8)


def _letterbox_content_rect(
    source_width: int, source_height: int, model_size: int
) -> tuple[int, int, int, int]:
    scale = min(model_size / source_width, model_size / source_height)
    content_width = max(1, min(model_size, int(round(source_width * scale))))
    content_height = max(1, min(model_size, int(round(source_height * scale))))
    left = (model_size - content_width) // 2
    top = (model_size - content_height) // 2
    return left, top, content_width, content_height


def _panel_content_box(
    panel_width: int,
    panel_height: int,
    source_width: int,
    source_height: int,
    mode: str,
) -> tuple[int, int, int, int]:
    if mode == "center-crop":
        content_width = content_height = min(panel_width, panel_height)
    else:
        scale = min(
            panel_width / source_width,
            panel_height / source_height,
        )
        content_width = max(1, int(round(source_width * scale)))
        content_height = max(1, int(round(source_height * scale)))
    left = (panel_width - content_width) // 2
    top = (panel_height - content_height) // 2
    return left, top, content_width, content_height


def _model_image_to_panel(
    image: np.ndarray,
    panel_width: int,
    panel_height: int,
    source_width: int,
    source_height: int,
    mode: str,
    interpolation: int,
) -> np.ndarray:
    """Undo model preprocessing, then fit content without distorting it."""
    model_size = image.shape[1]
    left, top, content_width, content_height = _panel_content_box(
        panel_width, panel_height, source_width, source_height, mode
    )
    content = image
    if mode == "letterbox":
        crop_left, crop_top, crop_width, crop_height = _letterbox_content_rect(
            source_width, source_height, model_size
        )
        content = image[
            crop_top : crop_top + crop_height,
            crop_left : crop_left + crop_width,
        ]
    elif mode not in ("stretch", "center-crop"):
        raise ValueError(f"Unknown resize mode: {mode}")

    content = cv2.resize(
        content,
        (content_width, content_height),
        interpolation=interpolation,
    )
    canvas = np.zeros((panel_height, panel_width, image.shape[2]), dtype=np.uint8)
    canvas[top : top + content_height, left : left + content_width] = content
    return canvas


def _flow_display_scales(
    panel_width: int,
    panel_height: int,
    source_width: int,
    source_height: int,
    model_size: int,
    mode: str,
) -> tuple[float, float]:
    _, _, panel_content_width, panel_content_height = _panel_content_box(
        panel_width, panel_height, source_width, source_height, mode
    )
    if mode == "letterbox":
        _, _, model_content_width, model_content_height = _letterbox_content_rect(
            source_width, source_height, model_size
        )
    elif mode in ("stretch", "center-crop"):
        model_content_width = model_content_height = model_size
    else:
        raise ValueError(f"Unknown resize mode: {mode}")
    return (
        panel_content_width / model_content_width,
        panel_content_height / model_content_height,
    )


def _resize_semseg(
    mask: np.ndarray,
    panel_width: int,
    panel_height: int,
    source_width: int,
    source_height: int,
    mode: str,
) -> np.ndarray:
    height, width = mask.shape[:2]
    if mode == "center-crop":
        side = min(height, width)
        top, left = (height - side) // 2, (width - side) // 2
        crop = mask[top : top + side, left : left + side]
    elif mode in ("stretch", "letterbox"):
        crop = mask
    else:
        raise ValueError(f"Unknown resize mode: {mode}")
    left, top, content_width, content_height = _panel_content_box(
        panel_width, panel_height, source_width, source_height, mode
    )
    resized = cv2.resize(
        crop,
        (content_width, content_height),
        interpolation=cv2.INTER_NEAREST,
    )
    canvas = np.zeros((panel_height, panel_width, 3), dtype=np.uint8)
    canvas[top : top + content_height, left : left + content_width] = resized
    return canvas


def _depth_limits(reader: H5IndexedReader | None, target_indices) -> tuple[float, float]:
    if reader is None:
        return 0.0, 1.0
    samples = []
    for target_index in target_indices:
        record = reader.get(target_index)
        if record is None or "depth" not in record:
            continue
        depth = np.asarray(record["depth"], dtype=np.float32)[::4, ::4]
        valid = record.get("valid_pixels")
        if valid is not None:
            valid = np.asarray(valid)[::4, ::4] > 0
            depth = depth[valid]
        else:
            depth = depth.reshape(-1)
        finite = depth[np.isfinite(depth)]
        if finite.size:
            samples.append(finite)
    if not samples:
        return 0.0, 1.0
    values = np.concatenate(samples)
    low, high = np.percentile(values, (2, 98))
    if not np.isfinite(low) or not np.isfinite(high) or high <= low:
        return float(np.nanmin(values)), float(np.nanmax(values) + 1e-6)
    return float(low), float(high)


def _depth_tile(
    record: dict[str, np.ndarray] | None,
    size: int,
    low: float,
    high: float,
) -> np.ndarray:
    if record is None or "depth" not in record:
        return _black_tile(size)
    depth = np.asarray(record["depth"], dtype=np.float32)
    if not np.isfinite(depth).any():
        return _black_tile(size)
    normalized = np.clip((depth - low) / max(high - low, 1e-6), 0, 1)
    grayscale = np.rint(normalized * 255).astype(np.uint8)
    tile = cv2.applyColorMap(grayscale, cv2.COLORMAP_TURBO)
    valid = record.get("valid_pixels")
    if valid is not None:
        tile[np.asarray(valid) == 0] = 0
    return tile


def _compose_backward_flow(
    reader: H5IndexedReader | None,
    previous_time: float,
    current_time: float,
    flow_rate: float,
    input_size: int,
):
    """Compose adjacent backward fields into one display-interval field.

    RAFT stores each field on the current-frame grid and points into the
    previous frame. Composition samples each earlier field at the coordinate
    reached by the already-composed displacement; averaging vectors would not
    preserve correspondence across changing frame grids.
    """
    if reader is None or previous_time < 0 or current_time <= previous_time:
        return None
    first_index = int(round(previous_time * flow_rate))
    last_index = int(round(current_time * flow_rate))
    if last_index <= first_index:
        return None

    first_record = reader.get(last_index)
    if first_record is None or "backward_flow" not in first_record:
        return None
    first_flow = np.asarray(first_record["backward_flow"], dtype=np.float32)
    if first_flow.ndim != 3 or first_flow.shape[0] != 2:
        raise ValueError(f"Unexpected backward-flow shape: {first_flow.shape}")
    height, width = first_flow.shape[1:]
    stride = float(input_size) / float(width)
    grid_y, grid_x = np.mgrid[0:height, 0:width].astype(np.float32)
    total = np.zeros((2, height, width), dtype=np.float32)
    visible_total = np.ones((height, width), dtype=bool)
    confidence_total = np.ones((height, width), dtype=np.float32)

    for pair_index in range(last_index, first_index, -1):
        record = reader.get(pair_index)
        if record is None or "backward_flow" not in record:
            return None
        flow = np.asarray(record["backward_flow"], dtype=np.float32)
        visibility = np.asarray(record.get("visibility", np.ones((height, width))))
        confidence = np.asarray(
            record.get("confidence", np.full((height, width), 255))
        )
        if visibility.ndim == 3 and visibility.shape[0] == 1:
            visibility = visibility[0]
        if confidence.ndim == 3 and confidence.shape[0] == 1:
            confidence = confidence[0]
        confidence = confidence.astype(np.float32)
        if confidence.size and confidence.max() > 1:
            confidence /= 255.0

        map_x = grid_x + total[0] / stride
        map_y = grid_y + total[1] / stride
        in_bounds = (
            (map_x >= 0)
            & (map_x <= width - 1)
            & (map_y >= 0)
            & (map_y <= height - 1)
        )
        flow_hwc = np.moveaxis(flow, 0, -1)
        sampled_flow = cv2.remap(
            flow_hwc,
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        sampled_visibility = cv2.remap(
            visibility.astype(np.float32),
            map_x,
            map_y,
            interpolation=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        ) > 0.5
        sampled_confidence = cv2.remap(
            confidence,
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        total += np.moveaxis(sampled_flow, -1, 0)
        visible_total &= in_bounds & sampled_visibility
        # Confidence is heuristic rather than calibrated; retain the weakest
        # link along the composed one-second path.
        confidence_total = np.minimum(confidence_total, sampled_confidence)

    confidence_total[~visible_total] = 0
    return total, visible_total.astype(np.uint8), confidence_total


def _flow_for_display(
    reader: H5IndexedReader | None,
    previous_time: float,
    current_time: float,
    flow_rate: float,
    display_rate: float,
    input_size: int,
):
    """Compose when possible, otherwise hold the latest available flow field."""
    if reader is None:
        return None
    if flow_rate >= display_rate:
        return _compose_backward_flow(
            reader, previous_time, current_time, flow_rate, input_size
        )

    # A 30 Hz flow teacher cannot invent true 50 Hz fields. Hold its most recent
    # backward field while rendering a higher-rate source video.
    target_index = int(math.floor(current_time * flow_rate + 1e-6))
    if target_index <= 0:
        return None
    record = reader.get(target_index)
    if record is None or "backward_flow" not in record:
        return None
    # Approximate the shorter display interval under a constant-velocity
    # assumption; exact native-rate flow requires generating labels at that FPS.
    flow = np.asarray(record["backward_flow"], dtype=np.float32)
    flow *= flow_rate / display_rate
    visibility = np.asarray(
        record.get("visibility", np.ones(flow.shape[-2:], dtype=np.uint8))
    )
    confidence = np.asarray(
        record.get("confidence", np.full(flow.shape[-2:], 255, dtype=np.uint8)),
        dtype=np.float32,
    )
    if visibility.ndim == 3 and visibility.shape[0] == 1:
        visibility = visibility[0]
    if confidence.ndim == 3 and confidence.shape[0] == 1:
        confidence = confidence[0]
    if confidence.size and confidence.max() > 1:
        confidence /= 255.0
    return flow, visibility.astype(np.uint8), confidence


def _flow_tile(
    composed,
    size: int,
    flow_max: float,
    flow_scale_x: float = 1.0,
    flow_scale_y: float = 1.0,
) -> tuple[np.ndarray, float | None]:
    if composed is None:
        return _black_tile(size), None
    flow, visibility, confidence = composed
    flow = np.asarray(flow, dtype=np.float32)
    u = cv2.resize(flow[0], (size, size), interpolation=cv2.INTER_LINEAR)
    v = cv2.resize(flow[1], (size, size), interpolation=cv2.INTER_LINEAR)
    u = u * flow_scale_x
    v = v * flow_scale_y
    magnitude = np.hypot(u, v)
    visibility = cv2.resize(
        visibility.astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST
    )
    if flow_max <= 0:
        visible_magnitude = magnitude[visibility > 0]
        flow_max = (
            float(np.percentile(visible_magnitude, 95))
            if visible_magnitude.size else 1.0
        )
        flow_max = max(flow_max, 1.0)
    angle = np.arctan2(v, u)
    hue = np.rint((angle + np.pi) * (179.0 / (2.0 * np.pi))).astype(np.uint8)
    saturation = np.full((size, size), 255, dtype=np.uint8)
    value = np.rint(np.clip(magnitude / max(flow_max, 1e-6), 0, 1) * 255)
    hsv = np.dstack((hue, saturation, value.astype(np.uint8)))
    tile = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    if confidence.ndim == 3 and confidence.shape[0] == 1:
        confidence = confidence[0]
    elif confidence.ndim == 3 and confidence.shape[-1] == 1:
        confidence = confidence[..., 0]
    confidence = cv2.resize(
        np.rint(np.clip(confidence, 0, 1) * 255).astype(np.uint8),
        (size, size),
        interpolation=cv2.INTER_LINEAR,
    )
    tile = np.rint(tile.astype(np.float32) * (confidence[..., None] / 255.0))
    tile = np.clip(tile, 0, 255).astype(np.uint8)
    tile[visibility == 0] = 0
    return tile, float((visibility > 0).mean())


def _find_semseg_mask(mask_entries, timestamp: float, max_age: float):
    if not mask_entries:
        return None, None
    times = [entry[0] for entry in mask_entries]
    index = bisect.bisect_right(times, timestamp + 1e-6) - 1
    if index < 0:
        return None, None
    mask_time, path = mask_entries[index]
    age = timestamp - mask_time
    if age < -1e-6 or age > max_age:
        return None, None
    return path, max(0.0, age)


def _draw_tile_title(canvas: np.ndarray, x: int, y: int, text: str) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    (width, height), baseline = cv2.getTextSize(text, font, 0.7, 2)
    cv2.rectangle(
        canvas,
        (x, y),
        (x + width + 18, y + height + baseline + 12),
        (0, 0, 0),
        thickness=cv2.FILLED,
    )
    cv2.putText(
        canvas,
        text,
        (x + 9, y + height + 5),
        font,
        0.7,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )


def _phase_lines(phase_series, timestamp: float, max_age: float):
    if phase_series is None:
        return []
    times, probabilities, names = phase_series
    index = bisect.bisect_right(times, timestamp + 1e-6) - 1
    if index < 0:
        return []
    age = timestamp - float(times[index])
    if age > max_age:
        return []
    probs = probabilities[index]
    if np.isclose(float(probs.max()), 1.0) and np.count_nonzero(probs > 0.5) == 1:
        phase_index = int(np.argmax(probs))
        name = (
            names[phase_index]
            if phase_index < len(names)
            else f"Phase {phase_index}"
        )
        return [f"Phase label (age {age:.1f}s)", f"{name}: 100%"]

    order = np.argsort(probs)[::-1][:3]
    lines = [f"Top phases (age {age:.1f}s)"]
    for rank, phase_index in enumerate(order, start=1):
        name = names[int(phase_index)] if int(phase_index) < len(names) else f"Phase {phase_index + 1}"
        lines.append(f"{rank}. {name}: {float(probs[phase_index]):.1%}")
    return lines


def _draw_phase_footer(
    canvas: np.ndarray,
    lines: list[str],
    top: int,
    width: int,
    height: int,
) -> None:
    """Reserve a separate footer for phase text instead of covering the video."""
    footer = canvas[top : top + height, :width]
    footer[:] = 0
    cv2.line(canvas, (0, top), (width - 1, top), (120, 120, 120), 1)
    if not lines:
        return
    cv2.putText(
        canvas,
        lines[0],
        (16, top + 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.82,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    entries = lines[1:4]
    column_width = width // 3
    for index, line in enumerate(entries):
        cv2.putText(
            canvas,
            line,
            (16 + index * column_width, top + min(height - 12, 72)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.68,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )


def _load_mask_entries(dataset_root: Path, case_name: str, fps: float):
    mask_dir = Path(dataset_root) / case_name / "masks"
    entries = []
    if not mask_dir.is_dir():
        return entries
    for path in mask_dir.glob("*.png"):
        if path.stem.isdigit():
            entries.append((int(path.stem) / fps, path))
    return sorted(entries, key=lambda entry: entry[0])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Render a synchronized 2×2 multimodal PGT demo video."
    )
    parser.add_argument("--case", default="S01")
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--video-root", type=Path, default=DEFAULT_VIDEO_ROOT)
    parser.add_argument("--depth-file", type=Path, default=None)
    parser.add_argument("--flow-file", type=Path, default=None)
    parser.add_argument("--phase-file", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--display-fps",
        type=int,
        default=0,
        help="Sampling rate; 0 uses the original video FPS.",
    )
    parser.add_argument(
        "--output-fps",
        type=int,
        default=0,
        help="MP4 playback rate; 0 matches --display-fps.",
    )
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--canvas-width", type=int, default=1280)
    parser.add_argument("--canvas-height", type=int, default=720)
    parser.add_argument("--resize-mode", choices=("stretch", "center-crop", "letterbox"), default="stretch")
    parser.add_argument("--start-sec", type=float, default=0.0)
    parser.add_argument(
        "--duration-sec",
        type=float,
        default=60.0,
        help="Demo duration; use 0 to render through the end of the video.",
    )
    parser.add_argument(
        "--flow-max-px",
        type=float,
        default=0.0,
        help="Color scale in panel pixels; 0 uses a per-frame robust auto scale.",
    )
    parser.add_argument(
        "--semseg-hold-sec",
        type=float,
        default=1.0,
        help="Maximum age for holding the latest 1 Hz semseg mask.",
    )
    parser.add_argument("--phase-max-age-sec", type=float, default=2.0)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace the requested demo video if it already exists.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Check input paths and report the proposed output without rendering.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if (
        args.display_fps < 0
        or args.output_fps < 0
        or args.size <= 0
        or args.canvas_width <= 0
        or args.canvas_height <= 0
    ):
        raise SystemExit("FPS values must be nonnegative and sizes positive.")
    if args.start_sec < 0 or args.duration_sec < 0:
        raise SystemExit("--start-sec and --duration-sec cannot be negative.")
    if args.flow_max_px < 0 or args.semseg_hold_sec < 0:
        raise SystemExit("--flow-max-px must be nonnegative and semseg hold nonnegative.")

    dataset_case = args.dataset_root / args.case
    video_path = args.video_root / f"{args.case}.mp4"
    if not dataset_case.is_dir():
        raise SystemExit(f"Dataset case not found: {dataset_case}")
    if not video_path.is_file():
        raise SystemExit(f"Source video not found: {video_path}")

    depth_path = args.depth_file or dataset_case / "depth" / "pgt_1hz.h5"
    flow_path = args.flow_file or dataset_case / "flow" / "pgt_v1.h5"
    phase_path = args.phase_file or dataset_case / "temporal" / "phase_gt_v1.h5"
    output_path = args.output or (
        PROJECT_ROOT / "visualize" / f"{args.case}_multimodal_demo.mp4"
    )

    metadata = video_metadata(video_path)
    source_fps = int(round(float(metadata["fps"])))
    display_fps = args.display_fps or source_fps
    output_fps = args.output_fps or display_fps
    if display_fps <= 0 or output_fps <= 0:
        raise SystemExit("Unable to determine source/display frame rate.")
    if output_fps % display_fps:
        raise SystemExit(
            "--output-fps must be an integer multiple of --display-fps."
        )
    canvas_width = args.canvas_width
    canvas_height = args.canvas_height
    panel_width = canvas_width // 2
    footer_height = max(100, int(round(canvas_height * 0.14)))
    panel_height = (canvas_height - footer_height) // 2
    footer_top = panel_height * 2
    start_index = int(round(args.start_sec * display_fps))
    if args.duration_sec == 0:
        max_frames = None
    else:
        max_frames = max(1, int(round(args.duration_sec * display_fps)))
    available_frames = max(
        0,
        int(
            math.ceil(
                int(metadata["frame_count"])
                * display_fps
                / float(metadata["fps"])
            )
        )
        - start_index,
    )
    if max_frames is None:
        max_frames = available_frames
    else:
        max_frames = min(max_frames, available_frames)
    if max_frames <= 0:
        raise SystemExit("The requested start time is at or beyond video end.")
    if args.dry_run:
        print(f"Case: {args.case}")
        print(
            f"Video: {metadata['width']}x{metadata['height']} @ "
            f"{metadata['fps']:g} FPS"
        )
        print(
            f"Display panel boxes: {panel_width}x{panel_height} "
            f"(source aspect preserved), sampling {display_fps} FPS; "
            f"MP4 output {output_fps} FPS"
        )
        print(
            f"Output canvas: {canvas_width}x{canvas_height}."
        )
        print(f"Range: target frame {start_index}, count {max_frames or 'to end'}")
        print(f"Depth: {depth_path} ({'present' if depth_path.is_file() else 'missing'})")
        print(f"Flow: {flow_path} ({'present' if flow_path.is_file() else 'missing'})")
        print(f"Phase: {phase_path} ({'present' if phase_path.is_file() else 'missing'})")
        print(f"Output: {output_path}")
        return 0

    depth_reader = None
    flow_reader = None
    writer = None
    try:
        if depth_path.is_file():
            depth_reader = H5IndexedReader(
                depth_path,
                data_keys=("depth", "valid_pixels"),
                index_key="target_index",
            )
        else:
            print(f"Warning: depth PGT missing: {depth_path}")
        if flow_path.is_file():
            flow_reader = H5IndexedReader(
                flow_path,
                data_keys=("backward_flow", "visibility", "confidence"),
                index_key="target_indices",
                index_column=1,
            )
        else:
            print(f"Warning: flow PGT missing: {flow_path}")
        phase_series = _read_phase_series(phase_path)
        if phase_series is None:
            print(
                "Warning: phase ground truth missing or has no completed chunks: "
                f"{phase_path}"
            )

        depth_rate = float(
            depth_reader.config.get("target_fps", args.display_fps)
            if depth_reader is not None
            else args.display_fps
        )
        flow_rate = float(
            flow_reader.config.get("target_fps", args.display_fps)
            if flow_reader is not None
            else args.display_fps
        )
        if flow_reader is not None and flow_rate < display_fps:
            print(
                f"Note: flow PGT is {flow_rate:g} Hz; display is {display_fps} Hz. "
                "The latest flow field will be held on intervening source frames."
            )
        if depth_reader is not None:
            configured_size = depth_reader.config.get("output_size")
            configured_transform = depth_reader.config.get("resize_mode")
            if (
                configured_size != args.size
                or configured_transform != args.resize_mode
            ):
                raise ValueError(
                    f"Depth output uses target_fps={depth_rate:g}, "
                    f"size={configured_size}, resize_mode={configured_transform}; "
                    f"requested size={args.size}, resize_mode={args.resize_mode}."
                )
        if flow_reader is not None:
            configured_size = flow_reader.config.get("input_size")
            configured_transform = flow_reader.config.get("resize_mode")
            if (
                configured_size != args.size
                or configured_transform != args.resize_mode
            ):
                raise ValueError(
                    f"Flow output uses target_fps={flow_rate:g}, "
                    f"size={configured_size}, resize_mode={configured_transform}; "
                    f"requested size={args.size}, resize_mode={args.resize_mode}."
                )

        display_times = [
            (start_index + offset) / float(display_fps)
            for offset in range(max_frames)
        ]
        depth_indices = [
            int(math.floor(timestamp * depth_rate + 1e-6))
            for timestamp in display_times
        ]
        depth_low, depth_high = _depth_limits(depth_reader, depth_indices)
        print(f"Depth heatmap range: [{depth_low:.4g}, {depth_high:.4g}]")

        mask_entries = _load_mask_entries(
            args.dataset_root, args.case, float(metadata["fps"])
        )
        mask_cache_path = None
        mask_cache = None

        output_path.parent.mkdir(parents=True, exist_ok=True)
        if output_path.exists() and not args.overwrite:
            raise FileExistsError(
                f"Demo output already exists: {output_path}. "
                "Choose another --output or pass --overwrite."
            )
        writer = cv2.VideoWriter(
            str(output_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            float(output_fps),
            (canvas_width, canvas_height),
        )
        if not writer.isOpened():
            raise RuntimeError(f"Unable to open output video: {output_path}")

        import tqdm

        progress = tqdm.tqdm(
            total=max_frames,
            desc=f"{args.case} multimodal demo",
            unit="frame",
            dynamic_ncols=True,
        )
        try:
            samples = iter_video_samples(
                video_path,
                target_fps=display_fps,
                size=args.size,
                resize_mode=args.resize_mode,
                start_target_index=start_index,
                max_frames=max_frames,
            )
            for sample in samples:
                source_panel = _model_image_to_panel(
                    sample.frame,
                    panel_width,
                    panel_height,
                    int(metadata["width"]),
                    int(metadata["height"]),
                    args.resize_mode,
                    cv2.INTER_LINEAR,
                )
                seg_path, seg_age = _find_semseg_mask(
                    mask_entries, sample.source_time, args.semseg_hold_sec
                )
                if seg_path is None:
                    semantic = _black_tile(panel_width, panel_height)
                else:
                    if seg_path != mask_cache_path:
                        raw_mask = cv2.imread(str(seg_path), cv2.IMREAD_COLOR)
                        if raw_mask is None:
                            raise ValueError(f"Unable to read mask: {seg_path}")
                        mask_cache = _resize_semseg(
                            raw_mask,
                            panel_width,
                            panel_height,
                            int(metadata["width"]),
                            int(metadata["height"]),
                            args.resize_mode,
                        )
                        mask_cache_path = seg_path
                    semantic = mask_cache.copy()
                    _draw_tile_title(
                        semantic,
                        8,
                        8,
                        f"Semseg 1 Hz (held {seg_age:.1f}s)",
                    )

                depth_index = int(math.floor(sample.target_time * depth_rate + 1e-6))
                depth_record = (
                    depth_reader.get(depth_index)
                    if depth_reader is not None else None
                )
                depth_model_tile = _depth_tile(
                    depth_record, args.size, depth_low, depth_high
                )
                depth = _model_image_to_panel(
                    depth_model_tile,
                    panel_width,
                    panel_height,
                    int(metadata["width"]),
                    int(metadata["height"]),
                    args.resize_mode,
                    cv2.INTER_LINEAR,
                )
                if depth_record is not None:
                    _draw_tile_title(depth, 8, 8, "Relative depth (PGT)")

                flow_start_time = sample.target_time - 1.0 / display_fps
                composed_flow = _flow_for_display(
                    flow_reader,
                    flow_start_time,
                    sample.target_time,
                    flow_rate,
                    display_fps,
                    args.size,
                )
                flow_scale_x, flow_scale_y = _flow_display_scales(
                    panel_width,
                    panel_height,
                    int(metadata["width"]),
                    int(metadata["height"]),
                    args.size,
                    args.resize_mode,
                )
                flow_model_tile, visible_fraction = _flow_tile(
                    composed_flow,
                    args.size,
                    args.flow_max_px,
                    flow_scale_x,
                    flow_scale_y,
                )
                flow = _model_image_to_panel(
                    flow_model_tile,
                    panel_width,
                    panel_height,
                    int(metadata["width"]),
                    int(metadata["height"]),
                    args.resize_mode,
                    cv2.INTER_LINEAR,
                )
                if visible_fraction is not None:
                    if flow_rate < display_fps:
                        flow_title = (
                            f"Flow {flow_rate:g}->{display_fps:g} Hz (resampled); "
                            f"{visible_fraction:.0%} visible"
                        )
                    else:
                        flow_title = (
                            f"{1.0 / display_fps:g}s composed flow; "
                            f"invisible=black ({visible_fraction:.0%} visible)"
                        )
                    _draw_tile_title(
                        flow,
                        8,
                        8,
                        flow_title,
                    )

                canvas = np.zeros(
                    (canvas_height, canvas_width, 3), dtype=np.uint8
                )
                canvas[:panel_height, :panel_width] = source_panel
                canvas[:panel_height, panel_width : 2 * panel_width] = flow
                canvas[panel_height : 2 * panel_height, :panel_width] = semantic
                canvas[
                    panel_height : 2 * panel_height, panel_width : 2 * panel_width
                ] = depth
                _draw_tile_title(
                    source_panel,
                    panel_width - 190,
                    panel_height - 36,
                    f"Original {sample.target_time:.1f}s",
                )
                canvas[:panel_height, :panel_width] = source_panel
                _draw_phase_footer(
                    canvas,
                    _phase_lines(
                        phase_series, sample.source_time, args.phase_max_age_sec
                    ),
                    footer_top,
                    canvas_width,
                    footer_height,
                )
                for _ in range(output_fps // display_fps):
                    writer.write(canvas)
                progress.update(1)
        finally:
            progress.close()
        print(f"Saved demo: {output_path}")
    finally:
        if writer is not None:
            writer.release()
        if depth_reader is not None:
            depth_reader.close()
        if flow_reader is not None:
            flow_reader.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
