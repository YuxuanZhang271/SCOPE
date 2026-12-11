"""Timestamp-aligned streaming dataset access for SCOPE training and evaluation."""

from __future__ import annotations

import ast
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import h5py
import numpy as np

from src.dataset_cases import validate_case_selection
from src.phase_labels import NUM_PHASES, PHASE_NAMES, TRANSITION_PHASE_ID
from src.preprocess.common import (
    DEFAULT_DATASET_ROOT,
    DEFAULT_VIDEO_ROOT,
    FrameSample,
    iter_video_samples,
    video_metadata,
)
from src.semantic_labels import (
    NUM_SEMANTIC_CLASSES,
    RAW_ID_TO_TRAIN_ID,
)


@dataclass(frozen=True)
class SupervisedFrame:
    """One native-rate frame and whichever aligned targets are available."""

    image_rgb: np.ndarray
    target_index: int
    source_frame: int
    target_time_sec: float
    source_time_sec: float
    semantic_target: np.ndarray | None
    depth_target: np.ndarray | None
    depth_valid: np.ndarray | None
    flow_target: np.ndarray | None
    flow_visibility: np.ndarray | None
    flow_confidence: np.ndarray | None
    phase_id: int
    phase_annotated: bool


class H5IndexReader:
    """Read indexed rows from the chunked HDF5 schema used by preprocessors."""

    def __init__(
        self,
        path: Path,
        *,
        index_key: str,
        data_keys: tuple[str, ...],
        index_column: int | None = None,
    ) -> None:
        self.path = Path(path)
        try:
            self.file = h5py.File(self.path, "r")
        except OSError as error:
            raise RuntimeError(
                f"Cannot read {self.path}; ensure its writer has closed the file."
            ) from error
        if "chunks" not in self.file:
            self.close()
            raise ValueError(f"No chunk groups found in {self.path}.")

        config_text = self.file.attrs.get("config_json", "{}")
        if isinstance(config_text, bytes):
            config_text = config_text.decode("utf-8")
        self.config = json.loads(str(config_text))
        self.data_keys = data_keys
        self.index_map: dict[int, tuple[str, int]] = {}
        self.cached_group: str | None = None
        self.cached_data: dict[str, np.ndarray] = {}

        for group_name in sorted(self.file["chunks"].keys()):
            group = self.file["chunks"][group_name]
            if not bool(group.attrs.get("complete", False)) or index_key not in group:
                continue
            indices = np.asarray(group[index_key][()])
            if index_column is not None:
                if indices.ndim != 2 or index_column >= indices.shape[1]:
                    self.close()
                    raise ValueError(
                        f"Unexpected {index_key} shape in {self.path}::{group_name}: "
                        f"{indices.shape}"
                    )
                indices = indices[:, index_column]
            else:
                indices = indices.reshape(-1)
            for offset, index in enumerate(indices):
                key = int(index)
                if key in self.index_map:
                    self.close()
                    raise ValueError(f"Duplicate index {key} in {self.path}.")
                self.index_map[key] = (group_name, offset)

        if not self.index_map:
            self.close()
            raise ValueError(f"No complete indexed rows found in {self.path}.")

    def get(self, index: int) -> dict[str, np.ndarray] | None:
        location = self.index_map.get(int(index))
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
        return {key: value[offset] for key, value in self.cached_data.items()}

    def close(self) -> None:
        if getattr(self, "file", None) is not None and self.file:
            self.file.close()


def rasterize_semseg_label(
    path: Path,
    *,
    size: int,
    source_width: int,
    source_height: int,
    resize_mode: str,
    valid_pixels: np.ndarray,
) -> np.ndarray:
    """Rasterize YOLO polygon rows into canonical zero-based semantic IDs."""

    if size <= 0 or source_width <= 0 or source_height <= 0:
        raise ValueError("Image dimensions must be positive.")
    # OpenCV drawing does not support NumPy's signed int64 image layout.
    mask = np.zeros((size, size), dtype=np.uint8)
    if resize_mode == "stretch":
        crop_left = crop_top = 0.0
        crop_width, crop_height = float(source_width), float(source_height)
        scale_x = scale_y = float(size) / max(crop_width, crop_height)
        pad_left = pad_top = 0.0
        stretch = True
    elif resize_mode == "center-crop":
        side = float(min(source_width, source_height))
        crop_left = (source_width - side) / 2.0
        crop_top = (source_height - side) / 2.0
        crop_width = crop_height = side
        scale_x = scale_y = size / side
        pad_left = pad_top = 0.0
        stretch = False
    elif resize_mode == "letterbox":
        factor = min(size / source_width, size / source_height)
        resized_width = max(1, min(size, int(round(source_width * factor))))
        resized_height = max(1, min(size, int(round(source_height * factor))))
        crop_left = crop_top = 0.0
        crop_width, crop_height = float(source_width), float(source_height)
        scale_x = resized_width / crop_width
        scale_y = resized_height / crop_height
        pad_left = float((size - resized_width) // 2)
        pad_top = float((size - resized_height) // 2)
        stretch = False
    else:
        raise ValueError(f"Unsupported resize mode: {resize_mode}")

    if not path.is_file():
        return mask
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        fields = line.split()
        if not fields:
            continue
        try:
            raw_id = int(fields[0])
            coordinates = np.asarray([float(value) for value in fields[1:]], dtype=np.float64)
        except ValueError as error:
            raise ValueError(f"Invalid polygon row {path}:{line_number}") from error
        if raw_id not in RAW_ID_TO_TRAIN_ID:
            raise ValueError(
                f"Unknown semantic class ID {raw_id} in {path}:{line_number}"
            )
        if coordinates.size < 6 or coordinates.size % 2:
            raise ValueError(
                f"Expected at least three normalized points in {path}:{line_number}"
            )
        if not np.isfinite(coordinates).all():
            raise ValueError(f"Non-finite polygon point in {path}:{line_number}")

        points = coordinates.reshape(-1, 2)
        x = points[:, 0] * max(source_width - 1, 1)
        y = points[:, 1] * max(source_height - 1, 1)
        x = (x - crop_left) * scale_x + pad_left
        y = (y - crop_top) * scale_y + pad_top
        if stretch:
            # Stretch maps each original axis to the full square independently.
            x = points[:, 0] * (size - 1)
            y = points[:, 1] * (size - 1)
        xy = np.rint(np.stack((x, y), axis=1))
        xy = np.clip(xy, 0, size - 1).astype(np.int32)
        cv2.fillPoly(mask, [xy], RAW_ID_TO_TRAIN_ID[raw_id])

    valid = np.asarray(valid_pixels)
    if valid.shape != mask.shape:
        raise ValueError(
            f"valid_pixels has shape {valid.shape}; expected {mask.shape}."
        )
    mask[valid == 0] = 255
    return mask


def _phase_contract(path: Path) -> tuple[dict, list[tuple[int, int, int]]]:
    try:
        with h5py.File(path, "r") as stream:
            raw = stream.attrs.get("config_json", "{}")
            if isinstance(raw, bytes):
                raw = raw.decode("utf-8")
            config = json.loads(str(raw))
    except OSError as error:
        raise RuntimeError(
            f"Cannot read {path}; ensure its writer has closed the file."
        ) from error
    if config.get("format") != "scope_doctor_phase_ground_truth_v1":
        raise ValueError(f"Unexpected phase ground-truth format in {path}.")
    if tuple(config.get("phase_names", ())) != PHASE_NAMES:
        raise ValueError(f"Phase-name mapping mismatch in {path}.")
    intervals = [
        (int(item["start_frame"]), int(item["end_frame"]), int(item["phase_id"]))
        for item in config.get("phase_intervals", [])
    ]
    return config, intervals


class CaseFrameStream:
    """Chronological 30 Hz frame/target stream for a single video case."""

    def __init__(
        self,
        dataset_root: Path = DEFAULT_DATASET_ROOT,
        video_root: Path = DEFAULT_VIDEO_ROOT,
        case_name: str = "S01",
        *,
        size: int = 512,
        target_fps: int = 30,
        resize_mode: str = "stretch",
        decode_threads: int = 4,
        allow_partial_flow: bool = False,
    ) -> None:
        self.dataset_root = Path(dataset_root)
        self.video_root = Path(video_root)
        self.case_name = case_name
        validate_case_selection(
            self.dataset_root,
            [case_name],
            operation="data stream",
            allow_partial_flow=allow_partial_flow,
        )
        self.case_dir = self.dataset_root / case_name
        self.video_path = self.video_root / f"{case_name}.mp4"
        self.size = size
        self.target_fps = target_fps
        self.resize_mode = resize_mode
        self.decode_threads = decode_threads
        self.allow_partial_flow = bool(allow_partial_flow)
        if size <= 0 or target_fps <= 0 or decode_threads <= 0:
            raise ValueError("size, target_fps, and decode_threads must be positive.")
        if not (self.case_dir / "images").is_dir():
            raise FileNotFoundError(f"Case images not found: {self.case_dir / 'images'}")
        if not self.video_path.is_file():
            raise FileNotFoundError(f"Source video not found: {self.video_path}")

        self.metadata = video_metadata(self.video_path)
        self.depth_reader: H5IndexReader | None = None
        self.flow_reader: H5IndexReader | None = None
        self.phase_config, self.phase_intervals = _phase_contract(
            self.case_dir / "temporal" / "phase_gt_v1.h5"
        )
        try:
            self._open_target_readers()
        except Exception:
            self.close()
            raise

    def _open_target_readers(self) -> None:
        depth_path = self.case_dir / "depth" / "pgt_1hz.h5"
        flow_path = self.case_dir / "flow" / "pgt_v1.h5"
        if depth_path.is_file():
            self.depth_reader = H5IndexReader(
                depth_path,
                index_key="source_frame",
                data_keys=("depth", "valid_pixels"),
            )
            depth_config = self.depth_reader.config
            if (
                depth_config.get("output_size") != self.size
                or depth_config.get("resize_mode") != self.resize_mode
            ):
                raise ValueError(
                    f"{self.case_name} depth PGT preprocessing does not match "
                    f"size={self.size}, resize_mode={self.resize_mode}."
                )
        if flow_path.is_file():
            self.flow_reader = H5IndexReader(
                flow_path,
                index_key="target_indices",
                index_column=1,
                data_keys=("backward_flow", "visibility", "confidence"),
            )
            flow_config = self.flow_reader.config
            if (
                flow_config.get("input_size") != self.size
                or flow_config.get("resize_mode") != self.resize_mode
                or flow_config.get("target_fps") != self.target_fps
            ):
                raise ValueError(
                    f"{self.case_name} flow PGT preprocessing does not match "
                    f"size={self.size}, resize_mode={self.resize_mode}, "
                    f"target_fps={self.target_fps}."
                )

    def _phase_at_source_frame(self, source_frame: int) -> tuple[int, bool]:
        for start, end, phase_id in self.phase_intervals:
            if start <= source_frame <= end:
                return phase_id, True
        return TRANSITION_PHASE_ID, False

    def iter_frames(
        self,
        max_frames: int | None = None,
        start_sec: float = 0.0,
    ) -> Iterator[SupervisedFrame]:
        if start_sec < 0:
            raise ValueError("start_sec cannot be negative.")
        start_target_index = int(round(start_sec * self.target_fps))
        labels_dir = self.case_dir / "labels"
        for sample in iter_video_samples(
            self.video_path,
            target_fps=self.target_fps,
            size=self.size,
            resize_mode=self.resize_mode,
            start_target_index=start_target_index,
            max_frames=max_frames,
            decode_threads=self.decode_threads,
        ):
            image_rgb = cv2.cvtColor(sample.frame, cv2.COLOR_BGR2RGB)
            label_path = labels_dir / f"{sample.source_index:06d}.txt"
            semantic_target = None
            if label_path.is_file():
                semantic_target = rasterize_semseg_label(
                    label_path,
                    size=self.size,
                    source_width=int(self.metadata["width"]),
                    source_height=int(self.metadata["height"]),
                    resize_mode=self.resize_mode,
                    valid_pixels=sample.valid_mask,
                )

            depth_target = None
            depth_valid = None
            if self.depth_reader is not None:
                depth_record = self.depth_reader.get(sample.source_index)
                if depth_record is not None and "depth" in depth_record:
                    depth_target = np.asarray(depth_record["depth"], dtype=np.float32)
                    depth_valid = np.asarray(
                        depth_record.get(
                            "valid_pixels",
                            np.ones((self.size, self.size), dtype=np.uint8),
                        ),
                        dtype=np.uint8,
                    )

            flow_target = None
            flow_visibility = None
            flow_confidence = None
            if self.flow_reader is not None and sample.target_index > 0:
                flow_record = self.flow_reader.get(sample.target_index)
                if flow_record is None:
                    if not self.allow_partial_flow:
                        raise KeyError(
                            f"Missing flow target for {self.case_name} target frame "
                            f"{sample.target_index}."
                        )
                else:
                    flow_target = np.asarray(
                        flow_record["backward_flow"], dtype=np.float32
                    )
                    flow_visibility = np.asarray(
                        flow_record["visibility"], dtype=np.float32
                    )
                    flow_confidence = np.asarray(
                        flow_record["confidence"], dtype=np.float32
                    ) / 255.0

            phase_id, phase_annotated = self._phase_at_source_frame(
                sample.source_index
            )
            yield SupervisedFrame(
                image_rgb=image_rgb,
                target_index=sample.target_index,
                source_frame=sample.source_index,
                target_time_sec=sample.target_time,
                source_time_sec=sample.source_time,
                semantic_target=semantic_target,
                depth_target=depth_target,
                depth_valid=depth_valid,
                flow_target=flow_target,
                flow_visibility=flow_visibility,
                flow_confidence=flow_confidence,
                phase_id=phase_id,
                phase_annotated=phase_annotated,
            )

    def close(self) -> None:
        if self.depth_reader is not None:
            self.depth_reader.close()
            self.depth_reader = None
        if self.flow_reader is not None:
            self.flow_reader.close()
            self.flow_reader = None

    def __enter__(self) -> "CaseFrameStream":
        return self

    def __exit__(self, _exc_type, _exc_value, _traceback) -> None:
        self.close()
