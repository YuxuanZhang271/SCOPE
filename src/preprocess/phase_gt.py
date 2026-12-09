"""Convert refined phase-interval annotations to per-case 1 Hz ground truth."""

from __future__ import annotations

import argparse
import ast
from pathlib import Path

import numpy as np

from ..phase_labels import NUM_PHASES, PHASE_NAMES, TRANSITION_PHASE_ID
from .common import (
    DEFAULT_DATASET_ROOT,
    DEFAULT_VIDEO_ROOT,
    ChunkedH5Writer,
    list_case_images,
    sha256_file,
    video_metadata,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Convert Temporal_class_refined/Sxx.txt intervals into chunked "
            "per-case phase ground truth at the stored 1 Hz image timestamps."
        )
    )
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument(
        "--annotation-root",
        type=Path,
        default=None,
        help="Defaults to <dataset-root>/Temporal_class_refined.",
    )
    parser.add_argument("--video-root", type=Path, default=DEFAULT_VIDEO_ROOT)
    parser.add_argument("--case", default=None, help="Process only one case, e.g. S01.")
    parser.add_argument("--chunk-size", type=int, default=256)
    parser.add_argument("--output-name", default="phase_gt_v1.h5")
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Resume complete HDF5 chunks when the annotation/config hash matches.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate annotations and report coverage without writing HDF5.",
    )
    return parser


def _read_intervals(path: Path) -> list[tuple[int, int, int]]:
    try:
        raw = ast.literal_eval(path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError, ValueError) as error:
        raise ValueError(f"Unable to parse phase annotation {path}: {error}") from error
    if not isinstance(raw, dict):
        raise ValueError(f"Phase annotation must be a dictionary: {path}")

    intervals: list[tuple[int, int, int]] = []
    for raw_phase_id, raw_spans in raw.items():
        try:
            phase_id = int(raw_phase_id)
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"Invalid phase ID {raw_phase_id!r} in {path}"
            ) from error
        if phase_id <= TRANSITION_PHASE_ID or phase_id >= NUM_PHASES:
            raise ValueError(
                f"Phase ID {phase_id} in {path} must be in "
                f"[1, {NUM_PHASES - 1}]."
            )
        if not isinstance(raw_spans, (list, tuple)):
            raise ValueError(f"Intervals for phase {phase_id} must be a list in {path}")

        for span in raw_spans:
            if not isinstance(span, (list, tuple)) or len(span) != 2:
                raise ValueError(
                    f"Expected [start_frame, end_frame] for phase {phase_id} "
                    f"in {path}; got {span!r}."
                )
            try:
                start_frame, end_frame = (int(value) for value in span)
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"Non-integer frame range {span!r} in {path}"
                ) from error
            if start_frame < 0 or end_frame < start_frame:
                raise ValueError(f"Invalid frame range {span!r} in {path}")
            intervals.append((start_frame, end_frame, phase_id))

    intervals.sort()
    for previous, current in zip(intervals, intervals[1:]):
        if current[0] <= previous[1]:
            raise ValueError(
                f"Overlapping phase intervals in {path}: {previous} and {current}"
            )
    return intervals


def _prepare_case(
    dataset_root: Path,
    annotation_root: Path,
    video_root: Path,
    case_name: str,
) -> tuple[list[dict[str, object]], list[tuple[int, int, int]], float]:
    annotation_path = annotation_root / f"{case_name}.txt"
    if not annotation_path.is_file():
        raise FileNotFoundError(f"Phase annotation not found: {annotation_path}")
    intervals = _read_intervals(annotation_path)

    video_path = video_root / f"{case_name}.mp4"
    if not video_path.is_file():
        raise FileNotFoundError(f"Source video not found: {video_path}")
    metadata = video_metadata(video_path)
    source_fps = float(metadata["fps"])
    frame_count = int(metadata["frame_count"])

    for start_frame, end_frame, _ in intervals:
        if frame_count > 0 and end_frame >= frame_count:
            raise ValueError(
                f"{case_name}: interval end {end_frame} exceeds the source "
                f"video's last frame {frame_count - 1}."
            )

    images = list_case_images(dataset_root, case_name)
    samples: list[dict[str, object]] = []
    previous_source_time: float | None = None
    for image_path in images:
        if not image_path.stem.isdigit():
            raise ValueError(
                f"Expected numeric source-frame filename, got {image_path}."
            )
        source_frame = int(image_path.stem)
        if frame_count > 0 and source_frame >= frame_count:
            raise ValueError(
                f"{image_path} refers to source frame {source_frame}, but "
                f"{video_path.name} has {frame_count} frame(s)."
            )
        source_time = source_frame / source_fps
        target_index = int(round(source_time))
        target_time = float(target_index)
        if abs(source_time - target_time) > 0.05:
            raise ValueError(
                f"{image_path.name} maps to {source_time:.3f}s, not the 1 Hz grid."
            )
        if previous_source_time is not None:
            if abs((source_time - previous_source_time) - 1.0) > 0.05:
                raise ValueError(
                    f"{case_name} images are not uniformly 1 Hz near "
                    f"{image_path.name}."
                )
        previous_source_time = source_time

        matches = [
            phase_id
            for start_frame, end_frame, phase_id in intervals
            if start_frame <= source_frame <= end_frame
        ]
        if len(matches) > 1:
            raise ValueError(
                f"{case_name}: source frame {source_frame} matches multiple "
                f"phase intervals: {matches}"
            )
        phase_id = matches[0] if matches else TRANSITION_PHASE_ID
        samples.append(
            {
                "target_index": target_index,
                "source_frame": source_frame,
                "target_time_sec": target_time,
                "source_time_sec": source_time,
                "image_name": image_path.name,
                "phase_id": phase_id,
                "phase_annotated": int(bool(matches)),
            }
        )

    return samples, intervals, source_fps


def _annotation_reference(path: Path, dataset_root: Path) -> str:
    try:
        return path.resolve().relative_to(dataset_root.resolve()).as_posix()
    except ValueError:
        return path.name


def _write_case(
    args: argparse.Namespace,
    dataset_root: Path,
    annotation_root: Path,
    case_name: str,
) -> tuple[Path, np.ndarray]:
    samples, intervals, source_fps = _prepare_case(
        dataset_root, annotation_root, args.video_root, case_name
    )
    annotation_path = annotation_root / f"{case_name}.txt"
    config = {
        "format": "scope_doctor_phase_ground_truth_v1",
        "case": case_name,
        "annotation_source": _annotation_reference(annotation_path, dataset_root),
        "annotation_sha256": sha256_file(annotation_path),
        "source_fps": source_fps,
        "target_fps": 1.0,
        "input_source": "images/",
        "frame_id_unit": "source_video_frame",
        "interval_endpoints": "inclusive",
        "uncovered_phase_id": TRANSITION_PHASE_ID,
        "uncovered_phase_name": PHASE_NAMES[TRANSITION_PHASE_ID],
        "num_phases": NUM_PHASES,
        "phase_names": list(PHASE_NAMES),
        "phase_intervals": [
            {"start_frame": start, "end_frame": end, "phase_id": phase_id}
            for start, end, phase_id in intervals
        ],
        "image_count": len(samples),
        "chunk_size": args.chunk_size,
        "label_encoding": "integer phase_id plus one-hot phase_probabilities",
    }

    output_path = dataset_root / case_name / "temporal" / args.output_name
    phase_ids = np.asarray(
        [sample["phase_id"] for sample in samples], dtype=np.uint8
    )
    if not args.dry_run:
        with ChunkedH5Writer(output_path, config, resume=args.resume) as writer:
            for chunk_index, start in enumerate(
                range(0, len(samples), args.chunk_size)
            ):
                if writer.is_complete(chunk_index):
                    continue
                chunk = samples[start : start + args.chunk_size]
                chunk_ids = phase_ids[start : start + args.chunk_size]
                arrays = {
                    "target_index": np.asarray(
                        [sample["target_index"] for sample in chunk], dtype=np.int64
                    ),
                    "source_frame": np.asarray(
                        [sample["source_frame"] for sample in chunk], dtype=np.int64
                    ),
                    "target_time_sec": np.asarray(
                        [sample["target_time_sec"] for sample in chunk],
                        dtype=np.float64,
                    ),
                    "source_time_sec": np.asarray(
                        [sample["source_time_sec"] for sample in chunk],
                        dtype=np.float64,
                    ),
                    "image_name": np.asarray(
                        [str(sample["image_name"]).encode("utf-8") for sample in chunk],
                        dtype="S32",
                    ),
                    "phase_id": chunk_ids,
                    "phase_annotated": np.asarray(
                        [sample["phase_annotated"] for sample in chunk],
                        dtype=np.uint8,
                    ),
                    "phase_probabilities": np.eye(
                        NUM_PHASES, dtype=np.float16
                    )[chunk_ids],
                }
                writer.write_chunk(chunk_index, arrays)

    counts = np.bincount(phase_ids, minlength=NUM_PHASES)
    print(
        f"[{case_name}] {'phase GT dry run' if args.dry_run else 'phase GT'}: "
        f"{len(samples)} frame(s), transition={int(counts[0])}, "
        f"output={output_path}"
    )
    return output_path, counts


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.chunk_size <= 0:
        raise SystemExit("--chunk-size must be positive.")
    if Path(args.output_name).name != args.output_name:
        raise SystemExit("--output-name must be a filename, not a path.")

    dataset_root = Path(args.dataset_root)
    annotation_root = (
        Path(args.annotation_root)
        if args.annotation_root is not None
        else dataset_root / "Temporal_class_refined"
    )
    if not dataset_root.is_dir() or not annotation_root.is_dir():
        raise SystemExit("Dataset root or Temporal_class_refined directory is missing.")
    if not Path(args.video_root).is_dir():
        raise SystemExit(f"Video root not found: {args.video_root}")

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

    annotation_cases = {path.stem for path in annotation_root.glob("S*.txt")}
    case_names = {path.name for path in case_dirs}
    if not args.case:
        missing = sorted(case_names - annotation_cases)
        extra = sorted(annotation_cases - case_names)
        if missing or extra:
            raise SystemExit(
                f"Annotation/case mismatch: missing={missing}, extra={extra}"
            )

    transition_total = 0
    frame_total = 0
    for case_dir in case_dirs:
        _, counts = _write_case(
            args, dataset_root, annotation_root, case_dir.name
        )
        frame_total += int(counts.sum())
        transition_total += int(counts[TRANSITION_PHASE_ID])
    print(
        f"Total: {frame_total} frame(s); phase 0 transitions/uncovered: "
        f"{transition_total} ({transition_total / max(frame_total, 1):.2%})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
