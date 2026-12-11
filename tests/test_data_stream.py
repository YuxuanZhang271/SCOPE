from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np

from src.data import CaseFrameStream
from src.phase_labels import PHASE_NAMES
from src.preprocess.common import ChunkedH5Writer, FrameSample


class CaseFrameStreamTests(unittest.TestCase):
    def test_aligns_semseg_depth_flow_and_phase_by_frame_contract(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "dataset"
            video_root = Path(temporary) / "videos"
            case = root / "S01"
            for name in ("images", "labels", "depth", "flow", "temporal"):
                (case / name).mkdir(parents=True, exist_ok=True)
            video_root.mkdir()
            video_path = video_root / "S01.mp4"
            video_path.touch()
            (case / "labels" / "000000.txt").write_text(
                "1 0.1 0.1 0.8 0.1 0.8 0.8 0.1 0.8\n",
                encoding="utf-8",
            )

            depth_config = {
                "format": "test-depth",
                "output_size": 64,
                "resize_mode": "stretch",
            }
            with ChunkedH5Writer(
                case / "depth" / "pgt_1hz.h5", depth_config, resume=True
            ) as writer:
                writer.write_chunk(
                    0,
                    {
                        "source_frame": np.asarray([0], dtype=np.int64),
                        "depth": np.full((1, 64, 64), 176, dtype=np.float16),
                        "valid_pixels": np.ones((1, 64, 64), dtype=np.uint8),
                    },
                )

            flow_config = {
                "format": "test-flow",
                "input_size": 64,
                "resize_mode": "stretch",
                "target_fps": 30,
                "flow_direction": "current_to_previous",
                "flow_units": "input_pixels",
            }
            with ChunkedH5Writer(
                case / "flow" / "pgt_v1.h5", flow_config, resume=True
            ) as writer:
                writer.write_chunk(
                    0,
                    {
                        "target_indices": np.asarray([[0, 1]], dtype=np.int64),
                        "backward_flow": np.ones(
                            (1, 2, 8, 8), dtype=np.float16
                        ),
                        "visibility": np.ones((1, 1, 8, 8), dtype=np.uint8),
                        "confidence": np.full(
                            (1, 1, 8, 8), 128, dtype=np.uint8
                        ),
                    },
                )

            phase_config = {
                "format": "scope_doctor_phase_ground_truth_v1",
                "phase_names": list(PHASE_NAMES),
                "phase_intervals": [
                    {"start_frame": 0, "end_frame": 30, "phase_id": 1}
                ],
            }
            with h5py.File(case / "temporal" / "phase_gt_v1.h5", "w") as stream:
                stream.attrs["config_json"] = json.dumps(phase_config)

            valid = np.ones((64, 64), dtype=np.uint8)
            samples = [
                FrameSample(
                    target_index=index,
                    source_index=index,
                    target_time=index / 30,
                    source_time=index / 30,
                    frame=np.zeros((64, 64, 3), dtype=np.uint8),
                    valid_mask=valid,
                )
                for index in (0, 1)
            ]
            with (
                patch(
                    "src.data.video_metadata",
                    return_value={
                        "fps": 30.0,
                        "frame_count": 2,
                        "width": 64,
                        "height": 64,
                    },
                ),
                patch(
                    "src.data.iter_video_samples",
                    return_value=iter(samples),
                ),
            ):
                with CaseFrameStream(
                    root, video_root, "S01", size=64, target_fps=30
                ) as stream:
                    frames = list(stream.iter_frames())

        self.assertEqual(len(frames), 2)
        self.assertIsNotNone(frames[0].semantic_target)
        self.assertEqual(int(frames[0].semantic_target[20, 20]), 1)
        self.assertIsNotNone(frames[0].depth_target)
        self.assertIsNone(frames[0].flow_target)
        self.assertEqual(frames[0].phase_id, 1)
        self.assertIsNone(frames[1].semantic_target)
        self.assertIsNone(frames[1].depth_target)
        np.testing.assert_array_equal(frames[1].flow_target, np.ones((2, 8, 8)))
        self.assertAlmostEqual(float(frames[1].flow_confidence.mean()), 128 / 255)
        self.assertEqual(frames[1].phase_id, 1)

    def test_partial_flow_mode_masks_missing_pairs(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "dataset"
            video_root = Path(temporary) / "videos"
            case = root / "S01"
            for name in ("images", "flow", "temporal"):
                (case / name).mkdir(parents=True, exist_ok=True)
            video_root.mkdir()
            (video_root / "S01.mp4").touch()
            with ChunkedH5Writer(
                case / "flow" / "pgt_v1.h5",
                {
                    "input_size": 64,
                    "resize_mode": "stretch",
                    "target_fps": 30,
                },
            ) as output:
                output.write_chunk(
                    0,
                    {
                        "target_indices": np.asarray([[0, 1]], dtype=np.int64),
                        "backward_flow": np.zeros((1, 2, 8, 8), dtype=np.float16),
                        "visibility": np.ones((1, 1, 8, 8), dtype=np.uint8),
                        "confidence": np.full(
                            (1, 1, 8, 8), 255, dtype=np.uint8
                        ),
                    },
                )
            with h5py.File(case / "temporal" / "phase_gt_v1.h5", "w") as stream:
                stream.attrs["config_json"] = json.dumps(
                    {
                        "format": "scope_doctor_phase_ground_truth_v1",
                        "phase_names": list(PHASE_NAMES),
                        "phase_intervals": [
                            {"start_frame": 0, "end_frame": 2, "phase_id": 1}
                        ],
                    }
                )

            valid = np.ones((64, 64), dtype=np.uint8)
            samples = [
                FrameSample(
                    target_index=index,
                    source_index=index,
                    target_time=index / 30,
                    source_time=index / 30,
                    frame=np.zeros((64, 64, 3), dtype=np.uint8),
                    valid_mask=valid,
                )
                for index in range(3)
            ]
            metadata = {
                "fps": 30.0,
                "frame_count": 3,
                "width": 64,
                "height": 64,
            }
            with (
                patch("src.data.video_metadata", return_value=metadata),
                patch(
                    "src.data.iter_video_samples",
                    return_value=iter(samples),
                ),
            ):
                with CaseFrameStream(
                    root, video_root, "S01", size=64, target_fps=30
                ) as stream:
                    with self.assertRaisesRegex(KeyError, "Missing flow target"):
                        list(stream.iter_frames())

            with (
                patch("src.data.video_metadata", return_value=metadata),
                patch(
                    "src.data.iter_video_samples",
                    return_value=iter(samples),
                ),
            ):
                with CaseFrameStream(
                    root,
                    video_root,
                    "S01",
                    size=64,
                    target_fps=30,
                    allow_partial_flow=True,
                ) as stream:
                    frames = list(stream.iter_frames())
            self.assertIsNone(frames[2].flow_target)
            self.assertIsNone(frames[2].flow_visibility)


if __name__ == "__main__":
    unittest.main()
