from __future__ import annotations

import argparse
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np

from src.phase_labels import NUM_PHASES, PHASE_NAMES
from src.preprocess.phase_gt import _read_intervals, _write_case


class PhaseGroundTruthTests(unittest.TestCase):
    def test_interval_endpoints_are_inclusive_and_sorted(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "S01.txt"
            path.write_text(
                "{2: [['000090', '000120']], 1: [['000000', '000030']]}",
                encoding="utf-8",
            )

            self.assertEqual(
                _read_intervals(path),
                [(0, 30, 1), (90, 120, 2)],
            )

    def test_overlapping_intervals_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "S01.txt"
            path.write_text(
                "{1: [['000000', '000030']], 2: [['000030', '000060']]}",
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "Overlapping"):
                _read_intervals(path)

    def test_gap_frames_become_phase_zero_in_hdf5(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "dataset"
            case_dir = root / "S01"
            image_dir = case_dir / "images"
            annotation_root = root / "Temporal_class_refined"
            video_root = Path(temporary) / "videos"
            image_dir.mkdir(parents=True)
            annotation_root.mkdir()
            video_root.mkdir()

            for frame_id in (0, 30, 60, 90):
                (image_dir / f"{frame_id:06d}.jpg").touch()
            (annotation_root / "S01.txt").write_text(
                "{1: [['000000', '000030']], 2: [['000090', '000090']]}",
                encoding="utf-8",
            )
            (video_root / "S01.mp4").touch()

            args = argparse.Namespace(
                video_root=video_root,
                chunk_size=2,
                output_name="phase_gt_v1.h5",
                dry_run=False,
                resume=True,
            )
            with patch(
                "src.preprocess.phase_gt.video_metadata",
                return_value={"fps": 30.0, "frame_count": 121},
            ):
                output_path, counts = _write_case(
                    args, root, annotation_root, "S01"
                )

            np.testing.assert_array_equal(counts, [1, 2, 1, 0, 0, 0, 0, 0])
            with h5py.File(output_path, "r") as stream:
                self.assertEqual(PHASE_NAMES[0], "Transition period")
                self.assertEqual(len(PHASE_NAMES), NUM_PHASES)
                groups = stream["chunks"]
                phase_ids = np.concatenate(
                    [groups[name]["phase_id"][()] for name in sorted(groups)]
                )
                annotated = np.concatenate(
                    [groups[name]["phase_annotated"][()] for name in sorted(groups)]
                )
                probabilities = np.concatenate(
                    [
                        groups[name]["phase_probabilities"][()]
                        for name in sorted(groups)
                    ],
                    axis=0,
                )

            np.testing.assert_array_equal(phase_ids, [1, 1, 0, 2])
            np.testing.assert_array_equal(annotated, [1, 1, 0, 1])
            np.testing.assert_array_equal(probabilities.argmax(axis=1), phase_ids)
            np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)


if __name__ == "__main__":
    unittest.main()
