from __future__ import annotations

import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from src.preprocess.common import matching_video_cases
from src.preprocess.flow import build_parser


class VideoCaseSelectionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        root = Path(self.temporary.name)
        self.dataset_root = root / "dataset"
        self.video_root = root / "videos"
        self.video_root.mkdir()

        for case_name in ("S01", "S08", "S09", "S10", "S11"):
            (self.dataset_root / case_name / "images").mkdir(parents=True)
            (self.video_root / f"{case_name}.mp4").touch()
        (self.video_root / "S32.mp4").touch()

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_start_case_includes_it_and_later_cases(self) -> None:
        cases, unmatched = matching_video_cases(
            self.dataset_root, self.video_root, start_case="S09"
        )

        self.assertEqual(
            [case_name for case_name, _ in cases],
            ["S09", "S10", "S11"],
        )
        self.assertEqual(unmatched, ["S32"])

    def test_single_case_selection_remains_exact(self) -> None:
        cases, _ = matching_video_cases(
            self.dataset_root, self.video_root, case_name="S09"
        )

        self.assertEqual([case_name for case_name, _ in cases], ["S09"])

    def test_unknown_start_case_is_rejected(self) -> None:
        with self.assertRaisesRegex(FileNotFoundError, "start case"):
            matching_video_cases(
                self.dataset_root, self.video_root, start_case="S12"
            )

    def test_case_and_start_case_are_mutually_exclusive(self) -> None:
        parser = build_parser()
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                parser.parse_args(["--case", "S09", "--start-case", "S10"])


if __name__ == "__main__":
    unittest.main()
