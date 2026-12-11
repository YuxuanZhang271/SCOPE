from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.data import CaseFrameStream
from src.dataset_cases import (
    EXCLUSION_MANIFEST_FORMAT,
    validate_case_selection,
)
from src.evaluate import evaluate_cases
from src.train import main as train_main


class DatasetCaseExclusionTests(unittest.TestCase):
    @staticmethod
    def _write_exclusion_manifest(root: Path) -> None:
        (root / "case_exclusions.json").write_text(
            json.dumps(
                {
                    "format": EXCLUSION_MANIFEST_FORMAT,
                    "excluded_cases": [
                        {
                            "case": "S09",
                            "reason": "Incomplete flow PGT.",
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )

    def test_missing_manifest_allows_case_selection(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            validate_case_selection(Path(temporary), ["S01"])

    def test_manifest_rejects_explicitly_selected_case(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self._write_exclusion_manifest(root)

            with self.assertRaisesRegex(
                ValueError, "training split includes excluded case.*S09"
            ):
                validate_case_selection(
                    root, ["S01", "S09"], operation="training split"
                )

    def test_partial_flow_mode_allows_other_task_supervision(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self._write_exclusion_manifest(root)
            validate_case_selection(
                root,
                ["S09"],
                operation="training split",
                allow_partial_flow=True,
            )

    def test_case_frame_stream_rejects_excluded_case_before_opening_inputs(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "dataset"
            root.mkdir()
            self._write_exclusion_manifest(root)

            with self.assertRaisesRegex(ValueError, "S09: Incomplete flow PGT"):
                CaseFrameStream(root, Path(temporary) / "videos", "S09")

    def test_train_and_evaluation_reject_excluded_cases(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self._write_exclusion_manifest(root)

            with self.assertRaisesRegex(
                SystemExit, "training split includes excluded case.*S09"
            ):
                train_main(
                    [
                        "--dataset-root",
                        str(root),
                        "--train-cases",
                        "S09",
                        "--val-cases",
                        "",
                        "--test-cases",
                        "",
                        "--no-allow-partial-flow",
                    ]
                )

            import torch

            with self.assertRaisesRegex(
                ValueError, "evaluation includes excluded case.*S09"
            ):
                evaluate_cases(
                    None,
                    ["S09"],
                    dataset_root=root,
                    device=torch.device("cpu"),
                    depth_scale=1.0,
                )

    def test_malformed_manifest_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "case_exclusions.json").write_text(
                '{"format":"unknown","excluded_cases":[]}', encoding="utf-8"
            )

            with self.assertRaisesRegex(ValueError, "Unsupported.*format"):
                validate_case_selection(root, ["S01"])


if __name__ == "__main__":
    unittest.main()
