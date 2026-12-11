from __future__ import annotations

import unittest
from pathlib import Path

from src.dataset_cases import load_case_split


class CaseSplitTests(unittest.TestCase):
    def test_manifest_and_plain_text_lists_are_a_complete_case_partition(self) -> None:
        project_root = Path(__file__).resolve().parents[1]
        split_root = project_root / "splits"
        split = load_case_split(split_root / "gastro28_case_split_v1.json")

        self.assertEqual(
            {name: len(cases) for name, cases in split.items()},
            {"train": 20, "validation": 4, "test": 4},
        )
        all_cases = [case for cases in split.values() for case in cases]
        self.assertEqual(len(all_cases), 28)
        self.assertEqual(len(set(all_cases)), 28)
        self.assertNotIn("S32", all_cases)

        text_files = {
            "train": "train_cases.txt",
            "validation": "val_cases.txt",
            "test": "test_cases.txt",
        }
        for group, filename in text_files.items():
            lines = [
                line.strip()
                for line in (split_root / filename).read_text().splitlines()
                if line.strip()
            ]
            self.assertEqual(lines, split[group])


if __name__ == "__main__":
    unittest.main()
