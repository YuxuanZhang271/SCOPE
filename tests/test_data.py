from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.data import rasterize_semseg_label
from src.semantic_labels import NUM_SEMANTIC_CLASSES, SEMANTIC_NAMES


class SemanticRasterizationTests(unittest.TestCase):
    def test_polygons_keep_canonical_raw_ids_and_background(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "000030.txt"
            path.write_text(
                "1 0.1 0.1 0.6 0.1 0.6 0.6 0.1 0.6\n"
                "27 0.7 0.7 0.9 0.7 0.9 0.9 0.7 0.9\n",
                encoding="utf-8",
            )
            target = rasterize_semseg_label(
                path,
                size=32,
                source_width=1920,
                source_height=1080,
                resize_mode="stretch",
                valid_pixels=np.ones((32, 32), dtype=np.uint8),
            )

        self.assertEqual(target.shape, (32, 32))
        self.assertEqual(target.dtype, np.uint8)
        self.assertEqual(int(target[0, 0]), 0)
        self.assertEqual(int(target[8, 8]), 1)
        self.assertEqual(int(target[25, 25]), 27)
        self.assertEqual(NUM_SEMANTIC_CLASSES, 28)
        self.assertEqual(SEMANTIC_NAMES[26], "Blood pool")
        self.assertEqual(SEMANTIC_NAMES[27], "Ligasure")

    def test_existing_empty_label_is_background(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "empty.txt"
            path.touch()
            target = rasterize_semseg_label(
                path,
                size=16,
                source_width=1920,
                source_height=1080,
                resize_mode="stretch",
                valid_pixels=np.ones((16, 16), dtype=np.uint8),
            )
        self.assertTrue(np.all(target == 0))

    def test_unknown_polygon_class_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "000030.txt"
            path.write_text(
                "28 0.1 0.1 0.6 0.1 0.6 0.6\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "Unknown semantic class ID"):
                rasterize_semseg_label(
                    path,
                    size=32,
                    source_width=1920,
                    source_height=1080,
                    resize_mode="stretch",
                    valid_pixels=np.ones((32, 32), dtype=np.uint8),
                )
