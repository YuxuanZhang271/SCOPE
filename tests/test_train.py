from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import patch

from src.train import (
    _estimate_epoch_steps,
    build_parser,
    update_early_stopping,
)


class EarlyStoppingTests(unittest.TestCase):
    def test_training_defaults_to_100_epoch_cap_and_three_checks(self) -> None:
        args = build_parser().parse_args([])
        self.assertEqual(args.epochs, 100)
        self.assertEqual(args.batch_size, 4)
        self.assertEqual(args.val_every_steps, 500)
        self.assertEqual(args.log_every_steps, 100)
        self.assertEqual(args.periodic_val_frames, 512)
        self.assertEqual(args.run_dir, Path("./checkpoints/"))
        self.assertEqual(args.early_stopping_patience, 3)
        self.assertEqual(args.early_stopping_min_delta, 0.0)

    def test_epoch_step_estimate_accounts_for_rate_and_clip_batches(self) -> None:
        with patch(
            "src.train.video_metadata",
            return_value={"frame_count": 100, "fps": 50.0},
        ):
            steps = _estimate_epoch_steps(
                ["S01"],
                video_root=Path("/not-read"),
                target_fps=30,
                start_sec=0.0,
                max_frames=None,
                clip_length=8,
                batch_size=2,
            )
        self.assertEqual(steps, 5)

    def test_improvement_resets_patience_and_non_improvement_increments(self) -> None:
        best, stale, improved = update_early_stopping(2.0, float("inf"), 0)
        self.assertEqual((best, stale, improved), (2.0, 0, True))

        best, stale, improved = update_early_stopping(2.1, best, stale)
        self.assertEqual((best, stale, improved), (2.0, 1, False))

        best, stale, improved = update_early_stopping(1.9, best, stale)
        self.assertEqual((best, stale, improved), (1.9, 0, True))

    def test_min_delta_filters_small_validation_improvements(self) -> None:
        best, stale, improved = update_early_stopping(
            1.98, 2.0, 0, min_delta=0.05
        )
        self.assertEqual((best, stale, improved), (2.0, 1, False))

        best, stale, improved = update_early_stopping(
            1.94, best, stale, min_delta=0.05
        )
        self.assertEqual((best, stale, improved), (1.94, 0, True))

    def test_non_finite_validation_loss_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            update_early_stopping(float("nan"), 1.0, 0)


if __name__ == "__main__":
    unittest.main()
