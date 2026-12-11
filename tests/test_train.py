from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import patch

from src.train import (
    _ddp_dropped_batch_indices,
    _estimate_epoch_steps,
    _legacy_resume_global_batch,
    build_parser,
    update_early_stopping,
)


class EarlyStoppingTests(unittest.TestCase):
    def test_legacy_partial_checkpoint_cursors_translate_to_global_batches(
        self,
    ) -> None:
        case_order = ["S01", "S02"]
        case_steps = {"S01": 3, "S02": 2}
        common = {
            "case_order": case_order,
            "case_steps": case_steps,
            "global_batch_limit": 5,
            "dropped_global_batches": set(),
            "rank": 0,
            "world_size": 1,
        }
        self.assertEqual(
            _legacy_resume_global_batch(
                {"next_case_index": 1, "next_batch_index": 1},
                **common,
            ),
            4,
        )
        self.assertEqual(
            _legacy_resume_global_batch(
                {
                    "distributed_local_steps": 1,
                },
                **{
                    **common,
                    "global_batch_limit": 5,
                    "dropped_global_batches": {0},
                    "rank": 0,
                    "world_size": 2,
                },
            ),
            3,
        )

    def test_ddp_remainder_batches_are_rotated_and_ranks_remain_even(self) -> None:
        dropped_by_epoch = [
            _ddp_dropped_batch_indices(5, 2, epoch) for epoch in range(3)
        ]
        self.assertEqual(len(set.union(*dropped_by_epoch)), 3)
        for dropped in dropped_by_epoch:
            rank_counts = [
                sum(index % 2 == rank for index in range(5) if index not in dropped)
                for rank in range(2)
            ]
            self.assertEqual(rank_counts, [2, 2])

    def test_training_defaults_to_100_epoch_cap_and_three_checks(self) -> None:
        args = build_parser().parse_args([])
        self.assertEqual(args.epochs, 100)
        self.assertEqual(args.batch_size, 4)
        self.assertEqual(args.val_every_steps, 500)
        self.assertEqual(args.log_every_steps, 100)
        self.assertEqual(args.periodic_val_frames, 512)
        self.assertEqual(args.num_workers, 2)
        self.assertEqual(args.decode_threads, 2)
        self.assertEqual(args.run_dir, Path("./checkpoints/"))
        self.assertEqual(args.early_stopping_patience, 3)
        self.assertEqual(args.early_stopping_min_delta, 0.0)
        self.assertEqual(args.model_variant, "simplified")
        self.assertTrue(args.allow_partial_flow)
        self.assertTrue(args.split_manifest.is_file())
        self.assertGreater(args.temporal_semseg_weight, 0.0)
        self.assertGreater(args.temporal_depth_weight, 0.0)
        self.assertGreater(args.temporal_phase_weight, 0.0)

    def test_worker_settings_are_configurable(self) -> None:
        args = build_parser().parse_args(
            ["--num-workers", "0", "--decode-threads", "3"]
        )
        self.assertEqual(args.num_workers, 0)
        self.assertEqual(args.decode_threads, 3)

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
