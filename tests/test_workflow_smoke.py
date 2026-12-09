from __future__ import annotations

import csv
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import h5py
import numpy as np

from src.evaluate import main as evaluate_main
from src.infer import main as infer_main
from src.phase_labels import PHASE_NAMES
from src.preprocess.common import ChunkedH5Writer
from src.train import main as train_main


class ScriptWorkflowSmokeTests(unittest.TestCase):
    def test_train_evaluate_infer_on_tiny_case(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset_root = root / "dataset"
            video_root = root / "videos"
            case_dir = dataset_root / "S01"
            video_root.mkdir()
            for name in ("images", "labels", "depth", "flow", "temporal"):
                (case_dir / name).mkdir(parents=True, exist_ok=True)

            video_path = video_root / "S01.mp4"
            writer = cv2.VideoWriter(
                str(video_path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                30.0,
                (64, 64),
            )
            if not writer.isOpened():
                self.skipTest("OpenCV mp4v writer is unavailable in this environment.")
            for index in range(3):
                image = np.full((64, 64, 3), 40 + index * 30, dtype=np.uint8)
                writer.write(image)
            writer.release()

            (case_dir / "labels" / "000000.txt").write_text(
                "1 0.1 0.1 0.8 0.1 0.8 0.8 0.1 0.8\n",
                encoding="utf-8",
            )
            with ChunkedH5Writer(
                case_dir / "depth" / "pgt_1hz.h5",
                {"output_size": 64, "resize_mode": "stretch"},
            ) as output:
                output.write_chunk(
                    0,
                    {
                        "source_frame": np.asarray([0], dtype=np.int64),
                        "depth": np.full((1, 64, 64), 176, dtype=np.float16),
                        "valid_pixels": np.ones((1, 64, 64), dtype=np.uint8),
                    },
                )
            with ChunkedH5Writer(
                case_dir / "flow" / "pgt_v1.h5",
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
                        "confidence": np.full((1, 1, 8, 8), 255, dtype=np.uint8),
                    },
                )
            with h5py.File(case_dir / "temporal" / "phase_gt_v1.h5", "w") as stream:
                stream.attrs["config_json"] = json.dumps(
                    {
                        "format": "scope_doctor_phase_ground_truth_v1",
                        "phase_names": list(PHASE_NAMES),
                        "phase_intervals": [
                            {"start_frame": 0, "end_frame": 2, "phase_id": 1}
                        ],
                    }
                )

            validation_case = dataset_root / "S02"
            shutil.copytree(case_dir, validation_case)
            shutil.copy2(video_path, video_root / "S02.mp4")
            import torch

            resume_run_dir = root / "runs" / "resume"
            resume_args = [
                "--dataset-root",
                str(dataset_root),
                "--video-root",
                str(video_root),
                "--train-cases",
                "S01",
                "--val-cases",
                "S02",
                "--test-cases",
                "",
                "--epochs",
                "1",
                "--early-stopping-patience",
                "2",
                "--val-every-steps",
                "1",
                "--log-every-steps",
                "1",
                "--periodic-val-frames",
                "2",
                "--clip-length",
                "2",
                "--max-frames",
                "2",
                "--max-steps-per-epoch",
                "1",
                "--size",
                "64",
                "--target-fps",
                "30",
                "--device",
                "cpu",
                "--depth-scale",
                "176",
                "--run-dir",
                str(resume_run_dir),
            ]
            with patch(
                "src.evaluate.evaluate_cases",
                side_effect=[
                    {"total": 0.5},
                    RuntimeError("simulated interruption during full validation"),
                ],
            ):
                with self.assertRaisesRegex(RuntimeError, "simulated interruption"):
                    train_main(resume_args)
            partial_checkpoint = resume_run_dir / "last.pt"
            partial_data = torch.load(
                partial_checkpoint, map_location="cpu", weights_only=True
            )
            self.assertFalse(partial_data["epoch_complete"])
            self.assertEqual(partial_data["global_step"], 1)

            with patch(
                "src.evaluate.evaluate_cases",
                return_value={"total": 2.0},
            ) as resumed_validation:
                self.assertEqual(
                    train_main(
                        resume_args + ["--resume", str(partial_checkpoint)]
                    ),
                    0,
                )
                self.assertEqual(resumed_validation.call_count, 1)
            resumed_data = torch.load(
                partial_checkpoint, map_location="cpu", weights_only=True
            )
            self.assertTrue(resumed_data["epoch_complete"])
            self.assertEqual(resumed_data["global_step"], 1)

            run_dir = root / "runs" / "pilot"
            with patch(
                "src.evaluate.evaluate_cases",
                side_effect=[
                    {"total": 0.5},
                    {"total": 2.0},
                    {"total": 0.4},
                    {"total": 2.1},
                    {"total": 0.3},
                    {"total": 2.2},
                ],
            ) as evaluate_cases:
                self.assertEqual(
                    train_main(
                        [
                            "--dataset-root",
                            str(dataset_root),
                            "--video-root",
                            str(video_root),
                            "--train-cases",
                            "S01",
                            "--val-cases",
                            "S02",
                            "--test-cases",
                            "",
                            "--epochs",
                            "5",
                            "--early-stopping-patience",
                            "2",
                            "--val-every-steps",
                            "1",
                            "--log-every-steps",
                            "1",
                            "--periodic-val-frames",
                            "2",
                            "--clip-length",
                            "2",
                            "--max-frames",
                            "2",
                            "--max-steps-per-epoch",
                            "1",
                            "--size",
                            "64",
                            "--target-fps",
                            "30",
                            "--device",
                            "cpu",
                            "--depth-scale",
                            "176",
                            "--run-dir",
                            str(run_dir),
                        ]
                    ),
                    0,
                )
                self.assertEqual(evaluate_cases.call_count, 6)

            self.assertTrue((dataset_root / "semantic_classes.json").is_file())
            checkpoint = run_dir / "last.pt"
            self.assertTrue(checkpoint.is_file())
            checkpoint_data = torch.load(
                checkpoint, map_location="cpu", weights_only=True
            )
            self.assertEqual(checkpoint_data["epoch"], 3)
            self.assertTrue(checkpoint_data["epoch_complete"])
            self.assertEqual(checkpoint_data["global_step"], 3)
            self.assertEqual(checkpoint_data["batch_size"], 4)
            self.assertEqual(checkpoint_data["early_stopping_patience"], 2)
            self.assertEqual(checkpoint_data["epochs_without_improvement"], 2)
            metrics = [
                json.loads(line)
                for line in (run_dir / "metrics.jsonl").read_text(
                    encoding="utf-8"
                ).splitlines()
            ]
            self.assertEqual(len(metrics), 3)
            for key in (
                "train_total",
                "val_total",
                "estimated_steps_this_epoch",
                "train_seconds",
                "validation_seconds",
                "step_seconds_mean",
                "estimated_remaining_seconds",
                "batch_size",
            ):
                self.assertIn(key, metrics[-1])
            with (run_dir / "train_metrics.csv").open(
                encoding="utf-8", newline=""
            ) as stream:
                train_rows = list(csv.DictReader(stream))
            self.assertEqual(len(train_rows), 3)
            with (run_dir / "val_metrics.csv").open(
                encoding="utf-8", newline=""
            ) as stream:
                val_rows = list(csv.DictReader(stream))
            self.assertEqual(
                [row["validation_kind"] for row in val_rows],
                ["periodic", "full", "periodic", "full", "periodic", "full"],
            )
            best_checkpoint = run_dir / "best.pt"
            self.assertTrue(best_checkpoint.is_file())
            best_checkpoint_data = torch.load(
                best_checkpoint, map_location="cpu", weights_only=True
            )
            self.assertEqual(best_checkpoint_data["epoch"], 1)
            self.assertEqual(best_checkpoint_data["best_val_loss"], 2.0)
            output_json = root / "evaluation.json"
            self.assertEqual(
                evaluate_main(
                    [
                        "--checkpoint",
                        str(best_checkpoint),
                        "--dataset-root",
                        str(dataset_root),
                        "--video-root",
                        str(video_root),
                        "--cases",
                        "S02",
                        "--size",
                        "64",
                        "--target-fps",
                        "30",
                        "--clip-length",
                        "2",
                        "--max-frames",
                        "2",
                        "--device",
                        "cpu",
                        "--output-json",
                        str(output_json),
                    ]
                ),
                0,
            )
            self.assertTrue(output_json.is_file())

            prediction_path = root / "predictions.h5"
            self.assertEqual(
                infer_main(
                    [
                        "--input-video",
                        str(video_path),
                        "--checkpoint",
                        str(checkpoint),
                        "--output",
                        str(prediction_path),
                        "--size",
                        "64",
                        "--target-fps",
                        "30",
                        "--max-frames",
                        "2",
                        "--chunk-size",
                        "2",
                        "--device",
                        "cpu",
                    ]
                ),
                0,
            )
            with h5py.File(prediction_path, "r") as stream:
                group = stream["chunks"]["000000"]
                self.assertEqual(group["semseg_id"].shape, (2, 64, 64))
                self.assertEqual(group["phase_probabilities"].shape, (2, 8))


if __name__ == "__main__":
    unittest.main()
