from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import cv2
import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data import SupervisedFrame
from src.engine import (
    CaseClipBatchDataset,
    compute_multitask_losses,
    iter_case_clip_batches,
    pack_clip,
    pack_clip_batch,
)
from src.model import SCOPEModelConfig, SCOPEPerceptionModel
from src.phase_labels import PHASE_NAMES
from src.model.losses import (
    temporal_depth_consistency_loss,
    temporal_phase_consistency_loss,
    temporal_semantic_consistency_loss,
)


class EngineSmokeTests(unittest.TestCase):
    def test_case_batch_loader_supports_sync_and_spawn_workers(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "dataset"
            video_root = Path(temporary) / "videos"
            video_root.mkdir()
            case_names = ("S01", "S02")
            for case_index, case_name in enumerate(case_names):
                case_dir = root / case_name
                (case_dir / "images").mkdir(parents=True)
                (case_dir / "temporal").mkdir()
                with h5py.File(
                    case_dir / "temporal" / "phase_gt_v1.h5", "w"
                ) as stream:
                    stream.attrs["config_json"] = json.dumps(
                        {
                            "format": "scope_doctor_phase_ground_truth_v1",
                            "phase_names": list(PHASE_NAMES),
                            "phase_intervals": [],
                        }
                    )
                video_path = video_root / f"{case_name}.mp4"
                writer = cv2.VideoWriter(
                    str(video_path),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    30.0,
                    (32, 32),
                )
                if not writer.isOpened():
                    writer.release()
                    self.skipTest("OpenCV mp4v video encoding is unavailable.")
                for frame_index in range(4):
                    frame = np.full(
                        (32, 32, 3),
                        40 + case_index * 100 + frame_index,
                        dtype=np.uint8,
                    )
                    writer.write(frame)
                writer.release()

            expected = {
                ("S01", 0),
                ("S01", 1),
                ("S02", 2),
                ("S02", 3),
            }
            for num_workers in (0, 2):
                dataset = CaseClipBatchDataset(
                    case_names,
                    {"S01": 2, "S02": 2},
                    dataset_root=root,
                    video_root=video_root,
                    size=32,
                    target_fps=30,
                    resize_mode="stretch",
                    clip_length=2,
                    batch_size=1,
                    max_frames=4,
                    start_sec=0.0,
                    allow_partial_flow=True,
                    decode_threads=1,
                    global_batch_limit=4,
                    dropped_global_batches=set(),
                    start_global_batch=0,
                    rank=0,
                    world_size=1,
                )
                loader_options = {
                    "dataset": dataset,
                    "batch_size": None,
                    "num_workers": num_workers,
                }
                if num_workers:
                    loader_options["multiprocessing_context"] = "spawn"
                batches = list(DataLoader(**loader_options))

                observed = {
                    (case_name, int(batch_index))
                    for case_name, batch_index, _, _ in batches
                }
                self.assertEqual(observed, expected)
                self.assertEqual(len(batches), len(expected))
                for _, _, images, targets in batches:
                    self.assertEqual(tuple(images.shape), (1, 2, 3, 32, 32))
                    self.assertEqual(tuple(targets["phase_id"].shape), (1, 2))
                    self.assertEqual(tuple(targets["flow_pair_valid"].shape), (1, 2))

            resumed_dataset = CaseClipBatchDataset(
                case_names,
                {"S01": 2, "S02": 2},
                dataset_root=root,
                video_root=video_root,
                size=32,
                target_fps=30,
                resize_mode="stretch",
                clip_length=2,
                batch_size=1,
                max_frames=4,
                start_sec=0.0,
                allow_partial_flow=True,
                decode_threads=1,
                global_batch_limit=4,
                dropped_global_batches=set(),
                start_global_batch=2,
                rank=0,
                world_size=1,
            )
            resumed_batches = list(
                DataLoader(
                    resumed_dataset,
                    batch_size=None,
                    num_workers=2,
                    multiprocessing_context="spawn",
                )
            )
            self.assertEqual(
                {(name, int(index)) for name, index, _, _ in resumed_batches},
                {("S02", 2), ("S02", 3)},
            )

    def test_temporal_consistency_losses_are_zero_for_identical_aligned_outputs(
        self,
    ) -> None:
        logits = torch.zeros(1, 2, 3, 8, 8, requires_grad=True)
        depth = torch.ones(1, 2, 1, 8, 8, requires_grad=True)
        flow = torch.zeros(1, 2, 2, 2, 2)
        visibility = torch.ones(1, 2, 1, 2, 2)
        confidence = torch.ones_like(visibility)
        pair_valid = torch.tensor([[0.0, 1.0]])
        phase_logits = torch.zeros(1, 2, 8, requires_grad=True)
        phase_targets = torch.tensor([[2, 2]])
        phase_annotated = torch.ones(1, 2, dtype=torch.bool)

        semantic_loss_value = temporal_semantic_consistency_loss(
            logits, flow, visibility, confidence, pair_valid
        )
        depth_loss_value = temporal_depth_consistency_loss(
            depth, flow, visibility, confidence, pair_valid
        )
        phase_loss_value = temporal_phase_consistency_loss(
            phase_logits, phase_targets, phase_annotated
        )

        self.assertAlmostEqual(float(semantic_loss_value.detach()), 0.0, places=6)
        self.assertAlmostEqual(float(depth_loss_value.detach()), 0.0, places=6)
        self.assertAlmostEqual(float(phase_loss_value.detach()), 0.0, places=6)

    def test_motion_losses_mask_the_clip_first_frame_without_history(self) -> None:
        predictions = {
            "semseg_logits": torch.zeros(1, 2, 2, 1, 1),
            "semseg_log_variance": torch.zeros(1, 2, 1, 1, 1),
            "depth": torch.ones(1, 2, 1, 1, 1),
            "depth_log_variance": torch.zeros(1, 2, 1, 1, 1),
            "flow_backward_pixels_lowres": torch.zeros(1, 2, 2, 1, 1),
            "flow_visibility_logits": torch.tensor([[[[[-8.0]]], [[[0.0]]]]]),
            "phase_logits": torch.zeros(1, 2, 8),
        }
        targets = {
            "semseg": torch.zeros(1, 2, 1, 1, dtype=torch.long),
            "semseg_weight": torch.ones(1, 2, 1, 1),
            "depth": torch.ones(1, 2, 1, 1, 1),
            "depth_valid": torch.ones(1, 2, 1, 1, 1),
            "flow": torch.tensor([[[[[10.0]], [[10.0]]], [[[0.0]], [[0.0]]]]]),
            "flow_visibility": torch.ones(1, 2, 1, 1, 1),
            "flow_confidence": torch.ones(1, 2, 1, 1, 1),
            "flow_pair_valid": torch.ones(1, 2),
            "phase_id": torch.zeros(1, 2, dtype=torch.long),
            "phase_annotated": torch.ones(1, 2, dtype=torch.bool),
        }

        reset_losses = compute_multitask_losses(
            predictions,
            targets,
            depth_scale=1.0,
            clip_start_has_previous=False,
        )
        contiguous_losses = compute_multitask_losses(
            predictions,
            targets,
            depth_scale=1.0,
            clip_start_has_previous=True,
        )

        self.assertEqual(float(reset_losses["flow"]), 0.0)
        self.assertGreater(float(contiguous_losses["flow"]), 0.0)
        self.assertLess(
            float(reset_losses["visibility"]),
            float(contiguous_losses["visibility"]),
        )

    def test_clip_batches_keep_final_short_clip_separate(self) -> None:
        class FakeStream:
            def iter_frames(self, **_kwargs):
                return iter(range(5))

        batches = list(
            iter_case_clip_batches(
                FakeStream(),
                clip_length=2,
                batch_size=2,
            )
        )
        self.assertEqual(
            [[len(clip) for clip in batch] for batch in batches],
            [[2, 2], [1]],
        )

    def test_one_cpu_clip_forward_loss_and_backward(self) -> None:
        size = 64
        flow_size = size // 8
        semantic = np.zeros((size, size), dtype=np.int64)
        semantic[16:40, 16:40] = 1
        image = np.full((size, size, 3), 127, dtype=np.uint8)
        depth = np.full((size, size), 176.0, dtype=np.float32)
        valid = np.ones((size, size), dtype=np.uint8)

        first = SupervisedFrame(
            image_rgb=image,
            target_index=0,
            source_frame=0,
            target_time_sec=0.0,
            source_time_sec=0.0,
            semantic_target=semantic,
            depth_target=depth,
            depth_valid=valid,
            flow_target=None,
            flow_visibility=None,
            flow_confidence=None,
            phase_id=1,
            phase_annotated=True,
        )
        second = SupervisedFrame(
            image_rgb=image.copy(),
            target_index=1,
            source_frame=1,
            target_time_sec=1 / 30,
            source_time_sec=1 / 30,
            semantic_target=None,
            depth_target=None,
            depth_valid=None,
            flow_target=np.zeros((2, flow_size, flow_size), dtype=np.float32),
            flow_visibility=np.ones((1, flow_size, flow_size), dtype=np.float32),
            flow_confidence=np.ones((1, flow_size, flow_size), dtype=np.float32),
            phase_id=1,
            phase_annotated=True,
        )
        images, targets = pack_clip([first, second], device=torch.device("cpu"), image_size=size)
        model = SCOPEPerceptionModel(
            SCOPEModelConfig(
                num_classes=28,
                stage_channels=(16, 32, 64, 96),
                fpn_channels=16,
                memory_heads=4,
            )
        )
        predictions, _ = model.forward_clip(images, detach_every=2)
        semantic_log_variance = predictions["semseg_log_variance"]
        self.assertLessEqual(
            float(semantic_log_variance.detach().abs().max()), 3.0
        )
        self.assertLessEqual(
            float(predictions["depth_log_variance"].detach().abs().max()), 3.0
        )
        semantic_log_variance.retain_grad()
        losses = compute_multitask_losses(
            predictions,
            targets,
            depth_scale=176.0,
        )
        temporal_losses = compute_multitask_losses(
            predictions,
            targets,
            depth_scale=176.0,
            loss_weights={
                "temporal_semseg": 0.05,
                "temporal_depth": 0.02,
                "temporal_phase": 0.05,
            },
        )
        self.assertEqual(tuple(predictions["phase_logits"].shape), (1, 2, 8))
        self.assertTrue(torch.isfinite(losses["total"]).item())
        self.assertTrue(torch.isfinite(temporal_losses["total"]).item())
        losses["total"].backward()
        self.assertIsNotNone(semantic_log_variance.grad)
        self.assertGreater(float(semantic_log_variance.grad.abs().sum()), 0.0)
        self.assertTrue(any(parameter.grad is not None for parameter in model.parameters()))

        model.zero_grad(set_to_none=True)
        batched_images, batched_targets = pack_clip_batch(
            [[first, second], [first, second]],
            device=torch.device("cpu"),
            image_size=size,
        )
        self.assertEqual(tuple(batched_images.shape), (2, 2, 3, size, size))
        batched_predictions, _ = model.forward_clip(
            batched_images, detach_every=2
        )
        batched_losses = compute_multitask_losses(
            batched_predictions,
            batched_targets,
            depth_scale=176.0,
        )
        self.assertTrue(torch.isfinite(batched_losses["total"]).item())
        batched_losses["total"].backward()
        self.assertTrue(any(parameter.grad is not None for parameter in model.parameters()))


if __name__ == "__main__":
    unittest.main()
