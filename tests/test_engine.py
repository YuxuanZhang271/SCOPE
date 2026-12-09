from __future__ import annotations

import unittest

import numpy as np
import torch

from src.data import SupervisedFrame
from src.engine import (
    compute_multitask_losses,
    iter_case_clip_batches,
    pack_clip,
    pack_clip_batch,
)
from src.model import SCOPEModelConfig, SCOPEPerceptionModel


class EngineSmokeTests(unittest.TestCase):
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
        semantic_log_variance.retain_grad()
        losses = compute_multitask_losses(
            predictions,
            targets,
            depth_scale=176.0,
        )
        self.assertEqual(tuple(predictions["phase_logits"].shape), (1, 2, 8))
        self.assertTrue(torch.isfinite(losses["total"]).item())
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
