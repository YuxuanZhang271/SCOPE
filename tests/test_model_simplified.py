from __future__ import annotations

import unittest

import torch

from src.model_simplified import SCOPEModelConfig, SCOPEPerceptionModel


class SimplifiedModelTests(unittest.TestCase):
    def test_streaming_clip_outputs_and_state_contract(self) -> None:
        model = SCOPEPerceptionModel(
            SCOPEModelConfig(
                num_classes=28,
                stage_channels=(16, 32, 64, 96),
                fpn_channels=16,
                memory_heads=4,
            )
        ).eval()
        frames = torch.rand(1, 2, 3, 64, 64)

        with torch.inference_mode():
            predictions, state = model.forward_clip(frames)

        self.assertEqual(tuple(predictions["semseg_logits"].shape), (1, 2, 28, 64, 64))
        self.assertEqual(tuple(predictions["depth"].shape), (1, 2, 1, 64, 64))
        self.assertEqual(tuple(predictions["phase_logits"].shape), (1, 2, 8))
        self.assertEqual(
            tuple(predictions["flow_backward_pixels_lowres"].shape),
            (1, 2, 2, 8, 8),
        )
        self.assertLessEqual(
            float(predictions["semseg_log_variance"].abs().max()), 3.0
        )
        self.assertLessEqual(
            float(predictions["depth_log_variance"].abs().max()), 3.0
        )
        self.assertIsNotNone(state.previous_p3)
        self.assertFalse(hasattr(state, "previous_p4"))

    def test_two_frame_clip_backpropagates(self) -> None:
        model = SCOPEPerceptionModel(
            SCOPEModelConfig(
                num_classes=28,
                stage_channels=(16, 32, 64, 96),
                fpn_channels=16,
                memory_heads=4,
            )
        ).train()
        frames = torch.rand(1, 2, 3, 64, 64)

        predictions, state = model.forward_clip(frames, detach_every=2)
        objective = sum(value.float().mean() for value in predictions.values())
        objective.backward()

        self.assertTrue(torch.isfinite(objective))
        self.assertIsNotNone(state.previous_p3)
        self.assertTrue(any(parameter.grad is not None for parameter in model.parameters()))


if __name__ == "__main__":
    unittest.main()
