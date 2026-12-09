# SCOPE trainable perception model

This package ends at the perception outputs. It does **not** implement map
fusion, camera-pose estimation, point-cloud generation, or 3D/4D reconstruction.

## Components

- `encoder.py`: shared CSP-inspired CNN and P2–P5 feature pyramid.
- `motion.py`: P3 local-correlation motion head using shared features; no
  separate RAFT encoder is run at inference.
- `memory.py`: per-stream recurrent state, bounded visual-token memory, and
  backward-flow feature warping.
- `fusion.py`: confidence-gated temporal fusion and selective semantic/depth
  feature exchange.
- `decoders.py`: semantic logits/uncertainty, positive depth/uncertainty, and
  phase logits.
- `network.py`: streaming and clip-level model composition.
- `losses.py`: weighted semantic, masked regression, and warped temporal losses.

## Tensor contract

For input `image: [B, 3, H, W]`, with `H` and `W` preferably divisible by 32:

- `p2`: `[B, F, H/4, W/4]` (optional high-resolution level)
- `p3`: `[B, F, H/8, W/8]`
- `p4`: `[B, F, H/16, W/16]`
- `p5`: `[B, F, H/32, W/32]`
- `semseg_logits`: `[B, 28, H, W]`; background is ID 0 and surgical labels are
  IDs 1–27 according to `src/semantic_labels.py`.
- `depth`: `[B, 1, H, W]`
- `flow_backward_pixels`: `[B, 2, H, W]`; the low-resolution version is also
  returned. The flow points from each current-frame location to the previous
  feature location used to sample/align it.
- `phase_logits`: `[B, N_phases]` (default: transition plus seven surgical phases)

The streaming caller owns a `TemporalState` per camera/video stream:

```python
from src.model import SCOPEModelConfig, SCOPEPerceptionModel
from src.semantic_labels import NUM_SEMANTIC_CLASSES

model = SCOPEPerceptionModel(
    SCOPEModelConfig(num_classes=NUM_SEMANTIC_CLASSES)
)
state = None
predictions, state = model(frame, state)
```

For training, call `forward_clip` with `[B, T, 3, H, W]`; `detach_every`
controls truncated back-propagation through time. Semantic targets passed to
`semantic_loss` must already be remapped to contiguous zero-based IDs
`0..N_cls-1` using `src/semantic_labels.py`.
Missing label files remain unlabeled, while intentionally empty label files
produce background targets.

The included CNN is a compact training baseline, not a drop-in loader for a
YOLO26 checkpoint. A pretrained YOLO feature adapter or teacher distillation
can be added once the Ultralytics version and checkpoint interface are fixed.
