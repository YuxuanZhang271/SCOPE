# Simplified SCOPE model

This package is an experimental, simpler alternative to `src/model`; the
original package remains available as a baseline.

- Temporal feature fusion is limited to P3.
- There is no P4 temporal warp or semantic-depth gated exchange.
- `TemporalState` stores previous P3 and compact visual tokens, not previous P4.
- Semantic and depth decoders remain task-specific and consume the same fused
  feature pyramid.
- Output tensor names/shapes and streaming `forward` / `forward_clip` behavior
  match the original model.
- Log-variance outputs are smoothly bounded to `[-3, 3]`.

The package reuses the original encoder, motion head, pyramid decoder, phase
classifier, and backward-flow warp utility. Training and checkpoint loading
select it with `model_variant="simplified"`; checkpoints without that field
continue to load as the original model.
