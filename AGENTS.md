# Repository Agent Instructions

## Project scope

- SCOPE is a causal, multi-task perception prototype for laparoscopic video.
  Keep changes focused on perception; camera-pose estimation, mapping, and
  reconstruction are outside the current model contract.
- For substantial work, summarize the goal and consequential assumptions before
  editing. Keep implementation within the requested scope and preserve existing
  user changes.
- Be ambitious about simplification and performance, but support claims with
  tests or benchmarks rather than estimates.

## Dataset and supervision contracts

- Dataset root: `/home/yuxuanzhang/Workspace/Datasets/Gastro28_scope`.
- Source videos: `/home/yuxuanzhang/Workspace/Datasets/002_S8a_videos`.
- Use `conda run -n scope ...` for project Python commands.
- There are 28 case folders with matching videos. `S32.mp4` has no case folder;
  exclude it unless explicitly requested.
- Stored case images are sampled at 1 Hz and named by source-video frame ID.
  Sources are 30 or 50 FPS. Keep source frame IDs/timestamps when aligning
  labels; do not assume every source video is 50 FPS.
- Phase labels come from `Temporal_class_refined/Sxx.txt`. Interval endpoints
  are inclusive; IDs 1–7 follow `src/phase_labels.py`. Stored images outside
  those intervals receive phase 0, “Transition period”. The `phase_annotated`
  field distinguishes interval-covered frames from frames assigned phase 0 by
  the gap rule.
- Canonical phase output is one chunked file per case at
  `Sxx/temporal/phase_gt_v1.h5`. Keep the source TXT annotations unchanged.
- Preserve existing `images/`, `labels/`, and `masks/`; a missing semantic
  label means unlabeled, not background.
- The canonical semantic map is `src/semantic_labels.py`: ID 0 is background,
  IDs 1–27 follow the CRF surgical catalog, and the model has 28 semantic
  outputs. Dataset context metadata confirms ID 26 is Blood pool and ID 27 is
  Ligasure; ID 19 has a legacy “Nndoscopic scissor” spelling. Raw polygon IDs
  use this map. Per-case `nc` values are stale/inconsistent; do not use them.
- `train.py` writes the exact class map to
  `Gastro28_scope/semantic_classes.json` and into each checkpoint.
- Polygon-label provenance (manual versus SAM-2 pseudo-label) is not encoded
  per file yet. The initial loader treats present labels equally; do not report
  these metrics as human-verified until provenance/weights are established.
- `case_exclusions.json` records incomplete flow PGT, not unusable semantic,
  depth, or phase data. Partial-flow mode may use those other targets, but a
  missing flow pair must be masked from both flow and visibility objectives.
- Convert BGR video frames to RGB float32 in `[0,1]` after the shared 512×512
  transform. Keep preprocessing identical in data, train, evaluate, and infer.
- Depth targets are raw relative-depth predictions, not metric ground truth.
  Flow targets are backward current-to-previous displacement in input-pixel
  units, stored at stride 8 with separate visibility and confidence.
- The default student flow head is bounded to ±2 P3 cells per component
  (`correlation_radius=2`, stride 8), or about ±16 input pixels. Compare this
  limit with the flow-target distribution before training; use visibility and
  confidence to handle unreliable large-motion outliers.

## Engineering and validation

- Prefer executable checks for durable invariants: validate inputs, use types
  where they clarify contracts, and add regression tests when fixing bugs.
  Keep prose for intent, provenance, and operating constraints.
- Use resumable, chunked HDF5 rather than per-frame output files. Do not read an
  HDF5 file while a writer is open; validate it after the writer closes.
- Before bulk data work, check output paths, case coverage, free space, and
  active processes. Keep generated files and source annotations distinct.
- Split train/validation/test by case, never by frame. The canonical full-data
  split is `splits/gastro28_case_split_v1.json` (20 train / 4 validation /
  4 test), with matching plain-text lists. It includes partial-flow cases for
  non-flow supervision; missing flow pairs must remain masked.
- The default trainer uses `src/model_simplified`; use `torchrun` for DDP. The
  batch-size argument is global across ranks.
- Train/evaluate readers open HDF5 targets. Start them only after all relevant
  PGT writers have closed their files.
- Run the focused suite with:
  `conda run -n scope python -m unittest discover -s tests -v`
- Report exactly which checks ran and any limitations; do not imply a
  visualization or benchmark was run unless it was.
