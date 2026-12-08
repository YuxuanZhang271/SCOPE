# SCOPE Agent Notes

## Paths and environment

- PGT dataset root: `/home/yuxuanzhang/Workspace/Datasets/Gastro28_scope`
- Original videos: `/home/yuxuanzhang/Workspace/Datasets/002_S8a_videos`
- Python environment: `conda activate scope`

## Dataset conventions

- Existing per-case `images/`, `labels/`, and `masks/` contain semseg data. Preserve them; do not overwrite them.
- Save generated PGT beside those directories in per-case `depth/`, `flow/`, and `temporal/` folders. Store flow visibility and confidence with the flow outputs.
- A missing semseg label file means unlabeled, not background. Keep this distinct from an intentionally empty label file.
- By default, process only source videos with matching case folders. `S32.mp4` currently has no `Gastro28_scope/S32` folder; exclude it unless requested.

## Runtime and alignment

- Deployment target: 512×512 pixels at 30 FPS.
- Source videos include 30 FPS 3840×2160 and 50 FPS 1920×1080. Preserve source frame IDs and timestamps; use timestamp-based mapping when resampling to 30 FPS.
- Before bulk PGT generation, choose and document one transform matching deployment (resize, crop, or letterbox). Apply it consistently to RGB, labels, masks, depth, and flow.
- The CRF phase teacher expects 512×512 inputs and was trained on 1 Hz sequences. Run it chronologically, reset state per case, and retain all seven phase probabilities.
- SCOPE flow supervision is backward displacement (current pixel to previous pixel). Record direction, pixel units, frame timestamps, and teacher provenance.
- Save raw numeric depth predictions, not colorized or independently normalized preview videos.

## Processing and provenance

- Current host: 2× RTX 3090 (24 GB each), 14 CPU cores/28 threads, and 123 GiB RAM. Recheck hardware and free storage before long runs.
- Use explicit GPU selection, benchmark short clips first, and make bulk jobs resumable with chunked outputs.
- Record teacher/checkpoint hashes, software versions, transforms, resampling policy, and confidence thresholds with each PGT dataset version.
