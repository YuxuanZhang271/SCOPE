# SCOPE

**Surgical Cognition Odometry & Perception Engine**

SCOPE is a causal, multi-task perception-model prototype for laparoscopic
video. Its current model predicts semantic segmentation, relative depth,
backward optical flow, flow visibility, and surgical phase. It ends at
perception outputs; it does **not** implement camera-pose estimation, map
fusion, point-cloud generation, or 3D/4D reconstruction.

- [SCOPE](#scope)
  - [Model](#model)
    - [Components](#components)
    - [Tensor contract](#tensor-contract)
  - [Dataset and supervision preparation](#dataset-and-supervision-preparation)
    - [Data locations and case coverage](#data-locations-and-case-coverage)
    - [Targets and labels](#targets-and-labels)
  - [Training, evaluation, and inference](#training-evaluation-and-inference)
  - [Multimodal visualization](#multimodal-visualization)


## Model

### Components

- `src/model/encoder.py`: shared CSP-inspired CNN and P2–P5 feature pyramid.
- `src/model/motion.py`: P3 local-correlation motion head using shared features;
  no separate RAFT encoder runs in the student at inference.
- `src/model/memory.py`: per-stream recurrent state, bounded visual-token
  memory, and backward-flow feature warping.
- `src/model/fusion.py`: confidence-gated temporal fusion and selective
  semantic/depth feature exchange.
- `src/model/decoders.py`: semantic logits/uncertainty, positive depth/
  uncertainty, and phase logits.
- `src/model/network.py`: streaming and clip-level model composition.
- `src/model/losses.py`: weighted semantic, masked regression, and warped
  temporal losses.
- `src/model_simplified/`: experimental sibling model with P3-only temporal
  fusion, no semantic-depth gated exchange, compact state without `previous_p4`,
  and smoothly bounded task uncertainty.
- `src/data.py` and `src/engine.py`: source-frame-aligned streaming targets,
  clip packing, shared objectives, and checkpoint utilities.

### Tensor contract

For `image: [B, 3, H, W]`, with height and width preferably divisible by 32:

| Output | Shape / meaning |
|---|---|
| `p2` | `[B, F, H/4, W/4]` (optional) |
| `p3` | `[B, F, H/8, W/8]` |
| `p4` | `[B, F, H/16, W/16]` |
| `p5` | `[B, F, H/32, W/32]` |
| `semseg_logits` | `[B, 28, H, W]` (background 0 plus surgical IDs 1–27) |
| `depth` | `[B, 1, H, W]` |
| `flow_backward_pixels` | `[B, 2, H, W]`; current-pixel to previous-frame
  sampling displacement. A low-resolution P3 version is also returned. |
| `phase_logits` | `[B, N_phases]` (8 classes by default: transition plus seven surgical phases) |

The streaming caller owns a `TemporalState` for each camera/video stream:

```python
from src.model import SCOPEModelConfig, SCOPEPerceptionModel
from src.semantic_labels import NUM_SEMANTIC_CLASSES

model = SCOPEPerceptionModel(
    SCOPEModelConfig(num_classes=NUM_SEMANTIC_CLASSES)
)
state = None
predictions, state = model(frame, state)
```

For training, `forward_clip` accepts `[B, T, 3, H, W]`; `detach_every` controls
truncated back-propagation through time. Semantic targets use the canonical
contiguous mapping in `src/semantic_labels.py`; preserve the distinction
between missing labels (unlabeled) and intentionally empty masks (background).
The shared data path converts BGR video frames to RGB float32 in `[0,1]`.

The included CNN is a compact training baseline, not a drop-in loader for a
YOLO26 checkpoint. A pretrained feature adapter or teacher distillation can be
added once the feature interface is fixed. One-second PGT should be
confidence-weighted; it does not replace native-rate frame pairs for temporal
learning.

## Dataset and supervision preparation

### Data locations and case coverage

- Dataset/output root:
  `/home/yuxuanzhang/Workspace/Datasets/Gastro28_scope`
- Original videos:
  `/home/yuxuanzhang/Workspace/Datasets/002_S8a_videos`
- Python environment: `conda activate scope`

The 28 dataset cases already contain semseg data. The source-video directory
also contains `S32.mp4`, but there is no corresponding `Gastro28_scope/S32`
case, so preparation skips it by default. Existing `images/`, `labels/`, and
`masks/` are not modified. A missing label file means “unlabeled,” not
background.

The canonical semseg map is in `src/semantic_labels.py`: ID 0 is background;
IDs 1–27 are the surgical categories. Polygon IDs were audited across all
cases; context metadata confirms ID 26 is Blood pool and ID 27 is Ligasure.
ID 19’s legacy “Nndoscopic scissor” spelling is normalized to “Endoscopic
scissor”. Some per-case `data_config.yaml` files have stale `nc` values and
omit labels present in the polygons; the student uses the canonical map, not
those `nc` values. Training writes the map to
`Gastro28_scope/semantic_classes.json`.
The current label loader weights every present polygon file equally; manual
versus SAM-2 pseudo-label provenance still needs to be audited before
interpreting semseg validation as human-ground-truth performance.

`Gastro28_scope/case_exclusions.json` records cases whose 30 Hz flow PGT is
incomplete. Their images, labels, masks, depth, and phase targets remain
available. The default `CaseFrameStream` is strict; training/evaluation can
explicitly enable partial-flow mode, in which a missing flow pair is masked
from both flow and visibility losses while other available task targets remain
usable. Missing flow is never interpreted as zero motion. Existing flow files
remain unchanged and can be completed later by preprocessing.

The source videos include 30 FPS 3840×2160 and 50 FPS 1920×1080 footage.
The stored JPGs in `images/` are sampled at 1 Hz; semseg masks exist only for a
subset of those images. Depth and phase targets use the stored 1 Hz images.
Flow uses timestamp-resampled adjacent frames at the 30 FPS deployment rate.
The depth teacher does not need masks, so it runs on all stored images, not
only the semseg-labeled subset. Use one 512×512 transform consistently for
RGB, masks, and model inputs. The depth/flow command default is `stretch`;
confirm it matches the deployed camera pipeline before a full run. Phase
intervals map by original source-frame ID and do not depend on image resizing.

Generated files are stored per case alongside semseg data:

```text
Gastro28_scope/S01/
  images/
  labels/
  masks/
  depth/pgt_1hz.h5
  flow/pgt_v1.h5
  temporal/phase_gt_v1.h5
```

Each HDF5 file contains resumable chunks and a run configuration/provenance
fingerprint. Re-running with the same settings skips completed chunks; a
configuration mismatch is rejected rather than silently mixing targets.

### Targets and labels

- **Depth (`depth/`)**: raw float16 Depth Anything V2 relative-depth
  predictions at 512×512 for every stored 1 Hz image. The stored values are not
  per-frame normalized color images and are not metric ground truth.
- **Flow (`flow/`)**: RAFT bidirectional inference at adjacent target-rate
  frames. The saved backward field is `[N_pairs, 2, 64, 64]` in 512-input-pixel
  units, matching SCOPE’s stride-8 motion head. The same file stores uint8
  visibility and confidence maps; confidence is a heuristic based on
  forward/backward consistency and photometric warp error. FFmpeg `bwdif`
  deinterlaces frames marked interlaced before sampling, retaining one
  progressive frame per source frame; this decode recipe is recorded in the
  run configuration.
- **Phase (`temporal/`)**: doctor-annotated phase IDs at 1 Hz from
  `Temporal_class_refined/Sxx.txt`. IDs 1–7 follow the CRF phase order; frames
  outside the inclusive annotated intervals are assigned phase 0
  (“Transition period”). `phase_gt_v1.h5` stores integer IDs, a one-hot
  probability representation, source frame/timestamp metadata, and an
  annotation-coverage flag. The source TXT files remain authoritative.

`src/preprocess/` provides commands for PGT preparation and phase-label
conversion:

```bash
conda run -n scope python -m src.preprocess.phase_gt --dataset-root /home/yuxuanzhang/Workspace/Datasets/Gastro28_scope --video-root /home/yuxuanzhang/Workspace/Datasets/002_S8a_videos --resume
```

```bash
conda run -n scope python -m src.preprocess.depth --dataset-root /home/yuxuanzhang/Workspace/Datasets/Gastro28_scope --video-root /home/yuxuanzhang/Workspace/Datasets/002_S8a_videos --size 512 --resize-mode stretch --device cuda:0 --encoder vitl --input-size 518 --batch-size 4 --cpu-threads 4 --output-name pgt_1hz.h5 --resume
```

```bash
conda run -n scope python -m src.preprocess.flow --dataset-root /home/yuxuanzhang/Workspace/Datasets/Gastro28_scope --video-root /home/yuxuanzhang/Workspace/Datasets/002_S8a_videos --target-fps 30 --size 512 --resize-mode stretch --device cuda:1 --checkpoint third_party/RAFT/models/raft-things.pth --iters 20 --batch-pairs 2 --cpu-threads 4 --resume
```

Use `--start-case S09` to process S09 and all later cases in sorted order
(inclusive); use `--dry-run` first to confirm the selected cases. `--case S09`
continues to select S09 only.

Run depth and flow in separate terminals to use GPU 0 and GPU 1 concurrently.
Phase annotation conversion is CPU-only. Each converter supports `--dry-run`
to validate inputs and report output paths without writing files.

## Training, evaluation, and inference

The scripts share one native-rate data stream: flow is supervised at 30 Hz;
semseg and depth are applied where their 1 Hz/sparse targets align; phase IDs
are mapped from inclusive source-frame intervals. Phase 0 transition gaps are
included in phase loss. The student uses 28 semantic outputs and 8 phase
outputs. The canonical case-wise split is
`splits/gastro28_case_split_v1.json` (20 train / 4 validation / 4 test), with
matching plain-text case lists. All 28 available case folders are assigned
once, with no frame-level leakage; `S32.mp4` has no dataset case folder.
Semantic ID 21 occurs only in training case S04, so it has no independent
held-out case support. Semantic ID 27 is represented by S20/S21/S30 across
train/validation/test, but their flow PGT is partial; flow metrics use only
available pairs.

`--epochs` is a maximum (default 100), not a promise to run all 100. Training
stops after three consecutive **full validation** checks without an
improvement in validation total loss by default. Configure this with
`--early-stopping-patience` and `--early-stopping-min-delta`.

`--batch-size` is the global number of independent clips per optimizer step
(default 4); under two-GPU DDP that is 2 clips per GPU. Each clip has
`--clip-length` frames. The default training architecture is
`src/model_simplified`; select `--model-variant original` for the previous
baseline. Checkpoints record the model variant. DDP shards clip batches across
ranks and writes logs/checkpoints from rank 0. To preserve the streaming
sampler, each rank currently decodes the case stream and computes only its
assigned batches; profile the data path before assuming linear speed-up. The
progress bar reports
epoch/global steps, running training loss, step time, learning rate, and ETA.
CPU input loading uses `--num-workers` DataLoader processes per rank (default
2; use `0` for synchronous loading) and `--decode-threads` FFmpeg threads per
worker (default 2). With two DDP ranks, those defaults create four loader
workers; tune both settings to available CPU and memory.
A small flow-confidence-masked temporal consistency objective is enabled by
default for semantics, relative depth, and stable phase labels; tune it with
`--temporal-semseg-weight`, `--temporal-depth-weight`, and
`--temporal-phase-weight`. Gap-assigned phase-0 frames use the configurable
`--unannotated-transition-weight` (default 0.25). Phase CE also uses capped
inverse-frequency weights estimated from training-case phase targets; the
weights are stored in the checkpoint and tuned with
`--phase-class-weight-power`. A capped validation pass
(512 frames per validation case by default) and `last.pt`
checkpoint update occur every 500 optimizer steps. Full validation runs at each
epoch end and controls `best.pt` and early stopping. Change these intervals with
`--val-every-steps`, `--log-every-steps`, and `--periodic-val-frames` (set the
last to 0 for full-case periodic validation).

`train_metrics.csv` records rolling training losses every 100 optimizer steps;
`val_metrics.csv` records periodic and full validation results, including the
number of clips with supervision per task and flow-pair coverage. Per-task
validation losses average only clips with that task's targets. `metrics.jsonl`
continues to contain epoch summaries and timing. `--max-frames` caps the
training and full-validation windows per case; omit it to use full videos.
The default run directory is `./checkpoints/`; `--run-name` optionally selects
a subdirectory within it.

```bash
conda run --no-capture-output -n scope torchrun \
  --standalone --nproc_per_node=2 -m src.train \
  --device cuda:0 --batch-size 4 --clip-length 16 --epochs 2 \
  --run-dir ./checkpoints/simplified_ddp_v1
```
```
conda run -n scope python -m src.evaluate \
  --checkpoint ./checkpoints/simplified_ddp_v1/last.pt --cases S05 \
  --device cuda:0 --start-sec 0 --max-frames 128 \
  --output-json ./checkpoints/simplified_ddp_v1/test_S05.json
```
```
conda run -n scope python -m src.infer \
  --input-video /home/yuxuanzhang/Workspace/Datasets/002_S8a_videos/S05.mp4 --checkpoint ./checkpoints/simplified_ddp_v1/last.pt \
  --output /home/yuxuanzhang/Workspace/Datasets/Gastro28_scope/S05/inference/student_v1.h5 \
  --device cuda:0 --start-sec 0 --max-frames 128
```

`--max-frames` is a per-case pilot cap at the selected target rate; omit it to
process a full case. `--start-sec` chooses a time window (the decoder currently
streams from the beginning to reach that window). Checkpoints/logs use
`--run-dir`; generated supervision and inference predictions stay under
`Gastro28_scope`. The depth scale is estimated from training cases and remains
dimensionless, not a metric-depth calibration. The trainer masks flow targets
at clip starts without prior state. The simplified model smoothly bounds its
learned log variance to stabilize uncertainty-weighted losses.

Run the test suite with:

```bash
conda run -n scope python -m unittest discover -s tests -v
```

## Multimodal visualization

`src/visualize.py` renders a 2×2 demo at **1280×720 by default**, with source
aspect ratio preserved inside each panel. The layout is original video | flow
above semseg | depth. Playback defaults to the source video's FPS; depth, phase,
and semseg update at 1 Hz, with semseg age shown. The phase label is shown in a
separate footer below the grid.

Flow color auto-scales by default. When flow PGT rate matches or exceeds the
display rate, adjacent backward fields are composed by warping each earlier
field along the accumulated coordinates—not averaged. Visibility is
intersected along the path, invisible pixels are black, and confidence
modulates brightness. If the source is 50 FPS but flow PGT is 30 FPS, the
latest field is held and scaled for display at 50 FPS; this is approximate.
Regenerate flow at native rate for exact 50 FPS pairwise flow. Missing
modalities are black.

```bash
conda run -n scope python -m src.visualize --case S01 --start-sec 120 --duration-sec 30
```

By default the video is written to
`./visualize/S01_multimodal_demo.mp4`, outside the dataset tree; use
`--overwrite` to replace an existing demo. Run visualization **after** the
HDF5 writers close their files; concurrent reads during writes are not enabled.
Missing modality files are shown as black tiles, so phase will display as black
until its ground-truth file has been generated.
