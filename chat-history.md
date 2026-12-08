---
title: SCOPE CV Project — Chat History
date: 2026-12-08
---

# SCOPE CV Project — Chat History

## User

Our current project system at https://github.com/YuxuanZhang271/CRF.

My laparoscopic vision technique exploration: [https://github.com/YuxuanZhang271/SurgiPano, https://github.com/YuxuanZhang271/SCOPE, https://github.com/YuxuanZhang271/Depth-Anything-V2, https://github.com/YuxuanZhang271/tapnet, https://github.com/YuxuanZhang271/Stitch-seg].

My building VLM for high-level guidance and surgical agentic system: https://github.com/YuxuanZhang271/EGSI

For our CV model, I'd consider it as the bridge of our system, between the hardware, VLM (multimodal perception), and other utilities. I'm quite confused for the past 2 months exploring all these techniques, but now I found out that I just want a multi-head model, can predict semantic segmentation, depth estimation, optical flow, temporal recognition in real-time, and do the reconstruction and to enable the flexible endoscope robot navigation.

For ideas please refer to 20 to 22 notes at "/Users/yuxuanzhang/Library/Mobile\ Documents/iCloud\~md\~obsidian/Documents/knowledge-base/20\ -\ Ideas", and papers at "/Users/yuxuanzhang/Library/Mobile\ Documents/iCloud\~md\~obsidian/Documents/knowledge-base/30\ -\ Papers/SCOPE".

May you suggest me the scope of my CV project, that which directions should I keep, and which to abort, to determine my mind.

## Assistant

## Recommendation

Keep SCOPE, but narrow its promise to **confidence-aware spatiotemporal semantic memory for supervised flexible-endoscope guidance**. Make the research question:

> Can temporal segmentation and confidence-gated tissue tracking preserve an operator-selected target through deformation, occlusion, and field-of-view exits—and improve its reacquisition in CRF?

A multi-head model can be part of the implementation, but it should not be the project definition. Segmentation and depth are per-frame predictions; optical flow needs frame pairs; phase recognition uses temporal context; mapping maintains state; navigation depends on calibration and a separate controller. **Build the bridge at the shared state interface, not by forcing one network to do everything.**

Your existing system is a useful starting point: [CRF](https://github.com/YuxuanZhang271/CRF) already has Gastro28 segmentation, phase recognition, short-range flow refinement, and category-centering; [SurgiPano](https://github.com/YuxuanZhang271/SurgiPano) provides separate Stitch, TAPIR, and EMDQ-inspired experiments; [EGSI](https://github.com/YuxuanZhang271/EGSI) consumes perception and phase outputs while keeping the VLM separate. The main gap is persistent, confidence-bearing target identity—not another collection of model heads.

| Keep in the scope now | Defer or drop as a current requirement |
|---|---|
| Gastro28 semantic segmentation as the **primary task**; retain the CRF model as a baseline. | A single network that predicts segmentation, depth, flow, phase, reconstruction, and robot actions. |
| Causal phase recognition as low-rate **soft context** for segmentation—not a hard override. Add sub-stages only once their labels are clinically defined. | Full metric depth, 3D/4D reconstruction, FEM, and DAWM unless you have synchronized pose and independent 3D/CTA ground truth. |
| Tissue/target correspondence with visibility and uncertainty. Keep TAPIR and optical flow as candidates to compare; don’t assume you need to train a new flow head. | Treating Depth Anything output as ground-truth geometry, or claiming the system recovers unseen anatomy. |
| A persistent semantic map: start with a flat canvas; test relative-depth layers only if they measurably improve occlusion handling or reacquisition. | Autonomous camera policy or direct robot commands from the CV model. Use operator-selected targets and the existing CRF controller for downstream validation. |

The map should be treated as **memory of observed anatomy**, not a complete reconstruction. Keep visibility, confidence, observation age, and an explicit `unknown` state. Use relative depth only if it helps preserve already-seen foreground/background layers; do not make metric reconstruction a success criterion without suitable truth data.

For the model, first compare the existing segmenter with temporal-memory and soft phase-conditioning variants. A shared encoder with separate segmentation and optional relative-depth/edge heads is a reasonable experiment. Keep tracking, phase, and mapping modular unless a shared model demonstrably improves both accuracy and end-to-end latency.

## The interface that makes it a bridge

Define a timestamped `PerceptionPacket` for CRF and EGSI with fields such as frame ID/time, calibration and robot-pose provenance, masks and confidence, track IDs and visibility, phase probabilities, map-registration quality, and target coordinates with uncertainty. The VLM should consume compact, time-aligned observations for high-level reasoning; the CV system should not emit robot commands. Different parts can run at different rates, and “real time” should mean measured **end-to-end p95 latency**, not one model’s FPS.

## Practical decision gates

1. **Establish the baseline:** split by patient/case, not random frames; add a few short, densely annotated clips covering deformation and occlusion.
2. **Test temporal value:** compare frame-only segmentation, temporal memory, and soft phase context on held-out cases.
3. **Add mapping only if it helps:** measure target reacquisition and landmark reprojection against an independent reference. Your SurgiPano README correctly notes that self-reprojection alone cannot establish registration accuracy.
4. **Validate the system link:** pass operator-selected targets to CRF in shadow mode, then a phantom study. Measure target error, stale-target failures, and end-to-end latency.

The literature you collected makes “multi-task heads plus reconstruction” a weak standalone novelty claim: [M2H](https://arxiv.org/abs/2510.17363) combines per-frame semantics and geometry; [Endo3R](https://arxiv.org/abs/2504.03198) addresses online endoscopic depth and pose; [FeatureEndo-4DGS](https://proceedings.mlr.press/v297/li26a.html) combines semantics with dynamic 4D reconstruction; and [Stitch-Inferencer](https://github.com/YuxuanZhang271/Stitch-seg) studies panorama-assisted segmentation and tracking. Your stronger project-specific claim is **reliable target persistence under gastrectomy deformation, with measurable navigation utility**.

I couldn’t access the provided public SCOPE repository URL (it returned 404), so I based that part on your local SCOPE/idea notes and the accessible CRF, EGSI, SurgiPano, and Stitch-seg materials.

A few things worth a second look:
- Do I have dense-mask clips and persistent landmarks for a few high-deformation sequences?
- Are camera/Flex pose and calibration synchronized to those same videos?
- What hardware and end-to-end p95 latency should define “real time”?

## User

Our limitation is that, our annotation on 28 cases of laparoscopic gastrectomy, for each case the original video is about 40min to 1h, but human-involved mask annotation is only about 200-300 frames. And we fine-tuned SAM-2 and made it generate psuedo mask GT for every 1s, which significantly increase the temporal consistency on dataset.

Our current SCOPE models are two, the YOLO26m-seg for semseg, and a YOLO26m_TeCNO for phase recognition, that you may check at https://github.com/YuxuanZhang271/CRF/tree/main/src/scope. However, the temporal consistency and accuracy for current seg model is poor, as it's only a single frame recognition model, and we fine-tuned on human-annotated frames.

I'd like to know:
1. If SAM-2 generated consistent PGT worth verification for the temporal consistency improvement?
2. If temporal-consistent model should replace yolo, and DepthAnything as well, and all other single frame recognition?
3. I think one advantage of multi-head model is that, we actually fuse the features in different focus to enhance the overall performance over single head one. However I'd like to know if spatial fusion like M2H works, or frequency fusion (like Fourier or Discrete orthogonal moment), or space-frequence combination better?

## Assistant

That clarification changes the emphasis: **your current system does not yet have a temporal segmentation model.** In [CRF’s `surgical.py`](https://github.com/YuxuanZhang271/CRF/blob/main/src/scope/surgical.py), YOLO26m-seg supplies the masks. The `TeCNO` model in [`temporal.py`](https://github.com/YuxuanZhang271/CRF/blob/main/src/scope/temporal.py) predicts *phase* from pooled YOLO features and mask statistics; it does not stabilize segmentation. The [`flow.py`](https://github.com/YuxuanZhang271/CRF/blob/main/src/scope/flow.py) refiner uses Farneback flow for display masks, while YOLO detections remain authoritative.

So the next question is whether audited SAM2 labels can train a better **temporal segmentation model**—not whether to replace every model in SCOPE.

## 1. Are SAM2 pseudo-ground-truth masks worth verifying?

**Yes. Treat them as noisy training labels, not ground truth.** If the full 28 videos are sampled once per second, that is roughly **67,000–101,000 pseudo-labeled frames**. That is a substantial training resource, but the frames are correlated, and SAM2 can propagate a wrong mask consistently.

Before relying on the masks:

- **Split by case before fine-tuning SAM2 or generating PGT.** For cross-case evaluation, a held-out case must not contribute human prompts, pseudo-labels, or tuning decisions. If you evaluate a workflow that uses a few prompts from the test case, report it separately as within-case adaptation.
- **Audit against human masks**, stratifying by class, phase, deformation, occlusion, and image quality. For thin vessels, include boundary or centerline measures, not just Dice/IoU. Check class identity, object absence, and mask merges/splits too.
- **Use some contiguous, human-verified clips at native frame rate.** Masks every second can supervise sampled frames, but they do not establish that the model behaves consistently on all intervening video frames.
- In training, give human masks the strongest supervision; use PGT with filtering or lower, confidence-weighted loss. Do not evaluate temporal accuracy against the same SAM2 outputs used to train the student.

SAM2 can propagate a prompted mask, but propagation alone is not a 28-class semantic classifier. Ensure your PGT pipeline handles class assignment, new appearances, disappearance, and identity changes. A [systematic SAM2 study in surgical video](https://arxiv.org/abs/2501.00525) also found performance sensitive to the video and prompting strategy; temporal memory does not guarantee better results in every dynamic scene.

## 2. Should a temporal model replace YOLO, Depth Anything, and other frame models?

**No—not as a blanket replacement. Replace only a component that wins on held-out human labels and your runtime budget.**

- **Keep YOLO26m-seg as the baseline and fallback.** Train a candidate temporal segmentation student using human masks plus audited PGT. You could initially keep its spatial backbone and add a lightweight causal memory/refinement module, rather than redesigning the whole model. SAM2 can remain the offline teacher.
- **Keep TeCNO as a separate phase task.** Your current phase head consumes YOLO-derived features, and the code checks that the temporal checkpoint matches the segmentation checkpoint’s SHA and feature protocol. Changing YOLO therefore means retraining/re-exporting TeCNO or deliberately defining a new compatible feature interface.
- **Keep Depth Anything as an independent baseline if depth is useful to your map.** Depth estimation is a different task; a temporal segmenter does not replace it. Without reliable depth ground truth, use it only as a tentative relative-depth cue—not as verified metric geometry.
- Keep a frame-level recognition path available for re-detection and new objects. Temporal memory can help continuity, but should not be trusted indefinitely through occlusion, scene change, or topology change.

A sensible comparison is: current YOLO; YOLO plus temporal segmentation; then a temporal student trained with human masks and filtered PGT. Replace YOLO for segmentation only if the candidate improves **human-verified** spatial accuracy *and* temporal behavior without violating the end-to-end latency target.

## 3. Spatial fusion, frequency fusion, or both?

My recommended order is **temporal modeling first, spatial cross-task fusion second, frequency features as a later ablation**.

- **M2H-style spatial fusion is a reasonable first fusion experiment.** It exchanges local cues between tasks such as segmentation, depth, edges, and normals. That may help spatial boundaries and consistency, but M2H is a single-image model: it does not, by itself, solve mask flicker or temporal drift. Its reported setting is also not laparoscopic gastrectomy, so treat it as an architectural baseline, not evidence that it will transfer.
- **Do not start with global Fourier fusion.** A global spectrum can be a poor fit for precise pixel localization. If you test frequency features, local wavelets or windowed transforms are a more interpretable first choice because they retain more spatial locality.
- **Treat discrete orthogonal moments as descriptors, not as optical flow.** Krawtchouk and related moments characterize local appearance/shape distributions; they do not directly measure motion or persistent tissue identity. They may be more useful as an auxiliary **region-reliability or registration-anchor** signal than as a main segmentation branch.
- **Combining space, frequency, and time is not automatically better.** A recent [SRTD-Net](https://doi.org/10.1016/j.bspc.2026.111666) already explores wavelet-domain frequency separation alongside spatial reliability and temporal dynamics for endoscopic segmentation. That is worth benchmarking, but the combination itself is not a sufficient novelty claim—and its results may not transfer to your data.

I would run a small, controlled ablation: **current YOLO → temporal student → temporal student plus M2H-style spatial fusion → optionally add one local wavelet or moment-based reliability feature.** Keep the training data, held-out cases, and latency measurement comparable. With 28 cases, only keep the extra branch if it adds a repeatable gain on human-verified masks, especially for thin/rare classes and high-deformation clips.

**Bottom line:** use SAM2 as a carefully audited offline label generator; develop a temporal *segmentation* student while retaining YOLO as the baseline; keep TeCNO phase recognition and Depth Anything as separate tasks; and prioritize spatial-temporal learning before spectral fusion.

## User

Okay, write down our chat history into a markdown file at "~/Downloads".

## Assistant

Created this transcript at `~/Downloads/SCOPE-CV-project-chat-history.md`.
