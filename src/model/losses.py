"""Loss helpers for the trainable perception heads.

Targets are expected to be remapped to zero-based semantic IDs before calling
these functions. They do not perform dataset-specific class remapping.
"""

from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor
from torch.nn import functional as F

from .memory import warp_with_backward_flow

LOG_VARIANCE_LIMIT = 3.0


def semantic_loss(
    logits: Tensor,
    target: Tensor,
    pixel_weight: Optional[Tensor] = None,
    ignore_index: int = 255,
    dice_weight: float = 0.5,
    log_variance: Optional[Tensor] = None,
) -> Tensor:
    """Weighted cross-entropy plus soft Dice loss.

    ``pixel_weight`` can encode lower confidence for pseudo-label pixels.
    """

    if logits.ndim != 4 or target.ndim != 3:
        raise ValueError("logits must be [B,N,H,W] and target [B,H,W].")
    num_classes = logits.shape[1]
    valid = target != ignore_index
    if bool(valid.any()):
        valid_targets = target[valid]
        if int(valid_targets.min()) < 0 or int(valid_targets.max()) >= num_classes:
            raise ValueError(
                "Semantic targets must be zero-based in [0, N_cls-1]; "
                "apply the canonical dataset class remap first."
            )

    safe_target = target.masked_fill(~valid, 0)
    weights = valid.to(dtype=logits.dtype)
    if pixel_weight is not None:
        if pixel_weight.shape != target.shape:
            raise ValueError("pixel_weight must have the same shape as target.")
        weights = weights * pixel_weight.to(dtype=logits.dtype).clamp_min(0.0)

    ce = F.cross_entropy(logits, safe_target, reduction="none")
    if log_variance is not None:
        if log_variance.shape[0] != logits.shape[0]:
            raise ValueError("log_variance and logits batch sizes must match.")
        if log_variance.shape[-2:] != logits.shape[-2:]:
            log_variance = F.interpolate(
                log_variance,
                size=logits.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        log_variance = log_variance.clamp(-LOG_VARIANCE_LIMIT, LOG_VARIANCE_LIMIT)
        ce = torch.exp(-log_variance[:, 0]) * ce + 0.5 * log_variance[:, 0]
    ce_loss = (ce * weights).sum() / weights.sum().clamp_min(1.0)

    probabilities = logits.softmax(dim=1)
    one_hot = F.one_hot(safe_target, num_classes=num_classes).permute(0, 3, 1, 2)
    one_hot = one_hot.to(dtype=probabilities.dtype)
    weighted_mask = weights.unsqueeze(1)
    reduce_dims = (0, 2, 3)
    intersection = (probabilities * one_hot * weighted_mask).sum(dim=reduce_dims)
    denominator = ((probabilities + one_hot) * weighted_mask).sum(dim=reduce_dims)
    target_mass = (one_hot * weighted_mask).sum(dim=reduce_dims)
    present = target_mass > 0
    dice = (2.0 * intersection + 1e-6) / (denominator + 1e-6)
    if bool(present.any()):
        dice_loss = 1.0 - dice[present].mean()
    else:
        dice_loss = logits.new_zeros(())
    return (1.0 - dice_weight) * ce_loss + dice_weight * dice_loss


def masked_smooth_l1(
    prediction: Tensor,
    target: Tensor,
    valid_mask: Tensor,
    log_variance: Optional[Tensor] = None,
    beta: float = 1.0,
) -> Tensor:
    """Masked smooth-L1 loss with optional heteroscedastic uncertainty."""

    if prediction.shape != target.shape:
        raise ValueError(
            f"prediction and target shapes differ: {prediction.shape} vs {target.shape}"
        )
    if valid_mask.ndim != 4 or valid_mask.shape[0] != prediction.shape[0]:
        raise ValueError("valid_mask must have shape [B,1,H,W].")
    error = F.smooth_l1_loss(prediction, target, reduction="none", beta=beta)
    mask = valid_mask.to(dtype=error.dtype)
    if mask.shape[-2:] != error.shape[-2:]:
        mask = F.interpolate(mask, size=error.shape[-2:], mode="nearest")
    mask = mask.expand_as(error)

    if log_variance is not None:
        if log_variance.shape[0] != prediction.shape[0]:
            raise ValueError("log_variance and prediction batch sizes must match.")
        if log_variance.shape[-2:] != error.shape[-2:]:
            log_variance = F.interpolate(
                log_variance, size=error.shape[-2:], mode="bilinear", align_corners=False
            )
        log_variance = log_variance.clamp(-LOG_VARIANCE_LIMIT, LOG_VARIANCE_LIMIT)
        error = torch.exp(-log_variance) * error + 0.5 * log_variance

    return (error * mask).sum() / mask.sum().clamp_min(1.0)


def relative_depth_loss(
    prediction: Tensor,
    target: Tensor,
    valid_mask: Tensor,
    log_variance: Optional[Tensor] = None,
    beta: float = 0.1,
    epsilon: float = 1e-6,
) -> Tensor:
    """Robust log-ratio loss for positive, dimensionless relative-depth maps."""

    if prediction.shape != target.shape:
        raise ValueError("prediction and target depth shapes must match.")
    if prediction.ndim != 4 or prediction.shape[1] != 1:
        raise ValueError("depth tensors must have shape [B,1,H,W].")
    if valid_mask.ndim != 4 or valid_mask.shape[0] != prediction.shape[0]:
        raise ValueError("valid_mask must have shape [B,1,H,W].")

    prediction_log = prediction.clamp_min(epsilon).log()
    target_log = target.clamp_min(epsilon).log()
    error = F.smooth_l1_loss(
        prediction_log, target_log, reduction="none", beta=beta
    )
    mask = valid_mask.to(dtype=error.dtype)
    if mask.shape[-2:] != error.shape[-2:]:
        mask = F.interpolate(mask, size=error.shape[-2:], mode="nearest")
    mask = mask.expand_as(error)

    if log_variance is not None:
        if log_variance.shape[0] != prediction.shape[0]:
            raise ValueError("log_variance and prediction batch sizes must match.")
        if log_variance.shape[-2:] != error.shape[-2:]:
            log_variance = F.interpolate(
                log_variance, size=error.shape[-2:], mode="bilinear",
                align_corners=False,
            )
        log_variance = log_variance.clamp(-LOG_VARIANCE_LIMIT, LOG_VARIANCE_LIMIT)
        error = torch.exp(-log_variance) * error + 0.5 * log_variance

    return (error * mask).sum() / mask.sum().clamp_min(1.0)


def phase_classification_loss(
    logits: Tensor,
    target: Tensor,
    ignore_index: int = 255,
    sample_weight: Optional[Tensor] = None,
    class_weight: Optional[Tensor] = None,
) -> Tensor:
    """Cross-entropy for hard phase IDs, including phase 0 transition labels."""

    if logits.ndim != 2 or target.ndim != 1:
        raise ValueError("logits must be [N, N_phases] and target [N].")
    if logits.shape[0] != target.shape[0]:
        raise ValueError("phase logits and target lengths must match.")
    valid = target != ignore_index
    if not bool(valid.any()):
        return logits.new_zeros(())
    valid_target = target[valid]
    if int(valid_target.min()) < 0 or int(valid_target.max()) >= logits.shape[1]:
        raise ValueError("Phase targets must be zero-based IDs within the logits.")
    if class_weight is not None:
        if class_weight.ndim != 1 or class_weight.numel() != logits.shape[1]:
            raise ValueError("class_weight must contain one value per phase.")
        class_weight = class_weight.to(device=logits.device, dtype=logits.dtype)
        if bool((class_weight < 0).any()):
            raise ValueError("class_weight values must be nonnegative.")
    per_sample = F.cross_entropy(
        logits[valid],
        valid_target,
        weight=class_weight,
        reduction="none",
    )
    if sample_weight is None:
        return per_sample.mean()
    if sample_weight.shape != target.shape:
        raise ValueError("sample_weight must have the same shape as target.")
    weight = sample_weight[valid].to(
        device=per_sample.device, dtype=per_sample.dtype
    ).clamp_min(0.0)
    return (per_sample * weight).sum() / valid.sum().clamp_min(1.0)


def visibility_loss(
    logits: Tensor,
    target: Tensor,
    pair_valid: Tensor,
) -> Tensor:
    """BCE visibility supervision, masked for the first frame of each clip."""

    if logits.shape != target.shape or logits.ndim != 4 or logits.shape[1] != 1:
        raise ValueError("visibility logits and target must both be [B,1,H,W].")
    if pair_valid.shape[0] != logits.shape[0]:
        raise ValueError("pair_valid and visibility batch sizes must match.")
    error = F.binary_cross_entropy_with_logits(
        logits, target.to(dtype=logits.dtype), reduction="none"
    )
    weight = pair_valid.to(device=logits.device, dtype=logits.dtype)
    if weight.ndim == 1:
        weight = weight.view(-1, 1, 1, 1)
    if weight.ndim != 4:
        raise ValueError("pair_valid must be [B] or [B,1,H,W].")
    if weight.shape[-2:] not in ((1, 1), logits.shape[-2:]):
        weight = F.interpolate(weight, size=logits.shape[-2:], mode="nearest")
    weight = weight.expand_as(error)
    return (error * weight).sum() / weight.sum().clamp_min(1.0)


def temporal_kl_loss(
    current_logits: Tensor,
    previous_logits_warped: Tensor,
    valid_visibility: Tensor,
    confidence: Optional[Tensor] = None,
    temperature: float = 1.0,
) -> Tensor:
    """Confidence-masked KL consistency for already motion-aligned logits."""

    if current_logits.shape != previous_logits_warped.shape:
        raise ValueError("Current and warped previous logits must have matching shapes.")
    if valid_visibility.shape[0] != current_logits.shape[0]:
        raise ValueError("Visibility and logits batch sizes must match.")

    teacher = F.softmax(previous_logits_warped.detach() / temperature, dim=1)
    student_log = F.log_softmax(current_logits / temperature, dim=1)
    per_pixel = F.kl_div(student_log, teacher, reduction="none").sum(dim=1, keepdim=True)

    weight = valid_visibility.to(dtype=per_pixel.dtype)
    if weight.shape[-2:] != per_pixel.shape[-2:]:
        weight = F.interpolate(weight, size=per_pixel.shape[-2:], mode="nearest")
    if confidence is not None:
        if confidence.shape[-2:] != per_pixel.shape[-2:]:
            confidence = F.interpolate(
                confidence, size=per_pixel.shape[-2:], mode="bilinear", align_corners=False
            )
        weight = weight * confidence.to(dtype=per_pixel.dtype).clamp(0.0, 1.0)

    return (per_pixel * weight).sum() / weight.sum().clamp_min(1.0)


def _flow_pixels_to_grid_cells(
    flow_pixels: Tensor, image_size: tuple[int, int], grid_size: tuple[int, int]
) -> Tensor:
    flow_cells = flow_pixels.clone()
    flow_cells[:, 0] /= float(image_size[1]) / float(grid_size[1])
    flow_cells[:, 1] /= float(image_size[0]) / float(grid_size[0])
    return flow_cells


def temporal_semantic_consistency_loss(
    logits: Tensor,
    backward_flow_pixels: Tensor,
    visibility: Tensor,
    confidence: Tensor,
    pair_valid: Tensor,
    *,
    temperature: float = 1.0,
    epsilon: float = 1e-6,
) -> Tensor:
    """Flow-warped semantic KL consistency on the supervised P3 grid.

    The backward field points from the current frame to the previous frame and
    is expressed in input-pixel units. Previous probabilities are a detached
    teacher; visibility, confidence, and pair validity mask unreliable pairs.
    """

    if logits.ndim != 5:
        raise ValueError("logits must have shape [B,T,C,H,W].")
    if backward_flow_pixels.ndim != 5 or backward_flow_pixels.shape[2] != 2:
        raise ValueError("backward_flow_pixels must have shape [B,T,2,h,w].")
    if visibility.shape != confidence.shape or visibility.ndim != 5:
        raise ValueError("visibility and confidence must have matching [B,T,1,h,w] shapes.")
    batch, time, classes, height, width = logits.shape
    flow_grid = backward_flow_pixels.shape[-2:]
    if (
        backward_flow_pixels.shape[:2] != (batch, time)
        or visibility.shape[:2] != (batch, time)
        or visibility.shape[2] != 1
        or visibility.shape[-2:] != flow_grid
    ):
        raise ValueError("Temporal semantic inputs have inconsistent dimensions.")
    if pair_valid.shape != (batch, time):
        raise ValueError("pair_valid must have shape [B,T].")
    if temperature <= 0:
        raise ValueError("temperature must be positive.")
    if time < 2:
        return logits.new_zeros(())

    logits = logits.float()
    backward_flow_pixels = backward_flow_pixels.float()
    visibility = visibility.float()
    confidence = confidence.float()
    pair_valid = pair_valid.float()
    low_logits = F.interpolate(
        logits.reshape(batch * time, classes, height, width),
        size=flow_grid,
        mode="bilinear",
        align_corners=False,
    ).reshape(batch, time, classes, *flow_grid)
    losses = []
    weights = []
    for frame_index in range(1, time):
        flow_cells = _flow_pixels_to_grid_cells(
            backward_flow_pixels[:, frame_index],
            (height, width),
            flow_grid,
        )
        teacher = low_logits[:, frame_index - 1].detach().div(temperature).softmax(1)
        teacher = warp_with_backward_flow(teacher, flow_cells)
        teacher = teacher.clamp_min(epsilon)
        teacher = teacher / teacher.sum(dim=1, keepdim=True).clamp_min(epsilon)
        student_log = F.log_softmax(
            low_logits[:, frame_index] / temperature, dim=1
        )
        per_pixel = (
            teacher * (teacher.log() - student_log)
        ).sum(dim=1, keepdim=True) * (temperature ** 2)
        weight = (
            visibility[:, frame_index].to(dtype=per_pixel.dtype)
            * confidence[:, frame_index].to(dtype=per_pixel.dtype).clamp(0, 1)
            * pair_valid[:, frame_index].view(batch, 1, 1, 1).to(
                dtype=per_pixel.dtype
            )
            * teacher.max(dim=1, keepdim=True).values.detach()
        )
        losses.append(per_pixel)
        weights.append(weight)

    numerator = sum((loss * weight).sum() for loss, weight in zip(losses, weights))
    denominator = sum(weight.sum() for weight in weights).clamp_min(1.0)
    return numerator / denominator


def temporal_depth_consistency_loss(
    depth: Tensor,
    backward_flow_pixels: Tensor,
    visibility: Tensor,
    confidence: Tensor,
    pair_valid: Tensor,
    *,
    beta: float = 0.1,
    epsilon: float = 1e-6,
) -> Tensor:
    """Robust log-depth consistency after backward-flow alignment."""

    if depth.ndim != 5 or depth.shape[2] != 1:
        raise ValueError("depth must have shape [B,T,1,H,W].")
    batch, time, _, height, width = depth.shape
    flow_grid = backward_flow_pixels.shape[-2:]
    if (
        backward_flow_pixels.shape[:3] != (batch, time, 2)
        or visibility.shape != confidence.shape
        or visibility.shape != (batch, time, 1, *flow_grid)
        or pair_valid.shape != (batch, time)
    ):
        raise ValueError("Temporal depth inputs have inconsistent dimensions.")
    if time < 2:
        return depth.new_zeros(())

    depth = depth.float()
    backward_flow_pixels = backward_flow_pixels.float()
    visibility = visibility.float()
    confidence = confidence.float()
    pair_valid = pair_valid.float()
    low_depth = F.interpolate(
        depth.reshape(batch * time, 1, height, width),
        size=flow_grid,
        mode="bilinear",
        align_corners=False,
    ).reshape(batch, time, 1, *flow_grid)
    losses = []
    weights = []
    for frame_index in range(1, time):
        flow_cells = _flow_pixels_to_grid_cells(
            backward_flow_pixels[:, frame_index],
            (height, width),
            flow_grid,
        )
        previous_log = low_depth[:, frame_index - 1].clamp_min(epsilon).log().detach()
        warped_previous_log = warp_with_backward_flow(previous_log, flow_cells)
        current_log = low_depth[:, frame_index].clamp_min(epsilon).log()
        error = F.smooth_l1_loss(
            current_log,
            warped_previous_log,
            reduction="none",
            beta=beta,
        )
        weight = (
            visibility[:, frame_index].to(dtype=error.dtype)
            * confidence[:, frame_index].to(dtype=error.dtype).clamp(0, 1)
            * pair_valid[:, frame_index].view(batch, 1, 1, 1).to(dtype=error.dtype)
        )
        losses.append(error)
        weights.append(weight)

    numerator = sum((loss * weight).sum() for loss, weight in zip(losses, weights))
    denominator = sum(weight.sum() for weight in weights).clamp_min(1.0)
    return numerator / denominator


def temporal_phase_consistency_loss(
    logits: Tensor,
    target: Tensor,
    phase_annotated: Optional[Tensor] = None,
    *,
    ignore_index: int = 255,
    unannotated_transition_weight: float = 0.25,
    temperature: float = 1.0,
) -> Tensor:
    """Causal adjacent-frame phase KL, applied only within stable labels."""

    if logits.ndim != 3 or target.ndim != 2:
        raise ValueError("logits and target must have shapes [B,T,C] and [B,T].")
    if logits.shape[:2] != target.shape:
        raise ValueError("Phase logits and targets must share B,T dimensions.")
    if phase_annotated is not None and phase_annotated.shape != target.shape:
        raise ValueError("phase_annotated must have shape [B,T].")
    if not 0.0 <= unannotated_transition_weight <= 1.0:
        raise ValueError("unannotated_transition_weight must be in [0,1].")
    if temperature <= 0:
        raise ValueError("temperature must be positive.")
    if target.shape[1] < 2:
        return logits.new_zeros(())

    logits = logits.float()
    previous_target = target[:, :-1]
    current_target = target[:, 1:]
    stable = (
        (previous_target == current_target)
        & (previous_target != ignore_index)
    )
    weight = stable.to(dtype=logits.dtype)
    if phase_annotated is not None:
        both_annotated = phase_annotated[:, :-1].bool() & phase_annotated[:, 1:].bool()
        inferred_transition = (current_target == 0) & ~both_annotated
        weight = weight * torch.where(
            inferred_transition,
            weight.new_full((), unannotated_transition_weight),
            weight.new_ones(()),
        )

    teacher = F.softmax(logits[:, :-1].detach() / temperature, dim=-1)
    student_log = F.log_softmax(logits[:, 1:] / temperature, dim=-1)
    per_pair = (
        teacher * (teacher.clamp_min(1e-6).log() - student_log)
    ).sum(dim=-1) * (temperature ** 2)
    return (per_pair * weight).sum() / stable.sum().clamp_min(1.0)
