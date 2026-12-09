"""Loss helpers for the trainable perception heads.

Targets are expected to be remapped to zero-based semantic IDs before calling
these functions. They do not perform dataset-specific class remapping.
"""

from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor
from torch.nn import functional as F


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
        log_variance = log_variance.clamp(-8.0, 8.0)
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
        log_variance = log_variance.clamp(-8.0, 8.0)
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
        log_variance = log_variance.clamp(-8.0, 8.0)
        error = torch.exp(-log_variance) * error + 0.5 * log_variance

    return (error * mask).sum() / mask.sum().clamp_min(1.0)


def phase_classification_loss(
    logits: Tensor,
    target: Tensor,
    ignore_index: int = 255,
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
    return F.cross_entropy(logits[valid], valid_target)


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
