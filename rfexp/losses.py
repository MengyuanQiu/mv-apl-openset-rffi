from __future__ import annotations

import torch
from torch.nn import functional as F


def _supervised_contrastive_fp32(
    features: torch.Tensor, labels: torch.Tensor, temperature: float
) -> torch.Tensor:
    if features.ndim != 3:
        raise ValueError(f"Expected [B,V,D], got {tuple(features.shape)}")
    batch, views, _ = features.shape
    z = F.normalize(features, dim=2).reshape(batch * views, -1)
    y = labels[:, None].expand(batch, views).reshape(-1)
    logits = z @ z.T / max(float(temperature), 1e-6)
    logits = logits - logits.max(dim=1, keepdim=True).values.detach()
    self_mask = torch.eye(len(z), dtype=torch.bool, device=z.device)
    positive = y[:, None].eq(y[None, :]) & ~self_mask
    exp_logits = torch.exp(logits) * (~self_mask).to(logits.dtype)
    log_probability = logits - torch.log(exp_logits.sum(dim=1, keepdim=True).clamp_min(1e-12))
    counts = positive.sum(dim=1)
    valid = counts > 0
    if not torch.any(valid):
        return features.new_zeros(())
    return -((positive.to(logits.dtype) * log_probability).sum(dim=1)[valid] / counts[valid]).mean()


def supervised_contrastive(features: torch.Tensor, labels: torch.Tensor, temperature: float) -> torch.Tensor:
    # The original DZZ multiview loss ran in full precision. Keep custom
    # log/exp and prototype operations in FP32 while the backbone uses AMP.
    with torch.cuda.amp.autocast(enabled=False):
        return _supervised_contrastive_fp32(features.float(), labels, temperature)


def _weighted_positive_contrastive_fp32(
    features: torch.Tensor,
    labels: torch.Tensor,
    view_ids: torch.Tensor,
    augmented: torch.Tensor,
    temperature: float,
    same_view_weight: float = 1.0,
    cross_view_weight: float = 1.5,
    augmented_weight: float = 1.5,
    cross_view_augmented_weight: float = 2.0,
) -> torch.Tensor:
    z = F.normalize(features, dim=1)
    logits = z @ z.T / max(float(temperature), 1e-6)
    logits = logits - logits.max(dim=1, keepdim=True).values.detach()
    self_mask = torch.eye(len(z), dtype=torch.bool, device=z.device)
    positive = labels[:, None].eq(labels[None, :]) & ~self_mask
    same_view = view_ids[:, None].eq(view_ids[None, :])
    any_augmented = augmented[:, None].bool() | augmented[None, :].bool()
    weights = torch.ones_like(logits)
    weights = torch.where(same_view & ~any_augmented, weights * float(same_view_weight), weights)
    weights = torch.where(~same_view & ~any_augmented, weights * float(cross_view_weight), weights)
    weights = torch.where(same_view & any_augmented, weights * float(augmented_weight), weights)
    weights = torch.where(~same_view & any_augmented, weights * float(cross_view_augmented_weight), weights)
    exp_logits = torch.exp(logits) * (~self_mask).to(logits.dtype)
    log_probability = logits - torch.log(exp_logits.sum(dim=1, keepdim=True).clamp_min(1e-12))
    positive_weights = positive.to(logits.dtype) * weights
    denominator = positive_weights.sum(dim=1)
    valid = denominator > 0
    if not torch.any(valid):
        return features.new_zeros(())
    return -((positive_weights * log_probability).sum(dim=1)[valid] / denominator[valid]).mean()


def weighted_positive_contrastive(
    features: torch.Tensor,
    labels: torch.Tensor,
    view_ids: torch.Tensor,
    augmented: torch.Tensor,
    temperature: float,
    same_view_weight: float = 1.0,
    cross_view_weight: float = 1.5,
    augmented_weight: float = 1.5,
    cross_view_augmented_weight: float = 2.0,
) -> torch.Tensor:
    with torch.cuda.amp.autocast(enabled=False):
        return _weighted_positive_contrastive_fp32(
            features.float(),
            labels,
            view_ids,
            augmented,
            temperature,
            same_view_weight,
            cross_view_weight,
            augmented_weight,
            cross_view_augmented_weight,
        )


def _prototype_margin_loss_fp32(
    features: torch.Tensor, labels: torch.Tensor, margin: float
) -> torch.Tensor:
    if features.ndim != 3:
        raise ValueError(f"Expected [B,V,D], got {tuple(features.shape)}")
    batch, views, _ = features.shape
    z = F.normalize(features, dim=2).reshape(batch * views, -1)
    y = labels[:, None].expand(batch, views).reshape(-1)
    classes = torch.unique(y)
    if len(classes) < 2:
        return features.new_zeros(())
    prototypes = torch.stack([F.normalize(z[y == label].mean(dim=0), dim=0) for label in classes])
    similarity = z @ prototypes.T
    own = y[:, None].eq(classes[None, :])
    negative = similarity.masked_fill(own, -1e4).max(dim=1).values
    positive = torch.empty_like(negative)
    active = torch.zeros_like(negative, dtype=torch.bool)
    for label_index, label in enumerate(classes):
        mask = y == label
        count = int(mask.sum().item())
        if count < 2:
            continue
        same = z[mask]
        leave_one_out = F.normalize((same.sum(dim=0, keepdim=True) - same) / float(count - 1), dim=1)
        positive[mask] = (same * leave_one_out).sum(dim=1)
        active[mask] = True
    if not torch.any(active):
        return features.new_zeros(())
    return F.relu(float(margin) + negative[active] - positive[active]).mean()


def prototype_margin_loss(features: torch.Tensor, labels: torch.Tensor, margin: float) -> torch.Tensor:
    with torch.cuda.amp.autocast(enabled=False):
        return _prototype_margin_loss_fp32(features.float(), labels, margin)
