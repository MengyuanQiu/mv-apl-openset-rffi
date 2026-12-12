from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .baseline_common import deep_update, load_yaml, resolve_path, seed_worker, set_global_seed, write_json, write_yaml
from .lora_legacy_models import ModelEMA, build_lora_legacy_model
from .lora_multiview_data import (
    EvalPacketDataset,
    LoRaMultiViewStore,
    PairTrainingDataset,
    get_device_splits,
    get_views,
    make_eval_rows,
    make_label_map,
    packet_plan_from_cfg,
    train_views_for_heldout,
)
from .lora_multiview_eval import evaluate_checkpoint
from .rf_augment import RFAugment


def _loader(dataset, batch_size: int, shuffle: bool, workers: int, seed: int, drop_last: bool = False) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        worker_init_fn=seed_worker,
        generator=generator,
        drop_last=drop_last,
    )


def _parse_patience(value: Any, epochs: int) -> int | None:
    if value is None:
        return None
    if isinstance(value, str):
        if value.lower() in {"none", "off", "disable", "disabled", "no_early_stop"}:
            return None
        return int(value)
    parsed = int(value)
    return None if parsed <= 0 else parsed


def _set_mix_schedule(model: nn.Module, method_cfg: dict[str, Any], epoch: int) -> float:
    backend_cfg = method_cfg.get("model", {}).get("backend", {})
    if not bool(backend_cfg.get("mixstyle", False)):
        model.set_mix_p(0.0)
        return 0.0
    train_cfg = method_cfg.get("train", {})
    warmup = int(train_cfg.get("warmup_epochs", 0))
    epochs = int(train_cfg.get("epochs", 1))
    start = float(backend_cfg.get("mix_p_start", 0.5))
    minimum = float(backend_cfg.get("mix_p_min", 0.2))
    progress = max(0.0, (epoch - warmup) / max(1, epochs - warmup))
    p = minimum + (start - minimum) * max(0.0, 1.0 - progress)
    model.set_mix_p(p)
    return p


def supervised_contrastive(features: torch.Tensor, labels: torch.Tensor, temperature: float = 0.1) -> torch.Tensor:
    if features.ndim != 3:
        raise ValueError(f"Expected [B,V,D], got {tuple(features.shape)}")
    bsz, n_views, _ = features.shape
    z = F.normalize(features, dim=2).reshape(bsz * n_views, -1)
    y = labels.view(-1, 1).repeat(1, n_views).reshape(-1)
    logits = z @ z.T / max(float(temperature), 1e-6)
    logits = logits - logits.max(dim=1, keepdim=True).values.detach()
    self_mask = torch.eye(logits.shape[0], dtype=torch.bool, device=logits.device)
    pos_mask = y.view(-1, 1).eq(y.view(1, -1)) & ~self_mask
    exp_logits = torch.exp(logits) * (~self_mask).float()
    log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True).clamp_min(1e-12))
    pos_count = pos_mask.sum(dim=1)
    valid = pos_count > 0
    if not torch.any(valid):
        return features.new_zeros(())
    return -((pos_mask.float() * log_prob).sum(dim=1)[valid] / pos_count[valid].float()).mean()


def pair_view_weighted_supcon(
    features: torch.Tensor,
    labels: torch.Tensor,
    view_ids: torch.Tensor,
    aug_flags: torch.Tensor,
    temperature: float,
    w_same_view: float,
    w_cross_view: float,
    w_aug: float,
    w_cross_view_aug: float,
) -> torch.Tensor:
    if features.ndim != 2:
        raise ValueError(f"Expected [N,D], got {tuple(features.shape)}")
    z = F.normalize(features, dim=1)
    y = labels.view(-1)
    v = view_ids.view(-1)
    a = aug_flags.view(-1).bool()
    logits = z @ z.T / max(float(temperature), 1e-6)
    logits = logits - logits.max(dim=1, keepdim=True).values.detach()
    self_mask = torch.eye(logits.shape[0], dtype=torch.bool, device=logits.device)
    pos_mask = y.view(-1, 1).eq(y.view(1, -1)) & ~self_mask
    same_view = v.view(-1, 1).eq(v.view(1, -1))
    any_aug = a.view(-1, 1) | a.view(1, -1)
    weights = torch.ones_like(logits)
    weights = torch.where(same_view & ~any_aug, weights * float(w_same_view), weights)
    weights = torch.where((~same_view) & ~any_aug, weights * float(w_cross_view), weights)
    weights = torch.where(same_view & any_aug, weights * float(w_aug), weights)
    weights = torch.where((~same_view) & any_aug, weights * float(w_cross_view_aug), weights)
    exp_logits = torch.exp(logits) * (~self_mask).float()
    log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True).clamp_min(1e-12))
    pos_weights = pos_mask.float() * weights
    denom = pos_weights.sum(dim=1)
    valid = denom > 0
    if not torch.any(valid):
        return features.new_zeros(())
    return -((pos_weights * log_prob).sum(dim=1)[valid] / denom[valid]).mean()


def prototype_margin_loss(features: torch.Tensor, labels: torch.Tensor, margin: float = 0.1) -> tuple[torch.Tensor, dict[str, float]]:
    if features.ndim != 3:
        raise ValueError(f"Expected [B,V,D], got {tuple(features.shape)}")
    z = F.normalize(features, dim=2).reshape(features.shape[0] * features.shape[1], -1)
    y = labels.view(-1, 1).repeat(1, features.shape[1]).reshape(-1)
    classes = torch.unique(y)
    if classes.numel() < 2:
        return features.new_zeros(()), {"active_ratio": 0.0, "s_pos_mean": float("nan"), "s_neg_mean": float("nan"), "gap_mean": float("nan")}
    protos = []
    valid_classes = []
    for cls in classes:
        mask = y == cls
        if torch.any(mask):
            p = F.normalize(z[mask].mean(dim=0, keepdim=True), dim=1).squeeze(0)
            protos.append(p)
            valid_classes.append(cls)
    if len(protos) < 2:
        return features.new_zeros(()), {"active_ratio": 0.0, "s_pos_mean": float("nan"), "s_neg_mean": float("nan"), "gap_mean": float("nan")}
    proto_mat = torch.stack(protos, dim=0)
    proto_classes = torch.stack(valid_classes, dim=0)
    neg_scores = (z @ proto_mat.T).masked_fill(y.view(-1, 1).eq(proto_classes.view(1, -1)), -1e4).max(dim=1).values

    pos_scores = torch.empty((z.shape[0],), dtype=z.dtype, device=z.device)
    active = torch.zeros((z.shape[0],), dtype=torch.bool, device=z.device)
    for cls in proto_classes:
        mask = y == cls
        count = int(mask.sum().detach().cpu())
        if count < 2:
            continue
        same = z[mask]
        sums = same.sum(dim=0, keepdim=True)
        loo_proto = F.normalize((sums - same) / float(count - 1), dim=1)
        pos_scores[mask] = (same * loo_proto).sum(dim=1)
        active[mask] = True
    if not torch.any(active):
        return features.new_zeros(()), {"active_ratio": 0.0, "s_pos_mean": float("nan"), "s_neg_mean": float("nan"), "gap_mean": float("nan")}
    loss_values = F.relu(float(margin) + neg_scores[active] - pos_scores[active])
    gap = pos_scores[active] - neg_scores[active]
    stats = {
        "active_ratio": float(active.float().mean().detach().cpu()),
        "s_pos_mean": float(pos_scores[active].mean().detach().cpu()),
        "s_neg_mean": float(neg_scores[active].mean().detach().cpu()),
        "gap_mean": float(gap.mean().detach().cpu()),
    }
    return loss_values.mean(), stats


def _classifier_weight_by_class(model: nn.Module) -> torch.Tensor:
    head = getattr(model, "head", None)
    if head is None:
        raise ValueError("Angular-margin baselines require a classifier head.")
    if hasattr(head, "fc"):
        return head.fc.weight
    if hasattr(head, "weight"):
        weight = head.weight
        if weight.ndim != 2:
            raise ValueError(f"Unsupported classifier weight shape={tuple(weight.shape)}")
        # CosineSimilarityHead stores [embedding_dim, num_classes].
        return weight.T
    raise ValueError(f"Unsupported classifier head for angular-margin loss: {type(head).__name__}")


def angular_margin_ce(
    model: nn.Module,
    features: torch.Tensor,
    labels: torch.Tensor,
    mode: str,
    margin: float,
    scale: float,
) -> torch.Tensor:
    if mode not in {"arcface", "cosface"}:
        raise ValueError(f"Unknown angular-margin mode={mode}")
    z = F.normalize(features, dim=1)
    w = F.normalize(_classifier_weight_by_class(model), dim=1)
    cosine = (z @ w.T).clamp(-1.0 + 1e-7, 1.0 - 1e-7)
    logits = cosine.clone()
    row = torch.arange(labels.numel(), device=labels.device)
    if mode == "arcface":
        theta = torch.acos(cosine[row, labels])
        logits[row, labels] = torch.cos(theta + float(margin))
    else:
        logits[row, labels] = cosine[row, labels] - float(margin)
    return F.cross_entropy(logits * float(scale), labels)


def batch_hard_triplet_loss(features: torch.Tensor, labels: torch.Tensor, margin: float = 0.2) -> tuple[torch.Tensor, dict[str, float]]:
    if features.ndim != 3:
        raise ValueError(f"Expected [B,V,D], got {tuple(features.shape)}")
    z = F.normalize(features, dim=2).reshape(features.shape[0] * features.shape[1], -1)
    y = labels.view(-1, 1).repeat(1, features.shape[1]).reshape(-1)
    sim = z @ z.T
    dist = 1.0 - sim
    self_mask = torch.eye(dist.shape[0], dtype=torch.bool, device=dist.device)
    pos_mask = y.view(-1, 1).eq(y.view(1, -1)) & ~self_mask
    neg_mask = ~y.view(-1, 1).eq(y.view(1, -1))
    valid = pos_mask.any(dim=1) & neg_mask.any(dim=1)
    if not torch.any(valid):
        return features.new_zeros(()), {"active_ratio": 0.0, "hard_pos": float("nan"), "hard_neg": float("nan")}
    hard_pos = dist.masked_fill(~pos_mask, -1.0).max(dim=1).values
    hard_neg = dist.masked_fill(~neg_mask, 1e4).min(dim=1).values
    loss = F.relu(hard_pos[valid] - hard_neg[valid] + float(margin)).mean()
    return loss, {
        "active_ratio": float(valid.float().mean().detach().cpu()),
        "hard_pos": float(hard_pos[valid].mean().detach().cpu()),
        "hard_neg": float(hard_neg[valid].mean().detach().cpu()),
    }


def center_radius_open_set_loss(
    features: torch.Tensor,
    labels: torch.Tensor,
    radius_margin: float = 0.2,
    separation_margin: float = 0.2,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Batch hypersphere loss for open-set embedding baselines.

    Embeddings are normalized, same-class samples are compacted around their
    batch center, and class centers are penalized when their cosine similarity
    exceeds the configured separation margin.
    """
    if features.ndim != 3:
        raise ValueError(f"Expected [B,V,D], got {tuple(features.shape)}")
    z = F.normalize(features, dim=2).reshape(features.shape[0] * features.shape[1], -1)
    y = labels.view(-1, 1).repeat(1, features.shape[1]).reshape(-1)
    classes = torch.unique(y)
    if classes.numel() < 2:
        return features.new_zeros(()), {
            "radius_mean": float("nan"),
            "compact": float("nan"),
            "sep_active_ratio": 0.0,
            "center_cos_mean": float("nan"),
        }

    centers = []
    center_labels = []
    radius_values = []
    compact_losses = []
    for cls in classes:
        mask = y == cls
        if not torch.any(mask):
            continue
        center = F.normalize(z[mask].mean(dim=0, keepdim=True), dim=1).squeeze(0)
        centers.append(center)
        center_labels.append(cls)
        dist = 1.0 - (z[mask] * center.view(1, -1)).sum(dim=1)
        radius_values.append(dist)
        compact_losses.append(dist.mean() + F.relu(dist - float(radius_margin)).mean())

    if len(centers) < 2:
        return features.new_zeros(()), {
            "radius_mean": float("nan"),
            "compact": float("nan"),
            "sep_active_ratio": 0.0,
            "center_cos_mean": float("nan"),
        }

    center_mat = torch.stack(centers, dim=0)
    center_cos = center_mat @ center_mat.T
    offdiag = ~torch.eye(center_cos.shape[0], dtype=torch.bool, device=center_cos.device)
    offdiag_cos = center_cos[offdiag]
    sep_values = F.relu(offdiag_cos - float(separation_margin))
    loss_compact = torch.stack(compact_losses).mean()
    loss_sep = sep_values.mean()
    loss = loss_compact + loss_sep
    radii = torch.cat(radius_values, dim=0)
    return loss, {
        "radius_mean": float(radii.mean().detach().cpu()),
        "compact": float(loss_compact.detach().cpu()),
        "sep_active_ratio": float((sep_values > 0).float().mean().detach().cpu()),
        "center_cos_mean": float(offdiag_cos.mean().detach().cpu()),
    }


def run_train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    method: str,
    pair_weight: float,
    supcon_weight: float,
    supcon_temperature: float,
    proto_margin_weight: float,
    proto_margin: float,
    triplet_weight: float,
    triplet_margin: float,
    center_radius_weight: float,
    center_radius_margin: float,
    center_separation_margin: float,
    angular_margin: float,
    angular_scale: float,
    grad_clip: float,
    ema: ModelEMA | None,
    pv_sipl_cfg: dict[str, Any] | None = None,
) -> dict[str, float]:
    model.train()
    ce = nn.CrossEntropyLoss()
    pv_cfg = dict(pv_sipl_cfg or {})
    pv_enabled = bool(pv_cfg.get("enabled", False))
    rf_aug = RFAugment(pv_cfg.get("augmentation", {})) if pv_enabled else None
    view_vocab = {str(v): idx for idx, v in enumerate(pv_cfg.get("view_vocab", []))}
    meters = {
        "loss": [],
        "ce": [],
        "ce_aug": [],
        "pair": [],
        "supcon": [],
        "proto_margin": [],
        "triplet": [],
        "center_radius": [],
        "center_radius_mean": [],
        "center_radius_compact": [],
        "center_sep_active_ratio": [],
        "center_cos_mean": [],
        "angular": [],
        "consistency": [],
        "aug_cosine": [],
        "proto_margin_active_ratio": [],
        "proto_margin_s_pos": [],
        "proto_margin_s_neg": [],
        "proto_margin_gap": [],
        "triplet_active_ratio": [],
        "triplet_hard_pos": [],
        "triplet_hard_neg": [],
        "acc": [],
    }
    for x_a, x_b, y, view_a, view_b in loader:
        x_a = x_a.to(device, non_blocking=True)
        x_b = x_b.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        z_a, logits_a = model(x_a)
        z_b, logits_b = model(x_b)
        loss_ce = 0.5 * (ce(logits_a, y) + ce(logits_b, y))
        loss_ce_aug = torch.zeros((), device=device)
        loss_consistency = torch.zeros((), device=device)
        aug_cosine = torch.zeros((), device=device)
        z_views = [z_a, z_b]
        label_views = [y, y]
        if pv_enabled:
            assert rf_aug is not None
            x_a_aug = rf_aug(x_a)
            x_b_aug = rf_aug(x_b)
            z_a_aug, logits_a_aug = model(x_a_aug)
            z_b_aug, logits_b_aug = model(x_b_aug)
            loss_ce_aug = 0.5 * (ce(logits_a_aug, y) + ce(logits_b_aug, y))
            zn_a = F.normalize(z_a, dim=1)
            zn_b = F.normalize(z_b, dim=1)
            zn_a_aug = F.normalize(z_a_aug, dim=1)
            zn_b_aug = F.normalize(z_b_aug, dim=1)
            loss_consistency = 0.5 * (
                (1.0 - F.cosine_similarity(zn_a, zn_a_aug, dim=1)).mean()
                + (1.0 - F.cosine_similarity(zn_b, zn_b_aug, dim=1)).mean()
            )
            aug_cosine = 0.5 * (
                F.cosine_similarity(zn_a, zn_a_aug, dim=1).mean()
                + F.cosine_similarity(zn_b, zn_b_aug, dim=1).mean()
            )
            z_views.extend([z_a_aug, z_b_aug])
            label_views.extend([y, y])
        if method in {"arcface", "cosface"}:
            loss_angular = 0.5 * (
                angular_margin_ce(model, z_a, y, method, angular_margin, angular_scale)
                + angular_margin_ce(model, z_b, y, method, angular_margin, angular_scale)
            )
            base_loss = loss_angular
        else:
            loss_angular = torch.zeros((), device=device)
            base_loss = loss_ce
        if pv_enabled:
            base_loss = base_loss + float(pv_cfg.get("ce_aug_weight", 0.5)) * loss_ce_aug
        if method in {"residential_target", "target_target", "random_view"}:
            loss_pair = (1.0 - F.cosine_similarity(F.normalize(z_a, dim=1), F.normalize(z_b, dim=1), dim=1)).mean()
        else:
            loss_pair = torch.zeros((), device=device)
        if pv_enabled:
            if bool(pv_cfg.get("include_aug_in_supcon", True)):
                all_features = torch.cat(z_views, dim=0)
                all_labels = torch.cat(label_views, dim=0)
                view_a_ids = torch.tensor([view_vocab.get(str(v), -1) for v in view_a], dtype=torch.long, device=device)
                view_b_ids = torch.tensor([view_vocab.get(str(v), -1) for v in view_b], dtype=torch.long, device=device)
                all_views = torch.cat([view_a_ids, view_b_ids, view_a_ids, view_b_ids], dim=0)
                all_aug = torch.cat(
                    [
                        torch.zeros_like(y, dtype=torch.long),
                        torch.zeros_like(y, dtype=torch.long),
                        torch.ones_like(y, dtype=torch.long),
                        torch.ones_like(y, dtype=torch.long),
                    ],
                    dim=0,
                )
                loss_supcon = pair_view_weighted_supcon(
                    all_features,
                    all_labels,
                    all_views,
                    all_aug,
                    temperature=float(pv_cfg.get("temperature", supcon_temperature)),
                    w_same_view=float(pv_cfg.get("w_same_view", 1.0)),
                    w_cross_view=float(pv_cfg.get("w_cross_view", 1.5)),
                    w_aug=float(pv_cfg.get("w_aug", 1.5)),
                    w_cross_view_aug=float(pv_cfg.get("w_cross_view_aug", 2.0)),
                )
            else:
                loss_supcon = supervised_contrastive(torch.stack([z_a, z_b], dim=1), y, supcon_temperature)
        elif method in {"supcon_device", "aopl_full"} or float(supcon_weight) > 0:
            loss_supcon = supervised_contrastive(torch.stack([z_a, z_b], dim=1), y, supcon_temperature)
        else:
            loss_supcon = torch.zeros((), device=device)
        if method == "aopl_full" or float(proto_margin_weight) > 0:
            if pv_enabled and bool(pv_cfg.get("apply_margin_to_aug", True)):
                loss_proto_margin, proto_stats = prototype_margin_loss(torch.stack(z_views, dim=1), y, proto_margin)
            else:
                loss_proto_margin, proto_stats = prototype_margin_loss(torch.stack([z_a, z_b], dim=1), y, proto_margin)
        else:
            loss_proto_margin = torch.zeros((), device=device)
            proto_stats = {"active_ratio": 0.0, "s_pos_mean": float("nan"), "s_neg_mean": float("nan"), "gap_mean": float("nan")}
        if method == "triplet_device" or float(triplet_weight) > 0:
            loss_triplet, triplet_stats = batch_hard_triplet_loss(torch.stack([z_a, z_b], dim=1), y, triplet_margin)
        else:
            loss_triplet = torch.zeros((), device=device)
            triplet_stats = {"active_ratio": 0.0, "hard_pos": float("nan"), "hard_neg": float("nan")}
        if method == "center_radius" or float(center_radius_weight) > 0:
            loss_center_radius, center_stats = center_radius_open_set_loss(
                torch.stack([z_a, z_b], dim=1),
                y,
                radius_margin=center_radius_margin,
                separation_margin=center_separation_margin,
            )
        else:
            loss_center_radius = torch.zeros((), device=device)
            center_stats = {
                "radius_mean": float("nan"),
                "compact": float("nan"),
                "sep_active_ratio": 0.0,
                "center_cos_mean": float("nan"),
            }
        loss = (
            base_loss
            + float(pair_weight) * loss_pair
            + float(supcon_weight) * loss_supcon
            + float(proto_margin_weight) * loss_proto_margin
            + float(triplet_weight) * loss_triplet
            + float(center_radius_weight) * loss_center_radius
            + float(pv_cfg.get("consistency_weight", 0.0)) * loss_consistency
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip))
        optimizer.step()
        if ema is not None:
            ema.update(model)
        pred = logits_a.argmax(dim=1)
        meters["loss"].append(float(loss.detach().cpu()))
        meters["ce"].append(float(loss_ce.detach().cpu()))
        meters["ce_aug"].append(float(loss_ce_aug.detach().cpu()))
        meters["pair"].append(float(loss_pair.detach().cpu()))
        meters["supcon"].append(float(loss_supcon.detach().cpu()))
        meters["proto_margin"].append(float(loss_proto_margin.detach().cpu()))
        meters["triplet"].append(float(loss_triplet.detach().cpu()))
        meters["center_radius"].append(float(loss_center_radius.detach().cpu()))
        meters["center_radius_mean"].append(float(center_stats["radius_mean"]))
        meters["center_radius_compact"].append(float(center_stats["compact"]))
        meters["center_sep_active_ratio"].append(float(center_stats["sep_active_ratio"]))
        meters["center_cos_mean"].append(float(center_stats["center_cos_mean"]))
        meters["angular"].append(float(loss_angular.detach().cpu()))
        meters["consistency"].append(float(loss_consistency.detach().cpu()))
        meters["aug_cosine"].append(float(aug_cosine.detach().cpu()))
        meters["proto_margin_active_ratio"].append(float(proto_stats["active_ratio"]))
        meters["proto_margin_s_pos"].append(float(proto_stats["s_pos_mean"]))
        meters["proto_margin_s_neg"].append(float(proto_stats["s_neg_mean"]))
        meters["proto_margin_gap"].append(float(proto_stats["gap_mean"]))
        meters["triplet_active_ratio"].append(float(triplet_stats["active_ratio"]))
        meters["triplet_hard_pos"].append(float(triplet_stats["hard_pos"]))
        meters["triplet_hard_neg"].append(float(triplet_stats["hard_neg"]))
        meters["acc"].append(float((pred == y).float().mean().detach().cpu()))
    return {k: float(np.mean(v)) for k, v in meters.items()}


@torch.no_grad()
def eval_classifier(model: nn.Module, loader: DataLoader, device: torch.device) -> dict[str, float]:
    model.eval()
    correct = 0
    total = 0
    losses = []
    ce = nn.CrossEntropyLoss()
    for x, y, _ in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        _, logits = model(x)
        losses.append(float(ce(logits, y).detach().cpu()))
        correct += int((logits.argmax(dim=1) == y).sum().detach().cpu())
        total += int(y.numel())
    return {"val_loss": float(np.mean(losses)), "val_acc": float(correct / max(total, 1))}


@torch.no_grad()
def eval_embedding_health(model: nn.Module, loader: DataLoader, device: torch.device) -> dict[str, float]:
    model.eval()
    z_parts, y_parts = [], []
    for x, y, _ in loader:
        x = x.to(device, non_blocking=True)
        z_raw = model.encode(x, normalize=False)
        z_parts.append(z_raw.cpu().numpy())
        y_parts.append(y.numpy())
    if not z_parts:
        return {
            "val_embedding_norm_mean": float("nan"),
            "val_embedding_norm_std": float("nan"),
            "val_normed_embedding_norm_mean": float("nan"),
            "val_normed_embedding_norm_std": float("nan"),
            "val_proto_accuracy": float("nan"),
            "val_proto_margin": float("nan"),
        }
    z_raw = np.concatenate(z_parts, axis=0)
    y = np.concatenate(y_parts, axis=0)
    z_norm = z_raw / (np.linalg.norm(z_raw, axis=1, keepdims=True) + 1e-8)
    raw_norm = np.linalg.norm(z_raw, axis=1)
    normed_norm = np.linalg.norm(z_norm, axis=1)

    enroll_idx, query_idx = [], []
    for cls in sorted(np.unique(y).tolist()):
        idx = np.flatnonzero(y == cls)
        if len(idx) < 2:
            continue
        n_enroll = len(idx) // 2
        enroll_idx.append(idx[:n_enroll])
        query_idx.append(idx[n_enroll:])

    proto_acc = float("nan")
    proto_margin = float("nan")
    true_proto_score = float("nan")
    nearest_negative_score = float("nan")
    true_negative_gap = float("nan")
    if enroll_idx and query_idx:
        enroll = np.concatenate(enroll_idx)
        query = np.concatenate(query_idx)
        classes = np.array(sorted(np.unique(y[enroll]).tolist()), dtype=np.int64)
        protos = []
        for cls in classes:
            p = z_norm[enroll][y[enroll] == cls].mean(axis=0)
            p = p / (np.linalg.norm(p) + 1e-8)
            protos.append(p)
        proto_mat = np.stack(protos, axis=0)
        scores = z_norm[query] @ proto_mat.T
        pred = classes[scores.argmax(axis=1)]
        proto_acc = float(np.mean(pred == y[query]))
        class_to_col = {int(cls): idx for idx, cls in enumerate(classes.tolist())}
        true_cols = np.array([class_to_col[int(cls)] for cls in y[query]], dtype=np.int64)
        true_scores = scores[np.arange(len(query)), true_cols]
        neg_scores = scores.copy()
        neg_scores[np.arange(len(query)), true_cols] = -1e4
        nearest_neg = neg_scores.max(axis=1)
        true_proto_score = float(np.mean(true_scores))
        nearest_negative_score = float(np.mean(nearest_neg))
        true_negative_gap = float(np.mean(true_scores - nearest_neg))
        if scores.shape[1] >= 2:
            top2 = np.partition(scores, -2, axis=1)[:, -2:]
            proto_margin = float(np.mean(top2[:, 1] - top2[:, 0]))

    return {
        "val_embedding_norm_mean": float(raw_norm.mean()),
        "val_embedding_norm_std": float(raw_norm.std()),
        "val_normed_embedding_norm_mean": float(normed_norm.mean()),
        "val_normed_embedding_norm_std": float(normed_norm.std()),
        "val_proto_accuracy": proto_acc,
        "val_proto_margin": proto_margin,
        "val_true_proto_score": true_proto_score,
        "val_nearest_negative_score": nearest_negative_score,
        "val_true_negative_gap": true_negative_gap,
    }


def make_val_dataset(store: LoRaMultiViewStore, known_devices: list[int], label_map: dict[int, int], views: list[str], plan) -> EvalPacketDataset:
    rows = []
    for view in views:
        rows.extend(make_eval_rows(store, view, known_devices, plan.val_offset, plan.val_count))
    return EvalPacketDataset(store, rows, label_map)


def sample_diagnostics(dataset: PairTrainingDataset, n: int = 1000) -> dict[str, Any]:
    view_pairs: dict[str, int] = {}
    devices: dict[str, int] = {}
    total = min(int(n), len(dataset))
    for idx in range(total):
        _, _, _, va, vb = dataset[idx]
        key = f"{va}->{vb}"
        view_pairs[key] = view_pairs.get(key, 0) + 1
        device = dataset.known_devices[idx % len(dataset.known_devices)]
        devices[str(device)] = devices.get(str(device), 0) + 1
    return {"sampled_items": total, "positive_pair_count": total, "view_pair_histogram": view_pairs, "device_sampling_histogram": devices}


def merge_method(defaults: dict[str, Any], method: dict[str, Any]) -> dict[str, Any]:
    out = deep_update(defaults, method)
    out["name"] = method["name"]
    out["method_type"] = method.get("method_type", method["name"])
    return out


def save_checkpoint(
    path: Path,
    model: nn.Module,
    method_cfg: dict[str, Any],
    method_name: str,
    label_map: dict[int, int],
    split_id: str,
    heldout_view: str,
    seed: int,
    epoch: int,
    selection_metric: str,
    selection_value: float,
    val_acc: float,
    val_proto_acc: float,
    checkpoint_kind: str,
) -> None:
    torch.save(
        {
            "model_state": model.state_dict(),
            "method_cfg": method_cfg,
            "method": method_name,
            "method_type": str(method_cfg.get("method_type", "ce")),
            "num_classes": len(label_map),
            "label_map": label_map,
            "split_id": split_id,
            "heldout_view": heldout_view,
            "seed": int(seed),
            "best_epoch": int(epoch),
            "best_selection_metric": selection_metric,
            "best_selection_value": float(selection_value),
            "best_val_acc": float(val_acc),
            "best_val_proto_accuracy": float(val_proto_acc),
            "checkpoint_kind": checkpoint_kind,
        },
        path,
    )


def train_one(config_path: Path, method_name: str, split_id: str, heldout_view: str, seed: int, eval_after: bool = True) -> dict[str, Any]:
    config = load_yaml(config_path)
    defaults = config.get("defaults", {})
    methods = {m["name"]: merge_method(defaults, m) for m in config["methods"]}
    if method_name not in methods:
        raise ValueError(f"Unknown method {method_name}; available={sorted(methods)}")
    method_cfg = methods[method_name]
    data_cfg = config["data"]
    train_cfg = method_cfg["train"]
    runtime_cfg = config.get("runtime", {})
    exp_name = str(config["experiment"]["name"])
    output_root = resolve_path(config["paths"]["output_dir"], config_path.parent)
    run_dir = output_root / exp_name / method_name / f"split_{split_id}" / f"heldout_{heldout_view}" / f"seed_{int(seed):03d}"
    run_dir.mkdir(parents=True, exist_ok=True)

    set_global_seed(seed, deterministic=bool(runtime_cfg.get("deterministic", False)))
    device = torch.device("cuda" if torch.cuda.is_available() and not runtime_cfg.get("cpu", False) else "cpu")
    source_root = resolve_path(config["paths"]["source_root"], config_path.parent)
    views = get_views(data_cfg)
    all_view_names = list(views.keys())
    if heldout_view not in all_view_names or heldout_view == "residential":
        raise ValueError(f"heldout_view must be one of A-F style target views, got {heldout_view}")
    split = get_device_splits(data_cfg)[split_id]
    known_devices = [int(x) for x in split["known"]]
    label_map = make_label_map(known_devices)
    plan = packet_plan_from_cfg(data_cfg)
    train_views = [str(v) for v in data_cfg.get("train_views", train_views_for_heldout(all_view_names, heldout_view))]
    if bool(method_cfg.get("pv_sipl", {}).get("enabled", False)):
        method_cfg.setdefault("pv_sipl", {})
        method_cfg["pv_sipl"]["view_vocab"] = list(train_views)
    store = LoRaMultiViewStore(source_root, views, normalize=str(data_cfg.get("normalize", "instance_zscore")))

    train_ds = PairTrainingDataset(
        store,
        known_devices,
        label_map,
        train_views,
        method=str(method_cfg.get("method_type", "ce")),
        packet_plan=plan,
        samples_per_epoch=int(train_cfg.get("samples_per_epoch", 4096)),
        seed=int(seed),
    )
    workers = int(runtime_cfg.get("num_workers", 0))
    batch_size = int(train_cfg.get("batch_size", 96))
    balanced_batches = bool(train_cfg.get("balanced_batches", True))
    train_loader = _loader(train_ds, batch_size, not balanced_batches, workers, seed, drop_last=bool(train_cfg.get("drop_last", False)))
    val_loader = _loader(make_val_dataset(store, known_devices, label_map, train_views, plan), batch_size, False, workers, seed)

    model = build_lora_legacy_model(method_cfg, num_classes=len(label_map)).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg.get("lr", 3e-4)),
        weight_decay=float(train_cfg.get("weight_decay", 1e-4)),
    )
    epochs = int(train_cfg.get("epochs", 60))
    warmup = int(train_cfg.get("warmup_epochs", 0))
    if warmup > 0 and epochs > warmup:
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[
                torch.optim.lr_scheduler.LinearLR(
                    optimizer,
                    start_factor=float(train_cfg.get("warmup_start_factor", 0.01)),
                    total_iters=warmup,
                ),
                torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer,
                    T_max=max(1, epochs - warmup),
                    eta_min=float(train_cfg.get("min_lr", 1e-6)),
                ),
            ],
            milestones=[warmup],
        )
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=float(train_cfg.get("min_lr", 1e-6)))
    ema = ModelEMA(model, decay=float(train_cfg.get("ema_decay", 0.999))) if bool(train_cfg.get("ema", True)) else None

    diag = sample_diagnostics(train_ds, int(train_cfg.get("diagnostic_samples", 1000)))
    write_json(run_dir / "sampling_diagnostics.json", {**diag, "train_views": train_views, "heldout_view": heldout_view})
    write_yaml(
        run_dir / "resolved_config.yaml",
        {
            "config": str(config_path),
            "method_cfg": method_cfg,
            "split_id": split_id,
            "heldout_view": heldout_view,
            "seed": int(seed),
            "known_devices": known_devices,
            "unknown_devices": [int(x) for x in split["unknown"]],
            "train_views": train_views,
            "label_map": label_map,
            "device": str(device),
            "balanced_batches": balanced_batches,
        },
    )

    history = []
    best_score = -1.0
    best_epoch = 0
    best_val_acc = float("nan")
    best_val_proto_acc = float("nan")
    selection_metric = str(train_cfg.get("selection_metric", "val_proto_accuracy"))
    started = time.time()
    patience = _parse_patience(train_cfg.get("patience", epochs), epochs)
    checkpoint_epochs = sorted({int(x) for x in train_cfg.get("checkpoint_epochs", []) if int(x) > 0})
    stale = 0
    for epoch in range(1, epochs + 1):
        mix_p = _set_mix_schedule(model, method_cfg, epoch)
        train_metrics = run_train_epoch(
            model,
            train_loader,
            optimizer,
            device,
            method=str(method_cfg.get("method_type", "ce")),
            pair_weight=float(method_cfg.get("loss", {}).get("w_pair", 0.0)),
            supcon_weight=float(method_cfg.get("loss", {}).get("w_supcon", 0.0)),
            supcon_temperature=float(method_cfg.get("loss", {}).get("supcon_temperature", 0.1)),
            proto_margin_weight=float(method_cfg.get("loss", {}).get("w_proto_margin", 0.0)),
            proto_margin=float(method_cfg.get("loss", {}).get("proto_margin_m", 0.1)),
            triplet_weight=float(method_cfg.get("loss", {}).get("w_triplet", 1.0 if str(method_cfg.get("method_type", "")) == "triplet_device" else 0.0)),
            triplet_margin=float(method_cfg.get("loss", {}).get("triplet_margin", 0.2)),
            center_radius_weight=float(method_cfg.get("loss", {}).get("w_center_radius", 1.0 if str(method_cfg.get("method_type", "")) == "center_radius" else 0.0)),
            center_radius_margin=float(method_cfg.get("loss", {}).get("center_radius_margin", 0.2)),
            center_separation_margin=float(method_cfg.get("loss", {}).get("center_separation_margin", 0.2)),
            angular_margin=float(method_cfg.get("loss", {}).get("angular_margin", 0.35)),
            angular_scale=float(method_cfg.get("loss", {}).get("angular_scale", 30.0)),
            grad_clip=float(train_cfg.get("grad_clip", 5.0)),
            ema=ema,
            pv_sipl_cfg=method_cfg.get("pv_sipl", {}),
        )
        eval_model = ema.ema_model if ema is not None else model
        val_metrics = eval_classifier(eval_model, val_loader, device)
        val_health = eval_embedding_health(eval_model, val_loader, device)
        scheduler.step()
        row = {
            "epoch": epoch,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "mix_p": float(mix_p),
            **{f"train_{k}": v for k, v in train_metrics.items()},
            **val_metrics,
            **val_health,
        }
        history.append(row)
        pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
        print(
            f"[lora-mv] {method_name} split={split_id} heldout={heldout_view} seed={seed} "
            f"epoch={epoch}/{epochs} train_acc={train_metrics['acc']:.4f} "
            f"val_acc={val_metrics['val_acc']:.4f} val_proto={val_health['val_proto_accuracy']:.4f}",
            flush=True,
        )
        if selection_metric in {"classifier_accuracy", "val_acc", "val_accuracy"}:
            select_value = float(val_metrics["val_acc"])
        elif selection_metric in {"val_proto_accuracy", "proto_accuracy"}:
            select_value = float(val_health["val_proto_accuracy"])
        else:
            raise ValueError(f"Unknown selection_metric={selection_metric}")
        if select_value > best_score:
            best_score = select_value
            best_epoch = epoch
            best_val_acc = float(val_metrics["val_acc"])
            best_val_proto_acc = float(val_health["val_proto_accuracy"])
            stale = 0
            save_checkpoint(
                run_dir / "best_model.pt",
                eval_model,
                method_cfg,
                method_name,
                label_map,
                split_id,
                heldout_view,
                seed,
                best_epoch,
                selection_metric,
                best_score,
                best_val_acc,
                best_val_proto_acc,
                "best",
            )
        else:
            stale += 1
        if epoch in checkpoint_epochs:
            save_checkpoint(
                run_dir / f"checkpoint_epoch_{epoch:03d}.pt",
                eval_model,
                method_cfg,
                method_name,
                label_map,
                split_id,
                heldout_view,
                seed,
                epoch,
                selection_metric,
                select_value,
                float(val_metrics["val_acc"]),
                float(val_health["val_proto_accuracy"]),
                f"epoch_{epoch:03d}",
            )
        if patience is not None and stale >= patience:
            print(f"[lora-mv] early stopping at epoch={epoch}", flush=True)
            break

    final_model = ema.ema_model if ema is not None else model
    last_row = history[-1] if history else {}
    final_val_acc = float(last_row.get("val_acc", float("nan")))
    final_val_proto_acc = float(last_row.get("val_proto_accuracy", float("nan")))
    final_select_value = final_val_proto_acc if selection_metric in {"val_proto_accuracy", "proto_accuracy"} else final_val_acc
    final_epoch = int(last_row.get("epoch", best_epoch))
    save_checkpoint(
        run_dir / "final_model.pt",
        final_model,
        method_cfg,
        method_name,
        label_map,
        split_id,
        heldout_view,
        seed,
        final_epoch,
        selection_metric,
        final_select_value,
        final_val_acc,
        final_val_proto_acc,
        "final",
    )

    summary = {
        "method": method_name,
        "split_id": split_id,
        "heldout_view": heldout_view,
        "seed": int(seed),
        "run_dir": str(run_dir),
        "best_epoch": int(best_epoch),
        "best_selection_metric": selection_metric,
        "best_selection_value": float(best_score),
        "best_val_acc": float(best_val_acc),
        "best_val_proto_accuracy": float(best_val_proto_acc),
        "final_epoch": int(final_epoch),
        "final_val_acc": float(final_val_acc),
        "final_val_proto_accuracy": float(final_val_proto_acc),
        "elapsed_sec": float(time.time() - started),
    }
    write_json(run_dir / "summary.json", summary)
    store.close()
    if eval_after:
        evaluate_checkpoint(config_path, run_dir / "best_model.pt", run_dir / "eval", batch_size=int(config.get("eval", {}).get("batch_size", 128)), workers=workers, cpu=bool(runtime_cfg.get("cpu", False)))
        evaluate_checkpoint(config_path, run_dir / "final_model.pt", run_dir / "eval_final", batch_size=int(config.get("eval", {}).get("batch_size", 128)), workers=workers, cpu=bool(runtime_cfg.get("cpu", False)))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train public LoRa device-level multi-view LOVO runs.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--split-id", required=True)
    parser.add_argument("--heldout-view", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--no-eval", action="store_true")
    args = parser.parse_args()
    train_one(Path(args.config).resolve(), args.method, args.split_id, args.heldout_view, int(args.seed), eval_after=not args.no_eval)


if __name__ == "__main__":
    main()
