from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    roc_auc_score,
    roc_curve,
)


def _fpr_at_tpr(labels: np.ndarray, scores: np.ndarray, target_tpr: float = 0.95) -> float:
    fpr, tpr, _ = roc_curve(labels, scores)
    eligible = np.flatnonzero(tpr >= float(target_tpr))
    return float(np.min(fpr[eligible])) if len(eligible) else 1.0


def _eer(labels: np.ndarray, scores: np.ndarray) -> float:
    fpr, tpr, _ = roc_curve(labels, scores)
    fnr = 1.0 - tpr
    index = int(np.argmin(np.abs(fpr - fnr)))
    return float(0.5 * (fpr[index] + fnr[index]))


def _tar_at_far(known_scores: np.ndarray, unknown_scores: np.ndarray, far: float) -> float:
    if far <= 0:
        threshold = float(np.max(unknown_scores)) + np.finfo(np.float64).eps
    else:
        ordered = np.sort(np.asarray(unknown_scores, dtype=np.float64))
        index = int(np.ceil((1.0 - float(far)) * float(len(ordered) - 1)))
        threshold = float(ordered[min(max(index, 0), len(ordered) - 1)])
    return float(np.mean(known_scores >= threshold))


def _oscr(
    known_scores: np.ndarray,
    unknown_scores: np.ndarray,
    known_correct: np.ndarray,
) -> float:
    scores = np.concatenate([known_scores, unknown_scores])
    is_unknown = np.concatenate(
        [np.zeros(len(known_scores), dtype=bool), np.ones(len(unknown_scores), dtype=bool)]
    )
    is_correct_known = np.concatenate([known_correct, np.zeros(len(unknown_scores), dtype=bool)])
    order = np.argsort(-scores, kind="stable")
    false_accept = np.concatenate(
        [[0.0], np.cumsum(is_unknown[order], dtype=np.float64) / float(len(unknown_scores))]
    )
    correct_accept = np.concatenate(
        [[0.0], np.cumsum(is_correct_known[order], dtype=np.float64) / float(len(known_scores))]
    )
    return float(np.trapz(correct_accept, false_accept))


def open_set_metrics(
    known_scores: np.ndarray,
    unknown_scores: np.ndarray,
    known_labels: np.ndarray,
    known_predictions: np.ndarray,
    validation_threshold: float,
) -> dict[str, float]:
    known_scores = np.asarray(known_scores, dtype=np.float64)
    unknown_scores = np.asarray(unknown_scores, dtype=np.float64)
    known_labels = np.asarray(known_labels, dtype=np.int64)
    known_predictions = np.asarray(known_predictions, dtype=np.int64)
    if len(known_scores) == 0 or len(unknown_scores) == 0:
        raise ValueError("Open-set metrics require both known and unknown samples")
    binary = np.concatenate([np.ones(len(known_scores)), np.zeros(len(unknown_scores))])
    scores = np.concatenate([known_scores, unknown_scores])
    correct = known_predictions == known_labels
    return {
        "known_count": int(len(known_scores)),
        "unknown_count": int(len(unknown_scores)),
        "closed_acc": float(np.mean(correct)),
        "closed_macro_acc": float(balanced_accuracy_score(known_labels, known_predictions)),
        "auroc": float(roc_auc_score(binary, scores)),
        "aupr_known": float(average_precision_score(binary, scores)),
        "fpr95": _fpr_at_tpr(binary, scores, 0.95),
        "eer": _eer(binary, scores),
        "tar_at_far_1pct": _tar_at_far(known_scores, unknown_scores, 0.01),
        "tar_at_far_5pct": _tar_at_far(known_scores, unknown_scores, 0.05),
        "tar_at_far_10pct": _tar_at_far(known_scores, unknown_scores, 0.10),
        "val_threshold": float(validation_threshold),
        "val_calibrated_tar": float(np.mean(known_scores >= validation_threshold)),
        "val_calibrated_frr": float(np.mean(known_scores < validation_threshold)),
        "val_calibrated_far": float(np.mean(unknown_scores >= validation_threshold)),
        "oscr": _oscr(known_scores, unknown_scores, correct),
    }


def device_macro_metrics(
    known_scores: np.ndarray,
    unknown_scores: np.ndarray,
    unknown_devices: np.ndarray,
    known_labels: np.ndarray,
    known_predictions: np.ndarray,
    validation_threshold: float,
) -> dict[str, float]:
    per_device: list[dict[str, float]] = []
    for device in sorted(set(str(value) for value in unknown_devices)):
        mask = np.asarray([str(value) == device for value in unknown_devices], dtype=bool)
        per_device.append(
            open_set_metrics(
                known_scores,
                unknown_scores[mask],
                known_labels,
                known_predictions,
                validation_threshold,
            )
        )
    result: dict[str, float] = {"unknown_device_count": int(len(per_device))}
    for key in per_device[0]:
        if key in {"known_count", "unknown_count", "val_threshold"}:
            continue
        result[key] = float(np.mean([row[key] for row in per_device]))
    return result
