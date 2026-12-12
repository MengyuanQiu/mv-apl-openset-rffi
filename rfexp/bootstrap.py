from __future__ import annotations

from typing import Dict, Iterable, Mapping, Tuple

import numpy as np


BOOTSTRAP_METRICS = ("closed_macro_acc", "auroc", "fpr95", "eer", "oscr")
HIGHER_IS_BETTER = {
    "closed_macro_acc": True,
    "auroc": True,
    "fpr95": False,
    "eer": False,
    "oscr": True,
}


def stratified_bootstrap_weights(
    strata: np.ndarray, replicates: int, rng: np.random.RandomState
) -> np.ndarray:
    """Return multinomial group-bootstrap counts, preserving every stratum size."""
    strata = np.asarray(strata)
    weights = np.zeros((int(replicates), len(strata)), dtype=np.uint16)
    for value in sorted(set(str(value) for value in strata)):
        indices = np.flatnonzero(np.asarray([str(item) == value for item in strata]))
        if len(indices) == 1:
            weights[:, indices[0]] = 1
            continue
        probabilities = np.full(len(indices), 1.0 / float(len(indices)), dtype=np.float64)
        counts = rng.multinomial(len(indices), probabilities, size=int(replicates))
        if counts.max(initial=0) > np.iinfo(np.uint16).max:
            raise OverflowError("Bootstrap multiplicity exceeds uint16")
        weights[:, indices] = counts.astype(np.uint16)
    return weights


def _tie_groups(sorted_scores: np.ndarray) -> np.ndarray:
    if len(sorted_scores) == 0:
        return np.asarray([], dtype=np.int64)
    return np.concatenate(
        [
            np.asarray([0], dtype=np.int64),
            np.flatnonzero(sorted_scores[1:] != sorted_scores[:-1]).astype(np.int64) + 1,
        ]
    )


def _weighted_auroc(
    known_scores: np.ndarray,
    unknown_scores: np.ndarray,
    known_weights: np.ndarray,
    unknown_weights: np.ndarray,
) -> np.ndarray:
    scores = np.concatenate([known_scores, unknown_scores])
    order = np.argsort(scores, kind="stable")
    starts = _tie_groups(scores[order])
    known_full = np.concatenate(
        [known_weights, np.zeros_like(unknown_weights)], axis=1
    )[:, order]
    unknown_full = np.concatenate(
        [np.zeros_like(known_weights), unknown_weights], axis=1
    )[:, order]
    known_group = np.add.reduceat(known_full, starts, axis=1).astype(np.float64)
    unknown_group = np.add.reduceat(unknown_full, starts, axis=1).astype(np.float64)
    unknown_below = np.cumsum(unknown_group, axis=1) - unknown_group
    numerator = np.sum(
        known_group * (unknown_below + 0.5 * unknown_group), axis=1
    )
    denominator = known_weights.sum(axis=1) * unknown_weights.sum(axis=1)
    return numerator / denominator


def _weighted_roc_metrics(
    known_scores: np.ndarray,
    unknown_scores: np.ndarray,
    known_weights: np.ndarray,
    unknown_weights: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    scores = np.concatenate([known_scores, unknown_scores])
    order = np.argsort(-scores, kind="stable")
    starts = _tie_groups(scores[order])
    known_full = np.concatenate(
        [known_weights, np.zeros_like(unknown_weights)], axis=1
    )[:, order]
    unknown_full = np.concatenate(
        [np.zeros_like(known_weights), unknown_weights], axis=1
    )[:, order]
    known_group = np.add.reduceat(known_full, starts, axis=1).astype(np.float64)
    unknown_group = np.add.reduceat(unknown_full, starts, axis=1).astype(np.float64)
    tpr = np.cumsum(known_group, axis=1) / known_weights.sum(axis=1)[:, None]
    fpr = np.cumsum(unknown_group, axis=1) / unknown_weights.sum(axis=1)[:, None]
    first_95 = np.argmax(tpr >= 0.95, axis=1)
    fpr95 = fpr[np.arange(len(fpr)), first_95]
    tpr_with_origin = np.concatenate(
        [np.zeros((len(tpr), 1), dtype=np.float64), tpr], axis=1
    )
    fpr_with_origin = np.concatenate(
        [np.zeros((len(fpr), 1), dtype=np.float64), fpr], axis=1
    )
    fnr = 1.0 - tpr_with_origin
    eer_index = np.argmin(np.abs(fpr_with_origin - fnr), axis=1)
    row = np.arange(len(fpr_with_origin))
    eer = 0.5 * (
        fpr_with_origin[row, eer_index] + fnr[row, eer_index]
    )
    return fpr95, eer


def _weighted_oscr(
    known_scores: np.ndarray,
    unknown_scores: np.ndarray,
    known_correct: np.ndarray,
    known_weights: np.ndarray,
    unknown_weights: np.ndarray,
) -> np.ndarray:
    scores = np.concatenate([known_scores, unknown_scores])
    order = np.argsort(-scores, kind="stable")
    correct_full = np.concatenate(
        [
            known_weights * known_correct.astype(np.uint16)[None, :],
            np.zeros_like(unknown_weights),
        ],
        axis=1,
    )[:, order]
    unknown_full = np.concatenate(
        [np.zeros_like(known_weights), unknown_weights], axis=1
    )[:, order]
    correct_accept = np.cumsum(correct_full, axis=1, dtype=np.float64)
    false_accept = np.cumsum(unknown_full, axis=1, dtype=np.float64)
    correct_accept /= known_weights.sum(axis=1)[:, None]
    false_accept /= unknown_weights.sum(axis=1)[:, None]
    correct_accept = np.concatenate(
        [np.zeros((len(correct_accept), 1)), correct_accept], axis=1
    )
    false_accept = np.concatenate(
        [np.zeros((len(false_accept), 1)), false_accept], axis=1
    )
    return np.trapz(correct_accept, false_accept, axis=1)


def weighted_open_set_metrics(
    known_scores: np.ndarray,
    unknown_scores: np.ndarray,
    known_labels: np.ndarray,
    known_predictions: np.ndarray,
    known_weights: np.ndarray,
    unknown_weights: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Vectorized metrics for bootstrap count matrices.

    Each row of the weight matrices represents one group-bootstrap replicate.
    """
    known_scores = np.asarray(known_scores, dtype=np.float64)
    unknown_scores = np.asarray(unknown_scores, dtype=np.float64)
    known_labels = np.asarray(known_labels, dtype=np.int64)
    known_predictions = np.asarray(known_predictions, dtype=np.int64)
    known_weights = np.asarray(known_weights)
    unknown_weights = np.asarray(unknown_weights)
    if known_weights.ndim != 2 or unknown_weights.ndim != 2:
        raise ValueError("Bootstrap weights must be two-dimensional")
    if known_weights.shape[0] != unknown_weights.shape[0]:
        raise ValueError("Known and unknown bootstrap replicate counts differ")
    if known_weights.shape[1] != len(known_scores):
        raise ValueError("Known weight width does not match scores")
    if unknown_weights.shape[1] != len(unknown_scores):
        raise ValueError("Unknown weight width does not match scores")

    correct = known_predictions == known_labels
    class_accuracies = []
    for label in sorted(set(int(value) for value in known_labels)):
        mask = known_labels == label
        denominator = known_weights[:, mask].sum(axis=1)
        numerator = (
            known_weights[:, mask] * correct[mask].astype(np.uint16)[None, :]
        ).sum(axis=1)
        class_accuracies.append(numerator / denominator)
    closed_macro = np.mean(np.stack(class_accuracies, axis=1), axis=1)
    fpr95, eer = _weighted_roc_metrics(
        known_scores, unknown_scores, known_weights, unknown_weights
    )
    return {
        "closed_macro_acc": closed_macro,
        "auroc": _weighted_auroc(
            known_scores, unknown_scores, known_weights, unknown_weights
        ),
        "fpr95": fpr95,
        "eer": eer,
        "oscr": _weighted_oscr(
            known_scores,
            unknown_scores,
            correct,
            known_weights,
            unknown_weights,
        ),
    }


def paired_bootstrap_case(
    primary: Mapping[str, np.ndarray],
    baseline: Mapping[str, np.ndarray],
    replicates: int,
    random_seed: int,
    chunk_size: int = 128,
) -> Dict[str, Dict[str, np.ndarray]]:
    """Paired, class/device-stratified bootstrap for one seed and domain case."""
    required = ("known_scores", "unknown_scores", "known_labels", "known_predictions")
    for key in required:
        if key not in primary or key not in baseline:
            raise KeyError(key)
    rng = np.random.RandomState(int(random_seed))
    primary_replicates = {
        metric: np.empty(int(replicates), dtype=np.float64)
        for metric in BOOTSTRAP_METRICS
    }
    baseline_replicates = {
        metric: np.empty(int(replicates), dtype=np.float64)
        for metric in BOOTSTRAP_METRICS
    }
    known_strata = np.asarray(primary["known_labels"]).astype(str)
    unknown_strata = np.asarray(primary["unknown_devices"]).astype(str)
    for start in range(0, int(replicates), int(chunk_size)):
        stop = min(start + int(chunk_size), int(replicates))
        count = stop - start
        known_weights = stratified_bootstrap_weights(known_strata, count, rng)
        unknown_weights = stratified_bootstrap_weights(unknown_strata, count, rng)
        primary_metrics = weighted_open_set_metrics(
            primary["known_scores"],
            primary["unknown_scores"],
            primary["known_labels"],
            primary["known_predictions"],
            known_weights,
            unknown_weights,
        )
        baseline_metrics = weighted_open_set_metrics(
            baseline["known_scores"],
            baseline["unknown_scores"],
            baseline["known_labels"],
            baseline["known_predictions"],
            known_weights,
            unknown_weights,
        )
        for metric in BOOTSTRAP_METRICS:
            primary_replicates[metric][start:stop] = primary_metrics[metric]
            baseline_replicates[metric][start:stop] = baseline_metrics[metric]
    return {
        "primary": primary_replicates,
        "baseline": baseline_replicates,
        "raw_delta": {
            metric: primary_replicates[metric] - baseline_replicates[metric]
            for metric in BOOTSTRAP_METRICS
        },
        "favorable_delta": {
            metric: (
                primary_replicates[metric] - baseline_replicates[metric]
                if HIGHER_IS_BETTER[metric]
                else baseline_replicates[metric] - primary_replicates[metric]
            )
            for metric in BOOTSTRAP_METRICS
        },
    }
