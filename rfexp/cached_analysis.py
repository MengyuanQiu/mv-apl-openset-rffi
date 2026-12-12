from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Tuple

import h5py
import numpy as np

from .evaluate import (
    _class_means,
    _cosine_score,
    _domain_cases,
    _fit_mahalanobis,
    _mahalanobis_score,
    _native_score,
)


STRING_KEYS = ("group_id", "device_id", "device_role", "domain_id", "partition")
METHOD_SCORERS = (
    ("ce", "cosine"),
    ("ce", "mahalanobis"),
    ("aopl", "cosine"),
    ("mvapl", "cosine"),
    ("arpl", "arpl_native"),
    ("arpl", "cosine"),
)


def _decode(values: np.ndarray) -> np.ndarray:
    return np.asarray(
        [value.decode("utf-8") if isinstance(value, bytes) else str(value) for value in values],
        dtype=str,
    )


def load_grouped_embeddings(path: Path) -> Dict[str, np.ndarray]:
    """Load the frozen group-level evaluation cache without touching raw IQ data."""
    with h5py.File(path, "r") as handle:
        if not bool(handle.attrs.get("complete", False)):
            raise ValueError("Incomplete embeddings cache: {}".format(path))
        grouped = {key: np.asarray(handle[key]) for key in handle.keys()}
    for key in STRING_KEYS:
        if key not in grouped:
            raise ValueError("Embeddings cache is missing {}: {}".format(key, path))
        grouped[key] = _decode(grouped[key])
    return grouped


def reconstruct_scorer(
    grouped: Mapping[str, np.ndarray], scorer: str
) -> Tuple[np.ndarray, np.ndarray]:
    prototype_mask = np.asarray(grouped["partition"]) == "prototype"
    if not np.any(prototype_mask):
        raise ValueError("Embeddings cache has no prototype groups")
    prototype_labels = np.asarray(grouped["label"])[prototype_mask].astype(np.int64)
    num_classes = int(prototype_labels.max()) + 1
    means = _class_means(
        np.asarray(grouped["features"])[prototype_mask], prototype_labels, num_classes
    )
    if scorer == "cosine":
        return _cosine_score(np.asarray(grouped["features"]), means)
    if scorer == "mahalanobis":
        precision = _fit_mahalanobis(
            np.asarray(grouped["features"])[prototype_mask], prototype_labels, means
        )
        return _mahalanobis_score(np.asarray(grouped["features"]), means, precision)
    if scorer == "arpl_native":
        if "native_logits" not in grouped:
            raise ValueError("ARPL native logits are absent from the frozen cache")
        return _native_score(np.asarray(grouped["native_logits"]))
    raise ValueError("Unknown scorer={}".format(scorer))


def threshold_from_known_validation(
    scores: np.ndarray, partitions: np.ndarray, quantile: float
) -> float:
    """Calibrate strictly on known validation groups; queries cannot enter this function."""
    if not 0.0 < float(quantile) < 1.0:
        raise ValueError("quantile must be in (0, 1)")
    val_mask = np.asarray(partitions) == "val"
    if not np.any(val_mask):
        raise ValueError("No known validation groups are available")
    return float(np.quantile(np.asarray(scores, dtype=np.float64)[val_mask], float(quantile)))


def domain_cases(
    dataset: str, grouped: Mapping[str, np.ndarray]
) -> List[Tuple[str, np.ndarray, np.ndarray]]:
    return _domain_cases(dataset, dict(grouped))


def read_score_rows(path: Path, scorer: str) -> Dict[str, Dict[str, Any]]:
    rows: Dict[str, Dict[str, Any]] = {}
    with path.open("r", encoding="utf-8", newline="") as stream:
        for raw in csv.DictReader(stream):
            if raw["scorer"] != scorer:
                continue
            group_id = raw["group_id"]
            if group_id in rows:
                raise ValueError("Duplicate scorer/group row: {}/{}".format(scorer, group_id))
            rows[group_id] = {
                "group_id": group_id,
                "device_id": raw["device_id"],
                "device_role": raw["device_role"],
                "domain_id": raw["domain_id"],
                "partition": raw["partition"],
                "label": int(raw["true_label"]),
                "score": float(raw["knownness_score"]),
                "prediction": int(raw["predicted_label"]),
                "sample_count": int(raw["sample_count"]),
            }
    if not rows:
        raise ValueError("No rows for scorer={} in {}".format(scorer, path))
    return rows


def query_reconstruction_audit(
    grouped: Mapping[str, np.ndarray],
    scores: np.ndarray,
    predictions: np.ndarray,
    stored_rows: Mapping[str, Mapping[str, Any]],
    tolerance: float = 1e-6,
) -> Dict[str, Any]:
    group_ids = np.asarray(grouped["group_id"])
    partitions = np.asarray(grouped["partition"])
    query_mask = np.asarray(
        [
            str(value).endswith("query") or str(value).startswith("unknown_query")
            for value in partitions
        ],
        dtype=bool,
    )
    cache_ids = set(str(value) for value in group_ids[query_mask])
    stored_ids = set(stored_rows)
    if cache_ids != stored_ids:
        raise ValueError(
            "Frozen query ID mismatch: cache_only={} csv_only={}".format(
                len(cache_ids - stored_ids), len(stored_ids - cache_ids)
            )
        )
    max_abs_error = 0.0
    prediction_mismatches = 0
    metadata_mismatches = 0
    for index in np.flatnonzero(query_mask):
        group_id = str(group_ids[index])
        row = stored_rows[group_id]
        max_abs_error = max(
            max_abs_error, abs(float(scores[index]) - float(row["score"]))
        )
        prediction_mismatches += int(
            int(predictions[index]) != int(row["prediction"])
        )
        for key in ("device_id", "device_role", "domain_id", "partition"):
            metadata_mismatches += int(
                str(grouped[key][index]) != str(row[key])
            )
        metadata_mismatches += int(
            int(grouped["label"][index]) != int(row["label"])
        )
    status = (
        "PASS"
        if max_abs_error <= tolerance
        and prediction_mismatches == 0
        and metadata_mismatches == 0
        else "FAIL"
    )
    return {
        "status": status,
        "query_group_count": int(np.count_nonzero(query_mask)),
        "max_abs_score_error": float(max_abs_error),
        "prediction_mismatches": int(prediction_mismatches),
        "metadata_mismatches": int(metadata_mismatches),
        "tolerance": float(tolerance),
    }


def read_official_threshold(path: Path, scorer: str) -> float:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return float(payload["scorers"][scorer]["validation_threshold"])
