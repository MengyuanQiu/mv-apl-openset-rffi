from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import h5py
import numpy as np
import yaml
from sklearn.covariance import LedoitWolf

from rfexp.config import PROJECT_ROOT
from rfexp.evaluate import (
    _class_means,
    _cosine_score,
    _domain_cases,
    _fit_mahalanobis,
    _mahalanobis_score,
)
from rfexp.metrics import device_macro_metrics, open_set_metrics
from rfexp.utils import atomic_json


ArrayTransform = Callable[[np.ndarray], np.ndarray]


def _decode(values: np.ndarray) -> np.ndarray:
    return np.asarray(
        [value.decode("utf-8") if isinstance(value, bytes) else str(value) for value in values],
        dtype=object,
    )


def load_grouped(path: Path) -> Dict[str, np.ndarray]:
    with h5py.File(path, "r") as handle:
        if not bool(handle.attrs.get("complete", False)):
            raise RuntimeError("Incomplete embedding cache: {}".format(path))
        grouped = {key: np.asarray(handle[key]) for key in handle.keys()}
    for key in ("group_id", "device_id", "device_role", "domain_id", "partition"):
        grouped[key] = _decode(grouped[key])
    grouped["features"] = np.asarray(grouped["features"], dtype=np.float64)
    return grouped


def _normalize(features: np.ndarray) -> np.ndarray:
    values = np.asarray(features, dtype=np.float64)
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return values / np.maximum(norms, 1e-12)


def fit_centered(fit_features: np.ndarray) -> Tuple[ArrayTransform, Dict[str, float]]:
    center = np.asarray(fit_features, dtype=np.float64).mean(axis=0, keepdims=True)

    def transform(features: np.ndarray) -> np.ndarray:
        return _normalize(np.asarray(features, dtype=np.float64) - center)

    return transform, {"fit_center_norm": float(np.linalg.norm(center))}


def fit_pc1_removed(fit_features: np.ndarray) -> Tuple[ArrayTransform, Dict[str, float]]:
    values = np.asarray(fit_features, dtype=np.float64)
    center = values.mean(axis=0, keepdims=True)
    centered = values - center
    covariance = centered.T.dot(centered) / float(max(1, len(centered) - 1))
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    direction = eigenvectors[:, -1:].T
    explained = float(eigenvalues[-1] / max(float(eigenvalues.sum()), 1e-12))

    def transform(features: np.ndarray) -> np.ndarray:
        shifted = np.asarray(features, dtype=np.float64) - center
        projected = shifted - shifted.dot(direction.T).dot(direction)
        return _normalize(projected)

    return transform, {
        "fit_center_norm": float(np.linalg.norm(center)),
        "fit_pc1_explained_ratio": explained,
    }


def fit_whitening(
    fit_features: np.ndarray, eigenvalue_floor_ratio: float
) -> Tuple[ArrayTransform, Dict[str, float]]:
    values = np.asarray(fit_features, dtype=np.float64)
    estimator = LedoitWolf(assume_centered=False).fit(values)
    covariance = np.asarray(estimator.covariance_, dtype=np.float64)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    floor = max(float(eigenvalues.max()) * float(eigenvalue_floor_ratio), 1e-12)
    inverse_sqrt = eigenvectors.dot(
        np.diag(1.0 / np.sqrt(np.maximum(eigenvalues, floor)))
    ).dot(eigenvectors.T)
    center = np.asarray(estimator.location_, dtype=np.float64)[None, :]

    def transform(features: np.ndarray) -> np.ndarray:
        whitened = (np.asarray(features, dtype=np.float64) - center).dot(inverse_sqrt)
        return _normalize(whitened)

    return transform, {
        "fit_center_norm": float(np.linalg.norm(center)),
        "fit_covariance_shrinkage": float(estimator.shrinkage_),
        "fit_covariance_condition": float(
            eigenvalues.max() / max(float(eigenvalues.min()), floor)
        ),
    }


def _geometry(
    features: np.ndarray,
    labels: np.ndarray,
    means: np.ndarray,
    known_mask: np.ndarray,
) -> Dict[str, float]:
    selected = features[known_mask]
    selected_labels = labels[known_mask]
    similarity = selected.dot(means.T)
    true_similarity = similarity[np.arange(len(selected)), selected_labels]
    masked = similarity.copy()
    masked[np.arange(len(selected)), selected_labels] = -np.inf
    wrong_similarity = masked.max(axis=1)
    return {
        "true_prototype_similarity": float(true_similarity.mean()),
        "nearest_wrong_similarity": float(wrong_similarity.mean()),
        "prototype_margin": float((true_similarity - wrong_similarity).mean()),
    }


def _fit_diagonal_mahalanobis(
    features: np.ndarray,
    labels: np.ndarray,
    means: np.ndarray,
    floor_ratio: float,
) -> Tuple[np.ndarray, Dict[str, float]]:
    residuals = np.asarray(features, dtype=np.float64) - means[labels]
    variance = np.mean(np.square(residuals), axis=0)
    floor = max(float(variance.max()) * float(floor_ratio), 1e-12)
    floored = np.maximum(variance, floor)
    precision = 1.0 / floored
    return precision, {
        "fit_diagonal_variance_min": float(floored.min()),
        "fit_diagonal_variance_max": float(floored.max()),
        "fit_precision_condition": float(floored.max() / floored.min()),
        "fit_precision_trace": float(precision.sum()),
    }


def _diagonal_mahalanobis_score(
    features: np.ndarray,
    means: np.ndarray,
    precision: np.ndarray,
    chunk_size: int = 1024,
) -> Tuple[np.ndarray, np.ndarray]:
    scores: List[np.ndarray] = []
    predictions: List[np.ndarray] = []
    for start in range(0, len(features), chunk_size):
        chunk = np.asarray(features[start : start + chunk_size], dtype=np.float64)
        delta = chunk[:, None, :] - means[None, :, :]
        distance = np.sum(np.square(delta) * precision[None, None, :], axis=2)
        predictions.append(distance.argmin(axis=1).astype(np.int64))
        scores.append((-distance.min(axis=1)).astype(np.float64))
    return np.concatenate(scores), np.concatenate(predictions)


def _score_variant(
    name: str,
    grouped: Dict[str, np.ndarray],
    fit_mask: np.ndarray,
    prototype_mask: np.ndarray,
    num_classes: int,
    floor_ratio: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, float]]:
    original = grouped["features"]
    diagnostics: Dict[str, float] = {}
    if name == "raw_cosine":
        features = _normalize(original)
        means = _class_means(
            features[prototype_mask], grouped["label"][prototype_mask], num_classes
        ).astype(np.float64)
        scores, predictions = _cosine_score(features, means)
    elif name == "centered_cosine":
        transform, diagnostics = fit_centered(original[fit_mask])
        features = transform(original)
        means = _class_means(
            features[prototype_mask], grouped["label"][prototype_mask], num_classes
        ).astype(np.float64)
        scores, predictions = _cosine_score(features, means)
    elif name == "pc1_removed_cosine":
        transform, diagnostics = fit_pc1_removed(original[fit_mask])
        features = transform(original)
        means = _class_means(
            features[prototype_mask], grouped["label"][prototype_mask], num_classes
        ).astype(np.float64)
        scores, predictions = _cosine_score(features, means)
    elif name == "whitened_cosine":
        transform, diagnostics = fit_whitening(original[fit_mask], floor_ratio)
        features = transform(original)
        means = _class_means(
            features[prototype_mask], grouped["label"][prototype_mask], num_classes
        ).astype(np.float64)
        scores, predictions = _cosine_score(features, means)
    elif name == "diagonal_mahalanobis":
        features = _normalize(original)
        means = _class_means(
            features[prototype_mask], grouped["label"][prototype_mask], num_classes
        ).astype(np.float64)
        diagonal_precision, diagnostics = _fit_diagonal_mahalanobis(
            features[prototype_mask],
            grouped["label"][prototype_mask],
            means,
            floor_ratio,
        )
        scores, predictions = _diagonal_mahalanobis_score(
            features, means, diagonal_precision
        )
    elif name == "mahalanobis":
        features = _normalize(original)
        means = _class_means(
            features[prototype_mask], grouped["label"][prototype_mask], num_classes
        ).astype(np.float64)
        precision = _fit_mahalanobis(
            features[prototype_mask], grouped["label"][prototype_mask], means
        )
        scores, predictions = _mahalanobis_score(features, means, precision)
        diagnostics = {
            "fit_precision_trace": float(np.trace(precision)),
            "fit_precision_condition": float(np.linalg.cond(precision)),
        }
    else:
        raise ValueError("Unknown posthoc variant={}".format(name))
    return (
        np.asarray(scores, dtype=np.float64),
        np.asarray(predictions, dtype=np.int64),
        np.asarray(features, dtype=np.float64),
        np.asarray(means, dtype=np.float64),
        diagnostics,
    )


def run(config_path: Path, force: bool = False) -> Path:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    source = config["source"]
    posthoc = config["posthoc"]
    output = PROJECT_ROOT / "artifacts/results/p4_posthoc_geometry_detail_v1.csv"
    if output.exists() and not force:
        print("[p4-posthoc] skip existing: {}".format(output.relative_to(PROJECT_ROOT)))
        return output

    rows: List[Dict[str, Any]] = []
    for dataset in ("drone", "robyns", "wisig"):
        for seed in source["seeds"]:
            embedding_path = (
                PROJECT_ROOT
                / source["run_root"]
                / dataset
                / source["method"]
                / "seed_{}".format(int(seed))
                / "embeddings.h5"
            )
            if not embedding_path.exists():
                raise FileNotFoundError(embedding_path)
            grouped = load_grouped(embedding_path)
            partitions = grouped["partition"]
            fit_mask = np.isin(partitions, np.asarray(posthoc["fit_partitions"], dtype=object))
            prototype_mask = partitions == "prototype"
            val_mask = partitions == "val"
            if np.any(grouped["label"][fit_mask] < 0):
                raise RuntimeError("Posthoc fit mask contains unknown labels")
            num_classes = int(grouped["label"][fit_mask].max()) + 1
            cases = _domain_cases(dataset, grouped)
            for variant in posthoc["variants"]:
                scores, predictions, features, means, diagnostics = _score_variant(
                    str(variant),
                    grouped,
                    fit_mask,
                    prototype_mask,
                    num_classes,
                    float(posthoc["whitening"]["eigenvalue_floor_ratio"]),
                )
                threshold = float(
                    np.quantile(scores[val_mask], float(posthoc["threshold_known_quantile"]))
                )
                val_accuracy = float(
                    np.mean(predictions[val_mask] == grouped["label"][val_mask])
                )
                for case_name, known_mask, unknown_mask in cases:
                    pooled = open_set_metrics(
                        scores[known_mask],
                        scores[unknown_mask],
                        grouped["label"][known_mask],
                        predictions[known_mask],
                        threshold,
                    )
                    macro = device_macro_metrics(
                        scores[known_mask],
                        scores[unknown_mask],
                        grouped["device_id"][unknown_mask],
                        grouped["label"][known_mask],
                        predictions[known_mask],
                        threshold,
                    )
                    row: Dict[str, Any] = {
                        "dataset": dataset,
                        "method": source["method"],
                        "seed": int(seed),
                        "variant": variant,
                        "case": case_name,
                        "fit_count": int(fit_mask.sum()),
                        "prototype_count": int(prototype_mask.sum()),
                        "val_count": int(val_mask.sum()),
                        "validation_threshold": threshold,
                        "validation_accuracy": val_accuracy,
                    }
                    for key, value in pooled.items():
                        row[key] = value
                    for key, value in macro.items():
                        row["device_macro_{}".format(key)] = value
                    row.update(
                        _geometry(
                            features, grouped["label"], means, known_mask
                        )
                    )
                    row.update(diagnostics)
                    rows.append(row)
                print(
                    "[p4-posthoc] dataset={} seed={} variant={} cases={}".format(
                        dataset, seed, variant, len(cases)
                    )
                )

    output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row})
    temporary = output.with_suffix(output.suffix + ".partial")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(output)
    atomic_json(
        PROJECT_ROOT / "artifacts/results/p4_posthoc_geometry_manifest_v1.json",
        {
            "schema_version": "rfexp-p4-posthoc-geometry-v1",
            "status": "PASS",
            "config": config_path.relative_to(PROJECT_ROOT).as_posix(),
            "fit_uses_query": False,
            "fit_partitions": posthoc["fit_partitions"],
            "datasets": ["drone", "robyns", "wisig"],
            "seeds": source["seeds"],
            "variants": posthoc["variants"],
            "row_count": len(rows),
            "output": output.relative_to(PROJECT_ROOT).as_posix(),
        },
    )
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="P4 query-blind posthoc MV-APL geometry tests.")
    parser.add_argument("--config", default="configs/p4_mvapl_diagnosis_v1.yaml")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    path = run(PROJECT_ROOT / args.config, force=args.force)
    print("[p4-posthoc] complete: {}".format(path.relative_to(PROJECT_ROOT)))


if __name__ == "__main__":
    main()
