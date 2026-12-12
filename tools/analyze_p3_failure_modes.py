from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, DefaultDict, Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from rfexp.cached_analysis import (
    METHOD_SCORERS,
    domain_cases,
    load_grouped_embeddings,
    read_score_rows,
)
from rfexp.config import PROJECT_ROOT
from rfexp.evaluate import _class_means
from rfexp.metrics import open_set_metrics
from rfexp.utils import atomic_json


DATASETS = ("drone", "robyns", "wisig")
METHODS = ("ce", "aopl", "mvapl", "arpl")
SEEDS = (42, 2024, 3407)


def _read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        raise ValueError("Refusing to write empty CSV: {}".format(path))
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _macro_mean(values: np.ndarray, strata: np.ndarray) -> float:
    means = []
    for value in sorted(set(str(item) for item in strata)):
        mask = np.asarray([str(item) == value for item in strata])
        means.append(float(np.mean(values[mask])))
    return float(np.mean(means))


def _minimum_class_recall(labels: np.ndarray, predictions: np.ndarray) -> float:
    recalls = []
    for label in sorted(set(int(value) for value in labels)):
        mask = labels == label
        recalls.append(float(np.mean(predictions[mask] == labels[mask])))
    return float(np.min(recalls))


def _training_rows(runs_root: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for dataset in DATASETS:
        for method in METHODS:
            for seed in SEEDS:
                path = (
                    runs_root
                    / dataset
                    / method
                    / "seed_{}".format(seed)
                    / "train_metrics.csv"
                )
                history = _read_csv(path)
                accuracy = np.asarray(
                    [float(row["accuracy"]) for row in history], dtype=np.float64
                )
                loss = np.asarray(
                    [float(row["loss"]) for row in history], dtype=np.float64
                )
                if int(history[-1]["optimizer_updates"]) != 8400:
                    raise ValueError("Formal update count changed: {}".format(path))
                rows.append(
                    {
                        "dataset": dataset,
                        "method": method,
                        "seed": int(seed),
                        "epochs": len(history),
                        "optimizer_updates": int(
                            history[-1]["optimizer_updates"]
                        ),
                        "train_accuracy_first20_mean": float(
                            np.mean(accuracy[:20])
                        ),
                        "train_accuracy_last20_mean": float(
                            np.mean(accuracy[-20:])
                        ),
                        "train_accuracy_final": float(accuracy[-1]),
                        "train_accuracy_best": float(np.max(accuracy)),
                        "train_loss_first20_mean": float(np.mean(loss[:20])),
                        "train_loss_last20_mean": float(np.mean(loss[-20:])),
                        "train_loss_final": float(loss[-1]),
                    }
                )
    return rows


def _geometry_for_mask(
    dataset: str,
    method: str,
    seed: int,
    split: str,
    domain: str,
    features: np.ndarray,
    labels: np.ndarray,
    means: np.ndarray,
) -> Dict[str, Any]:
    similarity = np.asarray(features, dtype=np.float64) @ np.asarray(
        means, dtype=np.float64
    ).T
    row = np.arange(len(labels))
    true_similarity = similarity[row, labels]
    wrong = similarity.copy()
    wrong[row, labels] = -np.inf
    nearest_wrong = np.max(wrong, axis=1)
    margin = true_similarity - nearest_wrong
    prediction = np.argmax(similarity, axis=1)
    centroid_alignment = []
    for label in sorted(set(int(value) for value in labels)):
        centroid = np.mean(features[labels == label], axis=0).astype(np.float64)
        centroid /= max(float(np.linalg.norm(centroid)), 1e-12)
        centroid_alignment.append(float(centroid @ means[label]))
    return {
        "dataset": dataset,
        "method": method,
        "seed": int(seed),
        "split": split,
        "domain": domain,
        "group_count": int(len(labels)),
        "class_count": int(len(set(int(value) for value in labels))),
        "true_prototype_cosine_mean": float(np.mean(true_similarity)),
        "true_prototype_cosine_class_macro": _macro_mean(
            true_similarity, labels
        ),
        "nearest_wrong_cosine_mean": float(np.mean(nearest_wrong)),
        "prototype_margin_mean": float(np.mean(margin)),
        "prototype_margin_class_macro": _macro_mean(margin, labels),
        "prototype_margin_q05": float(np.quantile(margin, 0.05)),
        "positive_margin_rate": float(np.mean(margin > 0.0)),
        "minimum_class_recall": _minimum_class_recall(labels, prediction),
        "domain_centroid_to_prototype_mean": float(
            np.mean(centroid_alignment)
        ),
    }


def _geometry_rows(runs_root: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for dataset in DATASETS:
        for method in METHODS:
            for seed in SEEDS:
                grouped = load_grouped_embeddings(
                    runs_root
                    / dataset
                    / method
                    / "seed_{}".format(seed)
                    / "embeddings.h5"
                )
                partitions = grouped["partition"]
                prototype_mask = partitions == "prototype"
                labels = grouped["label"].astype(np.int64)
                num_classes = int(labels[prototype_mask].max()) + 1
                means = _class_means(
                    grouped["features"][prototype_mask],
                    labels[prototype_mask],
                    num_classes,
                )
                val_mask = partitions == "val"
                rows.append(
                    _geometry_for_mask(
                        dataset,
                        method,
                        seed,
                        "val",
                        "source_validation",
                        grouped["features"][val_mask],
                        labels[val_mask],
                        means,
                    )
                )
                known_query = partitions == "known_query"
                for domain in sorted(
                    set(str(value) for value in grouped["domain_id"][known_query])
                ):
                    mask = known_query & (grouped["domain_id"] == domain)
                    rows.append(
                        _geometry_for_mask(
                            dataset,
                            method,
                            seed,
                            "known_query",
                            domain,
                            grouped["features"][mask],
                            labels[mask],
                            means,
                        )
                    )
    return rows


def _score_grouped(
    rows: Mapping[str, Mapping[str, Any]]
) -> Dict[str, np.ndarray]:
    ordered = [rows[group_id] for group_id in sorted(rows)]
    return {
        "group_id": np.asarray([row["group_id"] for row in ordered], dtype=str),
        "device_id": np.asarray([row["device_id"] for row in ordered], dtype=str),
        "domain_id": np.asarray([row["domain_id"] for row in ordered], dtype=str),
        "partition": np.asarray([row["partition"] for row in ordered], dtype=str),
        "label": np.asarray([row["label"] for row in ordered], dtype=np.int64),
        "score": np.asarray([row["score"] for row in ordered], dtype=np.float64),
        "prediction": np.asarray(
            [row["prediction"] for row in ordered], dtype=np.int64
        ),
    }


def _score_tail_rows(runs_root: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    scorers_by_method: DefaultDict[str, List[str]] = defaultdict(list)
    for method, scorer in METHOD_SCORERS:
        scorers_by_method[method].append(scorer)
    for dataset in DATASETS:
        for method in METHODS:
            for scorer in scorers_by_method[method]:
                for seed in SEEDS:
                    run_dir = (
                        runs_root
                        / dataset
                        / method
                        / "seed_{}".format(seed)
                    )
                    score_rows = read_score_rows(
                        run_dir / "scores_by_domain.csv", scorer
                    )
                    grouped = _score_grouped(score_rows)
                    for case_name, known_mask, unknown_mask in domain_cases(
                        dataset, grouped
                    ):
                        known = grouped["score"][known_mask]
                        unknown = grouped["score"][unknown_mask]
                        labels = grouped["label"][known_mask]
                        predictions = grouped["prediction"][known_mask]
                        metrics = open_set_metrics(
                            known,
                            unknown,
                            labels,
                            predictions,
                            validation_threshold=0.0,
                        )
                        pooled_std = float(
                            np.sqrt(
                                0.5
                                * (
                                    float(np.var(known))
                                    + float(np.var(unknown))
                                )
                            )
                        )
                        q05 = float(np.quantile(known, 0.05))
                        rows.append(
                            {
                                "dataset": dataset,
                                "method": method,
                                "scorer": scorer,
                                "seed": int(seed),
                                "case": case_name,
                                "known_groups": int(len(known)),
                                "unknown_groups": int(len(unknown)),
                                "closed_macro_acc": metrics[
                                    "closed_macro_acc"
                                ],
                                "minimum_known_class_recall": _minimum_class_recall(
                                    labels, predictions
                                ),
                                "auroc": metrics["auroc"],
                                "fpr95": metrics["fpr95"],
                                "eer": metrics["eer"],
                                "oscr": metrics["oscr"],
                                "known_score_q01": float(
                                    np.quantile(known, 0.01)
                                ),
                                "known_score_q05": q05,
                                "known_score_median": float(
                                    np.quantile(known, 0.5)
                                ),
                                "unknown_score_median": float(
                                    np.quantile(unknown, 0.5)
                                ),
                                "unknown_score_q95": float(
                                    np.quantile(unknown, 0.95)
                                ),
                                "unknown_score_q99": float(
                                    np.quantile(unknown, 0.99)
                                ),
                                "far_at_known_query_q05": float(
                                    np.mean(unknown >= q05)
                                ),
                                "standardized_mean_score_gap": (
                                    float(np.mean(known) - np.mean(unknown))
                                    / max(pooled_std, 1e-12)
                                ),
                            }
                        )
    return rows


def _summarize(
    rows: Sequence[Mapping[str, Any]],
    group_fields: Sequence[str],
    metrics: Sequence[str],
) -> List[Dict[str, Any]]:
    grouped: DefaultDict[Tuple[str, ...], List[Mapping[str, Any]]] = defaultdict(
        list
    )
    for row in rows:
        grouped[tuple(str(row[field]) for field in group_fields)].append(row)
    output: List[Dict[str, Any]] = []
    for key in sorted(grouped):
        values = grouped[key]
        record: Dict[str, Any] = {
            field: value for field, value in zip(group_fields, key)
        }
        record["n"] = len(values)
        for metric in metrics:
            array = np.asarray(
                [float(row[metric]) for row in values], dtype=np.float64
            )
            record[metric + "_mean"] = float(np.mean(array))
            record[metric + "_std"] = (
                float(np.std(array, ddof=1)) if len(array) > 1 else 0.0
            )
        output.append(record)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(
        description="P3 evidence analysis for MVAPL failure modes."
    )
    parser.add_argument("--runs-root", default="artifacts/runs")
    parser.add_argument("--output-dir", default="artifacts/results")
    args = parser.parse_args()
    runs_root = PROJECT_ROOT / args.runs_root
    output_dir = PROJECT_ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    training = _training_rows(runs_root)
    geometry = _geometry_rows(runs_root)
    score_tail = _score_tail_rows(runs_root)
    training_summary = _summarize(
        training,
        ("dataset", "method"),
        (
            "train_accuracy_last20_mean",
            "train_accuracy_final",
            "train_loss_last20_mean",
        ),
    )
    geometry_summary = _summarize(
        geometry,
        ("dataset", "method", "split", "domain"),
        (
            "true_prototype_cosine_class_macro",
            "prototype_margin_class_macro",
            "prototype_margin_q05",
            "positive_margin_rate",
            "minimum_class_recall",
            "domain_centroid_to_prototype_mean",
        ),
    )
    score_summary = _summarize(
        score_tail,
        ("dataset", "method", "scorer", "case"),
        (
            "closed_macro_acc",
            "minimum_known_class_recall",
            "auroc",
            "fpr95",
            "eer",
            "oscr",
            "far_at_known_query_q05",
            "standardized_mean_score_gap",
        ),
    )
    _write_csv(output_dir / "p3_training_convergence_v1.csv", training)
    _write_csv(output_dir / "p3_training_convergence_summary_v1.csv", training_summary)
    _write_csv(output_dir / "p3_embedding_geometry_v1.csv", geometry)
    _write_csv(output_dir / "p3_embedding_geometry_summary_v1.csv", geometry_summary)
    _write_csv(output_dir / "p3_score_tail_diagnostics_v1.csv", score_tail)
    _write_csv(output_dir / "p3_score_tail_summary_v1.csv", score_summary)
    result = {
        "schema_version": "rfexp-p3-failure-mode-evidence-v1",
        "status": "PASS",
        "protocol": {
            "retraining": False,
            "inputs": [
                "formal train_metrics.csv",
                "frozen group embeddings",
                "frozen query scores",
            ],
            "datasets": list(DATASETS),
            "methods": list(METHODS),
            "method_scorers": [
                {"method": method, "scorer": scorer}
                for method, scorer in METHOD_SCORERS
            ],
            "seeds": list(SEEDS),
            "analysis_levels": [
                "training convergence",
                "prototype geometry and domain shift",
                "known/unknown score tail overlap",
            ],
        },
        "integrity": {
            "training_rows": len(training),
            "training_summary_rows": len(training_summary),
            "geometry_rows": len(geometry),
            "geometry_summary_rows": len(geometry_summary),
            "score_tail_rows": len(score_tail),
            "score_tail_summary_rows": len(score_summary),
        },
    }
    atomic_json(output_dir / "p3_failure_mode_evidence_v1.json", result)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
