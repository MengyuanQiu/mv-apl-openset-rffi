from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, DefaultDict, Dict, List, Mapping, Sequence, Tuple

import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from rfexp.cached_analysis import domain_cases, load_grouped_embeddings
from rfexp.config import PROJECT_ROOT
from rfexp.evaluate import _class_means, _cosine_score
from rfexp.metrics import open_set_metrics
from rfexp.utils import atomic_json


DATASETS = ("drone", "robyns", "wisig")
METHODS = ("ce", "aopl", "mvapl", "arpl")
SEEDS = (42, 2024, 3407)
SUPPORT_COUNTS = (1, 5)
METRICS = ("closed_macro_acc", "auroc", "fpr95", "eer", "oscr")


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        raise ValueError("Refusing to write empty CSV: {}".format(path))
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _support_mask(
    dataset: str,
    domain: str,
    group_ids: np.ndarray,
    labels: np.ndarray,
    known_mask: np.ndarray,
    support_per_class: int,
) -> np.ndarray:
    selected = np.zeros(len(group_ids), dtype=bool)
    for label in sorted(set(int(value) for value in labels[known_mask])):
        candidates = np.flatnonzero(known_mask & (labels == label))
        ranked = sorted(
            candidates,
            key=lambda index: hashlib.sha256(
                (
                    "p3-target-enrollment-v1|{}|{}|{}|{}".format(
                        dataset, domain, label, group_ids[index]
                    )
                ).encode("utf-8")
            ).hexdigest(),
        )
        if len(ranked) <= int(support_per_class):
            raise ValueError(
                "Insufficient target groups for class={} domain={}".format(
                    label, domain
                )
            )
        selected[np.asarray(ranked[: int(support_per_class)])] = True
    return selected


def _metric_values(
    scores: np.ndarray,
    predictions: np.ndarray,
    labels: np.ndarray,
    known_mask: np.ndarray,
    unknown_mask: np.ndarray,
) -> Dict[str, float]:
    values = open_set_metrics(
        scores[known_mask],
        scores[unknown_mask],
        labels[known_mask],
        predictions[known_mask],
        validation_threshold=0.0,
    )
    return {metric: float(values[metric]) for metric in METRICS}


def _run_rows(runs_root: Path) -> List[Dict[str, Any]]:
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
                labels = grouped["label"].astype(np.int64)
                prototype_mask = grouped["partition"] == "prototype"
                num_classes = int(labels[prototype_mask].max()) + 1
                source_means = _class_means(
                    grouped["features"][prototype_mask],
                    labels[prototype_mask],
                    num_classes,
                )
                source_scores, source_predictions = _cosine_score(
                    grouped["features"], source_means
                )
                for case_name, known_mask, unknown_mask in domain_cases(
                    dataset, grouped
                ):
                    domain = case_name.split("|", 1)[0]
                    for support_per_class in SUPPORT_COUNTS:
                        support_mask = _support_mask(
                            dataset,
                            domain,
                            grouped["group_id"],
                            labels,
                            known_mask,
                            support_per_class,
                        )
                        remaining_known = known_mask & ~support_mask
                        target_means = _class_means(
                            grouped["features"][support_mask],
                            labels[support_mask],
                            num_classes,
                        )
                        target_scores, target_predictions = _cosine_score(
                            grouped["features"], target_means
                        )
                        source = _metric_values(
                            source_scores,
                            source_predictions,
                            labels,
                            remaining_known,
                            unknown_mask,
                        )
                        target = _metric_values(
                            target_scores,
                            target_predictions,
                            labels,
                            remaining_known,
                            unknown_mask,
                        )
                        row: Dict[str, Any] = {
                            "dataset": dataset,
                            "method": method,
                            "seed": int(seed),
                            "case": case_name,
                            "target_domain": domain,
                            "support_per_class": int(support_per_class),
                            "support_group_count": int(
                                np.count_nonzero(support_mask)
                            ),
                            "remaining_known_group_count": int(
                                np.count_nonzero(remaining_known)
                            ),
                            "unknown_group_count": int(
                                np.count_nonzero(unknown_mask)
                            ),
                        }
                        for metric in METRICS:
                            row["source_" + metric] = source[metric]
                            row["target_enroll_" + metric] = target[metric]
                            row["delta_" + metric] = target[metric] - source[metric]
                        rows.append(row)
    return rows


def _summary(rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    grouped: DefaultDict[
        Tuple[str, str, str, int], List[Mapping[str, Any]]
    ] = defaultdict(list)
    for row in rows:
        grouped[
            (
                str(row["dataset"]),
                str(row["method"]),
                str(row["case"]),
                int(row["support_per_class"]),
            )
        ].append(row)
    output: List[Dict[str, Any]] = []
    for key in sorted(grouped):
        dataset, method, case_name, support = key
        values = grouped[key]
        record: Dict[str, Any] = {
            "dataset": dataset,
            "method": method,
            "case": case_name,
            "support_per_class": support,
            "n_seeds": len(values),
        }
        for metric in METRICS:
            for prefix in ("source_", "target_enroll_", "delta_"):
                name = prefix + metric
                array = np.asarray(
                    [float(row[name]) for row in values], dtype=np.float64
                )
                record[name + "_mean"] = float(np.mean(array))
                record[name + "_std"] = (
                    float(np.std(array, ddof=1))
                    if len(array) > 1
                    else 0.0
                )
        output.append(record)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "No-retraining target-enrollment diagnostic. Known support groups "
            "are removed from evaluation queries."
        )
    )
    parser.add_argument("--runs-root", default="artifacts/runs")
    parser.add_argument("--output-dir", default="artifacts/results")
    args = parser.parse_args()
    output_dir = PROJECT_ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = _run_rows(PROJECT_ROOT / args.runs_root)
    summary = _summary(rows)
    _write_csv(output_dir / "p3_target_enrollment_diagnostic_v1.csv", rows)
    _write_csv(
        output_dir / "p3_target_enrollment_diagnostic_summary_v1.csv",
        summary,
    )
    result = {
        "schema_version": "rfexp-p3-target-enrollment-diagnostic-v1",
        "status": "PASS",
        "protocol": {
            "retraining": False,
            "support_counts_per_known_class": list(SUPPORT_COUNTS),
            "support_selection": "fixed SHA256 rank independent of method and seed",
            "support_removed_from_query": True,
            "unknown_support_used": False,
            "threshold_calibration": False,
            "reported_metrics": list(METRICS),
            "interpretation": (
                "diagnostic upper-bound on source-to-target prototype mismatch; "
                "not the primary zero-shot protocol"
            ),
        },
        "integrity": {
            "detail_rows": len(rows),
            "summary_rows": len(summary),
            "expected_detail_rows": 2
            * len(SEEDS)
            * len(METHODS)
            * (3 + 4 + 6),
        },
    }
    if result["integrity"]["detail_rows"] != result["integrity"][
        "expected_detail_rows"
    ]:
        result["status"] = "FAIL"
    atomic_json(
        output_dir / "p3_target_enrollment_diagnostic_v1.json", result
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if result["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
