from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from rfexp.bootstrap import (
    BOOTSTRAP_METRICS,
    HIGHER_IS_BETTER,
    paired_bootstrap_case,
    weighted_open_set_metrics,
)
from rfexp.cached_analysis import domain_cases, read_score_rows
from rfexp.config import PROJECT_ROOT
from rfexp.utils import atomic_json


DATASETS = ("drone", "robyns", "wisig")
SEEDS = (42, 2024, 3407)
PRIMARY = ("mvapl", "cosine")
BASELINES = (
    ("ce", "cosine", "ce_cosine"),
    ("ce", "mahalanobis", "ce_mahalanobis"),
    ("aopl", "cosine", "aopl_cosine"),
    ("arpl", "arpl_native", "arpl_native"),
    ("arpl", "cosine", "arpl_cosine"),
)


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        raise ValueError("Refusing to write an empty CSV: {}".format(path))
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _seed_for(*parts: object) -> int:
    digest = hashlib.sha256("|".join(str(value) for value in parts).encode("utf-8")).digest()
    return int.from_bytes(digest[:4], byteorder="little", signed=False)


def _rows_to_grouped(rows: Mapping[str, Mapping[str, Any]]) -> Dict[str, np.ndarray]:
    ordered = [rows[group_id] for group_id in sorted(rows)]
    return {
        "group_id": np.asarray([row["group_id"] for row in ordered], dtype=str),
        "device_id": np.asarray([row["device_id"] for row in ordered], dtype=str),
        "device_role": np.asarray([row["device_role"] for row in ordered], dtype=str),
        "domain_id": np.asarray([row["domain_id"] for row in ordered], dtype=str),
        "partition": np.asarray([row["partition"] for row in ordered], dtype=str),
        "label": np.asarray([row["label"] for row in ordered], dtype=np.int64),
        "score": np.asarray([row["score"] for row in ordered], dtype=np.float64),
        "prediction": np.asarray([row["prediction"] for row in ordered], dtype=np.int64),
    }


def _assert_aligned(
    primary: Mapping[str, Mapping[str, Any]],
    baseline: Mapping[str, Mapping[str, Any]],
) -> None:
    if set(primary) != set(baseline):
        raise ValueError(
            "Method group sets differ: primary_only={} baseline_only={}".format(
                len(set(primary) - set(baseline)), len(set(baseline) - set(primary))
            )
        )
    for group_id, primary_row in primary.items():
        baseline_row = baseline[group_id]
        for key in ("device_id", "device_role", "domain_id", "partition", "label"):
            if primary_row[key] != baseline_row[key]:
                raise ValueError(
                    "Metadata mismatch for group={} field={}".format(group_id, key)
                )


def _case_method_data(
    grouped: Mapping[str, np.ndarray],
    method_rows: Mapping[str, Mapping[str, Any]],
    known_mask: np.ndarray,
    unknown_mask: np.ndarray,
) -> Dict[str, np.ndarray]:
    known_ids = np.asarray(grouped["group_id"])[known_mask]
    unknown_ids = np.asarray(grouped["group_id"])[unknown_mask]
    return {
        "known_scores": np.asarray(
            [method_rows[str(group_id)]["score"] for group_id in known_ids],
            dtype=np.float64,
        ),
        "unknown_scores": np.asarray(
            [method_rows[str(group_id)]["score"] for group_id in unknown_ids],
            dtype=np.float64,
        ),
        "known_labels": np.asarray(grouped["label"])[known_mask].astype(np.int64),
        "known_predictions": np.asarray(
            [method_rows[str(group_id)]["prediction"] for group_id in known_ids],
            dtype=np.int64,
        ),
        "unknown_devices": np.asarray(grouped["device_id"])[unknown_mask].astype(str),
    }


def _point_metrics(data: Mapping[str, np.ndarray]) -> Dict[str, float]:
    known_weights = np.ones((1, len(data["known_scores"])), dtype=np.uint16)
    unknown_weights = np.ones((1, len(data["unknown_scores"])), dtype=np.uint16)
    values = weighted_open_set_metrics(
        data["known_scores"],
        data["unknown_scores"],
        data["known_labels"],
        data["known_predictions"],
        known_weights,
        unknown_weights,
    )
    return {metric: float(values[metric][0]) for metric in BOOTSTRAP_METRICS}


def _summary_row(
    dataset: str,
    baseline_name: str,
    seed_scope: str,
    case_scope: str,
    metric: str,
    primary_point: float,
    baseline_point: float,
    raw_delta: np.ndarray,
    favorable_delta: np.ndarray,
    replicates: int,
) -> Dict[str, Any]:
    raw_ci = np.quantile(raw_delta, [0.025, 0.975])
    favorable_ci = np.quantile(favorable_delta, [0.025, 0.975])
    return {
        "dataset": dataset,
        "primary": "mvapl_cosine",
        "baseline": baseline_name,
        "seed_scope": seed_scope,
        "case_scope": case_scope,
        "metric": metric,
        "higher_is_better": int(HIGHER_IS_BETTER[metric]),
        "primary_point": primary_point,
        "baseline_point": baseline_point,
        "raw_delta_mvapl_minus_baseline": primary_point - baseline_point,
        "raw_delta_ci_low": float(raw_ci[0]),
        "raw_delta_ci_high": float(raw_ci[1]),
        "favorable_delta": (
            primary_point - baseline_point
            if HIGHER_IS_BETTER[metric]
            else baseline_point - primary_point
        ),
        "favorable_delta_ci_low": float(favorable_ci[0]),
        "favorable_delta_ci_high": float(favorable_ci[1]),
        "bootstrap_mean_favorable_delta": float(np.mean(favorable_delta)),
        "ci_excludes_zero": int(float(favorable_ci[0]) > 0.0 or float(favorable_ci[1]) < 0.0),
        "replicates": int(replicates),
    }


def run(
    runs_root: Path,
    output_dir: Path,
    datasets: Iterable[str],
    replicates: int,
    chunk_size: int,
    physical_unknown_only: bool = False,
) -> Dict[str, Any]:
    if int(replicates) < 10000:
        raise ValueError("Formal P1 requires at least 10,000 bootstrap replicates")
    output_dir.mkdir(parents=True, exist_ok=True)
    detail_rows: List[Dict[str, Any]] = []
    aggregate_rows: List[Dict[str, Any]] = []
    alignment_checks = 0
    expected_case_counts: Dict[str, int] = {}

    for dataset in datasets:
        for baseline_method, baseline_scorer, baseline_name in BASELINES:
            seed_primary_points: List[Dict[str, float]] = []
            seed_baseline_points: List[Dict[str, float]] = []
            seed_raw: List[Dict[str, np.ndarray]] = []
            seed_favorable: List[Dict[str, np.ndarray]] = []
            for seed in SEEDS:
                primary_path = runs_root / dataset / PRIMARY[0] / "seed_{}".format(seed)
                baseline_path = runs_root / dataset / baseline_method / "seed_{}".format(seed)
                primary_rows = read_score_rows(
                    primary_path / "scores_by_domain.csv", PRIMARY[1]
                )
                baseline_rows = read_score_rows(
                    baseline_path / "scores_by_domain.csv", baseline_scorer
                )
                _assert_aligned(primary_rows, baseline_rows)
                alignment_checks += 1
                grouped = _rows_to_grouped(primary_rows)
                cases = domain_cases(dataset, grouped)
                if physical_unknown_only and dataset == "drone":
                    cases = [
                        item
                        for item in cases
                        if not item[0].endswith("|unknown_query_background")
                    ]
                if dataset in expected_case_counts and expected_case_counts[dataset] != len(cases):
                    raise ValueError("Domain case count changed for {}".format(dataset))
                expected_case_counts[dataset] = len(cases)
                case_primary_points: List[Dict[str, float]] = []
                case_baseline_points: List[Dict[str, float]] = []
                case_raw: Dict[str, List[np.ndarray]] = {
                    metric: [] for metric in BOOTSTRAP_METRICS
                }
                case_favorable: Dict[str, List[np.ndarray]] = {
                    metric: [] for metric in BOOTSTRAP_METRICS
                }
                for case_name, known_mask, unknown_mask in cases:
                    primary_data = _case_method_data(
                        grouped, primary_rows, known_mask, unknown_mask
                    )
                    baseline_data = _case_method_data(
                        grouped, baseline_rows, known_mask, unknown_mask
                    )
                    primary_point = _point_metrics(primary_data)
                    baseline_point = _point_metrics(baseline_data)
                    boot = paired_bootstrap_case(
                        primary_data,
                        baseline_data,
                        replicates=int(replicates),
                        random_seed=_seed_for(
                            "p1", dataset, baseline_name, seed, case_name
                        ),
                        chunk_size=int(chunk_size),
                    )
                    case_primary_points.append(primary_point)
                    case_baseline_points.append(baseline_point)
                    for metric in BOOTSTRAP_METRICS:
                        case_raw[metric].append(boot["raw_delta"][metric])
                        case_favorable[metric].append(
                            boot["favorable_delta"][metric]
                        )
                        detail_rows.append(
                            _summary_row(
                                dataset,
                                baseline_name,
                                str(seed),
                                case_name,
                                metric,
                                primary_point[metric],
                                baseline_point[metric],
                                boot["raw_delta"][metric],
                                boot["favorable_delta"][metric],
                                replicates,
                            )
                        )
                    print(
                        "[p1] dataset={} baseline={} seed={} case={} groups={}/{}".format(
                            dataset,
                            baseline_name,
                            seed,
                            case_name,
                            len(primary_data["known_scores"]),
                            len(primary_data["unknown_scores"]),
                        ),
                        flush=True,
                    )
                seed_primary_point = {
                    metric: float(
                        np.mean([row[metric] for row in case_primary_points])
                    )
                    for metric in BOOTSTRAP_METRICS
                }
                seed_baseline_point = {
                    metric: float(
                        np.mean([row[metric] for row in case_baseline_points])
                    )
                    for metric in BOOTSTRAP_METRICS
                }
                seed_primary_points.append(seed_primary_point)
                seed_baseline_points.append(seed_baseline_point)
                seed_raw_values = {
                    metric: np.mean(np.stack(case_raw[metric]), axis=0)
                    for metric in BOOTSTRAP_METRICS
                }
                seed_favorable_values = {
                    metric: np.mean(np.stack(case_favorable[metric]), axis=0)
                    for metric in BOOTSTRAP_METRICS
                }
                seed_raw.append(seed_raw_values)
                seed_favorable.append(seed_favorable_values)
                for metric in BOOTSTRAP_METRICS:
                    aggregate_rows.append(
                        _summary_row(
                            dataset,
                            baseline_name,
                            str(seed),
                            "case_macro",
                            metric,
                            seed_primary_point[metric],
                            seed_baseline_point[metric],
                            seed_raw_values[metric],
                            seed_favorable_values[metric],
                            replicates,
                        )
                    )
            for metric in BOOTSTRAP_METRICS:
                overall_raw = np.mean(
                    np.stack([row[metric] for row in seed_raw]), axis=0
                )
                overall_favorable = np.mean(
                    np.stack([row[metric] for row in seed_favorable]), axis=0
                )
                aggregate_rows.append(
                    _summary_row(
                        dataset,
                        baseline_name,
                        "all_seed_macro",
                        "case_macro",
                        metric,
                        float(
                            np.mean(
                                [row[metric] for row in seed_primary_points]
                            )
                        ),
                        float(
                            np.mean(
                                [row[metric] for row in seed_baseline_points]
                            )
                        ),
                        overall_raw,
                        overall_favorable,
                        replicates,
                    )
                )

    detail_path = output_dir / "p1_paired_bootstrap_detail_v1.csv"
    aggregate_path = output_dir / "p1_paired_bootstrap_aggregate_v1.csv"
    _write_csv(detail_path, detail_rows)
    _write_csv(aggregate_path, aggregate_rows)
    all_seed_rows = [
        row
        for row in aggregate_rows
        if row["seed_scope"] == "all_seed_macro"
    ]
    result = {
        "schema_version": "rfexp-p1-bootstrap-v1",
        "status": "PASS",
        "protocol": {
            "primary": {"method": PRIMARY[0], "scorer": PRIMARY[1]},
            "baselines": [
                {"method": method, "scorer": scorer, "name": name}
                for method, scorer, name in BASELINES
            ],
            "datasets": list(datasets),
            "seeds": list(SEEDS),
            "replicates": int(replicates),
            "resampling_unit": "frozen query group",
            "stratification": {
                "known": "true class within each domain case",
                "unknown": "unknown physical device within each domain case",
            },
            "pairing": "identical bootstrap weights for MVAPL and comparator",
            "interval": "two-sided 95% percentile CI",
            "seed_inference": "fixed three-seed macro average; no n=3 p-value claim",
            "unknown_scope": (
                "unseen physical transmitters; Drone background reported separately"
                if physical_unknown_only
                else "all frozen unknown categories"
            ),
        },
        "integrity": {
            "method_alignment_checks": int(alignment_checks),
            "case_counts": expected_case_counts,
            "detail_row_count": len(detail_rows),
            "aggregate_row_count": len(aggregate_rows),
            "all_seed_row_count": len(all_seed_rows),
        },
        "outputs": {
            "detail_csv": detail_path.relative_to(PROJECT_ROOT).as_posix(),
            "aggregate_csv": aggregate_path.relative_to(PROJECT_ROOT).as_posix(),
        },
    }
    atomic_json(output_dir / "p1_paired_bootstrap_v1.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="P1 paired group-bootstrap analysis on frozen query scores."
    )
    parser.add_argument("--runs-root", default="artifacts/runs")
    parser.add_argument("--output-dir", default="artifacts/results")
    parser.add_argument("--dataset", default="all", choices=("all",) + DATASETS)
    parser.add_argument("--replicates", type=int, default=10000)
    parser.add_argument("--chunk-size", type=int, default=128)
    parser.add_argument(
        "--physical-unknown-only",
        action="store_true",
        help="Exclude Drone background RF from dataset-level physical-transmitter intervals.",
    )
    args = parser.parse_args()
    datasets = DATASETS if args.dataset == "all" else (args.dataset,)
    result = run(
        PROJECT_ROOT / args.runs_root,
        PROJECT_ROOT / args.output_dir,
        datasets,
        args.replicates,
        args.chunk_size,
        args.physical_unknown_only,
    )
    print(
        "[p1] complete: status={} detail_rows={} aggregate_rows={}".format(
            result["status"],
            result["integrity"]["detail_row_count"],
            result["integrity"]["aggregate_row_count"],
        )
    )


if __name__ == "__main__":
    main()
