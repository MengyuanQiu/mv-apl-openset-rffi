from __future__ import annotations

import argparse
import csv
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
    query_reconstruction_audit,
    read_official_threshold,
    read_score_rows,
    reconstruct_scorer,
    threshold_from_known_validation,
)
from rfexp.config import PROJECT_ROOT
from rfexp.utils import atomic_json


DATASETS = ("drone", "robyns", "wisig")
SEEDS = (42, 2024, 3407)
QUANTILES = (0.01, 0.025, 0.05, 0.10)


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        raise ValueError("Refusing to write an empty CSV: {}".format(path))
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _macro_rate(accepted: np.ndarray, strata: np.ndarray) -> float:
    values = []
    for value in sorted(set(str(item) for item in strata)):
        mask = np.asarray([str(item) == value for item in strata], dtype=bool)
        values.append(float(np.mean(accepted[mask])))
    if not values:
        raise ValueError("Macro rate requires at least one stratum")
    return float(np.mean(values))


def _case_rows(
    dataset: str,
    method: str,
    scorer: str,
    seed: int,
    grouped: Mapping[str, np.ndarray],
    scores: np.ndarray,
    quantile: float,
    threshold: float,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    labels = np.asarray(grouped["label"])
    devices = np.asarray(grouped["device_id"])
    for case_name, known_mask, unknown_mask in domain_cases(dataset, grouped):
        known_accept = scores[known_mask] >= threshold
        unknown_accept = scores[unknown_mask] >= threshold
        rows.append(
            {
                "dataset": dataset,
                "method": method,
                "scorer": scorer,
                "seed": int(seed),
                "case": case_name,
                "known_quantile": float(quantile),
                "validation_threshold": float(threshold),
                "known_group_count": int(np.count_nonzero(known_mask)),
                "unknown_group_count": int(np.count_nonzero(unknown_mask)),
                "known_class_count": int(len(set(int(value) for value in labels[known_mask]))),
                "unknown_device_count": int(len(set(str(value) for value in devices[unknown_mask]))),
                "tar_pooled": float(np.mean(known_accept)),
                "tar_known_class_macro": _macro_rate(
                    known_accept, labels[known_mask]
                ),
                "far_pooled": float(np.mean(unknown_accept)),
                "far_unknown_device_macro": _macro_rate(
                    unknown_accept, devices[unknown_mask]
                ),
            }
        )
    return rows


def _summaries(detail_rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    metric_names = (
        "tar_pooled",
        "tar_known_class_macro",
        "far_pooled",
        "far_unknown_device_macro",
    )
    grouped_values: DefaultDict[
        Tuple[str, str, str, str, float, str], List[float]
    ] = defaultdict(list)
    for row in detail_rows:
        for metric in metric_names:
            case_key = (
                str(row["dataset"]),
                str(row["method"]),
                str(row["scorer"]),
                str(row["case"]),
                float(row["known_quantile"]),
                metric,
            )
            dataset_key = (
                str(row["dataset"]),
                str(row["method"]),
                str(row["scorer"]),
                "case_seed_macro",
                float(row["known_quantile"]),
                metric,
            )
            grouped_values[case_key].append(float(row[metric]))
            grouped_values[dataset_key].append(float(row[metric]))
    rows: List[Dict[str, Any]] = []
    for key in sorted(grouped_values):
        dataset, method, scorer, scope, quantile, metric = key
        values = np.asarray(grouped_values[key], dtype=np.float64)
        rows.append(
            {
                "dataset": dataset,
                "method": method,
                "scorer": scorer,
                "scope": scope,
                "known_quantile": quantile,
                "metric": metric,
                "mean": float(np.mean(values)),
                "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                "minimum": float(np.min(values)),
                "maximum": float(np.max(values)),
                "n": int(len(values)),
            }
        )
    return rows


def run(
    runs_root: Path,
    output_dir: Path,
    datasets: Iterable[str],
    quantiles: Sequence[float],
    tolerance: float,
) -> Dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    detail_rows: List[Dict[str, Any]] = []
    audit_rows: List[Dict[str, Any]] = []
    cache_loads = 0
    scorer_reconstructions = 0
    selected_datasets = tuple(datasets)

    scorers_by_method: DefaultDict[str, List[str]] = defaultdict(list)
    for method, scorer in METHOD_SCORERS:
        scorers_by_method[method].append(scorer)

    for dataset in selected_datasets:
        for seed in SEEDS:
            for method in ("ce", "aopl", "mvapl", "arpl"):
                run_dir = runs_root / dataset / method / "seed_{}".format(seed)
                grouped = load_grouped_embeddings(run_dir / "embeddings.h5")
                cache_loads += 1
                for scorer in scorers_by_method[method]:
                    scores, predictions = reconstruct_scorer(grouped, scorer)
                    scorer_reconstructions += 1
                    stored_rows = read_score_rows(
                        run_dir / "scores_by_domain.csv", scorer
                    )
                    audit = query_reconstruction_audit(
                        grouped,
                        scores,
                        predictions,
                        stored_rows,
                        tolerance=float(tolerance),
                    )
                    threshold_05 = threshold_from_known_validation(
                        scores, grouped["partition"], 0.05
                    )
                    official_threshold = read_official_threshold(
                        run_dir / "metrics_by_domain.json", scorer
                    )
                    threshold_error = abs(threshold_05 - official_threshold)
                    threshold_status = (
                        "PASS" if threshold_error <= float(tolerance) else "FAIL"
                    )
                    audit_rows.append(
                        {
                            "dataset": dataset,
                            "method": method,
                            "scorer": scorer,
                            "seed": int(seed),
                            "query_group_count": audit["query_group_count"],
                            "max_abs_query_score_error": audit[
                                "max_abs_score_error"
                            ],
                            "prediction_mismatches": audit[
                                "prediction_mismatches"
                            ],
                            "metadata_mismatches": audit[
                                "metadata_mismatches"
                            ],
                            "reconstructed_q05_threshold": threshold_05,
                            "official_q05_threshold": official_threshold,
                            "abs_threshold_error": threshold_error,
                            "query_audit_status": audit["status"],
                            "threshold_audit_status": threshold_status,
                            "status": (
                                "PASS"
                                if audit["status"] == "PASS"
                                and threshold_status == "PASS"
                                else "FAIL"
                            ),
                        }
                    )
                    if audit["status"] != "PASS" or threshold_status != "PASS":
                        raise RuntimeError(
                            "Frozen reconstruction gate failed: {}/{}/{}/{} "
                            "score_error={} prediction_mismatches={} "
                            "metadata_mismatches={} threshold_error={}".format(
                                dataset,
                                method,
                                scorer,
                                seed,
                                audit["max_abs_score_error"],
                                audit["prediction_mismatches"],
                                audit["metadata_mismatches"],
                                threshold_error,
                            )
                        )
                    for quantile in quantiles:
                        threshold = threshold_from_known_validation(
                            scores, grouped["partition"], float(quantile)
                        )
                        detail_rows.extend(
                            _case_rows(
                                dataset,
                                method,
                                scorer,
                                seed,
                                grouped,
                                scores,
                                float(quantile),
                                threshold,
                            )
                        )
                    print(
                        "[p2] dataset={} method={} scorer={} seed={} audit=PASS".format(
                            dataset, method, scorer, seed
                        ),
                        flush=True,
                    )

    summary_rows = _summaries(detail_rows)
    detail_path = output_dir / "p2_threshold_sensitivity_detail_v1.csv"
    summary_path = output_dir / "p2_threshold_sensitivity_summary_v1.csv"
    audit_path = output_dir / "p2_cache_reconstruction_audit_v1.csv"
    _write_csv(detail_path, detail_rows)
    _write_csv(summary_path, summary_rows)
    _write_csv(audit_path, audit_rows)
    result = {
        "schema_version": "rfexp-p2-threshold-sensitivity-v1",
        "status": "PASS",
        "protocol": {
            "datasets": list(selected_datasets),
            "seeds": list(SEEDS),
            "method_scorers": [
                {"method": method, "scorer": scorer}
                for method, scorer in METHOD_SCORERS
            ],
            "known_validation_quantiles": [float(value) for value in quantiles],
            "threshold_source": "known validation groups only",
            "query_role": "reporting TAR/FAR only; never used for calibration",
            "input": "frozen group-level embeddings and native logits",
            "retraining_or_reinference": False,
        },
        "integrity": {
            "cache_load_count": int(cache_loads),
            "scorer_reconstruction_count": int(scorer_reconstructions),
            "audit_row_count": len(audit_rows),
            "audit_failures": int(
                sum(1 for row in audit_rows if row["status"] != "PASS")
            ),
            "detail_row_count": len(detail_rows),
            "summary_row_count": len(summary_rows),
            "score_tolerance": float(tolerance),
        },
        "outputs": {
            "detail_csv": detail_path.relative_to(PROJECT_ROOT).as_posix(),
            "summary_csv": summary_path.relative_to(PROJECT_ROOT).as_posix(),
            "audit_csv": audit_path.relative_to(PROJECT_ROOT).as_posix(),
        },
    }
    atomic_json(output_dir / "p2_threshold_sensitivity_v1.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="P2 validation-threshold sensitivity from frozen embeddings."
    )
    parser.add_argument("--runs-root", default="artifacts/runs")
    parser.add_argument("--output-dir", default="artifacts/results")
    parser.add_argument("--dataset", default="all", choices=("all",) + DATASETS)
    parser.add_argument(
        "--quantiles", default="0.01,0.025,0.05,0.10"
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=1e-3,
        help=(
            "Cross-machine absolute reconstruction tolerance. Predictions and "
            "metadata must still match exactly."
        ),
    )
    args = parser.parse_args()
    datasets = DATASETS if args.dataset == "all" else (args.dataset,)
    quantiles = tuple(float(value) for value in args.quantiles.split(","))
    result = run(
        PROJECT_ROOT / args.runs_root,
        PROJECT_ROOT / args.output_dir,
        datasets,
        quantiles,
        args.tolerance,
    )
    print(
        "[p2] complete: status={} audit_rows={} detail_rows={}".format(
            result["status"],
            result["integrity"]["audit_row_count"],
            result["integrity"]["detail_row_count"],
        )
    )


if __name__ == "__main__":
    main()
