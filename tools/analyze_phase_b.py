from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

from rfexp.config import PROJECT_ROOT
from rfexp.utils import atomic_json, write_csv


METRICS = (
    "closed_macro_acc",
    "auroc",
    "fpr95",
    "eer",
    "oscr",
    "val_calibrated_tar",
    "val_calibrated_far",
)
LOWER_IS_BETTER = {"fpr95", "eer", "val_calibrated_far"}
COMBINATIONS = (
    ("ce", "cosine"),
    ("ce", "mahalanobis"),
    ("aopl", "cosine"),
    ("arpl", "cosine"),
    ("arpl", "arpl_native"),
    ("mvapl", "cosine"),
)
SEEDS = (42, 2024, 3407)
DATASETS = ("drone", "robyns", "wisig")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def mean_std(values: Iterable[float]) -> tuple[float, float]:
    collected = list(values)
    if not collected:
        return float("nan"), float("nan")
    if len(collected) == 1:
        return collected[0], 0.0
    return statistics.mean(collected), statistics.stdev(collected)


def aggregate_metrics(rows: list[dict[str, str]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[tuple[str, str, str, int, str], float]]:
    selected = [
        row
        for row in rows
        if row["scope"] == "pooled" and row["metric"] in METRICS
    ]
    case_seed_values: dict[tuple[str, str, str, int, str, str], list[float]] = defaultdict(list)
    for row in selected:
        key = (
            row["dataset"],
            row["method"],
            row["scorer"],
            int(row["seed"]),
            row["case"],
            row["metric"],
        )
        case_seed_values[key].append(float(row["value"]))
    duplicate_cells = [key for key, values in case_seed_values.items() if len(values) != 1]
    if duplicate_cells:
        raise ValueError(f"Duplicate metric cells detected: {duplicate_cells[:3]}")

    case_seed = {key: values[0] for key, values in case_seed_values.items()}
    case_rows: list[dict[str, Any]] = []
    case_seed_group: dict[tuple[str, str, str, str, str], list[float]] = defaultdict(list)
    for (dataset, method, scorer, seed, case, metric), value in case_seed.items():
        case_seed_group[(dataset, method, scorer, case, metric)].append(value)
    for key in sorted(case_seed_group):
        dataset, method, scorer, case, metric = key
        values = case_seed_group[key]
        mean, std = mean_std(values)
        case_rows.append(
            {
                "dataset": dataset,
                "method": method,
                "scorer": scorer,
                "case": case,
                "metric": metric,
                "mean": mean,
                "std": std,
                "n_seeds": len(values),
                "minimum": min(values),
                "maximum": max(values),
            }
        )

    macro_seed_group: dict[tuple[str, str, str, int, str], list[float]] = defaultdict(list)
    for (dataset, method, scorer, seed, _case, metric), value in case_seed.items():
        macro_seed_group[(dataset, method, scorer, seed, metric)].append(value)
    macro_seed = {key: statistics.mean(values) for key, values in macro_seed_group.items()}
    method_rows: list[dict[str, Any]] = []
    method_group: dict[tuple[str, str, str, str], list[float]] = defaultdict(list)
    for (dataset, method, scorer, _seed, metric), value in macro_seed.items():
        method_group[(dataset, method, scorer, metric)].append(value)
    for key in sorted(method_group):
        dataset, method, scorer, metric = key
        values = method_group[key]
        mean, std = mean_std(values)
        method_rows.append(
            {
                "dataset": dataset,
                "method": method,
                "scorer": scorer,
                "metric": metric,
                "mean": mean,
                "std": std,
                "n_seeds": len(values),
                "minimum": min(values),
                "maximum": max(values),
                "case_count_per_seed": len(
                    [
                        1
                        for candidate in case_seed
                        if candidate[0] == dataset
                        and candidate[1] == method
                        and candidate[2] == scorer
                        and candidate[3] == SEEDS[0]
                        and candidate[5] == metric
                    ]
                ),
            }
        )
    return method_rows, case_rows, macro_seed


def paired_deltas(macro_seed: dict[tuple[str, str, str, int, str], float]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for dataset in DATASETS:
        for baseline_method, baseline_scorer in COMBINATIONS:
            if (baseline_method, baseline_scorer) == ("mvapl", "cosine"):
                continue
            for metric in METRICS:
                raw: list[float] = []
                oriented: list[float] = []
                for seed in SEEDS:
                    primary = macro_seed.get((dataset, "mvapl", "cosine", seed, metric))
                    baseline = macro_seed.get(
                        (dataset, baseline_method, baseline_scorer, seed, metric)
                    )
                    if primary is None or baseline is None:
                        continue
                    delta = primary - baseline
                    raw.append(delta)
                    oriented.append(-delta if metric in LOWER_IS_BETTER else delta)
                raw_mean, raw_std = mean_std(raw)
                improvement_mean, improvement_std = mean_std(oriented)
                rows.append(
                    {
                        "dataset": dataset,
                        "baseline_method": baseline_method,
                        "baseline_scorer": baseline_scorer,
                        "metric": metric,
                        "mvapl_minus_baseline_mean": raw_mean,
                        "mvapl_minus_baseline_std": raw_std,
                        "oriented_improvement_mean": improvement_mean,
                        "oriented_improvement_std": improvement_std,
                        "mvapl_seed_wins": sum(value > 0.0 for value in oriented),
                        "ties": sum(value == 0.0 for value in oriented),
                        "n_seeds": len(oriented),
                    }
                )
    return rows


def summarize_costs(runs_root: Path) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, float]]] = defaultdict(list)
    for cost_path in sorted(runs_root.glob("*/*/seed_*/cost.json")):
        run_dir = cost_path.parent
        manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
        cost = json.loads(cost_path.read_text(encoding="utf-8"))
        grouped[(manifest["dataset"], manifest["method"])].append(
            {
                "hours": float(cost["elapsed_seconds"]) / 3600.0,
                "seconds_per_update": float(cost["seconds_per_optimizer_update"]),
                "peak_allocated_gib": float(cost["peak_cuda_memory_bytes"]) / float(2**30),
                "peak_reserved_gib": float(cost.get("peak_cuda_memory_reserved_bytes", 0)) / float(2**30),
                "eval_seconds": float(cost.get("evaluation_inference_seconds", float("nan"))),
            }
        )
    output: list[dict[str, Any]] = []
    for (dataset, method), values in sorted(grouped.items()):
        row: dict[str, Any] = {"dataset": dataset, "method": method, "n_seeds": len(values)}
        for field in ("hours", "seconds_per_update", "peak_allocated_gib", "peak_reserved_gib", "eval_seconds"):
            finite = [item[field] for item in values if math.isfinite(item[field])]
            mean, std = mean_std(finite)
            row[f"{field}_mean"] = mean
            row[f"{field}_std"] = std
        output.append(row)
    return output


def validate_coverage(method_rows: list[dict[str, Any]]) -> dict[str, Any]:
    available = {(row["dataset"], row["method"], row["scorer"], row["metric"]) for row in method_rows}
    expected = {
        (dataset, method, scorer, metric)
        for dataset in DATASETS
        for method, scorer in COMBINATIONS
        for metric in METRICS
    }
    missing = sorted(expected - available)
    bad_seed_counts = [
        {key: row[key] for key in ("dataset", "method", "scorer", "metric", "n_seeds")}
        for row in method_rows
        if row["n_seeds"] != 3
    ]
    return {
        "status": "PASS" if not missing and not bad_seed_counts else "FAIL",
        "expected_summary_cells": len(expected),
        "observed_summary_cells": len(expected & available),
        "missing": missing,
        "bad_seed_counts": bad_seed_counts,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze Phase B ARPL and all external baselines.")
    parser.add_argument("--long-results", default="artifacts/results/external_results_long_v1.csv")
    parser.add_argument("--runs-root", default="artifacts/runs")
    parser.add_argument("--output-dir", default="artifacts/results")
    args = parser.parse_args()
    rows = read_csv(PROJECT_ROOT / args.long_results)
    method_rows, case_rows, macro_seed = aggregate_metrics(rows)
    delta_rows = paired_deltas(macro_seed)
    cost_rows = summarize_costs(PROJECT_ROOT / args.runs_root)
    coverage = validate_coverage(method_rows)
    output_dir = PROJECT_ROOT / args.output_dir
    write_csv(output_dir / "phase_b_method_summary_v1.csv", method_rows)
    write_csv(output_dir / "phase_b_case_summary_v1.csv", case_rows)
    write_csv(output_dir / "phase_b_mvapl_paired_deltas_v1.csv", delta_rows)
    write_csv(output_dir / "phase_b_cost_summary_v1.csv", cost_rows)
    report = {
        "schema_version": "rfexp-phase-b-analysis-v1",
        "coverage": coverage,
        "method_summary_rows": len(method_rows),
        "case_summary_rows": len(case_rows),
        "paired_delta_rows": len(delta_rows),
        "cost_summary_rows": len(cost_rows),
        "cost_comparability_warning": (
            "Phase A full-run timing used the legacy I/O path while ARPL used the optimized I/O path; "
            "do not interpret their elapsed-time difference as method-only computational cost."
        ),
    }
    atomic_json(output_dir / "phase_b_analysis_v1.json", report)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if coverage["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
