from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PRIMARY_METRICS = (
    "closed_macro_acc",
    "auroc",
    "fpr95",
    "eer",
    "oscr",
    "val_calibrated_tar",
    "val_calibrated_far",
)


def _mean_std(values: list[float]) -> tuple[float, float]:
    if not values:
        return float("nan"), float("nan")
    if len(values) == 1:
        return values[0], 0.0
    return statistics.mean(values), statistics.stdev(values)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def summarize_costs(runs_root: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for cost_path in sorted(runs_root.glob("*/*/seed_*/cost.json")):
        run_dir = cost_path.parent
        cost = json.loads(cost_path.read_text(encoding="utf-8"))
        manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
        history = _read_csv(run_dir / "train_metrics.csv")
        final = history[-1]
        records.append(
            {
                "dataset": str(manifest["dataset"]),
                "method": str(manifest["method"]),
                "seed": int(manifest["seed"]),
                "elapsed_seconds": float(cost["elapsed_seconds"]),
                "seconds_per_optimizer_update": float(cost["seconds_per_optimizer_update"]),
                "peak_cuda_memory_gib": float(cost["peak_cuda_memory_bytes"]) / float(2**30),
                "evaluation_inference_seconds": float(cost.get("evaluation_inference_seconds", float("nan"))),
                "evaluation_signal_count": int(cost.get("evaluation_signal_count", 0)),
                "final_loss": float(final["loss"]),
                "final_accuracy": float(final["accuracy"]),
            }
        )
    return records


def print_costs(records: list[dict[str, Any]]) -> None:
    print(f"cost_run_count={len(records)}")
    for dataset in ("drone", "robyns", "wisig"):
        print(f"\n[COST] dataset={dataset}")
        for method in ("ce", "aopl", "mvapl"):
            selected = [
                record
                for record in records
                if record["dataset"] == dataset and record["method"] == method
            ]
            if not selected:
                continue
            fields = {
                "hours": [record["elapsed_seconds"] / 3600.0 for record in selected],
                "seconds_per_update": [
                    record["seconds_per_optimizer_update"] for record in selected
                ],
                "peak_gib": [record["peak_cuda_memory_gib"] for record in selected],
                "eval_seconds": [
                    record["evaluation_inference_seconds"] for record in selected
                ],
                "final_loss": [record["final_loss"] for record in selected],
                "final_accuracy": [record["final_accuracy"] for record in selected],
            }
            formatted = []
            for field, values in fields.items():
                mean, std = _mean_std(values)
                formatted.append(f"{field}={mean:.4f}+/-{std:.4f}")
            print(f"{method}: " + " ".join(formatted))

    print("\n[COST] seconds_per_update_ratio_vs_wisig")
    for method in ("ce", "aopl", "mvapl"):
        by_dataset: dict[str, float] = {}
        for dataset in ("drone", "robyns", "wisig"):
            values = [
                record["seconds_per_optimizer_update"]
                for record in records
                if record["dataset"] == dataset and record["method"] == method
            ]
            if values:
                by_dataset[dataset] = statistics.mean(values)
        if "wisig" not in by_dataset:
            continue
        base = by_dataset["wisig"]
        ratios = " ".join(
            f"{dataset}={by_dataset[dataset] / base:.2f}x"
            for dataset in ("drone", "robyns", "wisig")
            if dataset in by_dataset
        )
        print(f"{method}: {ratios}")


def summarize_metrics(long_path: Path) -> None:
    rows = _read_csv(long_path)
    filtered = [
        row
        for row in rows
        if row["scope"] == "pooled"
        and row["scorer"] == "cosine"
        and row["metric"] in PRIMARY_METRICS
    ]
    case_seed: dict[tuple[str, str, int, str], list[float]] = defaultdict(list)
    for row in filtered:
        case_seed[
            (row["dataset"], row["method"], int(row["seed"]), row["metric"])
        ].append(float(row["value"]))

    macro_seed = {
        key: statistics.mean(values)
        for key, values in case_seed.items()
    }
    print("\n[METRICS] case_macro_then_seed_mean_std")
    for dataset in ("drone", "robyns", "wisig"):
        print(f"\ndataset={dataset}")
        for method in ("ce", "aopl", "mvapl"):
            values_by_metric: dict[str, list[float]] = defaultdict(list)
            for (row_dataset, row_method, _seed, metric), value in macro_seed.items():
                if row_dataset == dataset and row_method == method:
                    values_by_metric[metric].append(value)
            fields = []
            for metric in PRIMARY_METRICS:
                mean, std = _mean_std(values_by_metric[metric])
                fields.append(f"{metric}={mean:.4f}+/-{std:.4f}")
            print(f"{method}: " + " ".join(fields))

    print("\n[METRICS] paired_delta_mvapl_minus_baseline")
    for dataset in ("drone", "robyns", "wisig"):
        print(f"\ndataset={dataset}")
        for metric in PRIMARY_METRICS:
            fields = []
            for baseline in ("ce", "aopl"):
                deltas = []
                for seed in (42, 2024, 3407):
                    primary = macro_seed.get((dataset, "mvapl", seed, metric))
                    control = macro_seed.get((dataset, baseline, seed, metric))
                    if primary is not None and control is not None:
                        deltas.append(primary - control)
                mean, std = _mean_std(deltas)
                fields.append(f"vs_{baseline}={mean:+.4f}+/-{std:.4f}")
            print(f"{metric}: " + " ".join(fields))


def main() -> None:
    parser = argparse.ArgumentParser(description="Read-only Phase A metric and cost audit.")
    parser.add_argument("--runs-root", default="artifacts/runs")
    parser.add_argument(
        "--long-results",
        default="artifacts/results/external_results_long_v1.csv",
    )
    args = parser.parse_args()
    runs_root = PROJECT_ROOT / args.runs_root
    long_path = PROJECT_ROOT / args.long_results
    print_costs(summarize_costs(runs_root))
    summarize_metrics(long_path)


if __name__ == "__main__":
    main()
