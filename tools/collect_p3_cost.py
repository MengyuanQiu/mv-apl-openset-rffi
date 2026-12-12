from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("drone", "robyns", "wisig")
METHODS = ("ce", "aopl", "mvapl", "arpl")


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        raise ValueError("Refusing to write empty CSV: {}".format(path))
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _read(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def collect(
    probe_name: str, seed: int, expected_updates: int, output_dir: Path
) -> Dict[str, Any]:
    training_rows: List[Dict[str, Any]] = []
    encoder_rows: List[Dict[str, Any]] = []
    scorer_rows: List[Dict[str, Any]] = []
    environments = set()
    for dataset in DATASETS:
        for method in METHODS:
            run_dir = (
                PROJECT_ROOT
                / "artifacts/probe_runs"
                / probe_name
                / dataset
                / method
                / "seed_{}".format(seed)
            )
            cost = _read(run_dir / "cost.json")
            manifest = _read(run_dir / "run_manifest.json")
            benchmark = _read(
                PROJECT_ROOT
                / "artifacts/probe_results/p3_cost_v1"
                / "{}_{}_seed_{}.json".format(dataset, method, seed)
            )
            if int(cost["optimizer_updates"]) != int(expected_updates):
                raise ValueError(
                    "Unexpected update count for {}/{}".format(dataset, method)
                )
            if manifest.get("status") != "complete" or not manifest.get("probe"):
                raise ValueError(
                    "Training probe is not complete: {}/{}".format(dataset, method)
                )
            effective_anchors = (
                int(manifest["classes_per_microbatch"])
                * int(manifest["anchors_per_class"])
                * int(manifest["gradient_accumulation"])
            )
            if effective_anchors != 96:
                raise ValueError(
                    "Effective anchors differ from 96: {}/{}={}".format(
                        dataset, method, effective_anchors
                    )
                )
            if benchmark.get("status") != "PASS":
                raise ValueError(
                    "Encoder/scorer benchmark failed: {}/{}".format(
                        dataset, method
                    )
                )
            env = benchmark["environment"]
            environments.add(
                (
                    str(env.get("python")),
                    str(env.get("torch")),
                    str(env.get("cuda_runtime")),
                    str(env.get("cuda_device_name")),
                )
            )
            profile = cost.get("profile_timing", {})
            updates = int(cost["optimizer_updates"])
            training_rows.append(
                {
                    "dataset": dataset,
                    "method": method,
                    "seed": int(seed),
                    "optimizer_updates": updates,
                    "effective_anchors_per_update": effective_anchors,
                    "parameters": int(cost["parameters"]),
                    "seconds_per_update": float(
                        cost["seconds_per_optimizer_update"]
                    ),
                    "data_wait_seconds_per_update": float(
                        profile.get("data_wait_seconds", 0.0)
                    )
                    / updates,
                    "forward_backward_seconds_per_update": float(
                        profile.get("forward_backward_seconds", 0.0)
                    )
                    / updates,
                    "optimizer_seconds_per_update": float(
                        profile.get("optimizer_seconds", 0.0)
                    )
                    / updates,
                    "peak_allocated_mib": float(
                        cost["peak_cuda_memory_bytes"]
                    )
                    / float(2**20),
                    "peak_reserved_mib": float(
                        cost["peak_cuda_memory_reserved_bytes"]
                    )
                    / float(2**20),
                    "h5_cache_mib": int(
                        cost["performance_io"]["h5_cache_mib"]
                    ),
                    "loader_workers": int(
                        cost["performance_io"]["loader_workers"]
                    ),
                }
            )
            encoder = benchmark["encoder_inference"]
            encoder_rows.append(
                {
                    "dataset": dataset,
                    "method": method,
                    "seed": int(seed),
                    "parameters": int(benchmark["parameters"]),
                    "logical_signal_count": int(
                        encoder["logical_signal_count"]
                    ),
                    "batch_size": int(encoder["batch_size"]),
                    "signals_per_second": float(
                        encoder["signals_per_second"]
                    ),
                    "milliseconds_per_signal": float(
                        encoder["milliseconds_per_signal"]
                    ),
                    "peak_allocated_mib": float(
                        encoder["peak_cuda_memory_allocated_bytes"]
                    )
                    / float(2**20),
                    "peak_reserved_mib": float(
                        encoder["peak_cuda_memory_reserved_bytes"]
                    )
                    / float(2**20),
                }
            )
            scorer = benchmark["scorer_only"]
            for scorer_name, timing in scorer["scorers"].items():
                fit = timing.get("fit_covariance", timing.get("fit_class_means"))
                scorer_rows.append(
                    {
                        "dataset": dataset,
                        "method": method,
                        "scorer": scorer_name,
                        "seed": int(seed),
                        "backend": scorer["backend"],
                        "known_classes": int(scorer["known_class_count"]),
                        "embedding_dim": int(scorer["embedding_dim"]),
                        "logical_group_count": int(
                            scorer["logical_group_count"]
                        ),
                        "score_median_seconds": float(
                            timing["median_seconds"]
                        ),
                        "score_groups_per_second": float(
                            timing["groups_per_second"]
                        ),
                        "fit_median_seconds": (
                            float(fit["median_seconds"])
                            if fit is not None
                            else 0.0
                        ),
                        "timed_repeats": int(timing["repeats"]),
                    }
                )
    if len(environments) != 1:
        raise ValueError("P3 environment changed across matrix: {}".format(environments))
    ce_lookup = {
        row["dataset"]: float(row["seconds_per_update"])
        for row in training_rows
        if row["method"] == "ce"
    }
    for row in training_rows:
        row["seconds_per_update_relative_to_ce"] = float(
            row["seconds_per_update"]
        ) / ce_lookup[row["dataset"]]
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(output_dir / "p3_training_cost_v1.csv", training_rows)
    _write_csv(output_dir / "p3_encoder_cost_v1.csv", encoder_rows)
    _write_csv(output_dir / "p3_scorer_cost_v1.csv", scorer_rows)
    result = {
        "schema_version": "rfexp-p3-cost-collection-v1",
        "status": "PASS",
        "probe_name": probe_name,
        "seed": int(seed),
        "optimizer_updates": int(expected_updates),
        "matrix": {
            "datasets": list(DATASETS),
            "methods": list(METHODS),
            "run_count": len(training_rows),
        },
        "integrity": {
            "environment_count": len(environments),
            "effective_anchors_per_update": 96,
            "training_row_count": len(training_rows),
            "encoder_row_count": len(encoder_rows),
            "scorer_row_count": len(scorer_rows),
            "legacy_timing_excluded": True,
        },
        "environment": {
            "python": list(environments)[0][0],
            "torch": list(environments)[0][1],
            "cuda_runtime": list(environments)[0][2],
            "cuda_device_name": list(environments)[0][3],
        },
        "outputs": {
            "training": "artifacts/results/p3_training_cost_v1.csv",
            "encoder": "artifacts/results/p3_encoder_cost_v1.csv",
            "scorer": "artifacts/results/p3_scorer_cost_v1.csv",
        },
    }
    temporary = output_dir / "p3_cost_collection_v1.json.partial"
    temporary.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(output_dir / "p3_cost_collection_v1.json")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect formal P3 cost probes.")
    parser.add_argument("--probe-name", default="p3_cost_v1")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--expected-updates", type=int, default=200)
    parser.add_argument("--output-dir", default="artifacts/results")
    args = parser.parse_args()
    result = collect(
        args.probe_name,
        args.seed,
        args.expected_updates,
        PROJECT_ROOT / args.output_dir,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
