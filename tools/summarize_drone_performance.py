from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

from rfexp.config import PROJECT_ROOT, load_config
from rfexp.utils import atomic_json, write_csv


DEFAULT_VARIANTS = (
    "drone_w0_c1",
    "drone_w0_c256",
    "drone_w2_c256",
    "drone_w4_c256",
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize standardized Drone I/O probes.")
    parser.add_argument("--method", default="mvapl")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--config", default="configs/experiment_v1.yaml")
    parser.add_argument("--variants", nargs="*", default=list(DEFAULT_VARIANTS))
    parser.add_argument("--formal", action="store_true")
    parser.add_argument("--minimum-updates", type=int, default=100)
    parser.add_argument("--minimum-candidate-speedup", type=float, default=1.10)
    parser.add_argument(
        "--output-dir",
        default="artifacts/probe_results",
    )
    args = parser.parse_args()
    rows: list[dict[str, Any]] = []
    for variant in args.variants:
        run_dir = (
            PROJECT_ROOT
            / "artifacts/probe_runs"
            / variant
            / "drone"
            / args.method
            / f"seed_{args.seed}"
        )
        cost_path = run_dir / "cost.json"
        if not cost_path.is_file():
            raise FileNotFoundError(cost_path)
        cost = json.loads(cost_path.read_text(encoding="utf-8"))
        metrics_path = run_dir / "train_metrics.csv"
        with metrics_path.open("r", encoding="utf-8", newline="") as handle:
            final_metrics = list(csv.DictReader(handle))[-1]
        io = cost["performance_io"]
        timing = cost.get("profile_timing", {})
        elapsed = float(cost["elapsed_seconds"])
        row = {
            "variant": variant,
            "workers": int(io["loader_workers"]),
            "h5_cache_mib": int(io["h5_cache_mib"]),
            "updates": int(cost["optimizer_updates"]),
            "elapsed_seconds": elapsed,
            "seconds_per_update": float(cost["seconds_per_optimizer_update"]),
            "peak_allocated_gib": float(cost["peak_cuda_memory_bytes"]) / float(2**30),
            "peak_reserved_gib": float(cost.get("peak_cuda_memory_reserved_bytes", 0)) / float(2**30),
            "data_wait_seconds": float(timing.get("data_wait_seconds", float("nan"))),
            "forward_backward_seconds": float(timing.get("forward_backward_seconds", float("nan"))),
            "optimizer_seconds": float(timing.get("optimizer_seconds", float("nan"))),
            "final_loss": float(final_metrics["loss"]),
            "final_accuracy": float(final_metrics["accuracy"]),
        }
        row["data_wait_fraction"] = row["data_wait_seconds"] / max(elapsed, 1e-12)
        rows.append(row)
    baseline = rows[0]["seconds_per_update"]
    for row in rows:
        row["speedup_vs_first"] = baseline / max(row["seconds_per_update"], 1e-12)
    best = min(rows, key=lambda row: row["seconds_per_update"])
    config = load_config(Path(args.config))
    configured_io = config["datasets"]["drone"]["io"]
    configured_workers = int(configured_io["training_workers"])
    configured_cache = int(configured_io["h5_cache_mib"])
    configured_candidates = [
        row
        for row in rows
        if row["workers"] == configured_workers
        and row["h5_cache_mib"] == configured_cache
    ]
    if len(configured_candidates) != 1:
        raise ValueError(
            "Exactly one probe variant must match the configured Drone I/O: "
            f"workers={configured_workers}, cache={configured_cache} MiB"
        )
    candidate = configured_candidates[0]
    metric_pairs = [
        (row[key], rows[0][key])
        for row in rows
        for key in ("final_loss", "final_accuracy")
    ]
    checks = {
        "minimum_updates": all(row["updates"] >= args.minimum_updates for row in rows),
        "finite_costs": all(
            math.isfinite(row["seconds_per_update"]) and row["seconds_per_update"] > 0.0
            for row in rows
        ),
        "scientific_metrics_equal": all(
            abs(value - reference) <= 1e-7 for value, reference in metric_pairs
        ),
        "candidate_speedup": candidate["speedup_vs_first"] >= args.minimum_candidate_speedup,
        "candidate_near_best": (
            candidate["seconds_per_update"] <= best["seconds_per_update"] * 1.10
        ),
    }
    core_passed = all(value for key, value in checks.items() if key != "minimum_updates")
    formal_passed = core_passed and checks["minimum_updates"]
    status = "PASS" if args.formal and formal_passed else ("DIAGNOSTIC" if not args.formal and core_passed else "FAIL")
    report = {
        "schema_version": "rfexp-drone-performance-probe-v1",
        "status": status,
        "formal_environment": bool(args.formal),
        "baseline_variant": rows[0]["variant"],
        "best_variant": best["variant"],
        "best_speedup_vs_first": best["speedup_vs_first"],
        "candidate_variant": candidate["variant"],
        "configured_training_workers": configured_workers,
        "configured_h5_cache_mib": configured_cache,
        "checks": checks,
        "thresholds": {
            "minimum_updates": args.minimum_updates,
            "minimum_candidate_speedup": args.minimum_candidate_speedup,
            "maximum_candidate_gap_from_best": 1.10,
        },
        "rows": rows,
    }
    output_dir = PROJECT_ROOT / args.output_dir
    atomic_json(output_dir / "drone_performance_probe_v1.json", report)
    write_csv(output_dir / "drone_performance_probe_v1.csv", rows)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if status == "FAIL" or (args.formal and status != "PASS"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
