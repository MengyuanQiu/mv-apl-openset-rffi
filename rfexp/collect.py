from __future__ import annotations

import argparse
import csv
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from .config import PROJECT_ROOT, load_config, output_root
from .utils import atomic_json


def collect(config_path: Path, *, smoke: bool = False) -> tuple[Path, Path]:
    config = load_config(config_path)
    runs_root = PROJECT_ROOT / "artifacts/smoke_runs" if smoke else output_root(config)
    result_root = PROJECT_ROOT / ("artifacts/smoke_results" if smoke else "artifacts/results")
    long_rows: list[dict[str, Any]] = []
    run_registry: list[dict[str, Any]] = []
    for metrics_path in sorted(runs_root.glob("*/*/seed_*/metrics_by_domain.json")):
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        run_dir = metrics_path.parent
        evaluation_manifest_path = run_dir / "evaluation_manifest.json"
        evaluation_manifest = (
            json.loads(evaluation_manifest_path.read_text(encoding="utf-8"))
            if evaluation_manifest_path.exists()
            else {}
        )
        run_registry.append(
            {
                "dataset": metrics["dataset"],
                "method": metrics["method"],
                "seed": int(metrics["seed"]),
                "status": evaluation_manifest.get("status", "missing"),
                "run_dir": run_dir.relative_to(PROJECT_ROOT).as_posix(),
            }
        )
        for scorer, scorer_result in metrics["scorers"].items():
            for case, case_result in scorer_result["cases"].items():
                for scope, scope_result in case_result.items():
                    for metric, value in scope_result.items():
                        if isinstance(value, (int, float)):
                            long_rows.append(
                                {
                                    "dataset": metrics["dataset"],
                                    "method": metrics["method"],
                                    "seed": int(metrics["seed"]),
                                    "scorer": scorer,
                                    "case": case,
                                    "scope": scope,
                                    "metric": metric,
                                    "value": float(value),
                                }
                            )
    if not long_rows:
        raise FileNotFoundError(f"No completed evaluation metrics below {runs_root}")

    buckets: dict[tuple[str, ...], list[float]] = defaultdict(list)
    for row in long_rows:
        key = tuple(str(row[field]) for field in ("dataset", "method", "scorer", "case", "scope", "metric"))
        buckets[key].append(float(row["value"]))
    summary_rows: list[dict[str, Any]] = []
    for key, values in sorted(buckets.items()):
        summary_rows.append(
            {
                "dataset": key[0],
                "method": key[1],
                "scorer": key[2],
                "case": key[3],
                "scope": key[4],
                "metric": key[5],
                "n_seeds": len(values),
                "mean": float(np.mean(values)),
                "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
            }
        )

    result_root.mkdir(parents=True, exist_ok=True)
    long_path = result_root / "external_results_long_v1.csv"
    summary_path = result_root / "external_results_summary_v1.csv"
    for path, rows in ((long_path, long_rows), (summary_path, summary_rows)):
        temporary = path.with_suffix(path.suffix + ".partial")
        with temporary.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temporary, path)
    atomic_json(
        result_root / "collection_manifest_v1.json",
        {
            "schema_version": "rfexp-collection-v1",
            "smoke": bool(smoke),
            "runs": run_registry,
            "long_rows": len(long_rows),
            "summary_rows": len(summary_rows),
            "status": "complete",
        },
    )
    return long_path, summary_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect per-run external RF metrics into long and summary tables.")
    parser.add_argument("--config", default="configs/experiment_v1.yaml")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    long_path, summary_path = collect(Path(args.config), smoke=args.smoke)
    print(f"[collect] long: {long_path.relative_to(PROJECT_ROOT)}")
    print(f"[collect] summary: {summary_path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()

