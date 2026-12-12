from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import h5py
import torch

from .config import PROJECT_ROOT, load_config, output_root
from .utils import atomic_json


REQUIRED_FILES = (
    "resolved_config.yaml",
    "run_manifest.json",
    "environment.json",
    "train_metrics.csv",
    "final_model.pt",
    "embeddings.h5",
    "scores_by_domain.csv",
    "metrics_by_domain.json",
    "evaluation_manifest.json",
    "cost.json",
)
BOUNDED_METRICS = {
    "closed_acc",
    "closed_macro_acc",
    "auroc",
    "aupr_known",
    "fpr95",
    "eer",
    "tar_at_far_1pct",
    "tar_at_far_5pct",
    "tar_at_far_10pct",
    "val_calibrated_tar",
    "val_calibrated_frr",
    "val_calibrated_far",
    "oscr",
}


def _walk_metrics(value: Any, path: str, failures: list[str]) -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            _walk_metrics(child, f"{path}.{key}" if path else str(key), failures)
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _walk_metrics(child, f"{path}[{index}]", failures)
    elif isinstance(value, (int, float)):
        if not math.isfinite(float(value)):
            failures.append(f"non-finite metric: {path}={value}")
        metric_name = path.rsplit(".", 1)[-1]
        if metric_name in BOUNDED_METRICS and not 0.0 <= float(value) <= 1.0:
            failures.append(f"metric outside [0,1]: {path}={value}")


def validate_run(run_dir: Path) -> dict[str, Any]:
    failures: list[str] = []
    for name in REQUIRED_FILES:
        if not (run_dir / name).is_file():
            failures.append(f"missing file: {name}")
    if failures:
        return {"run_dir": run_dir.relative_to(PROJECT_ROOT).as_posix(), "status": "FAIL", "failures": failures}

    run_manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    evaluation_manifest = json.loads((run_dir / "evaluation_manifest.json").read_text(encoding="utf-8"))
    metrics = json.loads((run_dir / "metrics_by_domain.json").read_text(encoding="utf-8"))
    if run_manifest.get("status") != "complete":
        failures.append("run manifest is not complete")
    if evaluation_manifest.get("status") != "complete":
        failures.append("evaluation manifest is not complete")
    for field in ("dataset", "method", "seed"):
        values = {run_manifest.get(field), evaluation_manifest.get(field), metrics.get(field)}
        if len(values) != 1:
            failures.append(f"{field} differs across manifests/metrics: {values}")
    if not metrics.get("scorers"):
        failures.append("metrics contain no scorer")
    for scorer, scorer_result in metrics.get("scorers", {}).items():
        if not scorer_result.get("cases"):
            failures.append(f"scorer has no domain case: {scorer}")
    _walk_metrics(metrics, "", failures)

    with (run_dir / "train_metrics.csv").open("r", encoding="utf-8-sig", newline="") as stream:
        train_rows = list(csv.DictReader(stream))
    if not train_rows:
        failures.append("empty train_metrics.csv")
    for row_index, row in enumerate(train_rows):
        for field, value in row.items():
            try:
                numeric = float(value)
            except (TypeError, ValueError):
                failures.append(f"non-numeric train metric row={row_index} field={field}: {value!r}")
                continue
            if not math.isfinite(numeric):
                failures.append(f"non-finite train metric row={row_index} field={field}")

    with h5py.File(run_dir / "embeddings.h5", "r") as handle:
        if not bool(handle.attrs.get("complete", False)):
            failures.append("embeddings.h5 is not complete")
        required = {"features", "label", "group_id", "device_id", "device_role", "domain_id", "partition", "sample_count"}
        missing = required - set(handle.keys())
        if missing:
            failures.append(f"embeddings.h5 missing datasets: {sorted(missing)}")
        elif handle["features"].shape[0] != handle["label"].shape[0]:
            failures.append("embedding/label row mismatch")
        if "features" in handle and handle["features"].shape[1] <= 0:
            failures.append("invalid embedding dimension")

    with (run_dir / "scores_by_domain.csv").open("r", encoding="utf-8-sig", newline="") as stream:
        score_rows = list(csv.DictReader(stream))
    if not score_rows:
        failures.append("empty scores_by_domain.csv")
    for row_index, row in enumerate(score_rows):
        try:
            score = float(row["knownness_score"])
        except (KeyError, ValueError):
            failures.append(f"invalid knownness score at row {row_index}")
            continue
        if not math.isfinite(score):
            failures.append(f"non-finite knownness score at row {row_index}")

    checkpoint = torch.load(run_dir / "final_model.pt", map_location="cpu")
    for field in ("dataset", "method", "seed"):
        if checkpoint.get(field) != run_manifest.get(field):
            failures.append(f"checkpoint {field} differs from run manifest")
    if not checkpoint.get("model_state"):
        failures.append("checkpoint has no model state")
    return {
        "run_dir": run_dir.relative_to(PROJECT_ROOT).as_posix(),
        "dataset": run_manifest.get("dataset"),
        "method": run_manifest.get("method"),
        "seed": run_manifest.get("seed"),
        "status": "PASS" if not failures else "FAIL",
        "failures": failures,
        "train_epochs": len(train_rows),
        "score_rows": len(score_rows),
        "scorers": sorted(metrics.get("scorers", {})),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate rfexp run artifacts and numeric contracts.")
    parser.add_argument("--config", default="configs/experiment_v1.yaml")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    config = load_config(Path(args.config))
    runs_root = PROJECT_ROOT / "artifacts/smoke_runs" if args.smoke else output_root(config)
    run_dirs = sorted(path.parent for path in runs_root.glob("*/*/seed_*/metrics_by_domain.json"))
    if not run_dirs:
        raise FileNotFoundError(f"No evaluated runs below {runs_root}")
    results = [validate_run(path) for path in run_dirs]
    report = {
        "schema_version": "rfexp-run-validation-v1",
        "smoke": bool(args.smoke),
        "status": "PASS" if all(result["status"] == "PASS" for result in results) else "FAIL",
        "runs": results,
    }
    report_root = PROJECT_ROOT / ("artifacts/smoke_results" if args.smoke else "artifacts/results")
    atomic_json(report_root / "run_validation_v1.json", report)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if report["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()

