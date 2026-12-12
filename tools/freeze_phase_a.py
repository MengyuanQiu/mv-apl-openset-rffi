from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_DATASETS = ("drone", "robyns", "wisig")
EXPECTED_METHODS = ("ce", "aopl", "mvapl")
EXPECTED_SEEDS = (42, 2024, 3407)
RUN_FILES = (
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
CODE_PATTERNS = (
    "rfexp/*.py",
    "configs/experiment_v1.yaml",
    "configs/training_environment_lock_v1.yaml",
    "requirements-train-py38.txt",
    "requirements-lock-py38-cu118.txt",
    "scripts/run_phase_a.ps1",
    "scripts/evaluate_phase_a.ps1",
)


def sha256_file(path: Path, block_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            block = stream.read(block_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def file_record(path: Path) -> dict[str, Any]:
    return {
        "path": path.relative_to(PROJECT_ROOT).as_posix(),
        "size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Freeze the completed 27-run Phase A evidence.")
    parser.add_argument(
        "--output",
        default="artifacts/results/phase_a_freeze_v1.json",
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    output = PROJECT_ROOT / args.output
    if output.exists() and not args.force:
        raise FileExistsError(f"Freeze manifest already exists: {args.output}")

    validation_path = PROJECT_ROOT / "artifacts/results/run_validation_v1.json"
    validation = json.loads(validation_path.read_text(encoding="utf-8"))
    if validation.get("status") != "PASS":
        raise RuntimeError("Phase A run validation is not PASS")
    expected = {
        (dataset, method, seed)
        for dataset in EXPECTED_DATASETS
        for method in EXPECTED_METHODS
        for seed in EXPECTED_SEEDS
    }
    actual = {
        (str(run["dataset"]), str(run["method"]), int(run["seed"]))
        for run in validation.get("runs", [])
        if run.get("method") in EXPECTED_METHODS
    }
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise RuntimeError(f"Phase A matrix mismatch: missing={missing}, extra={extra}")

    runs = []
    for dataset, method, seed in sorted(expected):
        run_dir = PROJECT_ROOT / "artifacts/runs" / dataset / method / f"seed_{seed}"
        files = []
        for name in RUN_FILES:
            path = run_dir / name
            if not path.is_file():
                raise FileNotFoundError(path)
            files.append(file_record(path))
        runs.append(
            {
                "dataset": dataset,
                "method": method,
                "seed": seed,
                "run_dir": run_dir.relative_to(PROJECT_ROOT).as_posix(),
                "files": files,
            }
        )

    code_files = []
    seen = set()
    for pattern in CODE_PATTERNS:
        for path in sorted(PROJECT_ROOT.glob(pattern)):
            if path.is_file() and path not in seen:
                code_files.append(file_record(path))
                seen.add(path)

    result_files = [
        file_record(PROJECT_ROOT / "artifacts/results/run_validation_v1.json"),
        file_record(PROJECT_ROOT / "artifacts/results/collection_manifest_v1.json"),
        file_record(PROJECT_ROOT / "artifacts/results/external_results_long_v1.csv"),
        file_record(PROJECT_ROOT / "artifacts/results/external_results_summary_v1.csv"),
    ]
    manifest = {
        "schema_version": "rfexp-phase-a-freeze-v1",
        "status": "frozen",
        "run_count": len(runs),
        "matrix": {
            "datasets": list(EXPECTED_DATASETS),
            "methods": list(EXPECTED_METHODS),
            "seeds": list(EXPECTED_SEEDS),
        },
        "validation": {
            "status": validation["status"],
            "schema_version": validation["schema_version"],
        },
        "code_and_config": code_files,
        "results": result_files,
        "runs": runs,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".partial")
    temporary.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(output)
    print(f"Phase A freeze complete: {output.relative_to(PROJECT_ROOT)}")
    print(f"runs={len(runs)} run_files={sum(len(run['files']) for run in runs)}")


if __name__ == "__main__":
    main()
