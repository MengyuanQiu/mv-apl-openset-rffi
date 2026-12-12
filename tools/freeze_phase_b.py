from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("drone", "robyns", "wisig")
SEEDS = (42, 2024, 3407)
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
RESULT_FILES = (
    "run_validation_v1.json",
    "collection_manifest_v1.json",
    "external_results_long_v1.csv",
    "external_results_summary_v1.csv",
    "phase_b_analysis_v1.json",
    "phase_b_method_summary_v1.csv",
    "phase_b_case_summary_v1.csv",
    "phase_b_mvapl_paired_deltas_v1.csv",
    "phase_b_cost_summary_v1.csv",
)
CODE_PATTERNS = (
    "rfexp/*.py",
    "tools/analyze_phase_b.py",
    "configs/experiment_v1.yaml",
    "configs/training_environment_lock_v1.yaml",
    "scripts/run_arpl.ps1",
    "scripts/run_arpl_parallel.ps1",
    "scripts/invoke_training_child.ps1",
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
    if not path.is_file():
        raise FileNotFoundError(path)
    return {
        "path": path.relative_to(PROJECT_ROOT).as_posix(),
        "size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Freeze completed 9-run ARPL Phase B evidence.")
    parser.add_argument("--output", default="artifacts/results/phase_b_freeze_v1.json")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    output = PROJECT_ROOT / args.output
    if output.exists() and not args.force:
        raise FileExistsError(f"Freeze manifest already exists: {args.output}")

    validation_path = PROJECT_ROOT / "artifacts/results/run_validation_v1.json"
    validation = json.loads(validation_path.read_text(encoding="utf-8"))
    if validation.get("status") != "PASS":
        raise RuntimeError("Formal run validation is not PASS")
    expected = {(dataset, "arpl", seed) for dataset in DATASETS for seed in SEEDS}
    actual = {
        (str(run["dataset"]), str(run["method"]), int(run["seed"]))
        for run in validation.get("runs", [])
        if run.get("method") == "arpl"
    }
    if actual != expected:
        raise RuntimeError(
            f"Phase B matrix mismatch: missing={sorted(expected - actual)} "
            f"extra={sorted(actual - expected)}"
        )

    runs = []
    for dataset, method, seed in sorted(expected):
        run_dir = PROJECT_ROOT / "artifacts/runs" / dataset / method / f"seed_{seed}"
        runs.append(
            {
                "dataset": dataset,
                "method": method,
                "seed": seed,
                "run_dir": run_dir.relative_to(PROJECT_ROOT).as_posix(),
                "files": [file_record(run_dir / name) for name in RUN_FILES],
            }
        )

    code_files = []
    seen = set()
    for pattern in CODE_PATTERNS:
        for path in sorted(PROJECT_ROOT.glob(pattern)):
            if path.is_file() and path not in seen:
                code_files.append(file_record(path))
                seen.add(path)
    result_root = PROJECT_ROOT / "artifacts/results"
    manifest = {
        "schema_version": "rfexp-phase-b-freeze-v1",
        "status": "frozen",
        "run_count": len(runs),
        "matrix": {"datasets": list(DATASETS), "method": "arpl", "seeds": list(SEEDS)},
        "validation": {
            "status": validation["status"],
            "formal_run_count": len(validation.get("runs", [])),
        },
        "code_and_config": code_files,
        "results": [file_record(result_root / name) for name in RESULT_FILES],
        "runs": runs,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".partial")
    temporary.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(output)
    print(f"Phase B freeze complete: {output.relative_to(PROJECT_ROOT)}")
    run_file_count = sum(len(run["files"]) for run in runs)
    print("runs={} run_files={}".format(len(runs), run_file_count))


if __name__ == "__main__":
    main()
