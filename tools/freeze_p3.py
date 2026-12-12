from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("drone", "robyns", "wisig")
METHODS = ("ce", "aopl", "mvapl", "arpl")
SEED = 42
RESULT_FILES = (
    "p3_cost_collection_v1.json",
    "p3_cost_analysis_v1.json",
    "p3_training_cost_v1.csv",
    "p3_encoder_cost_v1.csv",
    "p3_scorer_cost_v1.csv",
    "p3_failure_mode_evidence_v1.json",
    "p3_materials_analysis_v1.json",
    "p3_training_convergence_v1.csv",
    "p3_training_convergence_summary_v1.csv",
    "p3_embedding_geometry_v1.csv",
    "p3_embedding_geometry_summary_v1.csv",
    "p3_score_tail_diagnostics_v1.csv",
    "p3_score_tail_summary_v1.csv",
    "p3_target_enrollment_diagnostic_v1.json",
    "p3_target_enrollment_diagnostic_v1.csv",
    "p3_target_enrollment_diagnostic_summary_v1.csv",
)
CODE_FILES = (
    "configs/p3_cost_benchmark_v1.yaml",
    "rfexp/cost_benchmark.py",
    "tools/collect_p3_cost.py",
    "tools/analyze_p3_failure_modes.py",
    "tools/run_p3_target_enrollment_diagnostic.py",
    "tools/report_p3_cost.py",
    "tools/report_p3_materials.py",
    "tools/freeze_p3.py",
    "tests/test_p3.py",
    "scripts/run_p3_cost.ps1",
    "scripts/run_p3_diagnostics.ps1",
    "p3_unified_cost_report_v1.md",
    "p3_materials_and_failure_analysis_v1.md",
)


def _record(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            block = stream.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return {
        "path": path.relative_to(PROJECT_ROOT).as_posix(),
        "size_bytes": path.stat().st_size,
        "sha256": digest.hexdigest(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Freeze complete P3 evidence.")
    parser.add_argument(
        "--output", default="artifacts/results/p3_freeze_v1.json"
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    output = PROJECT_ROOT / args.output
    if output.exists() and not args.force:
        raise FileExistsError(output)
    cost = json.loads(
        (PROJECT_ROOT / "artifacts/results/p3_cost_collection_v1.json").read_text(
            encoding="utf-8"
        )
    )
    materials = json.loads(
        (PROJECT_ROOT / "artifacts/results/p3_materials_analysis_v1.json").read_text(
            encoding="utf-8"
        )
    )
    if cost.get("status") != "PASS" or materials.get("status") != "PASS":
        raise RuntimeError("P3 cost and diagnostic materials are not fully PASS")
    probes: List[Dict[str, Any]] = []
    for dataset in DATASETS:
        for method in METHODS:
            run_dir = (
                PROJECT_ROOT
                / "artifacts/probe_runs/p3_cost_v1"
                / dataset
                / method
                / "seed_{}".format(SEED)
            )
            benchmark = (
                PROJECT_ROOT
                / "artifacts/probe_results/p3_cost_v1"
                / "{}_{}_seed_{}.json".format(dataset, method, SEED)
            )
            probes.append(
                {
                    "dataset": dataset,
                    "method": method,
                    "seed": SEED,
                    "files": [
                        _record(run_dir / "run_manifest.json"),
                        _record(run_dir / "cost.json"),
                        _record(run_dir / "final_model.pt"),
                        _record(benchmark),
                    ],
                }
            )
    manifest = {
        "schema_version": "rfexp-p3-freeze-v1",
        "status": "frozen",
        "matrix": {
            "datasets": list(DATASETS),
            "methods": list(METHODS),
            "seed": SEED,
            "optimizer_updates": cost["optimizer_updates"],
        },
        "code_and_protocol": [
            _record(PROJECT_ROOT / path) for path in CODE_FILES
        ],
        "results": [
            _record(PROJECT_ROOT / "artifacts/results" / path)
            for path in RESULT_FILES
        ],
        "probes": probes,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".partial")
    temporary.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(output)
    print(
        "P3 freeze complete: {} probes={} files={}".format(
            output.relative_to(PROJECT_ROOT),
            len(probes),
            len(manifest["code_and_protocol"])
            + len(manifest["results"])
            + sum(len(row["files"]) for row in probes),
        )
    )


if __name__ == "__main__":
    main()
