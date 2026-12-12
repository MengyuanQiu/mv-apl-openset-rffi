from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Dict


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULT_FILES = (
    "p1_paired_bootstrap_detail_v1.csv",
    "p1_paired_bootstrap_aggregate_v1.csv",
    "p1_paired_bootstrap_v1.json",
    "p2_threshold_sensitivity_detail_v1.csv",
    "p2_threshold_sensitivity_summary_v1.csv",
    "p2_cache_reconstruction_audit_v1.csv",
    "p2_threshold_sensitivity_v1.json",
    "phase_c_p1_p2_analysis_v1.json",
)
CODE_FILES = (
    "README.md",
    "configs/analysis_phase_c_v1.yaml",
    "rfexp/bootstrap.py",
    "rfexp/cached_analysis.py",
    "rfexp/config.py",
    "rfexp/evaluate.py",
    "rfexp/metrics.py",
    "rfexp/utils.py",
    "tools/run_p1_bootstrap.py",
    "tools/run_p2_threshold_sensitivity.py",
    "tools/report_phase_c.py",
    "tools/freeze_phase_c.py",
    "tests/test_phase_c.py",
    "scripts/run_phase_c_p1_p2.ps1",
    "phase_c_p1_p2_result_report_v1.md",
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
    parser = argparse.ArgumentParser(description="Freeze Phase C P1/P2 evidence.")
    parser.add_argument(
        "--output", default="artifacts/results/phase_c_p1_p2_freeze_v1.json"
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    output = PROJECT_ROOT / args.output
    if output.exists() and not args.force:
        raise FileExistsError("Freeze manifest already exists: {}".format(args.output))
    result_root = PROJECT_ROOT / "artifacts/results"
    p1 = json.loads(
        (result_root / "p1_paired_bootstrap_v1.json").read_text(encoding="utf-8")
    )
    p2 = json.loads(
        (result_root / "p2_threshold_sensitivity_v1.json").read_text(
            encoding="utf-8"
        )
    )
    analysis = json.loads(
        (result_root / "phase_c_p1_p2_analysis_v1.json").read_text(
            encoding="utf-8"
        )
    )
    if any(payload.get("status") != "PASS" for payload in (p1, p2, analysis)):
        raise RuntimeError("P1/P2 analysis is not fully PASS")
    manifest = {
        "schema_version": "rfexp-phase-c-p1-p2-freeze-v1",
        "status": "frozen",
        "protocol": {
            "p1_replicates": p1["protocol"]["replicates"],
            "p2_quantiles": p2["protocol"]["known_validation_quantiles"],
            "datasets": p1["protocol"]["datasets"],
            "seeds": p1["protocol"]["seeds"],
        },
        "integrity": {
            "p1": p1["integrity"],
            "p2": p2["integrity"],
        },
        "code_and_protocol": [_record(PROJECT_ROOT / path) for path in CODE_FILES],
        "results": [_record(result_root / name) for name in RESULT_FILES],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".partial")
    temporary.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(output)
    print(
        "Phase C P1/P2 freeze complete: {} files={}".format(
            output.relative_to(PROJECT_ROOT),
            len(manifest["code_and_protocol"]) + len(manifest["results"]),
        )
    )


if __name__ == "__main__":
    main()
