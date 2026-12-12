from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple


PROJECT_ROOT = Path(__file__).resolve().parents[1]

EVIDENCE: Sequence[Tuple[str, str, str, str]] = (
    (
        "formal_external",
        "Phase A formal CE/AOPL/MV-APL freeze",
        "artifacts/results/phase_a_freeze_v1.json",
        "contemporaneous freeze manifest",
    ),
    (
        "formal_external",
        "Phase B ARPL and performance freeze",
        "artifacts/results/phase_b_freeze_v1.json",
        "contemporaneous freeze manifest",
    ),
    (
        "formal_external_analysis",
        "Phase C P1/P2 analysis freeze",
        "artifacts/results/phase_c_p1_p2_freeze_v1.json",
        "contemporaneous analysis freeze manifest",
    ),
    (
        "post_freeze_diagnostic",
        "P4 development diagnostic freeze",
        "artifacts/results/p4_development_freeze_v1.json",
        "post-freeze diagnostic manifest",
    ),
    (
        "post_freeze_diagnostic",
        "P4 confirmation diagnostic freeze",
        "artifacts/results/p4_confirmation_freeze_v1.json",
        "post-freeze diagnostic manifest",
    ),
    (
        "post_freeze_diagnostic",
        "P5 fixed midpoint config manifest",
        "artifacts/results/p5_config_manifest_v1.json",
        "post-freeze diagnostic configuration record",
    ),
    (
        "post_freeze_diagnostic",
        "P5 sensitivity analysis",
        "artifacts/results/p5_ce_aug_screen_analysis_v1.json",
        "post-freeze diagnostic result record",
    ),
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            block = stream.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def _json_metadata(path: Path) -> Dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return {"schema_version": None, "status": None}
    if not isinstance(payload, dict):
        return {"schema_version": None, "status": None}
    return {
        "schema_version": payload.get("schema_version"),
        "status": payload.get("status"),
    }


def build_index(project_root: Path = PROJECT_ROOT) -> Dict[str, Any]:
    records: List[Dict[str, Any]] = []
    for phase, label, relative, evidence_role in EVIDENCE:
        path = project_root / relative
        if not path.is_file():
            raise FileNotFoundError("Missing chronology evidence: {}".format(relative))
        metadata = _json_metadata(path)
        records.append(
            {
                "phase": phase,
                "label": label,
                "path": Path(relative).as_posix(),
                "evidence_role": evidence_role,
                "sha256": _sha256(path),
                "size_bytes": path.stat().st_size,
                "filesystem_mtime_utc": datetime.fromtimestamp(
                    path.stat().st_mtime, tz=timezone.utc
                ).isoformat(),
                "schema_version": metadata["schema_version"],
                "status": metadata["status"],
            }
        )

    formal_times = [
        record["filesystem_mtime_utc"]
        for record in records
        if record["phase"] in ("formal_external", "formal_external_analysis")
    ]
    diagnostic_times = [
        record["filesystem_mtime_utc"]
        for record in records
        if record["phase"] == "post_freeze_diagnostic"
    ]
    timestamp_order_consistent = max(formal_times) < min(diagnostic_times)
    return {
        "schema_version": "round2-experiment-chronology-audit-index-v1",
        "status": "PASS" if timestamp_order_consistent else "REVIEW",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "artifact_role": "derived audit index; not a preregistration or primary timestamp authority",
        "supported_statement": (
            "The catalogued formal benchmark freeze/analysis artifacts precede the "
            "catalogued P4/P5 diagnostic artifacts in the preserved workspace record. "
            "P4/P5 are treated as post-freeze diagnostics and did not replace formal benchmark outputs."
        ),
        "limitations": [
            "This file was generated retrospectively and only indexes pre-existing artifacts.",
            "Filesystem modification times are supporting metadata and can change during copying or restoration.",
            "Ordering claims must be traced to the listed contemporaneous manifests, hashes, logs, summaries, and notes.",
            "The index does not claim retrospective preregistration of P4/P5 rules.",
        ],
        "checks": {
            "all_evidence_present": True,
            "filesystem_timestamp_order_consistent": timestamp_order_consistent,
        },
        "evidence": records,
    }


def render_markdown(index: Mapping[str, Any]) -> str:
    lines = [
        "# Experiment chronology audit index",
        "",
        "This document is a derived index of pre-existing evidence. It is not a preregistration and does not make filesystem timestamps the primary provenance authority.",
        "",
        "## Supported statement",
        "",
        str(index["supported_statement"]),
        "",
        "## Evidence",
        "",
        "| Phase | Artifact | Existing role | Schema/status | SHA-256 | Filesystem mtime (UTC) |",
        "|---|---|---|---|---|---|",
    ]
    for record in index["evidence"]:
        schema_status = "{} / {}".format(record["schema_version"], record["status"])
        lines.append(
            "| {} | `{}` | {} | {} | `{}` | {} |".format(
                record["phase"],
                record["path"],
                record["evidence_role"],
                schema_status,
                record["sha256"],
                record["filesystem_mtime_utc"],
            )
        )
    lines.extend(["", "## Limitations", ""])
    lines.extend("- {}".format(item) for item in index["limitations"])
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the round-2 chronology audit index.")
    parser.add_argument(
        "--json-output",
        type=Path,
        default=Path("artifacts/results/experiment_chronology_v1.json"),
    )
    parser.add_argument(
        "--report-output",
        type=Path,
        default=Path("Article/revision_materials/experiment_chronology_audit_v1.md"),
    )
    args = parser.parse_args()
    index = build_index(PROJECT_ROOT)
    _atomic_text(args.json_output, json.dumps(index, indent=2, ensure_ascii=False) + "\n")
    _atomic_text(args.report_output, render_markdown(index))
    print("[round2-p0] status={}".format(index["status"]))


if __name__ == "__main__":
    main()
