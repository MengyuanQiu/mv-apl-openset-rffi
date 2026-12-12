from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENDPOINTS = (
    ("closed_set_target_acc", "known_acc"),
    ("open_set_AUROC", "auroc"),
    ("open_set_FPR95", "fpr95"),
    ("open_set_EER", "eer"),
    ("oscr", "oscr"),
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


def _relative(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def _read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return [dict(row) for row in csv.DictReader(stream)]


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        raise ValueError("Refusing to write empty P2 results")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def collect(matrix_path: Path, output_dir: Path, allow_incomplete: bool = False) -> Dict[str, Any]:
    matrix_path = matrix_path.resolve()
    output_dir = output_dir.resolve()
    matrix = _read_csv(matrix_path)
    if len(matrix) != 90:
        raise ValueError("Expected 90 frozen P2 rows, found {}".format(len(matrix)))
    detail: List[Dict[str, Any]] = []
    missing: List[str] = []
    input_paths: List[Path] = [matrix_path]
    for row in matrix:
        run_dir = PROJECT_ROOT / row["run_dir"]
        eval_path = run_dir / "eval_final/lora_multiview_eval.csv"
        oscr_path = run_dir / "eval_final/round2_oscr.json"
        if not eval_path.exists() or not oscr_path.exists():
            missing.append(row["run_dir"])
            continue
        eval_rows = _read_csv(eval_path)
        if len(eval_rows) != 1:
            raise ValueError("Expected one evaluation row: {}".format(eval_path))
        with oscr_path.open("r", encoding="utf-8") as stream:
            oscr = json.load(stream)
        eval_row = eval_rows[0]
        detail.append(
            {
                "variant_id": row["variant_id"],
                "axis": row["axis"],
                "level": row["level"],
                "heldout_view": row["heldout_view"],
                "split_id": row["split_id"],
                "seed": int(row["seed"]),
                "known_acc": float(eval_row["closed_set_target_acc"]),
                "auroc": float(eval_row["open_set_AUROC"]),
                "fpr95": float(eval_row["open_set_FPR95"]),
                "eer": float(eval_row["open_set_EER"]),
                "oscr": float(oscr["oscr"]),
                "run_dir": row["run_dir"],
            }
        )
        input_paths.extend([eval_path, oscr_path])
    if missing and not allow_incomplete:
        raise RuntimeError(
            "P2 is incomplete: {} of 90 runs are missing; first={}".format(
                len(missing), missing[0]
            )
        )

    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for row in detail:
        grouped.setdefault(str(row["variant_id"]), []).append(row)
    summary: List[Dict[str, Any]] = []
    for variant_id in sorted(grouped):
        members = sorted(grouped[variant_id], key=lambda item: str(item["heldout_view"]))
        summary_row: Dict[str, Any] = {
            "variant_id": variant_id,
            "axis": members[0]["axis"],
            "level": members[0]["level"],
            "views_completed": len(members),
        }
        for _, short_name in ENDPOINTS:
            values = np.asarray([float(item[short_name]) for item in members], dtype=np.float64)
            summary_row[short_name + "_macro_mean"] = float(np.mean(values))
            summary_row[short_name + "_view_min"] = float(np.min(values))
            summary_row[short_name + "_view_max"] = float(np.max(values))
        summary.append(summary_row)

    output_dir.mkdir(parents=True, exist_ok=True)
    detail_path = output_dir / "round2_p2_sensitivity_detail_v1.csv"
    summary_path = output_dir / "round2_p2_sensitivity_summary_v1.csv"
    if detail:
        _write_csv(detail_path, detail)
        _write_csv(summary_path, summary)
    manifest = {
        "schema_version": "round2-p2-results-v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "PASS" if len(detail) == 90 and not missing else "INCOMPLETE",
        "expected_runs": 90,
        "completed_runs": len(detail),
        "missing_runs": missing,
        "endpoints": [short for _, short in ENDPOINTS],
        "aggregation": "macro mean, minimum, and maximum across all six heldout views; one frozen seed",
        "inputs": [
            {"path": _relative(path), "sha256": _sha256(path)} for path in input_paths
        ],
        "outputs": [],
    }
    for path in (detail_path, summary_path):
        if path.exists():
            manifest["outputs"].append(
                {"path": _relative(path), "sha256": _sha256(path)}
            )
    manifest_path = output_dir / "round2_p2_results_manifest_v1.json"
    _atomic_text(manifest_path, json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect the frozen P2 sensitivity matrix.")
    parser.add_argument(
        "--matrix",
        type=Path,
        default=Path("configs/generated/round2_p2/round2_p2_matrix_v1.csv"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("Article/revision_materials/round2_results/p2"),
    )
    parser.add_argument("--allow-incomplete", action="store_true")
    args = parser.parse_args()
    manifest = collect(args.matrix, args.output_dir, args.allow_incomplete)
    print(
        "[round2-p2-collect] status={} completed={}/{}".format(
            manifest["status"], manifest["completed_runs"], manifest["expected_runs"]
        )
    )


if __name__ == "__main__":
    main()
