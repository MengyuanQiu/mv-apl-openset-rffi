from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping

import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def deep_update(base: Mapping[str, Any], override: Mapping[str, Any]) -> Dict[str, Any]:
    result = copy.deepcopy(dict(base))
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_update(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def load_yaml(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        value = yaml.safe_load(stream)
    if not isinstance(value, dict):
        raise ValueError("Expected YAML mapping: {}".format(path))
    return value


def read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return [dict(row) for row in csv.DictReader(stream)]


def canonical_method(config: Mapping[str, Any]) -> Dict[str, Any]:
    methods = [item for item in config["methods"] if item["name"] == "A5_mv_aug_positive_weighted"]
    if len(methods) != 1:
        raise ValueError("Expected one A5 method")
    method = deep_update(config["defaults"], methods[0])
    method["name"] = methods[0]["name"]
    method["method_type"] = methods[0].get("method_type", methods[0]["name"])
    return method


def audit(matrix_path: Path, output_path: Path) -> Dict[str, Any]:
    matrix_path = matrix_path.resolve()
    rows = read_csv(matrix_path)
    if len(rows) != 90:
        raise ValueError("Expected 90 matrix rows")
    failures = []
    checked_files = [matrix_path]
    for row in rows:
        run_dir = ROOT / row["run_dir"]
        config_path = ROOT / row["config_path"]
        expected_config = load_yaml(config_path)
        expected_method = canonical_method(expected_config)
        expected_views = ["residential"] + [view for view in "ABCDEF" if view != row["heldout_view"]]
        expected_method.setdefault("pv_sipl", {})["view_vocab"] = expected_views
        paths = {
            "resolved": run_dir / "resolved_config.yaml",
            "summary": run_dir / "summary.json",
            "history": run_dir / "history.csv",
            "checkpoint": run_dir / "final_model.pt",
            "eval": run_dir / "eval_final/lora_multiview_eval.csv",
            "oscr": run_dir / "eval_final/round2_oscr.json",
        }
        missing = [name for name, path in paths.items() if not path.exists()]
        if missing:
            failures.append({"run_dir": row["run_dir"], "reason": "missing", "items": missing})
            continue
        resolved = load_yaml(paths["resolved"])
        summary = json.loads(paths["summary"].read_text(encoding="utf-8"))
        history = read_csv(paths["history"])
        evaluation = read_csv(paths["eval"])
        oscr = json.loads(paths["oscr"].read_text(encoding="utf-8"))
        checks = {
            "method_config": resolved.get("method_cfg") == expected_method,
            "split": resolved.get("split_id") == "s0" and summary.get("split_id") == "s0",
            "heldout": resolved.get("heldout_view") == row["heldout_view"] and summary.get("heldout_view") == row["heldout_view"],
            "seed": int(resolved.get("seed", -1)) == 42 and int(summary.get("seed", -1)) == 42,
            "views": resolved.get("train_views") == expected_views,
            "epochs": len(history) == 200 and int(float(history[-1]["epoch"])) == 200 and int(summary.get("final_epoch", -1)) == 200,
            "eval_row": len(evaluation) == 1 and evaluation[0].get("heldout_view") == row["heldout_view"],
            "oscr_row": oscr.get("status") == "PASS" and oscr.get("heldout_view") == row["heldout_view"],
            "finite_endpoints": len(evaluation) == 1 and all(np.isfinite(float(evaluation[0][key])) for key in ("closed_set_target_acc", "open_set_AUROC", "open_set_FPR95", "open_set_EER")) and np.isfinite(float(oscr.get("oscr", float("nan")))),
        }
        failed = [name for name, passed in checks.items() if not passed]
        if failed:
            failures.append({"run_dir": row["run_dir"], "reason": "contract", "items": failed})
        checked_files.extend(paths.values())
    result = {
        "schema_version": "round2-p2-run-audit-v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "PASS" if not failures else "FAIL",
        "expected_runs": 90,
        "audited_runs": 90 - len([item for item in failures if item["reason"] == "missing"]),
        "failure_count": len(failures),
        "failures": failures,
        "checks": ["method_config", "split", "heldout", "seed", "train_views", "epochs", "eval_identity", "oscr_identity", "finite_endpoints"],
        "matrix": {"path": matrix_path.relative_to(ROOT).as_posix(), "sha256": sha256(matrix_path)},
        "checked_file_count": len(checked_files),
    }
    output_path = output_path.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".partial")
    temporary.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(output_path)
    if failures:
        raise RuntimeError("P2 run audit failed for {} runs".format(len(failures)))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--matrix", type=Path, default=Path("configs/generated/round2_p2/round2_p2_matrix_v1.csv"))
    parser.add_argument("--output", type=Path, default=Path("Article/revision_materials/round2_results/p2/round2_p2_run_audit_v1.json"))
    args = parser.parse_args()
    result = audit(args.matrix, args.output)
    print("[round2-p2-audit] status={} runs={} files={}".format(result["status"], result["audited_runs"], result["checked_file_count"]))


if __name__ == "__main__":
    main()
