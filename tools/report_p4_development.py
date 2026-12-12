from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List

import yaml

from rfexp.config import PROJECT_ROOT
from rfexp.utils import atomic_json


VARIANTS = (
    "no_weighted_contrastive",
    "no_prototype_margin",
    "no_consistency",
    "no_augmented_ce",
    "identity_augmentation",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            chunk = stream.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _file_record(path: Path) -> Dict[str, Any]:
    return {
        "path": path.relative_to(PROJECT_ROOT).as_posix(),
        "size_bytes": path.stat().st_size,
        "sha256": _sha256(path),
    }


def _last_update(path: Path) -> int:
    with path.open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise RuntimeError("Empty training metrics: {}".format(path))
    return int(float(rows[-1]["optimizer_updates"]))


def _audit_run(variant: str) -> Dict[str, Any]:
    root = (
        PROJECT_ROOT
        / "artifacts/p4_ablation_runs"
        / variant
        / "robyns/mvapl/seed_42"
    )
    manifest_path = root / "run_manifest.json"
    environment_path = root / "environment.json"
    metrics_path = root / "metrics_by_domain.json"
    config_path = root / "resolved_config.yaml"
    checkpoint_path = root / "final_model.pt"
    curve_path = root / "train_metrics.csv"
    for path in (
        manifest_path,
        environment_path,
        metrics_path,
        config_path,
        checkpoint_path,
        curve_path,
    ):
        if not path.exists():
            raise FileNotFoundError(path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    environment = json.loads(environment_path.read_text(encoding="utf-8"))
    resolved = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "complete":
        raise RuntimeError("Incomplete run: {}".format(variant))
    if int(manifest["epochs"]) != 200 or int(manifest["updates_per_epoch"]) != 42:
        raise RuntimeError("Unexpected schedule: {}".format(variant))
    if _last_update(curve_path) != 8400:
        raise RuntimeError("Unexpected optimizer update count: {}".format(variant))
    if resolved["p4_ablation"]["variant"] != variant:
        raise RuntimeError("Resolved variant mismatch: {}".format(variant))
    if environment["torch"] != "2.1.0+cu118":
        raise RuntimeError("Unexpected torch environment: {}".format(variant))
    if "RTX 4090" not in environment["cuda_device_name"]:
        raise RuntimeError("Unexpected GPU environment: {}".format(variant))
    return {
        "variant": variant,
        "status": "PASS",
        "optimizer_updates": 8400,
        "python": environment["python"],
        "torch": environment["torch"],
        "cuda_device_name": environment["cuda_device_name"],
        "files": [
            _file_record(manifest_path),
            _file_record(config_path),
            _file_record(metrics_path),
            _file_record(curve_path),
            _file_record(checkpoint_path),
        ],
    }


def _fmt(value: float) -> str:
    return "{:.4f}".format(float(value))


def report() -> Path:
    analysis_path = (
        PROJECT_ROOT / "artifacts/results/p4_causal_development_analysis_v1.json"
    )
    detail_path = (
        PROJECT_ROOT / "artifacts/results/p4_causal_development_detail_v1.csv"
    )
    analysis = json.loads(analysis_path.read_text(encoding="utf-8"))
    if analysis.get("status") != "PASS":
        raise RuntimeError("Development analysis is not PASS")
    if analysis.get("passing_variants") != ["no_augmented_ce"]:
        raise RuntimeError(
            "Frozen selection expects no_augmented_ce as the sole passing variant"
        )
    audits = [_audit_run(variant) for variant in VARIANTS]
    selected = "no_augmented_ce"
    values = analysis["variants"]
    baseline = analysis["baseline"]

    rows: List[str] = []
    for variant in VARIANTS:
        item = values[variant]
        rows.append(
            "| {} | {} | {} | {} | {} | {} |".format(
                variant,
                _fmt(item["cross_day_closed_delta"]),
                _fmt(item["cross_day_auroc_delta"]),
                _fmt(item["cross_day_oscr_delta"]),
                _fmt(item["cross_day_margin_delta"]),
                "PASS" if item["candidate_rule_pass"] else "FAIL",
            )
        )

    lines = [
        "# P4 Development result analysis",
        "",
        "All five single-variable runs completed with the frozen 200-epoch / 8,400-update budget on the same RTX 4090 environment. The only variant satisfying the predeclared development rule is no_augmented_ce.",
        "",
        "## Robyns seed-42 raw-cosine results",
        "",
        "| Variant | Δ cross-day closed-macro | Δ fine AUROC | Δ OSCR | Δ prototype margin | Rule |",
        "|---|---:|---:|---:|---:|:---:|",
    ] + rows + [
        "",
        "Baseline: cross-day closed-macro {}, fine-unknown AUROC {}, OSCR {}, margin {}, same-day closed-macro {}.".format(
            _fmt(baseline["cross_day_closed_macro"]),
            _fmt(baseline["cross_day_auroc"]),
            _fmt(baseline["cross_day_oscr"]),
            _fmt(baseline["cross_day_margin"]),
            _fmt(baseline["same_day_closed_macro"]),
        ),
        "",
        "## Interpretation",
        "",
        "- Removing weighted positive contrastive worsens closed-set, AUROC, OSCR, and margin. The weighted contrastive term is protective rather than the observed failure source.",
        "- Removing prototype margin or consistency produces only small changes, so neither is a sufficient explanation or repair.",
        "- Removing augmented-view CE improves cross-day closed-macro by 0.0753, OSCR by 0.0255, margin by 0.0123, and improves FPR95 despite a 0.0146 AUROC reduction. Same-day closed-macro changes by only -0.0026.",
        "- Disabling all stochastic augmentation improves cross-day closed-macro by 0.0877 and margin by 0.1121, but loses 0.0335 fine-unknown AUROC and fails the rejection guardrail. Augmentation is therefore not globally harmful; forcing every augmented sample through the CE class boundary is the more specific conflict.",
        "- The intervention result is causal for this fixed Robyns seed-42 training run, but the cross-dataset and cross-seed scope remains exploratory until the 3x3 replication matrix completes.",
        "",
        "## Frozen next step",
        "",
        "Selected variant: no_augmented_ce. It will be evaluated with the standard raw-cosine scorer. Mahalanobis remains diagnostic only and must not replace cosine when judging the training repair.",
        "",
        "The next stage fills the missing eight runs so the selected candidate covers three datasets and three seeds. The scheduler permits two processes but never two concurrent Drone runs.",
    ]
    report_path = PROJECT_ROOT / "p4_development_result_analysis_v1.md"
    temporary = report_path.with_suffix(report_path.suffix + ".partial")
    temporary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    temporary.replace(report_path)

    freeze_path = PROJECT_ROOT / "artifacts/results/p4_development_freeze_v1.json"
    atomic_json(
        freeze_path,
        {
            "schema_version": "rfexp-p4-development-freeze-v1",
            "status": "frozen",
            "selected_variant": selected,
            "selection_type": "predeclared_rule_single_passing_variant",
            "selection_is_exploratory": True,
            "replication_seeds_are_not_independent_test_data": True,
            "baseline": baseline,
            "selected_metrics": values[selected],
            "attempted_variants": list(VARIANTS),
            "run_audits": audits,
            "result_files": [
                _file_record(analysis_path),
                _file_record(detail_path),
                _file_record(report_path),
                _file_record(PROJECT_ROOT / "configs/p4_mvapl_diagnosis_v1.yaml"),
                _file_record(
                    PROJECT_ROOT
                    / "configs/generated/p4_mvapl_no_augmented_ce_v1.yaml"
                ),
            ],
        },
    )
    print("[p4-development] report: {}".format(report_path.relative_to(PROJECT_ROOT)))
    print("[p4-development] freeze: {}".format(freeze_path.relative_to(PROJECT_ROOT)))
    return report_path


def verify_freeze() -> None:
    freeze_path = PROJECT_ROOT / "artifacts/results/p4_development_freeze_v1.json"
    frozen = json.loads(freeze_path.read_text(encoding="utf-8"))
    if frozen.get("status") != "frozen":
        raise RuntimeError("P4 Development is not frozen")
    records: List[Dict[str, Any]] = list(frozen["result_files"])
    for audit in frozen["run_audits"]:
        records.extend(audit["files"])
    for record in records:
        path = PROJECT_ROOT / record["path"]
        if not path.exists():
            raise FileNotFoundError(path)
        if path.stat().st_size != int(record["size_bytes"]):
            raise RuntimeError("Frozen size mismatch: {}".format(record["path"]))
        if _sha256(path) != record["sha256"]:
            raise RuntimeError("Frozen SHA256 mismatch: {}".format(record["path"]))
    print(
        "[p4-development] freeze verification PASS: {} files".format(len(records))
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Report or verify P4 Development freeze.")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        verify_freeze()
    else:
        report()


if __name__ == "__main__":
    main()
