from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any, DefaultDict, Dict, List, Tuple

import numpy as np
import torch

from rfexp.config import PROJECT_ROOT
from rfexp.evaluate import _class_means
from rfexp.utils import atomic_json
from tools.run_p4_posthoc_geometry import load_grouped


DATASETS = ("drone", "robyns", "wisig")
SEEDS = (42, 2024, 3407)
VARIANT = "no_augmented_ce"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            chunk = stream.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _record(path: Path) -> Dict[str, Any]:
    return {
        "path": path.relative_to(PROJECT_ROOT).as_posix(),
        "size_bytes": path.stat().st_size,
        "sha256": _sha256(path),
    }


def _run_dir(dataset: str, seed: int, candidate: bool) -> Path:
    if candidate:
        return (
            PROJECT_ROOT
            / "artifacts/p4_ablation_runs"
            / VARIANT
            / dataset
            / "mvapl"
            / "seed_{}".format(seed)
        )
    return PROJECT_ROOT / "artifacts/runs" / dataset / "mvapl" / "seed_{}".format(seed)


def _audit_candidate_run(dataset: str, seed: int) -> Dict[str, Any]:
    root = _run_dir(dataset, seed, True)
    paths = [
        root / "run_manifest.json",
        root / "resolved_config.yaml",
        root / "metrics_by_domain.json",
        root / "train_metrics.csv",
        root / "final_model.pt",
    ]
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(path)
    manifest = json.loads(paths[0].read_text(encoding="utf-8"))
    if manifest.get("status") != "complete":
        raise RuntimeError("Incomplete candidate run: {}/{}".format(dataset, seed))
    if int(manifest["epochs"]) != 200 or int(manifest["updates_per_epoch"]) != 42:
        raise RuntimeError("Candidate schedule mismatch: {}/{}".format(dataset, seed))
    return {
        "dataset": dataset,
        "seed": seed,
        "status": "PASS",
        "files": [_record(path) for path in paths],
    }


def _head_direction_rows() -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for seed in SEEDS:
        for label, candidate in (("original", False), (VARIANT, True)):
            root = _run_dir("wisig", seed, candidate)
            grouped = load_grouped(root / "embeddings.h5")
            features = np.asarray(grouped["features"], dtype=np.float64)
            features /= np.maximum(
                np.linalg.norm(features, axis=1, keepdims=True), 1e-12
            )
            prototype_mask = grouped["partition"] == "prototype"
            means = np.asarray(
                _class_means(
                    features[prototype_mask],
                    grouped["label"][prototype_mask],
                    100,
                ),
                dtype=np.float64,
            )
            checkpoint = torch.load(root / "final_model.pt", map_location="cpu")
            weights = (
                checkpoint["model_state"]["head.weight"].detach().cpu().numpy().astype(np.float64)
            )
            weights /= np.maximum(
                np.linalg.norm(weights, axis=1, keepdims=True), 1e-12
            )
            for split, mask in (
                ("validation", grouped["partition"] == "val"),
                (
                    "W0_source",
                    (grouped["partition"] == "known_query")
                    & (grouped["domain_id"] == "W0_source"),
                ),
            ):
                labels = grouped["label"][mask]
                rows.append(
                    {
                        "variant": label,
                        "seed": seed,
                        "split": split,
                        "group_count": int(mask.sum()),
                        "prototype_accuracy": float(
                            np.mean((features[mask].dot(means.T)).argmax(axis=1) == labels)
                        ),
                        "head_direction_accuracy": float(
                            np.mean((features[mask].dot(weights.T)).argmax(axis=1) == labels)
                        ),
                        "prototype_head_diagonal_alignment": float(
                            np.diag(means.dot(weights.T)).mean()
                        ),
                    }
                )
    return rows


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _fmt(value: float) -> str:
    return "{:.4f}".format(float(value))


def report() -> Path:
    analysis_path = (
        PROJECT_ROOT / "artifacts/results/p4_causal_confirmation_analysis_v1.json"
    )
    analysis = json.loads(analysis_path.read_text(encoding="utf-8"))
    if analysis.get("status") != "PASS" or analysis.get("variant") != VARIANT:
        raise RuntimeError("Unexpected P4 confirmation analysis")
    if analysis.get("global_guardrail_pass"):
        raise RuntimeError("Report expects the candidate to fail the global guardrail")

    grouped: DefaultDict[str, List[Dict[str, Any]]] = defaultdict(list)
    for item in analysis["case_deltas"]:
        grouped[str(item["dataset"])].append(item)
    dataset_summary: List[Dict[str, Any]] = []
    for dataset in DATASETS:
        selected = grouped[dataset]
        dataset_summary.append(
            {
                "dataset": dataset,
                "closed_macro_delta": mean(
                    float(row["closed_macro_delta"]) for row in selected
                ),
                "auroc_delta": mean(float(row["auroc_delta"]) for row in selected),
                "fpr95_delta": mean(float(row["fpr95_delta"]) for row in selected),
                "oscr_delta": mean(float(row["oscr_delta"]) for row in selected),
            }
        )
    equal_dataset = {
        key: mean(float(row[key]) for row in dataset_summary)
        for key in ("closed_macro_delta", "auroc_delta", "fpr95_delta", "oscr_delta")
    }

    head_rows = _head_direction_rows()
    head_path = PROJECT_ROOT / "artifacts/results/p4_wisig_head_alignment_v1.csv"
    _write_csv(head_path, head_rows)
    head_summary: Dict[Tuple[str, str], Dict[str, float]] = {}
    for variant in ("original", VARIANT):
        for split in ("validation", "W0_source"):
            selected = [
                row
                for row in head_rows
                if row["variant"] == variant and row["split"] == split
            ]
            head_summary[(variant, split)] = {
                "prototype_accuracy": mean(
                    float(row["prototype_accuracy"]) for row in selected
                ),
                "head_direction_accuracy": mean(
                    float(row["head_direction_accuracy"]) for row in selected
                ),
                "alignment": mean(
                    float(row["prototype_head_diagonal_alignment"]) for row in selected
                ),
            }

    audits = [
        _audit_candidate_run(dataset, seed)
        for dataset in DATASETS
        for seed in SEEDS
    ]
    lines = [
        "# P4 cross-dataset replication result",
        "",
        "The frozen no_augmented_ce candidate completed all 3 datasets x 3 seeds. It consistently repairs Robyns cross-day identification but fails the predeclared universal guardrail because Drone and WiSig regress.",
        "",
        "## Equal-case dataset summaries",
        "",
        "| Dataset | Delta closed-macro | Delta AUROC | Delta FPR95 | Delta OSCR |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in dataset_summary:
        lines.append(
            "| {} | {} | {} | {} | {} |".format(
                row["dataset"],
                _fmt(row["closed_macro_delta"]),
                _fmt(row["auroc_delta"]),
                _fmt(row["fpr95_delta"]),
                _fmt(row["oscr_delta"]),
            )
        )
    lines += [
        "",
        "Equal-dataset mean: closed-macro {}, AUROC {}, FPR95 {}, OSCR {}.".format(
            _fmt(equal_dataset["closed_macro_delta"]),
            _fmt(equal_dataset["auroc_delta"]),
            _fmt(equal_dataset["fpr95_delta"]),
            _fmt(equal_dataset["oscr_delta"]),
        ),
        "",
        "## Interpretation",
        "",
        "- Robyns cross-day closed-macro gains are +0.0753, +0.0690, and +0.0716 for seeds 42, 2024, and 3407. The identification repair is directionally stable.",
        "- Robyns fine-unknown AUROC changes are -0.0146, -0.0309, and +0.0018. The average trade-off is moderate, but one seed violates the original 0.02 per-seed guardrail.",
        "- Drone source-domain unknown rejection regresses strongly: D0 AUROC falls for every seed and FPR95 increases by 0.2321 to 0.4464.",
        "- WiSig W0 closed-macro falls by approximately 0.35 for every seed. W1/W5 remain near chance, so the intervention removes source/time robustness without repairing receiver stress.",
        "- WiSig training accuracy remains 1.0. This is not optimizer underfit. Validation prototype accuracy falls from {} to {}, W0 prototype accuracy from {} to {}, and prototype-head directional alignment from {} to {}.".format(
            _fmt(head_summary[("original", "validation")]["prototype_accuracy"]),
            _fmt(head_summary[(VARIANT, "validation")]["prototype_accuracy"]),
            _fmt(head_summary[("original", "W0_source")]["prototype_accuracy"]),
            _fmt(head_summary[(VARIANT, "W0_source")]["prototype_accuracy"]),
            _fmt(head_summary[("original", "W0_source")]["alignment"]),
            _fmt(head_summary[(VARIANT, "W0_source")]["alignment"]),
        ),
        "",
        "## Decision",
        "",
        "Reject no_augmented_ce as a universal MV-APL replacement. Retain it as a Robyns-specific mechanistic ablation showing that augmented-view CE creates a dataset-dependent identification/rejection trade-off.",
        "",
        "The only justified follow-up is one pre-fixed midpoint sensitivity run at ce_aug_weight=0.25. The existing endpoints are 0.0 and 0.5. If the midpoint fails the same global guardrail, stop tuning this term and retain the original 0.5 configuration.",
    ]
    report_path = PROJECT_ROOT / "p4_confirmation_result_analysis_v1.md"
    temporary = report_path.with_suffix(report_path.suffix + ".partial")
    temporary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    temporary.replace(report_path)

    freeze_path = PROJECT_ROOT / "artifacts/results/p4_confirmation_freeze_v1.json"
    atomic_json(
        freeze_path,
        {
            "schema_version": "rfexp-p4-confirmation-freeze-v1",
            "status": "frozen",
            "candidate": VARIANT,
            "universal_decision": "rejected",
            "dataset_specific_decision": {
                "robyns": "retain_as_mechanistic_ablation",
                "drone": "regresses",
                "wisig": "regresses",
            },
            "global_case_weighted": {
                "closed_macro_delta": analysis["mean_closed_macro_delta"],
                "auroc_delta": analysis["mean_auroc_delta"],
                "fpr95_delta": analysis["mean_fpr95_delta"],
                "oscr_delta": analysis["mean_oscr_delta"],
            },
            "equal_dataset_weighted": equal_dataset,
            "next_experiment": {
                "parameter": "training.methods.mvapl.ce_aug_weight",
                "fixed_value": 0.25,
                "existing_endpoints": [0.0, 0.5],
                "stop_if_global_guardrail_fails": True,
            },
            "run_audits": audits,
            "result_files": [
                _record(analysis_path),
                _record(
                    PROJECT_ROOT
                    / "artifacts/results/p4_causal_confirmation_detail_v1.csv"
                ),
                _record(head_path),
                _record(report_path),
            ],
        },
    )
    print("[p4-confirmation] report: {}".format(report_path.relative_to(PROJECT_ROOT)))
    print("[p4-confirmation] freeze: {}".format(freeze_path.relative_to(PROJECT_ROOT)))
    return report_path


def main() -> None:
    report()


if __name__ == "__main__":
    main()

