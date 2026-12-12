from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any, DefaultDict, Dict, List, Tuple

import numpy as np

from rfexp.config import PROJECT_ROOT
from rfexp.evaluate import _class_means, _domain_cases
from rfexp.utils import atomic_json
from tools.run_p4_posthoc_geometry import load_grouped


DATASETS = ("drone", "robyns", "wisig")
WEIGHTS = ("0.00", "0.25", "0.50")


def _run_dir(weight: str, dataset: str, seed: int) -> Path:
    if weight == "0.50":
        return PROJECT_ROOT / "artifacts/runs" / dataset / "mvapl" / "seed_{}".format(seed)
    if weight == "0.00":
        return (
            PROJECT_ROOT
            / "artifacts/p4_ablation_runs/no_augmented_ce"
            / dataset
            / "mvapl"
            / "seed_{}".format(seed)
        )
    if weight == "0.25":
        return (
            PROJECT_ROOT
            / "artifacts/p5_sensitivity_runs/ce_aug_weight_025"
            / dataset
            / "mvapl"
            / "seed_{}".format(seed)
        )
    raise ValueError("Unknown weight={}".format(weight))


def _training_tail(path: Path) -> Dict[str, float]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    tail = rows[-min(20, len(rows)) :]
    return {
        "last20_train_accuracy": mean(float(row["accuracy"]) for row in tail),
        "last20_train_loss": mean(float(row["loss"]) for row in tail),
        "final_optimizer_updates": int(float(rows[-1]["optimizer_updates"])),
    }


def _geometry(path: Path, dataset: str) -> Dict[str, float]:
    grouped = load_grouped(path)
    features = np.asarray(grouped["features"], dtype=np.float64)
    features /= np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-12)
    prototype_mask = grouped["partition"] == "prototype"
    num_classes = int(grouped["label"][prototype_mask].max()) + 1
    means = np.asarray(
        _class_means(
            features[prototype_mask],
            grouped["label"][prototype_mask],
            num_classes,
        ),
        dtype=np.float64,
    )
    result: Dict[str, float] = {}
    for case, known_mask, _ in _domain_cases(dataset, grouped):
        similarity = features[known_mask].dot(means.T)
        labels = grouped["label"][known_mask]
        true_similarity = similarity[np.arange(len(labels)), labels]
        similarity[np.arange(len(labels)), labels] = -np.inf
        result[case] = float((true_similarity - similarity.max(axis=1)).mean())
    return result


def _collect(weight: str, dataset: str, seed: int) -> List[Dict[str, Any]]:
    root = _run_dir(weight, dataset, seed)
    required = (
        root / "run_manifest.json",
        root / "metrics_by_domain.json",
        root / "train_metrics.csv",
        root / "embeddings.h5",
    )
    for path in required:
        if not path.exists():
            raise FileNotFoundError(path)
    manifest = json.loads(required[0].read_text(encoding="utf-8"))
    if manifest.get("status") != "complete":
        raise RuntimeError("Incomplete run: {}".format(root))
    training = _training_tail(required[2])
    if training["final_optimizer_updates"] != 8400:
        raise RuntimeError("Unexpected optimizer update count: {}".format(root))
    geometry = _geometry(required[3], dataset)
    metrics = json.loads(required[1].read_text(encoding="utf-8"))
    scorer = metrics["scorers"]["cosine"]
    rows: List[Dict[str, Any]] = []
    for case, payload in sorted(scorer["cases"].items()):
        row: Dict[str, Any] = {
            "ce_aug_weight": weight,
            "dataset": dataset,
            "seed": seed,
            "case": case,
            "validation_threshold": float(scorer["validation_threshold"]),
            "prototype_margin": geometry[case],
        }
        row.update(payload["pooled"])
        row.update(training)
        rows.append(row)
    return rows


def _aggregate(
    rows: List[Dict[str, Any]], weight: str, dataset: str, case: str, metric: str
) -> float:
    selected = [
        float(row[metric])
        for row in rows
        if row["ce_aug_weight"] == weight
        and row["dataset"] == dataset
        and row["case"] == case
    ]
    if not selected:
        raise KeyError((weight, dataset, case, metric))
    return mean(selected)


def _delta(
    rows: List[Dict[str, Any]], dataset: str, case: str, metric: str
) -> float:
    return _aggregate(rows, "0.25", dataset, case, metric) - _aggregate(
        rows, "0.50", dataset, case, metric
    )


def _equal_dataset_delta(rows: List[Dict[str, Any]], metric: str) -> float:
    dataset_deltas: List[float] = []
    for dataset in DATASETS:
        cases = sorted(
            {
                str(row["case"])
                for row in rows
                if row["dataset"] == dataset and row["ce_aug_weight"] == "0.25"
            }
        )
        dataset_deltas.append(mean(_delta(rows, dataset, case, metric) for case in cases))
    return mean(dataset_deltas)


def _decision(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    robyns = "R1_cross_day|unknown_query_device_fine"
    drone_d0 = "D0_indoor_block|unknown_query_device"
    drone_d1 = "D1_indoor_to_OUT|unknown_query_device"
    wisig_w0 = "W0_source|unknown_query_device"
    values = {
        "robyns_cross_day_closed_delta": _delta(
            rows, "robyns", robyns, "closed_macro_acc"
        ),
        "robyns_fine_auroc_delta": _delta(rows, "robyns", robyns, "auroc"),
        "drone_d0_auroc_delta": _delta(rows, "drone", drone_d0, "auroc"),
        "drone_d0_fpr95_delta": _delta(rows, "drone", drone_d0, "fpr95"),
        "drone_d1_closed_delta": _delta(
            rows, "drone", drone_d1, "closed_macro_acc"
        ),
        "wisig_w0_closed_delta": _delta(
            rows, "wisig", wisig_w0, "closed_macro_acc"
        ),
        "wisig_w0_auroc_delta": _delta(rows, "wisig", wisig_w0, "auroc"),
        "equal_dataset_closed_delta": _equal_dataset_delta(
            rows, "closed_macro_acc"
        ),
        "equal_dataset_auroc_delta": _equal_dataset_delta(rows, "auroc"),
    }
    checks = {
        "robyns_closed_gain": values["robyns_cross_day_closed_delta"] >= 0.03,
        "robyns_auroc_guard": values["robyns_fine_auroc_delta"] >= -0.02,
        "drone_d0_auroc_guard": values["drone_d0_auroc_delta"] >= -0.02,
        "drone_d0_fpr95_guard": values["drone_d0_fpr95_delta"] <= 0.10,
        "drone_d1_closed_guard": values["drone_d1_closed_delta"] >= -0.03,
        "wisig_w0_closed_guard": values["wisig_w0_closed_delta"] >= -0.05,
        "wisig_w0_auroc_guard": values["wisig_w0_auroc_delta"] >= -0.03,
        "global_closed_guard": values["equal_dataset_closed_delta"] >= -0.01,
        "global_auroc_guard": values["equal_dataset_auroc_delta"] >= -0.01,
    }
    return {
        "values": values,
        "checks": checks,
        "pass": all(checks.values()),
    }


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    fields = sorted({key for row in rows for key in row})
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _weight_dataset_mean(
    rows: List[Dict[str, Any]], weight: str, dataset: str, metric: str
) -> float:
    cases = sorted(
        {
            str(row["case"])
            for row in rows
            if row["dataset"] == dataset and row["ce_aug_weight"] == weight
        }
    )
    if not cases:
        raise KeyError((weight, dataset, metric))
    return mean(_aggregate(rows, weight, dataset, case, metric) for case in cases)


def _write_report(
    path: Path, stage: str, rows: List[Dict[str, Any]], result: Dict[str, Any]
) -> None:
    decision = result["decision"]
    lines = [
        "# P5 CE-augmentation weight sensitivity: {}".format(stage),
        "",
        "## Frozen scope",
        "",
        "This report compares the existing endpoints `0.00` and `0.50` with the only new midpoint `0.25`. Raw cosine is the decision scorer; query metrics do not select checkpoints, and no additional weight is allowed after observing this result.",
        "",
        "## Equal-case means",
        "",
        "| Dataset | Weight | Closed macro ACC | AUROC | FPR95 | OSCR |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for dataset in DATASETS:
        for weight in WEIGHTS:
            values = [
                _weight_dataset_mean(rows, weight, dataset, metric)
                for metric in ("closed_macro_acc", "auroc", "fpr95", "oscr")
            ]
            lines.append(
                "| {} | {} | {:.4f} | {:.4f} | {:.4f} | {:.4f} |".format(
                    dataset, weight, *values
                )
            )
    lines.extend(
        [
            "",
            "## Midpoint deltas versus weight 0.50",
            "",
            "Positive deltas favor the midpoint for ACC/AUROC. For FPR95, a positive delta is worse.",
            "",
            "| Frozen quantity | Delta | Guardrail |",
            "|---|---:|:---:|",
        ]
    )
    value_checks = {
        "robyns_cross_day_closed_delta": "robyns_closed_gain",
        "robyns_fine_auroc_delta": "robyns_auroc_guard",
        "drone_d0_auroc_delta": "drone_d0_auroc_guard",
        "drone_d0_fpr95_delta": "drone_d0_fpr95_guard",
        "drone_d1_closed_delta": "drone_d1_closed_guard",
        "wisig_w0_closed_delta": "wisig_w0_closed_guard",
        "wisig_w0_auroc_delta": "wisig_w0_auroc_guard",
        "equal_dataset_closed_delta": "global_closed_guard",
        "equal_dataset_auroc_delta": "global_auroc_guard",
    }
    for key, value in decision["values"].items():
        passed = bool(decision["checks"][value_checks[key]])
        lines.append("| `{}` | {:+.4f} | {} |".format(key, value, "PASS" if passed else "FAIL"))
    failed = [name for name, passed in decision["checks"].items() if not passed]
    lines.extend(["", "## Frozen decision", ""])
    if decision["pass"] and stage == "screen":
        lines.append("**PASS:** all Stage-1 guardrails passed. Cross-seed replication is authorized.")
    elif decision["pass"]:
        lines.append("**PASS:** all replication guardrails passed. Liverpool validation is required before any manuscript method change.")
    else:
        lines.append("**STOP:** at least one frozen guardrail failed. Retain `ce_aug_weight=0.50`, add no new weights, and report P4/P5 as sensitivity and trade-off evidence.")
        lines.append("")
        lines.append("Failed checks: {}.".format(", ".join("`{}`".format(name) for name in failed)))
    lines.extend(
        [
            "",
            "Regardless of outcome, P5 closes model tuning. The next work item is revision-material consolidation.",
            "",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text("\n".join(lines), encoding="utf-8")
    temporary.replace(path)


def analyze(stage: str) -> Path:
    seeds = (42,) if stage == "screen" else (42, 2024, 3407)
    if stage == "replication":
        screen_path = (
            PROJECT_ROOT / "artifacts/results/p5_ce_aug_screen_analysis_v1.json"
        )
        screen = json.loads(screen_path.read_text(encoding="utf-8"))
        if not screen.get("proceed_to_replication"):
            raise RuntimeError("P5 screen did not authorize replication")
    rows: List[Dict[str, Any]] = []
    for weight in WEIGHTS:
        for dataset in DATASETS:
            for seed in seeds:
                rows.extend(_collect(weight, dataset, seed))
    decision = _decision(rows)
    result = {
        "schema_version": "rfexp-p5-ce-aug-sensitivity-v1",
        "status": "PASS",
        "stage": stage,
        "weights": list(WEIGHTS),
        "seeds": list(seeds),
        "decision": decision,
        "proceed_to_replication": bool(decision["pass"] and stage == "screen"),
        "eligible_for_liverpool_validation": bool(
            decision["pass"] and stage == "replication"
        ),
        "stop_weight_search": bool(not decision["pass"]),
        "query_selects_checkpoint": False,
        "no_additional_weight_allowed": True,
    }
    detail_path = (
        PROJECT_ROOT
        / "artifacts/results/p5_ce_aug_{}_detail_v1.csv".format(stage)
    )
    analysis_path = (
        PROJECT_ROOT
        / "artifacts/results/p5_ce_aug_{}_analysis_v1.json".format(stage)
    )
    report_path = PROJECT_ROOT / "p5_ce_aug_{}_result_analysis_v1.md".format(stage)
    _write_csv(detail_path, rows)
    atomic_json(analysis_path, result)
    _write_report(report_path, stage, rows, result)
    print("[p5] detail: {}".format(detail_path.relative_to(PROJECT_ROOT)))
    print("[p5] analysis: {}".format(analysis_path.relative_to(PROJECT_ROOT)))
    print("[p5] report: {}".format(report_path.relative_to(PROJECT_ROOT)))
    print("[p5] decision_pass={}".format(decision["pass"]))
    return analysis_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze the fixed P5 CE-augmentation midpoint.")
    parser.add_argument("--stage", choices=("screen", "replication"), required=True)
    args = parser.parse_args()
    analyze(args.stage)


if __name__ == "__main__":
    main()
