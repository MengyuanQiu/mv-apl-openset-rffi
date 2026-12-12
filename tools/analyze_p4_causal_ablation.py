from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean
from typing import Any, Dict, List, Optional

import numpy as np
import yaml

from rfexp.config import PROJECT_ROOT
from rfexp.evaluate import _class_means, _domain_cases
from rfexp.utils import atomic_json
from tools.run_p4_posthoc_geometry import load_grouped


def _read_train_tail(path: Path) -> Dict[str, float]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise RuntimeError("Empty training curve: {}".format(path))
    tail = rows[-min(20, len(rows)) :]
    return {
        "last20_train_accuracy": mean(float(row["accuracy"]) for row in tail),
        "last20_train_loss": mean(float(row["loss"]) for row in tail),
        "final_optimizer_updates": int(float(rows[-1]["optimizer_updates"])),
    }


def _geometry_by_case(path: Path, dataset: str) -> Dict[str, Dict[str, float]]:
    grouped = load_grouped(path)
    features = np.asarray(grouped["features"], dtype=np.float64)
    features /= np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-12)
    prototype_mask = grouped["partition"] == "prototype"
    fit_labels = grouped["label"][prototype_mask]
    num_classes = int(fit_labels.max()) + 1
    means = np.asarray(
        _class_means(features[prototype_mask], fit_labels, num_classes),
        dtype=np.float64,
    )
    result: Dict[str, Dict[str, float]] = {}
    for case, known_mask, _ in _domain_cases(dataset, grouped):
        selected = features[known_mask]
        labels = grouped["label"][known_mask]
        similarity = selected.dot(means.T)
        true_similarity = similarity[np.arange(len(selected)), labels]
        similarity[np.arange(len(selected)), labels] = -np.inf
        wrong_similarity = similarity.max(axis=1)
        result[case] = {
            "true_prototype_similarity": float(true_similarity.mean()),
            "nearest_wrong_similarity": float(wrong_similarity.mean()),
            "prototype_margin": float((true_similarity - wrong_similarity).mean()),
        }
    return result


def _run_dir(variant: str, dataset: str, seed: int) -> Path:
    if variant == "original":
        return PROJECT_ROOT / "artifacts/runs" / dataset / "mvapl" / "seed_{}".format(seed)
    return (
        PROJECT_ROOT
        / "artifacts/p4_ablation_runs"
        / variant
        / dataset
        / "mvapl"
        / "seed_{}".format(seed)
    )


def _collect_one(variant: str, dataset: str, seed: int) -> List[Dict[str, Any]]:
    run_dir = _run_dir(variant, dataset, seed)
    required = (
        run_dir / "run_manifest.json",
        run_dir / "metrics_by_domain.json",
        run_dir / "embeddings.h5",
        run_dir / "train_metrics.csv",
    )
    for path in required:
        if not path.exists():
            raise FileNotFoundError(path)
    manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("status") != "complete":
        raise RuntimeError("Incomplete run: {}".format(run_dir))
    metrics = json.loads((run_dir / "metrics_by_domain.json").read_text(encoding="utf-8"))
    cosine = metrics["scorers"]["cosine"]
    geometry = _geometry_by_case(run_dir / "embeddings.h5", dataset)
    training = _read_train_tail(run_dir / "train_metrics.csv")
    rows: List[Dict[str, Any]] = []
    for case, payload in sorted(cosine["cases"].items()):
        row: Dict[str, Any] = {
            "stage_variant": variant,
            "dataset": dataset,
            "seed": seed,
            "case": case,
            "validation_threshold": float(cosine["validation_threshold"]),
        }
        row.update(payload["pooled"])
        row.update(geometry[case])
        row.update(training)
        rows.append(row)
    return rows


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    fields = sorted({key for row in rows for key in row})
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _row(
    rows: List[Dict[str, Any]],
    variant: str,
    dataset: str,
    seed: int,
    case: str,
) -> Dict[str, Any]:
    for row in rows:
        if (
            row["stage_variant"] == variant
            and row["dataset"] == dataset
            and int(row["seed"]) == int(seed)
            and row["case"] == case
        ):
            return row
    raise KeyError((variant, dataset, seed, case))


def _development_analysis(
    rows: List[Dict[str, Any]], variants: List[str]
) -> Dict[str, Any]:
    cross_case = "R1_cross_day|unknown_query_device_fine"
    same_case = "R0_same_day|unknown_query_device_fine"
    baseline_cross = _row(rows, "original", "robyns", 42, cross_case)
    baseline_same = _row(rows, "original", "robyns", 42, same_case)
    results: Dict[str, Any] = {}
    passing: List[str] = []
    for variant in variants:
        cross = _row(rows, variant, "robyns", 42, cross_case)
        same = _row(rows, variant, "robyns", 42, same_case)
        item = {
            "cross_day_closed_macro": cross["closed_macro_acc"],
            "cross_day_closed_delta": cross["closed_macro_acc"]
            - baseline_cross["closed_macro_acc"],
            "cross_day_auroc": cross["auroc"],
            "cross_day_auroc_delta": cross["auroc"] - baseline_cross["auroc"],
            "cross_day_oscr_delta": cross["oscr"] - baseline_cross["oscr"],
            "cross_day_margin_delta": cross["prototype_margin"]
            - baseline_cross["prototype_margin"],
            "same_day_closed_delta": same["closed_macro_acc"]
            - baseline_same["closed_macro_acc"],
            "last20_train_accuracy": cross["last20_train_accuracy"],
            "candidate_rule_pass": False,
        }
        item["candidate_rule_pass"] = (
            item["cross_day_closed_delta"] >= 0.05
            and item["cross_day_auroc_delta"] >= -0.02
            and item["same_day_closed_delta"] >= -0.01
        )
        if item["candidate_rule_pass"]:
            passing.append(variant)
        results[variant] = item
    recommended: Optional[str] = None
    if passing:
        recommended = max(
            passing, key=lambda value: results[value]["cross_day_closed_delta"]
        )
    return {
        "status": "PASS",
        "baseline": {
            "cross_day_closed_macro": baseline_cross["closed_macro_acc"],
            "cross_day_auroc": baseline_cross["auroc"],
            "cross_day_oscr": baseline_cross["oscr"],
            "cross_day_margin": baseline_cross["prototype_margin"],
            "same_day_closed_macro": baseline_same["closed_macro_acc"],
        },
        "variants": results,
        "passing_variants": passing,
        "exploratory_recommended_variant": recommended,
        "selection_boundary": (
            "The recommendation is exploratory because all variants share the same query split. "
            "Replication seeds test optimizer stability, not independent-data confirmation."
        ),
    }


def _replication_analysis(
    rows: List[Dict[str, Any]], variant: str
) -> Dict[str, Any]:
    deltas: List[Dict[str, Any]] = []
    for dataset in ("drone", "robyns", "wisig"):
        for seed in (42, 2024, 3407):
            candidate_rows = [
                row
                for row in rows
                if row["stage_variant"] == variant
                and row["dataset"] == dataset
                and int(row["seed"]) == seed
            ]
            for candidate in candidate_rows:
                baseline = _row(
                    rows, "original", dataset, seed, str(candidate["case"])
                )
                deltas.append(
                    {
                        "dataset": dataset,
                        "seed": seed,
                        "case": candidate["case"],
                        "closed_macro_delta": candidate["closed_macro_acc"]
                        - baseline["closed_macro_acc"],
                        "auroc_delta": candidate["auroc"] - baseline["auroc"],
                        "fpr95_delta": candidate["fpr95"] - baseline["fpr95"],
                        "oscr_delta": candidate["oscr"] - baseline["oscr"],
                    }
                )
    return {
        "status": "PASS",
        "variant": variant,
        "mean_closed_macro_delta": mean(item["closed_macro_delta"] for item in deltas),
        "mean_auroc_delta": mean(item["auroc_delta"] for item in deltas),
        "mean_fpr95_delta": mean(item["fpr95_delta"] for item in deltas),
        "mean_oscr_delta": mean(item["oscr_delta"] for item in deltas),
        "global_guardrail_pass": (
            mean(item["closed_macro_delta"] for item in deltas) >= -0.01
            and mean(item["auroc_delta"] for item in deltas) >= -0.01
        ),
        "case_deltas": deltas,
        "interpretation_boundary": (
            "Seeds share query data; this is cross-seed replication, not independent test confirmation."
        ),
    }


def analyze(matrix_path: Path, stage: str, variant: Optional[str]) -> Path:
    matrix = yaml.safe_load(matrix_path.read_text(encoding="utf-8"))
    intervention_variants = [
        value
        for value in matrix["causal_ablation"]["variants"]
        if value != "original"
    ]
    rows: List[Dict[str, Any]] = []
    if stage == "development":
        rows.extend(_collect_one("original", "robyns", 42))
        for name in intervention_variants:
            rows.extend(_collect_one(name, "robyns", 42))
        analysis = _development_analysis(rows, intervention_variants)
    else:
        if not variant or variant not in intervention_variants:
            raise ValueError("A valid --variant is required for replication analysis")
        for dataset in ("drone", "robyns", "wisig"):
            for seed in (42, 2024, 3407):
                rows.extend(_collect_one("original", dataset, seed))
                rows.extend(_collect_one(variant, dataset, seed))
        analysis = _replication_analysis(rows, variant)
    analysis.update(
        {
            "schema_version": "rfexp-p4-causal-ablation-v1",
            "stage": stage,
            "all_attempted_variants_reported": stage == "development",
            "query_selects_checkpoint": False,
        }
    )
    detail_path = (
        PROJECT_ROOT
        / "artifacts/results/p4_causal_{}_detail_v1.csv".format(stage)
    )
    _write_csv(detail_path, rows)
    analysis_path = (
        PROJECT_ROOT
        / "artifacts/results/p4_causal_{}_analysis_v1.json".format(stage)
    )
    atomic_json(analysis_path, analysis)
    print("[p4-causal] detail: {}".format(detail_path.relative_to(PROJECT_ROOT)))
    print("[p4-causal] analysis: {}".format(analysis_path.relative_to(PROJECT_ROOT)))
    return analysis_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze P4 causal MV-APL ablations.")
    parser.add_argument("--matrix", default="configs/p4_mvapl_diagnosis_v1.yaml")
    parser.add_argument("--stage", choices=("development", "confirmation"), required=True)
    parser.add_argument("--variant")
    args = parser.parse_args()
    analyze(PROJECT_ROOT / args.matrix, args.stage, args.variant)


if __name__ == "__main__":
    main()
