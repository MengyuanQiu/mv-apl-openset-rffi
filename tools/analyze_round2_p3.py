from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np

from tools.run_round2_p3_scorer_decomposition import (
    COMPARISONS,
    METRICS,
    PROJECT_ROOT,
    STRESS_VIEWS,
    _bootstrap,
    _seed_for,
    cluster_rows,
    paired_analysis,
    summary_rows,
)


P3_ROOT = PROJECT_ROOT / "Article/revision_materials/round2_results/p3"
DETAIL = P3_ROOT / "round2_p3_scorer_decomposition_detail_v1.csv"
SUMMARY = P3_ROOT / "round2_p3_scorer_decomposition_summary_v1.csv"
PAIRED = P3_ROOT / "round2_p3_scorer_decomposition_paired_v1.csv"
MANIFEST = P3_ROOT / "round2_p3_scorer_decomposition_manifest_v1.json"
FREEZE = PROJECT_ROOT / "configs/generated/round2_p3/round2_p3_manifest_v1.json"
OUTPUT_AUDIT = P3_ROOT / "round2_p3_independent_audit_v1.csv"
OUTPUT_DIAGNOSTIC = (
    P3_ROOT / "round2_p3_interaction_and_view_deltas_v1.csv"
)

REFERENCE_MAIN = (
    PROJECT_ROOT.parent
    / "DZZ/dataset/radar_rffi_sim/runs_lora_iotj/"
    "iotj_aopl_main/lora_multiview_all_results_eval_final.csv"
)
REFERENCE_STRESS = (
    PROJECT_ROOT.parent
    / "DZZ/dataset/radar_rffi_sim/runs_lora_iotj/"
    "iotj_aopl_stress_eval_only/lora_multiview_stress_all_results.csv"
)
A5_MAIN = (
    PROJECT_ROOT
    / "Article/revision_materials/source_results/primary_ablation_main_v1.csv"
)
A5_STRESS = (
    PROJECT_ROOT
    / "Article/revision_materials/source_results/primary_ablation_stress_v1.csv"
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return [dict(row) for row in csv.DictReader(stream)]


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        raise ValueError("Refusing to write an empty audit table")
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _number(value: Any) -> float:
    return float(value)


def _add_check(
    rows: List[Dict[str, Any]],
    check: str,
    observed: Any,
    expected: Any,
    passed: bool,
    detail: str = "",
    severity: str = "error",
) -> None:
    status = "PASS" if passed else ("WARN" if severity == "warning" else "FAIL")
    rows.append(
        {
            "check": check,
            "status": status,
            "observed": observed,
            "expected": expected,
            "detail": detail,
        }
    )


def _compare_rows(
    recalculated: Sequence[Mapping[str, Any]],
    recorded: Sequence[Mapping[str, Any]],
    key_fields: Sequence[str],
    value_fields: Sequence[str],
) -> float:
    expected = {
        tuple(str(row[field]) for field in key_fields): row for row in recorded
    }
    actual = {
        tuple(str(row[field]) for field in key_fields): row
        for row in recalculated
    }
    if set(expected) != set(actual):
        raise ValueError("Recorded and recalculated keys differ")
    maximum = 0.0
    for key in expected:
        for field in value_fields:
            maximum = max(
                maximum,
                abs(_number(expected[key][field]) - _number(actual[key][field])),
            )
    return maximum


def _cosine_source_map(
    rows: Iterable[Mapping[str, str]],
    method: str,
    setting: str,
) -> Dict[Tuple[str, ...], Mapping[str, str]]:
    selected = {}
    for row in rows:
        if row["method"] != method:
            continue
        if setting == "Main":
            key = (
                str(row["split_id"]),
                str(int(row["seed"])),
                str(row["heldout_view"]),
            )
        else:
            key = (
                str(row["split_id"]),
                str(int(row["seed"])),
                str(row["source_heldout_view"]),
                str(row["stress_view"]),
            )
        selected[key] = row
    return selected


def reconcile_cosine(
    detail_rows: Sequence[Mapping[str, str]],
) -> Tuple[int, Dict[str, float]]:
    sources = {
        ("Main", "CE"): _cosine_source_map(
            _read_csv(REFERENCE_MAIN), "CE", "Main"
        ),
        ("Stress", "CE"): _cosine_source_map(
            _read_csv(REFERENCE_STRESS), "CE", "Stress"
        ),
        ("Main", "MVAPL"): _cosine_source_map(
            _read_csv(A5_MAIN), "A5_mv_aug_positive_weighted", "Main"
        ),
        ("Stress", "MVAPL"): _cosine_source_map(
            _read_csv(A5_STRESS),
            "A5_mv_aug_positive_weighted",
            "Stress",
        ),
    }
    fields = (
        ("scorer_known_acc", "prototype_known_acc"),
        ("open_set_AUROC", "open_set_AUROC"),
        ("open_set_FPR95", "open_set_FPR95"),
        ("open_set_EER", "open_set_EER"),
    )
    comparisons = 0
    maxima = {p3_field: 0.0 for p3_field, _ in fields}
    for row in detail_rows:
        if row["scorer"] != "cosine":
            continue
        setting = str(row["setting"])
        encoder = str(row["encoder"])
        if setting == "Main":
            key = (
                str(row["split_id"]),
                str(int(row["seed"])),
                str(row["source_heldout_view"]),
            )
        else:
            key = (
                str(row["split_id"]),
                str(int(row["seed"])),
                str(row["source_heldout_view"]),
                str(row["query_view"]),
            )
        source = sources[(setting, encoder)].get(key)
        if source is None:
            raise ValueError(
                "Missing source cosine record: {} {} {}".format(
                    setting, encoder, key
                )
            )
        for p3_field, source_field in fields:
            maxima[p3_field] = max(
                maxima[p3_field],
                abs(float(row[p3_field]) - float(source[source_field])),
            )
            comparisons += 1
    return comparisons, maxima


def independent_audit() -> List[Dict[str, Any]]:
    checks: List[Dict[str, Any]] = []
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    freeze = json.loads(FREEZE.read_text(encoding="utf-8"))
    detail = _read_csv(DETAIL)
    summary = _read_csv(SUMMARY)
    paired = _read_csv(PAIRED)

    _add_check(checks, "analysis manifest status", manifest["status"], "PASS", manifest["status"] == "PASS")
    _add_check(checks, "complete checkpoints", manifest["complete_checkpoints"], 108, int(manifest["complete_checkpoints"]) == 108)
    _add_check(checks, "detail row count", len(detail), 1296, len(detail) == 1296)
    _add_check(checks, "main row count", sum(row["setting"] == "Main" for row in detail), 216, sum(row["setting"] == "Main" for row in detail) == 216)
    _add_check(checks, "stress row count", sum(row["setting"] == "Stress" for row in detail), 1080, sum(row["setting"] == "Stress" for row in detail) == 1080)
    _add_check(checks, "freeze manifest status", freeze["status"], "FROZEN", freeze["status"] == "FROZEN")
    _add_check(checks, "frozen checkpoint hashes", len(freeze["checkpoints"]), 108, len(freeze["checkpoints"]) == 108)
    _add_check(
        checks,
        "analysis-to-freeze hash",
        manifest["freeze_manifest"]["sha256"],
        _sha256(FREEZE),
        manifest["freeze_manifest"]["sha256"] == _sha256(FREEZE),
    )
    for item in manifest["outputs"]:
        path = (PROJECT_ROOT / item["path"]).resolve()
        _add_check(
            checks,
            "output hash: {}".format(path.name),
            _sha256(path),
            item["sha256"],
            _sha256(path) == item["sha256"],
        )

    identity_fields = (
        "setting",
        "encoder",
        "scorer",
        "split_id",
        "seed",
        "source_heldout_view",
        "query_view",
    )
    identities = [tuple(row[field] for field in identity_fields) for row in detail]
    _add_check(checks, "duplicate endpoint rows", len(identities) - len(set(identities)), 0, len(identities) == len(set(identities)))

    endpoint_values = np.asarray(
        [
            float(row[metric])
            for row in detail
            for metric, _, _ in METRICS
        ],
        dtype=np.float64,
    )
    _add_check(checks, "finite endpoint values", int(np.isfinite(endpoint_values).sum()), len(endpoint_values), bool(np.all(np.isfinite(endpoint_values))))
    _add_check(checks, "endpoint range minimum", float(endpoint_values.min()), ">=0", float(endpoint_values.min()) >= 0.0)
    _add_check(checks, "endpoint range maximum", float(endpoint_values.max()), "<=1", float(endpoint_values.max()) <= 1.0)
    _add_check(checks, "known query count", sorted(set(row["known_query_count"] for row in detail)), "[1200]", set(row["known_query_count"] for row in detail) == {"1200"})
    _add_check(checks, "unknown query count", sorted(set(row["unknown_query_count"] for row in detail)), "[800]", set(row["unknown_query_count"] for row in detail) == {"800"})

    recalculated_summary = summary_rows(detail)
    summary_error = _compare_rows(
        recalculated_summary,
        summary,
        ("setting", "encoder", "scorer"),
        tuple(
            field
            for metric, _, _ in METRICS
            for field in (metric + "_mean", metric + "_std")
        ),
    )
    _add_check(checks, "summary independent recomputation max abs error", summary_error, "<=1e-12", summary_error <= 1e-12)

    recalculated_paired, _ = paired_analysis(detail, 10000)
    paired_error = _compare_rows(
        recalculated_paired,
        paired,
        ("setting", "comparison", "metric"),
        (
            "primary_mean",
            "baseline_mean",
            "raw_delta",
            "raw_ci95_low",
            "raw_ci95_high",
            "favorable_delta",
            "favorable_ci95_low",
            "favorable_ci95_high",
            "favorable_win_rate",
        ),
    )
    _add_check(checks, "paired bootstrap independent recomputation max abs error", paired_error, "<=1e-12", paired_error <= 1e-12)

    source_comparisons, source_errors = reconcile_cosine(detail)
    _add_check(
        checks,
        "cosine source comparisons",
        source_comparisons,
        2592,
        source_comparisons == 2592,
    )
    reconciliation_limits = {
        "scorer_known_acc": 1.0 / 1200.0 + 1e-12,
        "open_set_AUROC": 1e-3,
        "open_set_FPR95": 5.0 / 800.0 + 1e-12,
        "open_set_EER": 5e-3,
    }
    for metric, limit in reconciliation_limits.items():
        error = source_errors[metric]
        _add_check(
            checks,
            "cosine reconciliation maximum: {}".format(metric),
            "{:.9g}".format(error),
            "<={:.9g}".format(limit),
            error <= limit,
            (
                "Fresh inference versus the historical evaluator snapshot; "
                "the exact observed difference is retained."
            ),
        )

    cache_count = len(
        list(
            (
                PROJECT_ROOT / "artifacts/round2_p3_scorer_decomposition"
            ).glob("**/p3_scorer_decomposition.json")
        )
    )
    _add_check(
        checks,
        "local per-checkpoint cache records",
        cache_count,
        108,
        cache_count == 108,
        "Final CSVs are complete and reconciled, but copy the training-machine cache tree for full run-level provenance.",
        severity="warning",
    )
    return checks


def diagnostic_rows(detail: Sequence[Mapping[str, str]]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for setting in ("Main", "Stress"):
        setting_rows = [row for row in detail if row["setting"] == setting]
        views = (
            ("A", "B", "C", "D", "E", "F")
            if setting == "Main"
            else STRESS_VIEWS
        )
        for primary, baseline, comparison in COMPARISONS:
            for view in views:
                for metric, label, higher_is_better in METRICS:
                    primary_map = {
                        (
                            row["split_id"],
                            int(row["seed"]),
                            row["source_heldout_view"],
                        ): float(row[metric])
                        for row in setting_rows
                        if row["method_scorer"] == primary
                        and row["query_view"] == view
                    }
                    baseline_map = {
                        (
                            row["split_id"],
                            int(row["seed"]),
                            row["source_heldout_view"],
                        ): float(row[metric])
                        for row in setting_rows
                        if row["method_scorer"] == baseline
                        and row["query_view"] == view
                    }
                    keys = sorted(set(primary_map) & set(baseline_map))
                    raw = np.asarray(
                        [primary_map[key] - baseline_map[key] for key in keys],
                        dtype=np.float64,
                    )
                    favorable = raw if higher_is_better else -raw
                    rows.append(
                        {
                            "row_type": "view_delta",
                            "setting": setting,
                            "view": view,
                            "comparison": comparison,
                            "metric": metric,
                            "metric_label": label,
                            "higher_is_better": int(higher_is_better),
                            "clusters": len(keys),
                            "raw_delta": float(np.mean(raw)),
                            "favorable_delta": float(np.mean(favorable)),
                            "ci95_low": "",
                            "ci95_high": "",
                            "favorable_win_rate": float(np.mean(favorable > 0.0)),
                        }
                    )

        clustered = cluster_rows(detail, setting)
        for metric, label, higher_is_better in METRICS:
            keys = sorted(set(clustered["CE_cosine"]) & set(clustered["MVAPL_cosine"]))
            interaction = np.asarray(
                [
                    (
                        clustered["MVAPL_mahalanobis"][key][metric]
                        - clustered["MVAPL_cosine"][key][metric]
                    )
                    - (
                        clustered["CE_mahalanobis"][key][metric]
                        - clustered["CE_cosine"][key][metric]
                    )
                    for key in keys
                ],
                dtype=np.float64,
            )
            point, low, high = _bootstrap(
                interaction,
                10000,
                _seed_for("p3.1-interaction", setting, metric),
            )
            rows.append(
                {
                    "row_type": "scorer_interaction",
                    "setting": setting,
                    "view": "checkpoint_macro",
                    "comparison": "(MVAPL mahal - cosine) - (CE mahal - cosine)",
                    "metric": metric,
                    "metric_label": label,
                    "higher_is_better": int(higher_is_better),
                    "clusters": len(keys),
                    "raw_delta": point,
                    "favorable_delta": point if higher_is_better else -point,
                    "ci95_low": low,
                    "ci95_high": high,
                    "favorable_win_rate": float(
                        np.mean(
                            interaction > 0.0
                            if higher_is_better
                            else interaction < 0.0
                        )
                    ),
                }
            )
    return rows


def main() -> None:
    checks = independent_audit()
    _write_csv(OUTPUT_AUDIT, checks)
    details = _read_csv(DETAIL)
    diagnostics = diagnostic_rows(details)
    _write_csv(OUTPUT_DIAGNOSTIC, diagnostics)
    failures = [row for row in checks if row["status"] == "FAIL"]
    warnings = [row for row in checks if row["status"] == "WARN"]
    if failures:
        raise SystemExit(
            "P3.1 independent audit failed: {}".format(
                ", ".join(row["check"] for row in failures)
            )
        )
    print(
        "[round2-p3-audit] PASS checks={} warnings={} diagnostics={}".format(
            len(checks), len(warnings), len(diagnostics)
        )
    )


if __name__ == "__main__":
    main()
