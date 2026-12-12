from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tools.compute_primary_oscr import open_set_classification_rate  # noqa: E402


def _resolve_frozen_csv(filename: str) -> Path:
    public_path = PROJECT_ROOT / "results" / "frozen_benchmark" / filename
    if public_path.is_file():
        return public_path
    return PROJECT_ROOT / "Article" / "revision_materials" / "source_results" / filename


OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "round3_r2" / "t01_stats"
MAIN_CSV = _resolve_frozen_csv("primary_ablation_main_v1.csv")
STRESS_CSV = _resolve_frozen_csv("primary_ablation_stress_v1.csv")

DZZ_MAIN_DIR = (
    PROJECT_ROOT.parent
    / "DZZ"
    / "dataset"
    / "radar_rffi_sim"
    / "runs_lora_iotj"
    / "iotj_pv_sipl_causal_ablation_full"
)
DZZ_STRESS_DIR = (
    PROJECT_ROOT.parent
    / "DZZ"
    / "dataset"
    / "radar_rffi_sim"
    / "runs_lora_iotj"
    / "iotj_pv_sipl_causal_ablation_full_stress_eval_only"
)

A4C_CKPT_DIR = PROJECT_ROOT / "artifacts" / "checkpoints" / "A4C_raw_target_only_uniform"
ARTIFACTS_RESULTS = PROJECT_ROOT / "artifacts" / "results"

# Optional legacy internal archive paths (used only in --mode full)
PTQ_CONFIRM_DIR: Optional[Path] = None
STRESS_CONFIRM_DIR: Optional[Path] = None
ENH_RESULTS_DIR: Optional[Path] = None
FP32_PROFILE_DIR: Optional[Path] = None

BOOTSTRAP_REPLICATES = 10000
BOOTSTRAP_BASE_SEED = 20261205

COMPARISONS: Tuple[Tuple[str, str, str], ...] = (
    ("A5_mv_aug_positive_weighted", "A1_sampler_matched_supcon_aopl", "A5 - A1"),
    ("A5_mv_aug_positive_weighted", "A2_sampler_aug_ce_no_pos", "A5 - A2"),
    ("A4_mv_aug_positive_uniform", "A2_sampler_aug_ce_no_pos", "A4 - A2"),
    ("A5_mv_aug_positive_weighted", "A4_mv_aug_positive_uniform", "A5 - A4"),
    ("A2_sampler_aug_ce_no_pos", "A1_sampler_matched_supcon_aopl", "A2 - A1"),
    ("A7_mv_aug_weighted_no_consistency", "A5_mv_aug_positive_weighted", "A7 - A5"),
    ("A6_mv_aug_weighted_no_aug_ce", "A5_mv_aug_positive_weighted", "A6 - A5"),
)

PRIMARY_METRICS: Tuple[Tuple[str, str, bool], ...] = (
    ("closed_set_target_acc", "Closed ACC", True),
    ("prototype_known_acc", "Known ACC (Proto)", True),
    ("open_set_AUROC", "AUROC", True),
    ("open_set_AUPR", "AUPR", True),
    ("open_set_FPR95", "FPR95", False),
    ("open_set_EER", "EER", False),
    ("unseen_enrollment_acc", "Enrollment ACC", True),
)

CORE_METHODS: Tuple[str, ...] = (
    "A1_sampler_matched_supcon_aopl",
    "A2_sampler_aug_ce_no_pos",
    "A4_mv_aug_positive_uniform",
    "A5_mv_aug_positive_weighted",
)

STRESS_VIEWS: Tuple[str, ...] = (
    "B_antenna",
    "F_antenna",
    "F_walk",
    "moving_meeting_room",
    "moving_office",
)

SPLITS: Tuple[str, ...] = ("s0", "s1", "s2")
HELDOUT_VIEWS: Tuple[str, ...] = ("A", "B", "C", "D", "E", "F")
SEEDS: Tuple[int, ...] = (42, 2024, 3407)


def _seed_for(*parts: object) -> int:
    """Derive a deterministic 32-bit integer seed from string parts."""
    payload = "|".join([str(BOOTSTRAP_BASE_SEED)] + [str(p) for p in parts]).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "little")


def _rel(path: Path) -> str:
    return os.path.relpath(str(path.resolve()), str(PROJECT_ROOT.resolve())).replace("\\", "/")


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_text(content, encoding="utf-8")
    tmp.replace(path)


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        raise ValueError("Refusing to write empty CSV: {}".format(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    fieldnames = list(rows[0].keys())
    with tmp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def _validate_finite_csv(path: Path) -> None:
    df = pd.read_csv(path)
    num_cols = df.select_dtypes(include=[np.number]).columns
    for col in num_cols:
        arr = df[col].to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            raise ValueError("Non-finite values in {} column {}".format(path.name, col))


def _bootstrap_ci(
    values: np.ndarray,
    replicates: int,
    seed: int,
) -> Tuple[float, float, float, float]:
    """Return (mean, std, ci95_low, ci95_high) using deterministic paired bootstrap."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or len(arr) == 0 or not np.all(np.isfinite(arr)):
        raise ValueError("Bootstrap input must be non-empty finite 1D vector")
    rng = np.random.RandomState(int(seed))
    idx = rng.randint(0, len(arr), size=(int(replicates), len(arr)))
    means = arr[idx].mean(axis=1)
    q = np.quantile(means, [0.025, 0.975])
    std = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    return float(np.mean(arr)), std, float(q[0]), float(q[1])


def _fpr_at_tpr(binary_labels: np.ndarray, scores: np.ndarray, target_tpr: float = 0.95) -> float:
    fpr, tpr, _ = roc_curve(binary_labels, scores)
    eligible = np.flatnonzero(tpr >= float(target_tpr))
    return float(np.min(fpr[eligible])) if len(eligible) else 1.0


def _eer(binary_labels: np.ndarray, scores: np.ndarray) -> float:
    fpr, tpr, _ = roc_curve(binary_labels, scores)
    fnr = 1.0 - tpr
    idx = int(np.argmin(np.abs(fpr - fnr)))
    return float(0.5 * (fpr[idx] + fnr[idx]))


def _compute_binary_osr_metrics(
    known_scores: np.ndarray,
    unknown_scores: np.ndarray,
) -> Dict[str, float]:
    binary = np.concatenate([np.ones(len(known_scores)), np.zeros(len(unknown_scores))])
    scores = np.concatenate([known_scores, unknown_scores])
    return {
        "auroc": float(roc_auc_score(binary, scores)),
        "aupr": float(average_precision_score(binary, scores)),
        "fpr95": _fpr_at_tpr(binary, scores, 0.95),
        "eer": _eer(binary, scores),
    }


def _load_unit_tables() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load Main (432 rows) and Stress unit-averaged (432 rows) + raw Stress (2160 rows)."""
    df_main = pd.read_csv(MAIN_CSV)
    df_stress_raw = pd.read_csv(STRESS_CSV)
    if len(df_main) != 432:
        raise ValueError("Expected 432 rows in main CSV, got {}".format(len(df_main)))
    if len(df_stress_raw) != 2160:
        raise ValueError("Expected 2160 rows in stress CSV, got {}".format(len(df_stress_raw)))

    df_stress_raw = df_stress_raw.copy()
    if "heldout_view" not in df_stress_raw.columns or "source_heldout_view" in df_stress_raw.columns:
        df_stress_raw["heldout_view"] = df_stress_raw["source_heldout_view"]
    return df_main, df_stress_raw


# ---------------------------------------------------------------------------
# Module 1: 18-Cluster vs 54-Unit Paired Bootstrap
# ---------------------------------------------------------------------------
def run_module1_18cluster_bootstrap(
    df_main: pd.DataFrame,
    df_stress_raw: pd.DataFrame,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Compute 18-cluster and 54-unit paired bootstrap CIs for Main and Stress."""
    metric_cols = [m[0] for m in PRIMARY_METRICS]
    stress_unit = (
        df_stress_raw.groupby(["method", "split_id", "heldout_view", "seed"], as_index=False)[metric_cols]
        .mean()
    )
    if len(stress_unit) != 432:
        raise ValueError("Expected 432 stress unit rows, got {}".format(len(stress_unit)))

    rows: List[Dict[str, Any]] = []
    summary_payload: Dict[str, Any] = {"replicates": BOOTSTRAP_REPLICATES, "comparisons": {}}

    for setting, df_unit in (("Main", df_main), ("Stress", stress_unit)):
        df_cluster = (
            df_unit.groupby(["method", "split_id", "heldout_view"], as_index=False)[metric_cols]
            .mean()
        )
        for primary, baseline, label in COMPARISONS:
            p54 = df_unit[df_unit["method"] == primary].set_index(["split_id", "heldout_view", "seed"]).sort_index()
            b54 = df_unit[df_unit["method"] == baseline].set_index(["split_id", "heldout_view", "seed"]).sort_index()
            if not p54.index.equals(b54.index) or len(p54) != 54:
                raise ValueError("Unmatched 54-unit index for {} {}".format(setting, label))

            p18 = df_cluster[df_cluster["method"] == primary].set_index(["split_id", "heldout_view"]).sort_index()
            b18 = df_cluster[df_cluster["method"] == baseline].set_index(["split_id", "heldout_view"]).sort_index()
            if not p18.index.equals(b18.index) or len(p18) != 18:
                raise ValueError("Unmatched 18-cluster index for {} {}".format(setting, label))

            for metric, metric_label, higher_is_better in PRIMARY_METRICS:
                raw_18 = (p18[metric] - b18[metric]).to_numpy(dtype=np.float64)
                fav_18 = raw_18 if higher_is_better else -raw_18
                raw_54 = (p54[metric] - b54[metric]).to_numpy(dtype=np.float64)
                fav_54 = raw_54 if higher_is_better else -raw_54

                r18_mean, r18_std, r18_lo, r18_hi = _bootstrap_ci(
                    raw_18, BOOTSTRAP_REPLICATES, _seed_for("m1", setting, label, metric, "raw18")
                )
                f18_mean, _, f18_lo, f18_hi = _bootstrap_ci(
                    fav_18, BOOTSTRAP_REPLICATES, _seed_for("m1", setting, label, metric, "fav18")
                )
                _, _, f54_lo, f54_hi = _bootstrap_ci(
                    fav_54, BOOTSTRAP_REPLICATES, _seed_for("m1", setting, label, metric, "fav54")
                )

                row = {
                    "setting": setting,
                    "comparison": label,
                    "primary": primary,
                    "baseline": baseline,
                    "metric": metric,
                    "metric_label": metric_label,
                    "higher_is_better": int(higher_is_better),
                    "cluster_count": 18,
                    "unit_count": 54,
                    "primary_mean": float(p18[metric].mean()),
                    "baseline_mean": float(b18[metric].mean()),
                    "raw_delta_mean": r18_mean,
                    "raw_cluster_std": r18_std,
                    "raw_ci95_low_18c": r18_lo,
                    "raw_ci95_high_18c": r18_hi,
                    "favorable_delta_mean": f18_mean,
                    "favorable_ci95_low_18c": f18_lo,
                    "favorable_ci95_high_18c": f18_hi,
                    "favorable_ci95_low_54u": f54_lo,
                    "favorable_ci95_high_54u": f54_hi,
                    "cluster_win_rate": float(np.mean(fav_18 > 0.0)),
                    "ci18_excludes_zero": int(f18_lo > 0.0 or f18_hi < 0.0),
                    "ci54_excludes_zero": int(f54_lo > 0.0 or f54_hi < 0.0),
                }
                rows.append(row)
                summary_payload["comparisons"]["{}|{}|{}".format(setting, label, metric)] = row

    _write_csv(OUTPUT_DIR / "t01_18cluster_paired_bootstrap.csv", rows)
    _atomic_write_text(
        OUTPUT_DIR / "t01_18cluster_paired_bootstrap.json",
        json.dumps(summary_payload, indent=2),
    )
    return rows, summary_payload


# ---------------------------------------------------------------------------
# Module 2: Variance Decomposition, Per-View & Per-Split Summaries
# ---------------------------------------------------------------------------
def run_module2_variance_and_breakdowns(
    df_main: pd.DataFrame,
    df_stress_raw: pd.DataFrame,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Decompose 54-unit variance into seed, split, view, and interaction components."""
    metrics = ("prototype_known_acc", "open_set_AUROC", "open_set_FPR95", "open_set_EER")
    stress_unit = (
        df_stress_raw.groupby(["method", "split_id", "heldout_view", "seed"], as_index=False)[list(metrics)]
        .mean()
    )

    var_rows: List[Dict[str, Any]] = []
    view_rows: List[Dict[str, Any]] = []
    split_rows: List[Dict[str, Any]] = []

    for setting, df_unit in (("Main", df_main), ("Stress", stress_unit)):
        for method in CORE_METHODS:
            sub = df_unit[df_unit["method"] == method].copy()
            if len(sub) != 54:
                raise ValueError("Expected 54 rows for {} {}".format(setting, method))

            for metric in metrics:
                vals = sub[metric].to_numpy(dtype=np.float64)
                grand_mean = float(np.mean(vals))
                ss_total = float(np.sum((vals - grand_mean) ** 2))

                # 18-cluster means (each has 3 seeds)
                c_means = sub.groupby(["split_id", "heldout_view"])[metric].mean()
                s_means = sub.groupby("split_id")[metric].mean()
                v_means = sub.groupby("heldout_view")[metric].mean()

                # Sum of squares decomposition for balanced 3 x 6 x 3 design:
                # SS_total = SS_split + SS_view + SS_split_x_view + SS_seed_within_cluster
                ss_split = float(18 * np.sum((s_means.to_numpy(dtype=np.float64) - grand_mean) ** 2))
                ss_view = float(9 * np.sum((v_means.to_numpy(dtype=np.float64) - grand_mean) ** 2))

                joined = sub.merge(
                    c_means.rename("c_mean").reset_index(),
                    on=["split_id", "heldout_view"],
                    how="left",
                )
                ss_within_seed = float(np.sum((joined[metric] - joined["c_mean"]) ** 2))
                ss_cluster_total = float(3 * np.sum((c_means.to_numpy(dtype=np.float64) - grand_mean) ** 2))
                ss_interaction = max(0.0, ss_cluster_total - ss_split - ss_view)

                within_stds = sub.groupby(["split_id", "heldout_view"])[metric].std(ddof=1).to_numpy(dtype=np.float64)
                rms_within_seed_std = float(np.sqrt(np.mean(within_stds ** 2)))
                between_cluster_std = float(np.std(c_means.to_numpy(dtype=np.float64), ddof=1))

                var_rows.append(
                    {
                        "setting": setting,
                        "method": method,
                        "metric": metric,
                        "grand_mean": grand_mean,
                        "total_std_54u": float(np.std(vals, ddof=1)),
                        "between_cluster_std_18c": between_cluster_std,
                        "rms_within_cluster_seed_std": rms_within_seed_std,
                        "mean_within_cluster_seed_std": float(np.mean(within_stds)),
                        "max_within_cluster_seed_std": float(np.max(within_stds)),
                        "ss_total": ss_total,
                        "ss_split": ss_split,
                        "ss_view": ss_view,
                        "ss_split_x_view": ss_interaction,
                        "ss_within_seed": ss_within_seed,
                        "pct_var_split": 100.0 * ss_split / ss_total if ss_total > 0 else 0.0,
                        "pct_var_view": 100.0 * ss_view / ss_total if ss_total > 0 else 0.0,
                        "pct_var_split_x_view": 100.0 * ss_interaction / ss_total if ss_total > 0 else 0.0,
                        "pct_var_within_seed": 100.0 * ss_within_seed / ss_total if ss_total > 0 else 0.0,
                    }
                )

        # Per-view breakdown across all 4 core methods + A5-A1 and A5-A2 deltas
        for view in HELDOUT_VIEWS:
            for method in CORE_METHODS:
                sub_v = df_unit[(df_unit["method"] == method) & (df_unit["heldout_view"] == view)]
                row: Dict[str, Any] = {
                    "setting": setting,
                    "heldout_view": view,
                    "method": method,
                    "unit_count": len(sub_v),
                    "split_count": 3,
                }
                for metric in metrics:
                    row[metric + "_mean"] = float(sub_v[metric].mean())
                    row[metric + "_std9"] = float(sub_v[metric].std(ddof=1))
                    # 3-split cluster std
                    c3 = sub_v.groupby("split_id")[metric].mean()
                    row[metric + "_split_std3"] = float(c3.std(ddof=1))
                view_rows.append(row)

        # Per-split breakdown
        for split_id in SPLITS:
            for method in CORE_METHODS:
                sub_s = df_unit[(df_unit["method"] == method) & (df_unit["split_id"] == split_id)]
                row_s: Dict[str, Any] = {
                    "setting": setting,
                    "split_id": split_id,
                    "method": method,
                    "unit_count": len(sub_s),
                    "view_count": 6,
                }
                for metric in metrics:
                    row_s[metric + "_mean"] = float(sub_s[metric].mean())
                    row_s[metric + "_std18"] = float(sub_s[metric].std(ddof=1))
                    c6 = sub_s.groupby("heldout_view")[metric].mean()
                    row_s[metric + "_view_std6"] = float(c6.std(ddof=1))
                split_rows.append(row_s)

    _write_csv(OUTPUT_DIR / "t01_variance_decomposition.csv", var_rows)
    _write_csv(OUTPUT_DIR / "t01_per_view_summary.csv", view_rows)
    _write_csv(OUTPUT_DIR / "t01_per_split_summary.csv", split_rows)
    return var_rows, view_rows, split_rows


# ---------------------------------------------------------------------------
# Module 3: Five Stress Conditions Breakdown (R2-3)
# ---------------------------------------------------------------------------
def run_module3_stress_by_condition(
    df_stress_raw: pd.DataFrame,
    stress_npz_cache: Mapping[Tuple[str, str, int], Any],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Summarize each of the 5 stress conditions with exact counts, TAR/FAR, and 18-cluster CIs."""
    op_stress_path = DZZ_STRESS_DIR / "lora_multiview_stress_operating_metrics_all.csv"
    df_op = pd.read_csv(op_stress_path)
    df_op = df_op[
        (df_op["score"] == "prototype_cosine")
        & (df_op["threshold_policy"] == "known_val_q05")
        & (df_op["method"].isin(["A1_sampler_matched_supcon_aopl", "A2_sampler_aug_ce_no_pos", "A5_mv_aug_positive_weighted"]))
    ].copy()
    if len(df_op) != 3 * 270:
        raise ValueError("Expected 810 operating rows for A1/A2/A5, got {}".format(len(df_op)))

    rows: List[Dict[str, Any]] = []
    audit: Dict[str, Any] = {}

    methods_3 = (
        "A1_sampler_matched_supcon_aopl",
        "A2_sampler_aug_ce_no_pos",
        "A5_mv_aug_positive_weighted",
    )

    for stress_view in STRESS_VIEWS:
        for method in methods_3:
            sub_rank = df_stress_raw[
                (df_stress_raw["method"] == method) & (df_stress_raw["stress_view"] == stress_view)
            ].copy()
            sub_op = df_op[
                (df_op["method"] == method) & (df_op["stress_view"] == stress_view)
            ].copy()
            if len(sub_rank) != 54 or len(sub_op) != 54:
                raise ValueError("Expected 54 rows for {} {}".format(stress_view, method))

            merged = sub_rank.merge(
                sub_op[["split_id", "source_heldout_view", "seed", "registered_TAR", "unauthorized_FAR"]],
                left_on=["split_id", "heldout_view", "seed"],
                right_on=["split_id", "source_heldout_view", "seed"],
                how="inner",
            )
            if len(merged) != 54:
                raise ValueError("Merge failed for {} {}".format(stress_view, method))

            # For A5, also pull NPZ OSCR and cross-check TAR/FAR
            if method == "A5_mv_aug_positive_weighted":
                npz_records = []
                for (split_id, heldout, seed), z in stress_npz_cache.items():
                    tau = float(np.quantile(z["validation_scores"], 0.05))
                    k_scores = z["{}__known_scores".format(stress_view)].astype(np.float64)
                    u_scores = z["{}__unknown_scores".format(stress_view)].astype(np.float64)
                    op_k = z["{}__operating_known_scores".format(stress_view)].astype(np.float64)
                    op_u = z["{}__operating_unknown_scores".format(stress_view)].astype(np.float64)
                    k_pred = z["{}__known_prediction".format(stress_view)].astype(np.int64)
                    k_lbl = z["{}__known_labels".format(stress_view)].astype(np.int64)
                    oscr_val = open_set_classification_rate(k_scores, k_pred == k_lbl, u_scores)
                    npz_records.append(
                        {
                            "split_id": split_id,
                            "heldout_view": heldout,
                            "seed": seed,
                            "oscr_npz": oscr_val,
                            "tar_npz": float(np.mean(op_k >= tau)),
                            "far_npz": float(np.mean(op_u >= tau)),
                        }
                    )
                df_npz = pd.DataFrame(npz_records)
                merged = merged.merge(df_npz, on=["split_id", "heldout_view", "seed"], how="inner")
                tar_diff = float(np.max(np.abs(merged["tar_npz"] - merged["registered_TAR"])))
                far_diff = float(np.max(np.abs(merged["far_npz"] - merged["unauthorized_FAR"])))
                audit[stress_view] = {
                    "max_abs_tar_diff_npz_vs_dzz_csv": tar_diff,
                    "max_abs_far_diff_npz_vs_dzz_csv": far_diff,
                }

            cluster_cols = [
                "prototype_known_acc",
                "open_set_AUROC",
                "open_set_FPR95",
                "open_set_EER",
                "registered_TAR",
                "unauthorized_FAR",
            ]
            if "oscr_npz" in merged.columns:
                cluster_cols.append("oscr_npz")

            c18 = merged.groupby(["split_id", "heldout_view"], as_index=False)[cluster_cols].mean()

            row: Dict[str, Any] = {
                "stress_view": stress_view,
                "method": method,
                "unit_count": 54,
                "cluster_count": 18,
                "known_queries_per_unit": 1200,
                "unknown_queries_per_unit": 800,
                "total_known_queries": 54 * 1200,
                "total_unknown_queries": 54 * 800,
            }
            for col in ("prototype_known_acc", "open_set_AUROC", "open_set_FPR95", "open_set_EER", "registered_TAR", "unauthorized_FAR"):
                m, s, lo, hi = _bootstrap_ci(
                    c18[col].to_numpy(dtype=np.float64),
                    BOOTSTRAP_REPLICATES,
                    _seed_for("m3", stress_view, method, col),
                )
                row[col + "_mean"] = m
                row[col + "_cluster_std"] = s
                row[col + "_ci95_low"] = lo
                row[col + "_ci95_high"] = hi

            if "oscr_npz" in c18.columns:
                m, s, lo, hi = _bootstrap_ci(
                    c18["oscr_npz"].to_numpy(dtype=np.float64),
                    BOOTSTRAP_REPLICATES,
                    _seed_for("m3", stress_view, method, "oscr_npz"),
                )
                row["oscr_mean"] = m
                row["oscr_cluster_std"] = s
                row["oscr_ci95_low"] = lo
                row["oscr_ci95_high"] = hi
            else:
                row["oscr_mean"] = np.nan
                row["oscr_cluster_std"] = np.nan
                row["oscr_ci95_low"] = np.nan
                row["oscr_ci95_high"] = np.nan

            rows.append(row)

    # Also add aggregate Stress rows for A1/A2/A5 (macro across 5 stress views within unit -> 18 clusters)
    for method in methods_3:
        sub_rank = df_stress_raw[df_stress_raw["method"] == method].copy()
        sub_op = df_op[df_op["method"] == method].copy()
        u_rank = sub_rank.groupby(["split_id", "heldout_view", "seed"], as_index=False)[
            ["prototype_known_acc", "open_set_AUROC", "open_set_FPR95", "open_set_EER"]
        ].mean()
        u_op = sub_op.groupby(["split_id", "source_heldout_view", "seed"], as_index=False)[
            ["registered_TAR", "unauthorized_FAR"]
        ].mean().rename(columns={"source_heldout_view": "heldout_view"})
        merged_u = u_rank.merge(u_op, on=["split_id", "heldout_view", "seed"], how="inner")
        c18 = merged_u.groupby(["split_id", "heldout_view"], as_index=False)[
            ["prototype_known_acc", "open_set_AUROC", "open_set_FPR95", "open_set_EER", "registered_TAR", "unauthorized_FAR"]
        ].mean()
        agg_row: Dict[str, Any] = {
            "stress_view": "ALL_5_STRESS_MACRO",
            "method": method,
            "unit_count": 270,
            "cluster_count": 18,
            "known_queries_per_unit": 6000,
            "unknown_queries_per_unit": 4000,
            "total_known_queries": 54 * 6000,
            "total_unknown_queries": 54 * 4000,
        }
        for col in ("prototype_known_acc", "open_set_AUROC", "open_set_FPR95", "open_set_EER", "registered_TAR", "unauthorized_FAR"):
            m, s, lo, hi = _bootstrap_ci(
                c18[col].to_numpy(dtype=np.float64),
                BOOTSTRAP_REPLICATES,
                _seed_for("m3_agg", method, col),
            )
            agg_row[col + "_mean"] = m
            agg_row[col + "_cluster_std"] = s
            agg_row[col + "_ci95_low"] = lo
            agg_row[col + "_ci95_high"] = hi
        agg_row["oscr_mean"] = np.nan
        agg_row["oscr_cluster_std"] = np.nan
        agg_row["oscr_ci95_low"] = np.nan
        agg_row["oscr_ci95_high"] = np.nan
        rows.append(agg_row)

    _write_csv(OUTPUT_DIR / "t01_stress_by_condition.csv", rows)
    return rows, audit


# ---------------------------------------------------------------------------
# Module 4: A5 Per-Device Analysis & OSCR from 108 FP32 NPZ Caches
# ---------------------------------------------------------------------------
def _load_npz_caches() -> Tuple[Dict[Tuple[str, str, int], Any], Dict[Tuple[str, str, int], Any]]:
    main_cache: Dict[Tuple[str, str, int], Any] = {}
    stress_cache: Dict[Tuple[str, str, int], Any] = {}
    for split_id in SPLITS:
        for view in HELDOUT_VIEWS:
            for seed in SEEDS:
                seed_dir = "seed_{:03d}".format(seed)
                p_main = PTQ_CONFIRM_DIR / ("split_" + split_id) / ("heldout_" + view) / seed_dir / "scores_FP32.npz"
                p_stress = STRESS_CONFIRM_DIR / ("split_" + split_id) / ("heldout_" + view) / seed_dir / "scores_FP32.npz"
                if not p_main.exists():
                    raise FileNotFoundError("Missing Main NPZ: {}".format(p_main))
                if not p_stress.exists():
                    raise FileNotFoundError("Missing Stress NPZ: {}".format(p_stress))
                main_cache[(split_id, view, seed)] = np.load(p_main, allow_pickle=False)
                stress_cache[(split_id, view, seed)] = np.load(p_stress, allow_pickle=False)
    return main_cache, stress_cache


def _summarize_per_device(
    unit_device_known_rows: Sequence[Mapping[str, Any]],
    unit_device_unknown_rows: Sequence[Mapping[str, Any]],
    setting_label: str,
) -> List[Dict[str, Any]]:
    df_k = pd.DataFrame(unit_device_known_rows)
    df_u = pd.DataFrame(unit_device_unknown_rows)
    out: List[Dict[str, Any]] = []
    for dev in range(31, 41):
        sub_k = df_k[df_k["device_id"] == dev]
        sub_u = df_u[df_u["device_id"] == dev]

        row: Dict[str, Any] = {
            "setting": setting_label,
            "device_id": dev,
            "known_unit_count": int(len(sub_k)),
            "known_cluster_count": int(sub_k[["split_id", "heldout_view"]].drop_duplicates().shape[0]) if len(sub_k) else 0,
            "known_query_packets": int(sub_k["n_queries"].sum()) if len(sub_k) else 0,
            "known_proto_acc_mean": float(sub_k["proto_acc"].mean()) if len(sub_k) else np.nan,
            "known_proto_acc_std": float(sub_k["proto_acc"].std(ddof=1)) if len(sub_k) > 1 else 0.0,
            "known_tar_q05_mean": float(sub_k["tar_q05"].mean()) if len(sub_k) else np.nan,
            "known_tar_q05_std": float(sub_k["tar_q05"].std(ddof=1)) if len(sub_k) > 1 else 0.0,
            "known_score_mean": float(sub_k["score_mean"].mean()) if len(sub_k) else np.nan,
            "top_confused_target": str(sub_k["top_confused_target"].mode().iloc[0]) if len(sub_k) else "none",
            "unknown_unit_count": int(len(sub_u)),
            "unknown_cluster_count": int(sub_u[["split_id", "heldout_view"]].drop_duplicates().shape[0]) if len(sub_u) else 0,
            "unknown_query_packets": int(sub_u["n_queries"].sum()) if len(sub_u) else 0,
            "unknown_far_q05_mean": float(sub_u["far_q05"].mean()) if len(sub_u) else np.nan,
            "unknown_far_q05_std": float(sub_u["far_q05"].std(ddof=1)) if len(sub_u) > 1 else 0.0,
            "unknown_auroc_vs_known_mean": float(sub_u["auroc_vs_known"].mean()) if len(sub_u) else np.nan,
            "unknown_fpr95_vs_known_mean": float(sub_u["fpr95_vs_known"].mean()) if len(sub_u) else np.nan,
            "unknown_score_mean": float(sub_u["score_mean"].mean()) if len(sub_u) else np.nan,
        }
        out.append(row)
    return out


def run_module4_a5_npz_analysis(
    df_main: pd.DataFrame,
    df_stress_raw: pd.DataFrame,
    main_cache: Mapping[Tuple[str, str, int], Any],
    stress_cache: Mapping[Tuple[str, str, int], Any],
) -> Dict[str, Any]:
    """Compute A5 per-device metrics and unit/cluster OSCR from 108 FP32 NPZ files."""
    main_k_rows: List[Dict[str, Any]] = []
    main_u_rows: List[Dict[str, Any]] = []
    stress_k_rows: List[Dict[str, Any]] = []
    stress_u_rows: List[Dict[str, Any]] = []
    unit_audit_rows: List[Dict[str, Any]] = []

    a5_main_csv = df_main[df_main["method"] == "A5_mv_aug_positive_weighted"].set_index(
        ["split_id", "heldout_view", "seed"]
    )
    a5_stress_csv = df_stress_raw[df_stress_raw["method"] == "A5_mv_aug_positive_weighted"].set_index(
        ["split_id", "heldout_view", "seed", "stress_view"]
    )

    for (split_id, view, seed), z_m in sorted(main_cache.items()):
        tau_m = float(np.quantile(z_m["validation_scores"], 0.05))
        proto_classes = z_m["prototype_classes"].astype(np.int64)
        k_scores = z_m["known_scores"].astype(np.float64)
        u_scores = z_m["unknown_scores"].astype(np.float64)
        op_k = z_m["operating_known_scores"].astype(np.float64)
        op_u = z_m["operating_unknown_scores"].astype(np.float64)
        k_mat = z_m["known_score_matrix"].astype(np.float64)
        k_pred = proto_classes[np.argmax(k_mat, axis=1)]
        k_lbl = z_m["known_labels"].astype(np.int64)
        u_lbl = z_m["unknown_labels"].astype(np.int64)

        osr_m = _compute_binary_osr_metrics(k_scores, u_scores)
        oscr_m = open_set_classification_rate(k_scores, k_pred == k_lbl, u_scores)
        acc_m = float(np.mean(k_pred == k_lbl))
        tar_m = float(np.mean(op_k >= tau_m))
        far_m = float(np.mean(op_u >= tau_m))

        csv_row_m = a5_main_csv.loc[(split_id, view, seed)]
        unit_audit_rows.append(
            {
                "setting": "Main",
                "stress_view": "heldout_" + view,
                "split_id": split_id,
                "heldout_view": view,
                "seed": seed,
                "proto_acc_npz": acc_m,
                "auroc_npz": osr_m["auroc"],
                "fpr95_npz": osr_m["fpr95"],
                "eer_npz": osr_m["eer"],
                "oscr_npz": oscr_m,
                "tar_q05_npz": tar_m,
                "far_q05_npz": far_m,
                "auroc_csv": float(csv_row_m["open_set_AUROC"]),
                "auroc_diff": osr_m["auroc"] - float(csv_row_m["open_set_AUROC"]),
                "fpr95_diff": osr_m["fpr95"] - float(csv_row_m["open_set_FPR95"]),
            }
        )

        # Per-device Main
        for dev in np.unique(k_lbl):
            mask = k_lbl == dev
            preds_d = k_pred[mask]
            wrong = preds_d[preds_d != dev]
            if len(wrong):
                vals, cnts = np.unique(wrong, return_counts=True)
                top_conf = "{}:{}".format(int(vals[np.argmax(cnts)]), int(np.max(cnts)))
            else:
                top_conf = "none"
            main_k_rows.append(
                {
                    "split_id": split_id,
                    "heldout_view": view,
                    "seed": seed,
                    "device_id": int(dev),
                    "n_queries": int(np.sum(mask)),
                    "proto_acc": float(np.mean(preds_d == dev)),
                    "tar_q05": float(np.mean(op_k[mask] >= tau_m)),
                    "score_mean": float(np.mean(k_scores[mask])),
                    "top_confused_target": top_conf,
                }
            )
        for dev in np.unique(u_lbl):
            mask = u_lbl == dev
            u_sub = u_scores[mask]
            osr_d = _compute_binary_osr_metrics(k_scores, u_sub)
            main_u_rows.append(
                {
                    "split_id": split_id,
                    "heldout_view": view,
                    "seed": seed,
                    "device_id": int(dev),
                    "n_queries": int(np.sum(mask)),
                    "far_q05": float(np.mean(op_u[mask] >= tau_m)),
                    "auroc_vs_known": osr_d["auroc"],
                    "fpr95_vs_known": osr_d["fpr95"],
                    "score_mean": float(np.mean(u_sub)),
                }
            )

        # Stress NPZ
        z_s = stress_cache[(split_id, view, seed)]
        tau_s = float(np.quantile(z_s["validation_scores"], 0.05))
        for sv in STRESS_VIEWS:
            ks = z_s["{}__known_scores".format(sv)].astype(np.float64)
            us = z_s["{}__unknown_scores".format(sv)].astype(np.float64)
            ok = z_s["{}__operating_known_scores".format(sv)].astype(np.float64)
            ou = z_s["{}__operating_unknown_scores".format(sv)].astype(np.float64)
            kp = z_s["{}__known_prediction".format(sv)].astype(np.int64)
            kl = z_s["{}__known_labels".format(sv)].astype(np.int64)
            ul = z_s["{}__unknown_labels".format(sv)].astype(np.int64)

            osr_s = _compute_binary_osr_metrics(ks, us)
            oscr_s = open_set_classification_rate(ks, kp == kl, us)
            acc_s = float(np.mean(kp == kl))
            tar_s = float(np.mean(ok >= tau_s))
            far_s = float(np.mean(ou >= tau_s))

            csv_row_s = a5_stress_csv.loc[(split_id, view, seed, sv)]
            unit_audit_rows.append(
                {
                    "setting": "Stress",
                    "stress_view": sv,
                    "split_id": split_id,
                    "heldout_view": view,
                    "seed": seed,
                    "proto_acc_npz": acc_s,
                    "auroc_npz": osr_s["auroc"],
                    "fpr95_npz": osr_s["fpr95"],
                    "eer_npz": osr_s["eer"],
                    "oscr_npz": oscr_s,
                    "tar_q05_npz": tar_s,
                    "far_q05_npz": far_s,
                    "auroc_csv": float(csv_row_s["open_set_AUROC"]),
                    "auroc_diff": osr_s["auroc"] - float(csv_row_s["open_set_AUROC"]),
                    "fpr95_diff": osr_s["fpr95"] - float(csv_row_s["open_set_FPR95"]),
                }
            )

            for dev in np.unique(kl):
                mask = kl == dev
                preds_d = kp[mask]
                wrong = preds_d[preds_d != dev]
                if len(wrong):
                    vals, cnts = np.unique(wrong, return_counts=True)
                    top_conf = "{}:{}".format(int(vals[np.argmax(cnts)]), int(np.max(cnts)))
                else:
                    top_conf = "none"
                stress_k_rows.append(
                    {
                        "split_id": split_id,
                        "heldout_view": view,
                        "stress_view": sv,
                        "seed": seed,
                        "device_id": int(dev),
                        "n_queries": int(np.sum(mask)),
                        "proto_acc": float(np.mean(preds_d == dev)),
                        "tar_q05": float(np.mean(ok[mask] >= tau_s)),
                        "score_mean": float(np.mean(ks[mask])),
                        "top_confused_target": top_conf,
                    }
                )
            for dev in np.unique(ul):
                mask = ul == dev
                u_sub = us[mask]
                osr_d = _compute_binary_osr_metrics(ks, u_sub)
                stress_u_rows.append(
                    {
                        "split_id": split_id,
                        "heldout_view": view,
                        "stress_view": sv,
                        "seed": seed,
                        "device_id": int(dev),
                        "n_queries": int(np.sum(mask)),
                        "far_q05": float(np.mean(ou[mask] >= tau_s)),
                        "auroc_vs_known": osr_d["auroc"],
                        "fpr95_vs_known": osr_d["fpr95"],
                        "score_mean": float(np.mean(u_sub)),
                    }
                )

    dev_main_summary = _summarize_per_device(main_k_rows, main_u_rows, "Main_LOVO")
    dev_stress_summary = _summarize_per_device(stress_k_rows, stress_u_rows, "Stress_All5")
    # Also per-device breakdown per stress condition for moving stress diagnostics
    for sv in STRESS_VIEWS:
        sv_k = [r for r in stress_k_rows if r["stress_view"] == sv]
        sv_u = [r for r in stress_u_rows if r["stress_view"] == sv]
        dev_stress_summary.extend(_summarize_per_device(sv_k, sv_u, "Stress_" + sv))

    _write_csv(OUTPUT_DIR / "t01_a5_per_device_main.csv", dev_main_summary)
    _write_csv(OUTPUT_DIR / "t01_a5_per_device_stress.csv", dev_stress_summary)
    _write_csv(OUTPUT_DIR / "t01_a5_unit_oscr_audit.csv", unit_audit_rows)

    df_audit = pd.DataFrame(unit_audit_rows)
    df_m = df_audit[df_audit["setting"] == "Main"]
    df_s = df_audit[df_audit["setting"] == "Stress"]
    s_unit = df_s.groupby(["split_id", "heldout_view", "seed"], as_index=False)[
        ["proto_acc_npz", "auroc_npz", "fpr95_npz", "eer_npz", "oscr_npz", "tar_q05_npz", "far_q05_npz"]
    ].mean()

    c18_m = df_m.groupby(["split_id", "heldout_view"], as_index=False)[
        ["proto_acc_npz", "auroc_npz", "fpr95_npz", "eer_npz", "oscr_npz", "tar_q05_npz", "far_q05_npz"]
    ].mean()
    c18_s = s_unit.groupby(["split_id", "heldout_view"], as_index=False)[
        ["proto_acc_npz", "auroc_npz", "fpr95_npz", "eer_npz", "oscr_npz", "tar_q05_npz", "far_q05_npz"]
    ].mean()

    return {
        "main_units": int(len(df_m)),
        "stress_unit_view_rows": int(len(df_s)),
        "main_max_abs_auroc_diff_vs_csv": float(np.max(np.abs(df_m["auroc_diff"]))),
        "main_max_abs_fpr95_diff_vs_csv": float(np.max(np.abs(df_m["fpr95_diff"]))),
        "stress_max_abs_auroc_diff_vs_csv": float(np.max(np.abs(df_s["auroc_diff"]))),
        "stress_max_abs_fpr95_diff_vs_csv": float(np.max(np.abs(df_s["fpr95_diff"]))),
        "a5_main_oscr_18c_mean": float(c18_m["oscr_npz"].mean()),
        "a5_main_auroc_npz_mean": float(c18_m["auroc_npz"].mean()),
        "a5_main_tar_npz_mean": float(c18_m["tar_q05_npz"].mean()),
        "a5_main_far_npz_mean": float(c18_m["far_q05_npz"].mean()),
        "a5_stress_oscr_18c_mean": float(c18_s["oscr_npz"].mean()),
        "a5_stress_auroc_npz_mean": float(c18_s["auroc_npz"].mean()),
        "a5_stress_tar_npz_mean": float(c18_s["tar_q05_npz"].mean()),
        "a5_stress_far_npz_mean": float(c18_s["far_q05_npz"].mean()),
    }


# ---------------------------------------------------------------------------
# Module 5: Historical Training Wall Time & Cost Audit (R2-10)
# ---------------------------------------------------------------------------
def run_module5_cost_audit() -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Aggregate elapsed_sec across 432 DZZ summary.json files and audit existing cost CSVs."""
    summary_files = sorted(DZZ_MAIN_DIR.glob("*/*/*/*/summary.json"))
    if len(summary_files) != 432:
        raise ValueError("Expected 432 summary.json files, got {}".format(len(summary_files)))

    records = []
    for path in summary_files:
        payload = json.loads(path.read_text(encoding="utf-8"))
        elapsed_sec = float(payload["elapsed_sec"])
        records.append(
            {
                "method": str(payload["method"]),
                "split_id": str(payload["split_id"]),
                "heldout_view": str(payload["heldout_view"]),
                "seed": int(payload["seed"]),
                "elapsed_sec": elapsed_sec,
                "elapsed_min": elapsed_sec / 60.0,
            }
        )
    df = pd.DataFrame(records)
    wall_rows: List[Dict[str, Any]] = []
    for method, grp in df.groupby("method"):
        mins = grp["elapsed_min"].to_numpy(dtype=np.float64)
        secs = grp["elapsed_sec"].to_numpy(dtype=np.float64)
        wall_rows.append(
            {
                "method": str(method),
                "run_count": int(len(grp)),
                "mean_sec": float(np.mean(secs)),
                "mean_min": float(np.mean(mins)),
                "median_min": float(np.median(mins)),
                "std_min": float(np.std(mins, ddof=1)),
                "min_min": float(np.min(mins)),
                "max_min": float(np.max(mins)),
                "total_hours": float(np.sum(secs) / 3600.0),
            }
        )
    _write_csv(OUTPUT_DIR / "t01_training_wall_time.csv", wall_rows)

    enc_cost = pd.read_csv(ARTIFACTS_RESULTS / "p3_encoder_cost_v1.csv").to_dict("records")
    scr_cost = pd.read_csv(ARTIFACTS_RESULTS / "p3_scorer_cost_v1.csv").to_dict("records")
    trn_cost = pd.read_csv(ARTIFACTS_RESULTS / "p3_training_cost_v1.csv").to_dict("records")
    fp32_prof = pd.read_csv(FP32_PROFILE_DIR / "profile.csv").to_dict("records")
    fp32_json = json.loads((FP32_PROFILE_DIR / "profile.json").read_text(encoding="utf-8"))

    audit_payload = {
        "primary_lora_historical_wall_time_summary": wall_rows,
        "primary_lora_rtx4090_b1_profile": {
            "gpu": fp32_json["runtime"]["gpu"],
            "torch": fp32_json["runtime"]["python_torch"],
            "parameters": fp32_json["model"]["parameter_count"],
            "rows": fp32_prof,
        },
        "external_p3_encoder_cost_rows": len(enc_cost),
        "external_p3_scorer_cost_rows": len(scr_cost),
        "external_p3_training_cost_rows": len(trn_cost),
        "already_measured_fields": [
            "external batch_size (64/256/512) in p3_encoder_cost_v1.csv",
            "external known_classes / prototype count (12/12/100) and CPU cosine/mahalanobis/arpl_native fit+score time in p3_scorer_cost_v1.csv",
            "primary LoRa B=1 RTX 4090 MACs (0.8632 GMACs) & encoder latency (1.4636 ms mean) in fp32_deployment_profile",
            "primary LoRa 432-run historical elapsed_sec (A1 ~44.59m, A2 ~61.03m, A5 ~61.13m)",
        ],
        "remaining_for_t07_on_rtx4090": [
            "host-to-device (H2D) transfer latency across B=1 and batch sizes for all 4 datasets",
            "end-to-end (H2D + encoder + scorer) latency including primary LoRa cosine & Mahalanobis scorer",
            "controlled single-GPU wall-time verification for primary LoRa CE/A1/A2/MV-APL/LogitNorm",
        ],
    }
    _atomic_write_text(
        OUTPUT_DIR / "t01_cost_summary_audit.json",
        json.dumps(audit_payload, indent=2),
    )
    return wall_rows, audit_payload


# ---------------------------------------------------------------------------
# Module 6: A4 / A4C Alignment & Checkpoint Audit (R2-6, R2-10)
# ---------------------------------------------------------------------------
def run_module6_a4_a4c_audit(df_main: pd.DataFrame) -> Dict[str, Any]:
    """Verify unit-by-unit alignment of A4 in mv_rows.csv vs primary_ablation_main_v1.csv and A4C checkpoints."""
    enh_summary = json.loads((ENH_RESULTS_DIR / "enhancement_summary.json").read_text(encoding="utf-8"))
    mv_rows = pd.read_csv(ENH_RESULTS_DIR / "mv_rows.csv")
    a4_mv = mv_rows[mv_rows["profile_id"] == "A4_all_target_uniform"].copy()
    a4_csv = df_main[df_main["method"] == "A4_mv_aug_positive_uniform"].copy()

    merged = a4_mv.merge(
        a4_csv,
        left_on=["split", "heldout", "seed"],
        right_on=["split_id", "heldout_view", "seed"],
        suffixes=("_enh", "_main_csv"),
    )
    if len(merged) != 54:
        raise ValueError("Expected 54 matched A4 rows, got {}".format(len(merged)))

    check_metrics = (
        "closed_set_target_acc",
        "prototype_known_acc",
        "open_set_AUROC",
        "open_set_FPR95",
        "open_set_EER",
        "unseen_enrollment_acc",
    )
    diffs = {}
    for m in check_metrics:
        d = (merged[m + "_enh"] - merged[m + "_main_csv"]).to_numpy(dtype=np.float64)
        diffs[m] = {
            "enh_mean": float(merged[m + "_enh"].mean()),
            "main_csv_mean": float(merged[m + "_main_csv"].mean()),
            "max_abs_diff": float(np.max(np.abs(d))),
            "mean_diff": float(np.mean(d)),
        }

    final_ckpts = sorted(A4C_CKPT_DIR.glob("split_*/heldout_*/seed_*/final_model.pt"))
    payload = {
        "a4_matched_units": len(merged),
        "a4_alignment_vs_primary_main_csv": diffs,
        "a4_minus_a4c_18cluster_summary": enh_summary["mv_apl"]["cluster_paired_bootstrap"]["expanded_minus_raw_targets"],
        "a4c_final_model_checkpoint_count": len(final_ckpts),
        "a4c_checkpoint_dir": _rel(A4C_CKPT_DIR),
        "a4c_stress_coverage_status": "NOT_YET_EVALUATED_ON_STRESS (queued for Stage 2 T02 zero-training inference)",
    }
    _atomic_write_text(OUTPUT_DIR / "t01_a4_a4c_alignment_audit.json", json.dumps(payload, indent=2))
    return payload


# ---------------------------------------------------------------------------
# Module 7: Main LoRa 7-Scorer Baseline Audit (R2-8)
# ---------------------------------------------------------------------------
def run_module7_7scorer_audit(df_main: pd.DataFrame, df_stress_raw: pd.DataFrame) -> Dict[str, Any]:
    """Re-aggregate historical 7-scorer baselines over 18 clusters and audit vs primary CSVs."""
    df_m7 = pd.read_csv(DZZ_MAIN_DIR / "lora_multiview_score_baselines_all_eval_final.csv")
    df_s7 = pd.read_csv(DZZ_STRESS_DIR / "lora_multiview_stress_score_baselines_all.csv")

    target_methods = (
        "A1_sampler_matched_supcon_aopl",
        "A2_sampler_aug_ce_no_pos",
        "A4_mv_aug_positive_uniform",
        "A5_mv_aug_positive_weighted",
    )

    out_rows: List[Dict[str, Any]] = []
    # Main
    sub_m = df_m7[df_m7["method"].isin(target_methods)].copy()
    for (method, score_family, score), grp in sub_m.groupby(["method", "score_family", "score"]):
        if len(grp) != 54:
            raise ValueError("Expected 54 rows for Main {} {}, got {}".format(method, score, len(grp)))
        c18 = grp.groupby(["split_id", "heldout_view"], as_index=False)[["auroc", "aupr", "fpr95", "eer"]].mean()
        row: Dict[str, Any] = {
            "setting": "Main",
            "method": method,
            "score_family": score_family,
            "score": score,
            "unit_count": 54,
            "cluster_count": 18,
        }
        for m in ("auroc", "aupr", "fpr95", "eer"):
            mean, std, lo, hi = _bootstrap_ci(
                c18[m].to_numpy(dtype=np.float64),
                BOOTSTRAP_REPLICATES,
                _seed_for("m7", "Main", method, score, m),
            )
            row[m + "_mean"] = mean
            row[m + "_cluster_std"] = std
            row[m + "_ci95_low"] = lo
            row[m + "_ci95_high"] = hi
        out_rows.append(row)

    # Stress
    sub_s = df_s7[df_s7["method"].isin(target_methods)].copy()
    for (method, score_family, score), grp in sub_s.groupby(["method", "score_family", "score"]):
        if len(grp) != 270:
            raise ValueError("Expected 270 rows for Stress {} {}, got {}".format(method, score, len(grp)))
        u54 = grp.groupby(["split_id", "source_heldout_view", "seed"], as_index=False)[
            ["auroc", "aupr", "fpr95", "eer"]
        ].mean()
        c18 = u54.groupby(["split_id", "source_heldout_view"], as_index=False)[
            ["auroc", "aupr", "fpr95", "eer"]
        ].mean()
        row = {
            "setting": "Stress",
            "method": method,
            "score_family": score_family,
            "score": score,
            "unit_count": 270,
            "cluster_count": 18,
        }
        for m in ("auroc", "aupr", "fpr95", "eer"):
            mean, std, lo, hi = _bootstrap_ci(
                c18[m].to_numpy(dtype=np.float64),
                BOOTSTRAP_REPLICATES,
                _seed_for("m7", "Stress", method, score, m),
            )
            row[m + "_mean"] = mean
            row[m + "_cluster_std"] = std
            row[m + "_ci95_low"] = lo
            row[m + "_ci95_high"] = hi
        out_rows.append(row)

    _write_csv(OUTPUT_DIR / "t01_main_7scorer_audit.csv", out_rows)

    # Audit prototype_cosine vs primary_ablation_*_v1.csv
    df_out = pd.DataFrame(out_rows)
    discrepancies: Dict[str, Any] = {}
    stress_u = df_stress_raw.groupby(["method", "split_id", "heldout_view", "seed"], as_index=False)[
        ["open_set_AUROC", "open_set_FPR95", "open_set_EER"]
    ].mean()
    for setting, df_ref in (("Main", df_main), ("Stress", stress_u)):
        for method in target_methods:
            r7 = df_out[
                (df_out["setting"] == setting)
                & (df_out["method"] == method)
                & (df_out["score"] == "prototype_cosine")
            ].iloc[0]
            rr = df_ref[df_ref["method"] == method]
            discrepancies["{}|{}".format(setting, method)] = {
                "hist_7scorer_auroc": float(r7["auroc_mean"]),
                "primary_csv_auroc": float(rr["open_set_AUROC"].mean()),
                "auroc_diff": float(r7["auroc_mean"] - rr["open_set_AUROC"].mean()),
                "hist_7scorer_fpr95": float(r7["fpr95_mean"]),
                "primary_csv_fpr95": float(rr["open_set_FPR95"].mean()),
                "fpr95_diff": float(r7["fpr95_mean"] - rr["open_set_FPR95"].mean()),
            }

    payload = {
        "row_count": len(out_rows),
        "prototype_cosine_discrepancy_vs_primary_csv": discrepancies,
        "note": "Small ~0.0001-0.0019 historical R39 discrepancies reflect archive export rounding/re-eval lineage; do not mix raw deltas across sources.",
    }
    _atomic_write_text(OUTPUT_DIR / "t01_main_7scorer_audit.json", json.dumps(payload, indent=2))
    return payload


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run T01 18-cluster paired bootstrap, variance decomposition, and per-view/split breakdowns."
    )
    parser.add_argument(
        "--mode",
        choices=("public", "full"),
        default="public",
        help="'public' (default) runs Modules 1-2 from frozen public CSVs; 'full' also runs legacy NPZ/DZZ/cost audits.",
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Optional output directory (default: artifacts/round3_r2/t01_stats).",
    )
    parser.add_argument(
        "--legacy-root",
        default=None,
        help="Optional root containing legacy NPZ/profiling subdirs (ptq_confirmation, stress_quantization_confirmation, evidence/enhancement_v1_results, fp32_deployment_profile) for --mode full.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    global OUTPUT_DIR, PTQ_CONFIRM_DIR, STRESS_CONFIRM_DIR, ENH_RESULTS_DIR, FP32_PROFILE_DIR
    if args.out_dir:
        OUTPUT_DIR = Path(args.out_dir).resolve()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df_main, df_stress_raw = _load_unit_tables()

    m1_rows, m1_summary = run_module1_18cluster_bootstrap(df_main, df_stress_raw)
    m2_var, m2_view, m2_split = run_module2_variance_and_breakdowns(df_main, df_stress_raw)

    manifest: Dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "mode": args.mode,
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "bootstrap_base_seed": BOOTSTRAP_BASE_SEED,
        "public_reproduced_outputs": [
            "t01_18cluster_paired_bootstrap.csv",
            "t01_18cluster_paired_bootstrap.json",
            "t01_variance_decomposition.csv",
            "t01_per_view_summary.csv",
            "t01_per_split_summary.csv",
        ],
        "m1_row_count": len(m1_rows),
        "m2_variance_rows": len(m2_var),
        "m2_view_rows": len(m2_view),
        "m2_split_rows": len(m2_split),
    }

    if args.mode == "full":
        if not args.legacy_root:
            raise ValueError("--mode full requires --legacy-root pointing to historical NPZ/profiling archives.")
        legacy_root = Path(args.legacy_root).resolve()
        PTQ_CONFIRM_DIR = legacy_root / "ptq_confirmation"
        STRESS_CONFIRM_DIR = legacy_root / "stress_quantization_confirmation"
        ENH_RESULTS_DIR = legacy_root / "evidence" / "enhancement_v1_results"
        FP32_PROFILE_DIR = legacy_root / "fp32_deployment_profile"

        main_cache, stress_cache = _load_npz_caches()
        m3_rows, m3_audit = run_module3_stress_by_condition(df_stress_raw, stress_cache)
        m4_audit = run_module4_a5_npz_analysis(df_main, df_stress_raw, main_cache, stress_cache)
        m5_wall, m5_audit = run_module5_cost_audit()
        m6_audit = run_module6_a4_a4c_audit(df_main)
        m7_audit = run_module7_7scorer_audit(df_main, df_stress_raw)
        manifest.update(
            {
                "m3_stress_condition_rows": len(m3_rows),
                "m3_npz_vs_dzz_audit": m3_audit,
                "m4_a5_npz_audit": m4_audit,
                "m5_wall_time_methods": len(m5_wall),
                "m6_a4c_checkpoints": m6_audit["a4c_final_model_checkpoint_count"],
                "m7_7scorer_rows": m7_audit["row_count"],
            }
        )
    else:
        manifest["skipped_full_only_modules"] = [
            "module3_stress_by_condition_npz_audit",
            "module4_a5_npz_per_device_analysis",
            "module5_historical_wall_time_and_profile_audit",
            "module6_legacy_a4_a4c_alignment_audit",
            "module7_legacy_7scorer_audit",
        ]
        manifest["note"] = (
            "Public mode reproduces 18-cluster paired bootstrap CIs, variance decomposition, "
            "per-view (Table S27), and per-split/leave-one-split-out breakdowns from frozen public CSVs. "
            "Precomputed full-archive outputs are archived under results/post_freeze_diagnostics/t01_stats/."
        )

    # Validate finite values across all generated CSVs (except expected NaN in non-A5 OSCR rows of m3)
    for csv_path in sorted(OUTPUT_DIR.glob("*.csv")):
        if csv_path.name == "t01_stress_by_condition.csv":
            df_chk = pd.read_csv(csv_path)
            non_oscr = df_chk[[c for c in df_chk.columns if not c.startswith("oscr_")]]
            for col in non_oscr.select_dtypes(include=[np.number]).columns:
                if not np.all(np.isfinite(non_oscr[col].to_numpy(dtype=np.float64))):
                    raise ValueError("Non-finite in {} {}".format(csv_path.name, col))
        else:
            _validate_finite_csv(csv_path)

    _atomic_write_text(OUTPUT_DIR / "t01_manifest.json", json.dumps(manifest, indent=2))
    print("T01 completed successfully ({} mode). Summary:".format(args.mode))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
