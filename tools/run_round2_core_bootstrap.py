from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]

METHODS = (
    "A2_sampler_aug_ce_no_pos",
    "A4_mv_aug_positive_uniform",
    "A5_mv_aug_positive_weighted",
)

COMPARISONS = (
    ("A4_mv_aug_positive_uniform", "A2_sampler_aug_ce_no_pos", "A4 - A2"),
    ("A5_mv_aug_positive_weighted", "A2_sampler_aug_ce_no_pos", "A5 - A2"),
)

METRICS = (
    ("closed_set_target_acc", "Known ACC", True),
    ("open_set_AUROC", "AUROC", True),
    ("open_set_FPR95", "FPR95", False),
    ("open_set_EER", "EER", False),
    ("unseen_enrollment_acc", "Enrollment", True),
)


def _atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        raise ValueError("Refusing to write an empty CSV: {}".format(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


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


def _seed_for(*parts: object) -> int:
    payload = "|".join(str(part) for part in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "little")


def _read_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"method", "split_id", "seed"}
        required.update(metric for metric, _, _ in METRICS)
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError("Missing columns in {}: {}".format(path, sorted(missing)))
        return [dict(row) for row in reader if row.get("method") in METHODS]


def aggregate_clusters(
    rows: Iterable[Mapping[str, str]], setting: str
) -> Dict[str, Dict[Tuple[str, ...], Dict[str, Any]]]:
    if setting == "Main":
        key_fields = ("split_id", "seed", "heldout_view")
        expected_rows_per_cluster = 1
    elif setting == "Stress":
        key_fields = ("split_id", "seed", "source_heldout_view")
        expected_rows_per_cluster = 5
    else:
        raise ValueError("Unknown setting: {}".format(setting))

    grouped: Dict[Tuple[str, Tuple[str, ...]], List[Mapping[str, str]]] = {}
    for row in rows:
        method = str(row["method"])
        key = tuple(str(row[field]) for field in key_fields)
        grouped.setdefault((method, key), []).append(row)

    result: Dict[str, Dict[Tuple[str, ...], Dict[str, Any]]] = {
        method: {} for method in METHODS
    }
    for (method, key), members in grouped.items():
        if len(members) != expected_rows_per_cluster:
            raise ValueError(
                "{} {} cluster {} has {} rows; expected {}".format(
                    setting, method, key, len(members), expected_rows_per_cluster
                )
            )
        values: Dict[str, Any] = {
            "split_id": key[0],
            "seed": int(key[1]),
            "heldout_view": key[2],
            "source_rows": len(members),
        }
        for metric, _, _ in METRICS:
            metric_values = np.asarray(
                [float(member[metric]) for member in members], dtype=np.float64
            )
            if not np.all(np.isfinite(metric_values)):
                raise ValueError("Non-finite {} in {} {}".format(metric, method, key))
            values[metric] = float(np.mean(metric_values))
        result[method][key] = values

    for method in METHODS:
        if len(result[method]) != 54:
            raise ValueError(
                "{} {} has {} clusters; expected 54".format(
                    setting, method, len(result[method])
                )
            )
    return result


def bootstrap_interval(
    values: np.ndarray, replicates: int, random_seed: int
) -> Tuple[float, float, float]:
    data = np.asarray(values, dtype=np.float64)
    if data.ndim != 1 or len(data) == 0 or not np.all(np.isfinite(data)):
        raise ValueError("Bootstrap values must be a non-empty finite vector")
    random = np.random.RandomState(int(random_seed))
    indices = random.randint(0, len(data), size=(int(replicates), len(data)))
    means = data[indices].mean(axis=1)
    interval = np.quantile(means, [0.025, 0.975])
    return float(np.mean(data)), float(interval[0]), float(interval[1])


def analyze_setting(
    clustered: Mapping[str, Mapping[Tuple[str, ...], Mapping[str, Any]]],
    setting: str,
    replicates: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    detail_rows: List[Dict[str, Any]] = []
    aggregate_rows: List[Dict[str, Any]] = []
    for primary, baseline, comparison in COMPARISONS:
        primary_keys = set(clustered[primary])
        baseline_keys = set(clustered[baseline])
        if primary_keys != baseline_keys:
            raise ValueError("Unmatched cluster keys for {} {}".format(setting, comparison))
        ordered_keys = sorted(primary_keys)
        for metric, label, higher_is_better in METRICS:
            primary_values = np.asarray(
                [clustered[primary][key][metric] for key in ordered_keys],
                dtype=np.float64,
            )
            baseline_values = np.asarray(
                [clustered[baseline][key][metric] for key in ordered_keys],
                dtype=np.float64,
            )
            raw_delta = primary_values - baseline_values
            favorable_delta = raw_delta if higher_is_better else -raw_delta
            raw_point, raw_low, raw_high = bootstrap_interval(
                raw_delta,
                replicates,
                _seed_for("round2-p1", setting, comparison, metric, "raw"),
            )
            fav_point, fav_low, fav_high = bootstrap_interval(
                favorable_delta,
                replicates,
                _seed_for("round2-p1", setting, comparison, metric, "favorable"),
            )
            aggregate_rows.append(
                {
                    "setting": setting,
                    "comparison": comparison,
                    "primary": primary,
                    "baseline": baseline,
                    "metric": metric,
                    "metric_label": label,
                    "higher_is_better": int(higher_is_better),
                    "clusters": len(ordered_keys),
                    "primary_point": float(np.mean(primary_values)),
                    "baseline_point": float(np.mean(baseline_values)),
                    "raw_delta_primary_minus_baseline": raw_point,
                    "raw_ci95_low": raw_low,
                    "raw_ci95_high": raw_high,
                    "favorable_delta": fav_point,
                    "favorable_ci95_low": fav_low,
                    "favorable_ci95_high": fav_high,
                    "favorable_win_rate": float(np.mean(favorable_delta > 0.0)),
                    "favorable_ci_excludes_zero": int(fav_low > 0.0 or fav_high < 0.0),
                    "replicates": int(replicates),
                }
            )
            for index, key in enumerate(ordered_keys):
                detail_rows.append(
                    {
                        "setting": setting,
                        "comparison": comparison,
                        "primary": primary,
                        "baseline": baseline,
                        "split_id": key[0],
                        "seed": int(key[1]),
                        "heldout_view": key[2],
                        "metric": metric,
                        "metric_label": label,
                        "higher_is_better": int(higher_is_better),
                        "primary_value": float(primary_values[index]),
                        "baseline_value": float(baseline_values[index]),
                        "raw_delta_primary_minus_baseline": float(raw_delta[index]),
                        "favorable_delta": float(favorable_delta[index]),
                    }
                )
    return aggregate_rows, detail_rows


def _format_interval(row: Mapping[str, Any]) -> str:
    return "{:+.4f} [{:+.4f}, {:+.4f}]".format(
        float(row["favorable_delta"]),
        float(row["favorable_ci95_low"]),
        float(row["favorable_ci95_high"]),
    )


def render_latex(rows: Sequence[Mapping[str, Any]]) -> str:
    lookup = {
        (str(row["setting"]), str(row["comparison"]), str(row["metric_label"])): row
        for row in rows
    }
    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Incremental paired deltas of augmented-positive construction relative to the augmented-CE-only A2 control. Values are mean favorable-direction deltas with descriptive 95\\% paired bootstrap intervals over 54 frozen checkpoint clusters. Positive values favor A4/A5; the intervals do not represent unseen-seed or new-campaign uncertainty.}",
        "\\label{tab:core_incremental_paired}",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{6pt}",
        "\\begin{tabular}{lll@{\\hspace{1.5em}}c}",
        "\\toprule",
        "Setting & Comparison & Endpoint & Favorable $\\Delta$ [95\\% paired interval] \\\\",
        "\\midrule",
    ]
    for setting in ("Main", "Stress"):
        for comparison in ("A4 - A2", "A5 - A2"):
            labels = ("Known ACC", "AUROC", "FPR95", "EER", "Enrollment")
            for index, label in enumerate(labels):
                setting_cell = setting if comparison == "A4 - A2" and index == 0 else ""
                comparison_cell = comparison.replace("-", "$-$") if index == 0 else ""
                lines.append(
                    "{} & {} & {} & {} \\\\".format(
                        setting_cell,
                        comparison_cell,
                        label,
                        _format_interval(lookup[(setting, comparison, label)]),
                    )
                )
            if comparison == "A4 - A2":
                lines.append("\\addlinespace[2pt]")
        if setting == "Main":
            lines.append("\\midrule")
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""])
    return "\n".join(lines)


def run(
    main_csv: Path,
    stress_csv: Path,
    output_dir: Path,
    replicates: int = 10000,
) -> Dict[str, Any]:
    if int(replicates) < 10000:
        raise ValueError("Formal P1 analysis requires at least 10,000 replicates")
    output_dir.mkdir(parents=True, exist_ok=True)
    aggregate_rows: List[Dict[str, Any]] = []
    detail_rows: List[Dict[str, Any]] = []
    for path, setting in ((main_csv, "Main"), (stress_csv, "Stress")):
        clustered = aggregate_clusters(_read_rows(path), setting)
        aggregate, detail = analyze_setting(clustered, setting, int(replicates))
        aggregate_rows.extend(aggregate)
        detail_rows.extend(detail)

    aggregate_path = output_dir / "p1_core_incremental_bootstrap_v1.csv"
    detail_path = output_dir / "p1_core_incremental_cluster_deltas_v1.csv"
    table_path = output_dir / "p1_core_incremental_bootstrap_v1.tex"
    manifest_path = output_dir / "p1_core_incremental_bootstrap_v1.json"
    _write_csv(aggregate_path, aggregate_rows)
    _write_csv(detail_path, detail_rows)
    _atomic_text(table_path, render_latex(aggregate_rows))

    manifest: Dict[str, Any] = {
        "schema_version": "round2-p1-core-incremental-bootstrap-v1",
        "status": "PASS",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "analysis_scope": {
            "comparisons": [comparison for _, _, comparison in COMPARISONS],
            "main_clusters_per_method": 54,
            "stress_checkpoint_clusters_per_method": 54,
            "stress_rows_retained_per_checkpoint": 5,
            "replicates": int(replicates),
            "interval_interpretation": "descriptive paired uncertainty over frozen checkpoint clusters; not unseen-seed or new-campaign uncertainty",
        },
        "inputs": [
            {"path": _relative(main_csv), "sha256": _sha256(main_csv)},
            {"path": _relative(stress_csv), "sha256": _sha256(stress_csv)},
        ],
        "outputs": [],
    }
    for path in (aggregate_path, detail_path, table_path):
        manifest["outputs"].append(
            {"path": _relative(path), "sha256": _sha256(path), "size_bytes": path.stat().st_size}
        )
    _atomic_text(manifest_path, json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the frozen A4/A5 versus A2 paired cluster bootstrap."
    )
    parser.add_argument(
        "--main-csv",
        type=Path,
        default=Path("Article/revision_materials/source_results/primary_ablation_main_v1.csv"),
    )
    parser.add_argument(
        "--stress-csv",
        type=Path,
        default=Path("Article/revision_materials/source_results/primary_ablation_stress_v1.csv"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("Article/revision_materials/round2_results"),
    )
    parser.add_argument("--replicates", type=int, default=10000)
    args = parser.parse_args()
    manifest = run(
        args.main_csv,
        args.stress_csv,
        args.output_dir,
        replicates=args.replicates,
    )
    print("[round2-p1] status={}".format(manifest["status"]))


if __name__ == "__main__":
    main()
