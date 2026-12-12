from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
METRICS = (
    ("known_acc", "Known ACC", True),
    ("auroc", "AUROC", True),
    ("fpr95", "FPR95", False),
    ("eer", "EER", False),
    ("oscr", "OSCR", True),
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def relative(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return [dict(row) for row in csv.DictReader(stream)]


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        raise ValueError("Refusing to write empty P2 analysis")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def load_default(primary_csv: Path, oscr_dir: Path) -> List[Dict[str, Any]]:
    source = [
        row for row in read_csv(primary_csv)
        if row["method"] == "A5_mv_aug_positive_weighted"
        and row["split_id"] == "s0" and int(row["seed"]) == 42
    ]
    if len(source) != 6:
        raise ValueError("Expected six frozen default A5 rows")
    rows = []
    for row in sorted(source, key=lambda item: item["heldout_view"]):
        oscr_path = oscr_dir / "heldout_{}.json".format(row["heldout_view"])
        oscr = json.loads(oscr_path.read_text(encoding="utf-8"))
        rows.append({
            "variant_id": "default_a5", "axis": "frozen_default",
            "level": "default", "heldout_view": row["heldout_view"],
            "split_id": "s0", "seed": 42,
            "known_acc": float(row["closed_set_target_acc"]),
            "auroc": float(row["open_set_AUROC"]),
            "fpr95": float(row["open_set_FPR95"]),
            "eer": float(row["open_set_EER"]), "oscr": float(oscr["oscr"]),
            "run_dir": "reused frozen A5 checkpoint",
        })
    return rows


def summarize(rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    grouped: Dict[str, List[Mapping[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(row["variant_id"]), []).append(row)
    default = grouped["default_a5"]
    default_by_view = {
        key: {str(row["heldout_view"]): float(row[key]) for row in default}
        for key, _, _ in METRICS
    }
    order = ["default_a5"] + sorted(key for key in grouped if key != "default_a5")
    output = []
    for variant_id in order:
        members = grouped[variant_id]
        if len(members) != 6:
            raise ValueError("{} has {} views; expected six".format(variant_id, len(members)))
        record: Dict[str, Any] = {
            "variant_id": variant_id, "axis": members[0]["axis"],
            "level": members[0]["level"], "views": len(members),
        }
        for key, _, higher_better in METRICS:
            values = np.asarray([float(row[key]) for row in members])
            default_mean = float(np.mean(list(default_by_view[key].values())))
            raw_delta = float(np.mean(values)) - default_mean
            view_delta = np.asarray([
                float(row[key]) - default_by_view[key][str(row["heldout_view"])]
                for row in members
            ])
            favorable = view_delta if higher_better else -view_delta
            record[key + "_macro_mean"] = float(np.mean(values))
            record[key + "_delta_vs_default"] = raw_delta
            record[key + "_favorable_delta"] = raw_delta if higher_better else -raw_delta
            record[key + "_view_win_rate"] = float(np.mean(favorable > 0.0))
        output.append(record)
    return output


def latex_table(rows: Sequence[Mapping[str, Any]]) -> str:
    labels = {
        "default_a5": "Default A5", "joint_strong": "Joint strong",
        "joint_weak": "Joint weak", "leaveout_amplitude": "No amplitude",
        "leaveout_awgn": "No AWGN", "leaveout_cfo": "No CFO",
        "leaveout_phase": "No phase", "leaveout_shift": "No shift",
        "magnitude_high": "Magnitude high", "magnitude_low": "Magnitude low",
        "probability_high": "Probability high", "probability_low": "Probability low",
        "prototype_margin_005": "Margin 0.05", "prototype_margin_020": "Margin 0.20",
        "temperature_005": "Temperature 0.05", "temperature_010": "Temperature 0.10",
    }
    lines = [
        "\\begin{table*}[t]", "\\centering",
        "\\caption{Primary-data local sensitivity on frozen split s0 and seed 42, macro-averaged over all six heldout views. The default A5 checkpoints are reused. Lower is better for FPR95 and EER; higher is better otherwise.}",
        "\\label{tab:round2_p2_sensitivity}", "\\scriptsize",
        "\\setlength{\\tabcolsep}{4pt}", "\\begin{tabular}{llccccc}",
        "\\toprule", "Axis & Setting & Known ACC & AUROC & FPR95 & EER & OSCR \\\\",
        "\\midrule",
    ]
    previous_axis = None
    for row in rows:
        axis = str(row["axis"]).replace("_", " ")
        if previous_axis is not None and axis != previous_axis:
            lines.append("\\addlinespace[2pt]")
        values = [float(row[key + "_macro_mean"]) for key, _, _ in METRICS]
        lines.append("{} & {} & {} \\\\".format(
            axis if axis != previous_axis else "", labels[str(row["variant_id"])],
            " & ".join("{:.4f}".format(value) for value in values)))
        previous_axis = axis
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""])
    return "\n".join(lines)


def heatmap(rows: Sequence[Mapping[str, Any]], path: Path) -> None:
    variants = [row for row in rows if row["variant_id"] != "default_a5"]
    matrix = np.asarray([[float(row[key + "_favorable_delta"]) for key, _, _ in METRICS] for row in variants])
    limit = float(np.max(np.abs(matrix)))
    fig, axis = plt.subplots(figsize=(7.6, 6.6))
    image = axis.imshow(matrix, cmap="RdBu", vmin=-limit, vmax=limit, aspect="auto")
    axis.set_xticks(range(len(METRICS)), [label for _, label, _ in METRICS])
    axis.set_yticks(range(len(variants)), [str(row["variant_id"]).replace("_", " ") for row in variants])
    axis.set_xlabel("Favorable-direction delta from frozen default")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            axis.text(j, i, "{:+.3f}".format(matrix[i, j]), ha="center", va="center",
                      fontsize=7, color="white" if abs(matrix[i, j]) > 0.55 * limit else "black")
    fig.colorbar(image, ax=axis, fraction=0.035, pad=0.03).set_label("Positive favors the variant")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=240, bbox_inches="tight")
    plt.close(fig)


def analyze(detail: Path, primary: Path, oscr_dir: Path, output_dir: Path) -> Dict[str, Any]:
    detail, primary, oscr_dir, output_dir = detail.resolve(), primary.resolve(), oscr_dir.resolve(), output_dir.resolve()
    variants = read_csv(detail)
    if len(variants) != 90:
        raise ValueError("Expected 90 P2 variant rows")
    combined = load_default(primary, oscr_dir) + variants
    summary = summarize(combined)
    outputs = [
        output_dir / "round2_p2_with_default_detail_v1.csv",
        output_dir / "round2_p2_delta_summary_v1.csv",
        output_dir / "round2_p2_sensitivity_v1.tex",
        output_dir / "round2_p2_favorable_delta_heatmap_v1.png",
    ]
    write_csv(outputs[0], combined)
    write_csv(outputs[1], summary)
    atomic_text(outputs[2], latex_table(summary))
    heatmap(summary, outputs[3])
    input_paths = [detail, primary] + [oscr_dir / "heldout_{}.json".format(view) for view in "ABCDEF"]
    manifest = {
        "schema_version": "round2-p2-analysis-v1", "status": "PASS",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "rows_with_default": len(combined), "settings": len(summary),
        "inputs": [{"path": relative(path), "sha256": sha256(path)} for path in input_paths],
        "outputs": [{"path": relative(path), "sha256": sha256(path)} for path in outputs],
    }
    atomic_text(output_dir / "round2_p2_analysis_manifest_v1.json", json.dumps(manifest, indent=2) + "\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--detail", type=Path, default=Path("Article/revision_materials/round2_results/p2/round2_p2_sensitivity_detail_v1.csv"))
    parser.add_argument("--primary", type=Path, default=Path("Article/revision_materials/source_results/primary_ablation_main_v1.csv"))
    parser.add_argument("--oscr-dir", type=Path, default=Path("artifacts/round2_p2_default_oscr"))
    parser.add_argument("--output-dir", type=Path, default=Path("Article/revision_materials/round2_results/p2"))
    args = parser.parse_args()
    result = analyze(args.detail, args.primary, args.oscr_dir, args.output_dir)
    print("[round2-p2-analysis] status={} settings={} rows={}".format(result["status"], result["settings"], result["rows_with_default"]))


if __name__ == "__main__":
    main()
