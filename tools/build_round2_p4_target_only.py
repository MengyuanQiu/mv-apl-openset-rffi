from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple


ROOT = Path(__file__).resolve().parents[1]
METRICS = ("closed_macro_acc", "auroc", "fpr95", "eer", "oscr")
COMBINATIONS = (
    ("ce", "cosine", "CE + cosine"),
    ("ce", "mahalanobis", "CE + Mahalanobis"),
    ("aopl", "cosine", "AOPL + cosine"),
    ("arpl", "arpl_native", "ARPL native"),
    ("arpl", "cosine", "ARPL + cosine"),
    ("mvapl", "cosine", "MV-APL + cosine"),
)
TARGETS = (
    ("Drone OUT / device", "drone", ("D1_indoor_to_OUT|unknown_query_device",)),
    ("Robyns cross-day / fine", "robyns", ("R1_cross_day|unknown_query_device_fine",)),
    ("Robyns cross-day / hardware", "robyns", ("R1_cross_day|unknown_query_hardware",)),
    ("WiSig target W1--W5", "wisig", (
        "W1_receiver|unknown_query_device", "W2_time_1|unknown_query_device",
        "W3_time_2|unknown_query_device", "W4_time_3|unknown_query_device",
        "W5_joint|unknown_query_device",
    )),
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return [dict(row) for row in csv.DictReader(stream)]


def aggregate(rows: Sequence[Mapping[str, str]]) -> List[Dict[str, Any]]:
    cells: Dict[Tuple[str, str, str, int, str, str], float] = {}
    for row in rows:
        if row["scope"] != "pooled" or row["metric"] not in METRICS:
            continue
        key = (row["dataset"], row["method"], row["scorer"], int(row["seed"]), row["case"], row["metric"])
        if key in cells:
            raise ValueError("Duplicate external result cell: {}".format(key))
        cells[key] = float(row["value"])
    output = []
    for target_name, dataset, cases in TARGETS:
        for method, scorer, method_label in COMBINATIONS:
            per_seed = defaultdict(list)
            for seed in (42, 2024, 3407):
                for case in cases:
                    for metric in METRICS:
                        key = (dataset, method, scorer, seed, case, metric)
                        if key not in cells:
                            raise ValueError("Missing target-only cell: {}".format(key))
                        per_seed[(seed, metric)].append(cells[key])
            record: Dict[str, Any] = {
                "target": target_name, "dataset": dataset, "method": method,
                "scorer": scorer, "method_label": method_label,
                "case_count_per_seed": len(cases), "n_seeds": 3,
            }
            for metric in METRICS:
                seed_means = [statistics.mean(per_seed[(seed, metric)]) for seed in (42, 2024, 3407)]
                record[metric + "_mean"] = statistics.mean(seed_means)
                record[metric + "_std"] = statistics.stdev(seed_means)
                record[metric + "_seed_values"] = seed_means
            output.append(record)
    return output


def render_table(rows: Sequence[Mapping[str, Any]]) -> str:
    lines = [
        "\\begin{table*}[t]", "\\centering",
        "\\caption{Target-shift-only external validation. Values are mean $\\pm$ sample standard deviation over three fixed training seeds. WiSig first averages W1--W5 equally within each seed. Drone background, Drone D0, Robyns same-day cases, and WiSig W0 are excluded.}",
        "\\label{tab:target_only_external}", "\\scriptsize", "\\setlength{\\tabcolsep}{3pt}",
        "\\begin{tabular}{llccccc}", "\\toprule",
        "Target block & Method & Known ACC & AUROC & FPR95 & EER & OSCR \\\\ ", "\\midrule",
    ]
    previous = None
    for row in rows:
        target = str(row["target"])
        if previous is not None and target != previous:
            lines.append("\\midrule")
        cells = []
        for metric in METRICS:
            cells.append("{:.4f}$\\pm${:.4f}".format(float(row[metric + "_mean"]), float(row[metric + "_std"])))
        lines.append("{} & {} & {} \\\\".format(target if target != previous else "", row["method_label"], " & ".join(cells)))
        previous = target
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("artifacts/results/external_results_long_v1.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("Article/revision_materials/round2_results/p4"))
    args = parser.parse_args()
    input_path = args.input.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = aggregate(read_csv(input_path))
    if len(rows) != 24:
        raise ValueError("Expected 24 P4 target-only rows")
    data_path = output_dir / "round2_p4_target_only_v1.json"
    table_path = output_dir / "round2_p4_target_only_v1.tex"
    payload = {
        "schema_version": "round2-p4-target-only-v1", "status": "PASS",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "aggregation": "equal-case mean within seed, then mean and sample SD across three seeds",
        "exclusions": ["Drone background", "Drone D0", "Robyns R0", "WiSig W0"],
        "rows": rows,
    }
    data_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    table_path.write_text(render_table(rows), encoding="utf-8")
    manifest = {
        "schema_version": "round2-p4-target-only-manifest-v1", "status": "PASS",
        "input": {"path": input_path.relative_to(ROOT).as_posix(), "sha256": sha256(input_path)},
        "outputs": [
            {"path": data_path.relative_to(ROOT).as_posix(), "sha256": sha256(data_path)},
            {"path": table_path.relative_to(ROOT).as_posix(), "sha256": sha256(table_path)},
        ],
        "row_count": len(rows),
    }
    manifest_path = output_dir / "round2_p4_target_only_manifest_v1.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("[round2-p4] status=PASS rows={}".format(len(rows)))


if __name__ == "__main__":
    main()
