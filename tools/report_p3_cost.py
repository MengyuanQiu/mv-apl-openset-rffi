from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULT_ROOT = PROJECT_ROOT / "artifacts/results"


def _read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _find(
    rows: Sequence[Mapping[str, str]], **conditions: object
) -> List[Mapping[str, str]]:
    return [
        row
        for row in rows
        if all(str(row[key]) == str(value) for key, value in conditions.items())
    ]


def main() -> None:
    collection = json.loads(
        (RESULT_ROOT / "p3_cost_collection_v1.json").read_text(
            encoding="utf-8"
        )
    )
    if collection.get("status") != "PASS":
        raise RuntimeError("P3 cost collection is not PASS")
    training = _read_csv(RESULT_ROOT / "p3_training_cost_v1.csv")
    encoder = _read_csv(RESULT_ROOT / "p3_encoder_cost_v1.csv")
    scorer = _read_csv(RESULT_ROOT / "p3_scorer_cost_v1.csv")
    dataset_labels = {
        "drone": "DroneRFb-DIR",
        "robyns": "Robyns LoRa-22",
        "wisig": "WiSig Compact",
    }
    lines = [
        "# P3 统一计算成本结果",
        "",
        "环境：{}，PyTorch {}，CUDA {}，GPU {}。所有训练 probe 串行执行，统一 200 optimizer updates 和 96 effective anchors/update。".format(
            collection["environment"]["python"].split(" ")[0],
            collection["environment"]["torch"],
            collection["environment"]["cuda_runtime"],
            collection["environment"]["cuda_device_name"],
        ),
        "",
        "## Training cost",
        "",
        "| Dataset | Method | Params | s/update | vs CE | data wait/update | fwd+bwd/update | optimizer/update | peak alloc MiB | peak reserved MiB |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for dataset in ("drone", "robyns", "wisig"):
        for method in ("ce", "aopl", "mvapl", "arpl"):
            row = _find(training, dataset=dataset, method=method)[0]
            lines.append(
                "| {} | {} | {} | {:.4f} | {:.2f}× | {:.4f} | {:.4f} | {:.4f} | {:.1f} | {:.1f} |".format(
                    dataset_labels[dataset],
                    method.upper(),
                    int(row["parameters"]),
                    float(row["seconds_per_update"]),
                    float(row["seconds_per_update_relative_to_ce"]),
                    float(row["data_wait_seconds_per_update"]),
                    float(row["forward_backward_seconds_per_update"]),
                    float(row["optimizer_seconds_per_update"]),
                    float(row["peak_allocated_mib"]),
                    float(row["peak_reserved_mib"]),
                )
            )
    lines.extend(
        [
            "",
            "## Encoder-only inference",
            "",
            "输入 batch 已驻留 GPU；不包含 H5 I/O 和 host-to-device copy。",
            "",
            "| Dataset | Method | signals/s | ms/signal | batch | peak alloc MiB |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for dataset in ("drone", "robyns", "wisig"):
        for method in ("ce", "aopl", "mvapl", "arpl"):
            row = _find(encoder, dataset=dataset, method=method)[0]
            lines.append(
                "| {} | {} | {:.1f} | {:.4f} | {} | {:.1f} |".format(
                    dataset_labels[dataset],
                    method.upper(),
                    float(row["signals_per_second"]),
                    float(row["milliseconds_per_signal"]),
                    int(row["batch_size"]),
                    float(row["peak_allocated_mib"]),
                )
            )
    lines.extend(
        [
            "",
            "## Scorer-only CPU cost",
            "",
            "| Dataset | Method/scorer | groups/s | score median s | fit median s | groups |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for row in scorer:
        lines.append(
            "| {} | {} / {} | {:.1f} | {:.6f} | {:.6f} | {} |".format(
                dataset_labels[row["dataset"]],
                row["method"].upper(),
                row["scorer"],
                float(row["score_groups_per_second"]),
                float(row["score_median_seconds"]),
                float(row["fit_median_seconds"]),
                int(row["logical_group_count"]),
            )
        )
    relative = {
        dataset: {
            method: float(
                _find(training, dataset=dataset, method=method)[0][
                    "seconds_per_update_relative_to_ce"
                ]
            )
            for method in ("ce", "aopl", "mvapl", "arpl")
        }
        for dataset in ("drone", "robyns", "wisig")
    }
    lines.extend(
        [
            "",
            "## Interpretation boundary",
            "",
            "- training s/update 同时给出 data-wait、forward/backward 与 optimizer 分解，避免把 I/O 差异误认为 loss 开销。",
            "- MVAPL 的部署推理使用共享 encoder + cosine prototype scorer，不包含训练期双视图和额外 loss；因此训练成本和推理成本必须分开讨论。",
            "- scorer fit 时间与 per-query scoring 时间分开；Mahalanobis covariance fit 不是每个 query 重复执行。",
            "- 本表不混入旧 Phase A/Phase B wall time，也不读取任何 accuracy 或 unknown-query 指标选择配置。",
            "",
        ]
    )
    report_path = PROJECT_ROOT / "p3_unified_cost_report_v1.md"
    temporary = report_path.with_suffix(report_path.suffix + ".partial")
    temporary.write_text("\n".join(lines), encoding="utf-8")
    temporary.replace(report_path)
    payload = {
        "schema_version": "rfexp-p3-cost-report-v1",
        "status": "PASS",
        "relative_training_seconds_per_update": relative,
        "report": report_path.relative_to(PROJECT_ROOT).as_posix(),
    }
    temporary_json = RESULT_ROOT / "p3_cost_analysis_v1.json.partial"
    temporary_json.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary_json.replace(RESULT_ROOT / "p3_cost_analysis_v1.json")
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
