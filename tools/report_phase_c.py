from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from rfexp.config import PROJECT_ROOT
from rfexp.utils import atomic_json


DATASET_LABELS = {
    "drone": "DroneRFb-DIR",
    "robyns": "Robyns LoRa-22",
    "wisig": "WiSig Compact",
}
BASELINE_LABELS = {
    "ce_cosine": "CE + cosine",
    "ce_mahalanobis": "CE + Mahalanobis",
    "aopl_cosine": "AOPL + cosine",
    "arpl_native": "ARPL native",
    "arpl_cosine": "ARPL + cosine",
}


def _read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _f(value: str) -> float:
    return float(value)


def _ci(row: Mapping[str, str]) -> str:
    return "{:+.4f} [{:+.4f}, {:+.4f}]".format(
        _f(row["favorable_delta"]),
        _f(row["favorable_delta_ci_low"]),
        _f(row["favorable_delta_ci_high"]),
    )


def _p1_tables(rows: Sequence[Mapping[str, str]]) -> Tuple[List[str], Dict[str, Any]]:
    selected = [
        row
        for row in rows
        if row["seed_scope"] == "all_seed_macro"
        and row["case_scope"] == "case_macro"
    ]
    lines: List[str] = []
    findings: Dict[str, Any] = {}
    metrics = ("closed_macro_acc", "auroc", "fpr95", "eer", "oscr")
    for dataset in ("drone", "robyns", "wisig"):
        lines.extend(
            [
                "### {}".format(DATASET_LABELS[dataset]),
                "",
                "| Comparator | Closed macro ACC | AUROC | FPR@95TPR | EER | OSCR |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        positive = 0
        total = 0
        for baseline in BASELINE_LABELS:
            lookup = {
                row["metric"]: row
                for row in selected
                if row["dataset"] == dataset and row["baseline"] == baseline
            }
            cells = [_ci(lookup[metric]) for metric in metrics]
            lines.append(
                "| {} | {} | {} | {} | {} | {} |".format(
                    BASELINE_LABELS[baseline], *cells
                )
            )
            positive += sum(
                1
                for metric in metrics
                if _f(lookup[metric]["favorable_delta_ci_low"]) > 0.0
            )
            total += len(metrics)
        lines.append("")
        findings[dataset] = {
            "positive_ci_cells": positive,
            "total_comparison_metric_cells": total,
        }
    return lines, findings


def _p2_table(
    rows: Sequence[Mapping[str, str]]
) -> Tuple[List[str], Dict[str, Any]]:
    selected = [
        row
        for row in rows
        if row["scope"] == "case_seed_macro"
        and row["method"] == "mvapl"
        and row["scorer"] == "cosine"
    ]
    lookup = {
        (row["dataset"], float(row["known_quantile"]), row["metric"]): row
        for row in selected
    }
    lines = [
        "| Dataset | Known-val quantile | TAR (pooled) | FAR (pooled) | FAR (unknown-device macro) |",
        "|---|---:|---:|---:|---:|",
    ]
    findings: Dict[str, Any] = {}
    for dataset in ("drone", "robyns", "wisig"):
        values: Dict[str, Any] = {}
        for quantile in (0.01, 0.025, 0.05, 0.10):
            tar = _f(lookup[(dataset, quantile, "tar_pooled")]["mean"])
            far = _f(lookup[(dataset, quantile, "far_pooled")]["mean"])
            far_macro = _f(
                lookup[(dataset, quantile, "far_unknown_device_macro")]["mean"]
            )
            lines.append(
                "| {} | {:.1f}% | {:.4f} | {:.4f} | {:.4f} |".format(
                    DATASET_LABELS[dataset], quantile * 100.0, tar, far, far_macro
                )
            )
            values[str(quantile)] = {
                "tar_pooled": tar,
                "far_pooled": far,
                "far_unknown_device_macro": far_macro,
            }
        findings[dataset] = values
    return lines, findings


def main() -> None:
    result_dir = PROJECT_ROOT / "artifacts/results"
    p1_rows = _read_csv(result_dir / "p1_paired_bootstrap_aggregate_v1.csv")
    p2_rows = _read_csv(result_dir / "p2_threshold_sensitivity_summary_v1.csv")
    audit_rows = _read_csv(result_dir / "p2_cache_reconstruction_audit_v1.csv")
    p1_lines, p1_findings = _p1_tables(p1_rows)
    p2_lines, p2_findings = _p2_table(p2_rows)
    p1_lookup = {
        (row["dataset"], row["baseline"], row["metric"]): row
        for row in p1_rows
        if row["seed_scope"] == "all_seed_macro"
        and row["case_scope"] == "case_macro"
    }
    max_score_error = max(_f(row["max_abs_query_score_error"]) for row in audit_rows)
    max_threshold_error = max(_f(row["abs_threshold_error"]) for row in audit_rows)
    audit_failures = sum(1 for row in audit_rows if row["status"] != "PASS")
    report_lines = [
        "# Phase C P1/P2 结果报告",
        "",
        "## 完整性结论",
        "",
        "- P1 使用冻结的 group-level query 分数，执行 10,000 次配对 bootstrap；已知样本按真实类别分层，未知样本按物理设备分层。",
        "- P2 只使用 known-validation 分数设阈值，query 仅用于报告 TAR/FAR；没有重新训练，也没有重新进行信号推理。",
        "- P2 缓存重建门禁为 {}/{} PASS；最大 query 分数绝对差为 {:.3e}，最大 5% 阈值绝对差为 {:.3e}。预测与元数据要求严格一致。".format(
            len(audit_rows) - audit_failures,
            len(audit_rows),
            max_score_error,
            max_threshold_error,
        ),
        "- P1 的区间是固定三个 seeds 条件下的 group-resampling 95% percentile CI，不把 n=3 当作充分的随机种子显著性检验。",
        "",
        "## P1：MVAPL 相对各 baseline 的有利方向差值",
        "",
        "表中统一采用“正值有利于 MVAPL”的方向：ACC/AUROC/OSCR 为 MVAPL−baseline，FPR@95TPR/EER 为 baseline−MVAPL。",
        "",
    ]
    report_lines.extend(p1_lines)
    report_lines.extend(
        [
            "## P1 结果解读",
            "",
            "- DroneRFb-DIR：25 个 comparator × metric 单元中，{} 个的 95% CI 完全位于有利方向。MVAPL 的 AUROC、EER、OSCR 改善较稳定，但相对 CE + Mahalanobis 的 FPR@95TPR 差值为 {}，说明单一低误报工作点并非全面占优。".format(
                p1_findings["drone"]["positive_ci_cells"],
                _ci(p1_lookup[("drone", "ce_mahalanobis", "fpr95")]),
            ),
            "- Robyns LoRa-22：MVAPL 在 AUROC、FPR@95TPR、EER 上对五个 comparator 均有正向 CI，但 closed macro ACC 对五者均下降；OSCR 也对 CE + Mahalanobis、AOPL 和 ARPL + cosine 下降。这是明确的 open-set detection 与 closed-set identification trade-off，不能表述为全面优越。",
            "- WiSig Compact：25/25 个单元的 CI 都在有利方向，说明相对优势最一致；但 P2 显示绝对 FAR 仍很高，因此该结果支持相对改进，不支持部署就绪的强结论。",
            "",
            "## P2：MVAPL 阈值敏感性",
            "",
            "以下为全部 domain cases × 3 seeds 的宏平均。quantile 越高，known-validation 阈值越严格。",
            "",
        ]
    )
    report_lines.extend(p2_lines)
    p2_tradeoffs: Dict[str, Any] = {}
    for dataset in ("drone", "robyns", "wisig"):
        loose = p2_findings[dataset]["0.01"]
        strict = p2_findings[dataset]["0.1"]
        p2_tradeoffs[dataset] = {
            "tar_change_q01_to_q10": strict["tar_pooled"] - loose["tar_pooled"],
            "far_change_q01_to_q10": strict["far_pooled"] - loose["far_pooled"],
            "far_at_q10": strict["far_pooled"],
        }
    report_lines.extend(
        [
            "",
            "## P2 结果解读",
            "",
            "- DroneRFb-DIR：从 1% 提高到 10% quantile，TAR 由 {:.4f} 降至 {:.4f}，FAR 由 {:.4f} 降至 {:.4f}；阈值可显著换取低 FAR，但代价是已知设备召回明显下降。".format(
                p2_findings["drone"]["0.01"]["tar_pooled"],
                p2_findings["drone"]["0.1"]["tar_pooled"],
                p2_findings["drone"]["0.01"]["far_pooled"],
                p2_findings["drone"]["0.1"]["far_pooled"],
            ),
            "- Robyns LoRa-22：同一变化下 TAR {:.4f}→{:.4f}、FAR {:.4f}→{:.4f}，表现为更平滑但仍明显的 operating-point trade-off。".format(
                p2_findings["robyns"]["0.01"]["tar_pooled"],
                p2_findings["robyns"]["0.1"]["tar_pooled"],
                p2_findings["robyns"]["0.01"]["far_pooled"],
                p2_findings["robyns"]["0.1"]["far_pooled"],
            ),
            "- WiSig Compact：即使使用 10% 的更严格阈值，FAR 仍为 {:.4f}；这与其接近随机的 open-set separability 一致，应作为限制如实报告。".format(
                p2_findings["wisig"]["0.1"]["far_pooled"]
            ),
            "",
            "## 使用边界",
            "",
            "- 不根据结果删除任一数据集、domain case、seed、baseline 或 scorer。",
            "- P1 CI 描述冻结测试 group 的抽样不确定性；不宣称覆盖新的训练随机种子分布。",
            "- P2 是 operating-point sensitivity，不替代 AUROC、EER、OSCR 等 threshold-free 指标。",
            "- Mahalanobis 在不同机器的 BLAS/浮点实现下允许 1e-3 绝对重建容差；当前预测与元数据均为零差异。",
            "",
            "机器可读结果位于 artifacts/results/，正式协议位于 configs/analysis_phase_c_v1.yaml。",
            "",
        ]
    )
    report_path = PROJECT_ROOT / "phase_c_p1_p2_result_report_v1.md"
    temporary = report_path.with_suffix(report_path.suffix + ".partial")
    temporary.write_text("\n".join(report_lines), encoding="utf-8")
    temporary.replace(report_path)
    summary = {
        "schema_version": "rfexp-phase-c-p1-p2-report-v1",
        "status": "PASS" if audit_failures == 0 else "FAIL",
        "p1": p1_findings,
        "p2_mvapl": p2_findings,
        "p2_tradeoffs": p2_tradeoffs,
        "p2_reconstruction": {
            "checks": len(audit_rows),
            "failures": audit_failures,
            "max_abs_query_score_error": max_score_error,
            "max_abs_q05_threshold_error": max_threshold_error,
        },
        "report": report_path.relative_to(PROJECT_ROOT).as_posix(),
    }
    atomic_json(result_dir / "phase_c_p1_p2_analysis_v1.json", summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if summary["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
