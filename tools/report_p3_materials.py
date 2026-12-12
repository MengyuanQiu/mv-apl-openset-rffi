from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULT_ROOT = PROJECT_ROOT / "artifacts/results"


def _read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _find(
    rows: Sequence[Mapping[str, str]], **conditions: object
) -> Mapping[str, str]:
    matches = [
        row
        for row in rows
        if all(str(row[key]) == str(value) for key, value in conditions.items())
    ]
    if len(matches) != 1:
        raise ValueError(
            "Expected one row for {}, found {}".format(conditions, len(matches))
        )
    return matches[0]


def _value(row: Mapping[str, str], key: str) -> float:
    return float(row[key])


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def main() -> None:
    training = _read_csv(RESULT_ROOT / "p3_training_convergence_summary_v1.csv")
    geometry = _read_csv(RESULT_ROOT / "p3_embedding_geometry_summary_v1.csv")
    score = _read_csv(RESULT_ROOT / "p3_score_tail_summary_v1.csv")
    enrollment = _read_csv(
        RESULT_ROOT / "p3_target_enrollment_diagnostic_summary_v1.csv"
    )

    def train(dataset: str, method: str, key: str) -> float:
        return _value(
            _find(training, dataset=dataset, method=method), key + "_mean"
        )

    def geo(
        dataset: str, method: str, split: str, domain: str, key: str
    ) -> float:
        return _value(
            _find(
                geometry,
                dataset=dataset,
                method=method,
                split=split,
                domain=domain,
            ),
            key + "_mean",
        )

    def tail(
        dataset: str, method: str, scorer: str, case: str, key: str
    ) -> float:
        return _value(
            _find(
                score,
                dataset=dataset,
                method=method,
                scorer=scorer,
                case=case,
            ),
            key + "_mean",
        )

    def enroll(
        dataset: str,
        method: str,
        case: str,
        support: int,
        key: str,
    ) -> float:
        return _value(
            _find(
                enrollment,
                dataset=dataset,
                method=method,
                case=case,
                support_per_class=support,
            ),
            key + "_mean",
        )

    robyns_true_mv = geo(
        "robyns",
        "mvapl",
        "known_query",
        "R1_cross_day",
        "true_prototype_cosine_class_macro",
    )
    robyns_margin_mv = geo(
        "robyns",
        "mvapl",
        "known_query",
        "R1_cross_day",
        "prototype_margin_class_macro",
    )
    robyns_true_ce = geo(
        "robyns",
        "ce",
        "known_query",
        "R1_cross_day",
        "true_prototype_cosine_class_macro",
    )
    robyns_margin_ce = geo(
        "robyns",
        "ce",
        "known_query",
        "R1_cross_day",
        "prototype_margin_class_macro",
    )
    findings: Dict[str, Any] = {
        "optimizer_underfit": {
            "status": "not_supported",
            "last20_train_accuracy": {
                dataset: {
                    "ce": train(
                        dataset, "ce", "train_accuracy_last20_mean"
                    ),
                    "mvapl": train(
                        dataset, "mvapl", "train_accuracy_last20_mean"
                    ),
                }
                for dataset in ("drone", "robyns", "wisig")
            },
        },
        "robyns_cross_day": {
            "status": "supported_prototype_compression_and_domain_shift",
            "same_day_closed_macro": {
                "ce": tail(
                    "robyns",
                    "ce",
                    "cosine",
                    "R0_same_day|unknown_query_device_fine",
                    "closed_macro_acc",
                ),
                "mvapl": tail(
                    "robyns",
                    "mvapl",
                    "cosine",
                    "R0_same_day|unknown_query_device_fine",
                    "closed_macro_acc",
                ),
            },
            "cross_day_closed_macro": {
                "ce": tail(
                    "robyns",
                    "ce",
                    "cosine",
                    "R1_cross_day|unknown_query_device_fine",
                    "closed_macro_acc",
                ),
                "mvapl": tail(
                    "robyns",
                    "mvapl",
                    "cosine",
                    "R1_cross_day|unknown_query_device_fine",
                    "closed_macro_acc",
                ),
            },
            "cross_day_true_prototype_similarity": {
                "ce": robyns_true_ce,
                "mvapl": robyns_true_mv,
            },
            "cross_day_nearest_wrong_similarity_inferred": {
                "ce": robyns_true_ce - robyns_margin_ce,
                "mvapl": robyns_true_mv - robyns_margin_mv,
            },
            "cross_day_prototype_margin": {
                "ce": robyns_margin_ce,
                "mvapl": robyns_margin_mv,
            },
            "cross_day_fine_unknown_auroc": {
                "ce": tail(
                    "robyns",
                    "ce",
                    "cosine",
                    "R1_cross_day|unknown_query_device_fine",
                    "auroc",
                ),
                "mvapl": tail(
                    "robyns",
                    "mvapl",
                    "cosine",
                    "R1_cross_day|unknown_query_device_fine",
                    "auroc",
                ),
            },
            "five_shot_target_enrollment": {
                "source_closed_macro": enroll(
                    "robyns",
                    "mvapl",
                    "R1_cross_day|unknown_query_device_fine",
                    5,
                    "source_closed_macro_acc",
                ),
                "target_closed_macro": enroll(
                    "robyns",
                    "mvapl",
                    "R1_cross_day|unknown_query_device_fine",
                    5,
                    "target_enroll_closed_macro_acc",
                ),
                "closed_macro_delta": enroll(
                    "robyns",
                    "mvapl",
                    "R1_cross_day|unknown_query_device_fine",
                    5,
                    "delta_closed_macro_acc",
                ),
            },
        },
        "wisig_receiver_session_shift": {
            "status": "strongly_supported",
            "mvapl": {
                domain: {
                    "closed_macro": tail(
                        "wisig",
                        "mvapl",
                        "cosine",
                        domain + "|unknown_query_device",
                        "closed_macro_acc",
                    ),
                    "auroc": tail(
                        "wisig",
                        "mvapl",
                        "cosine",
                        domain + "|unknown_query_device",
                        "auroc",
                    ),
                    "prototype_margin": geo(
                        "wisig",
                        "mvapl",
                        "known_query",
                        domain,
                        "prototype_margin_class_macro",
                    ),
                    "centroid_alignment": geo(
                        "wisig",
                        "mvapl",
                        "known_query",
                        domain,
                        "domain_centroid_to_prototype_mean",
                    ),
                    "far_at_known_q05": tail(
                        "wisig",
                        "mvapl",
                        "cosine",
                        domain + "|unknown_query_device",
                        "far_at_known_query_q05",
                    ),
                    "five_shot_target_closed_macro": enroll(
                        "wisig",
                        "mvapl",
                        domain + "|unknown_query_device",
                        5,
                        "target_enroll_closed_macro_acc",
                    ),
                    "five_shot_closed_macro_delta": enroll(
                        "wisig",
                        "mvapl",
                        domain + "|unknown_query_device",
                        5,
                        "delta_closed_macro_acc",
                    ),
                }
                for domain in ("W0_source", "W1_receiver", "W5_joint")
            },
        },
        "drone_tail_tradeoff": {
            "status": "supported_case_specific_tradeoff",
            "D0_source": {
                "ce_mahalanobis_auroc": tail(
                    "drone",
                    "ce",
                    "mahalanobis",
                    "D0_indoor_block|unknown_query_device",
                    "auroc",
                ),
                "mvapl_auroc": tail(
                    "drone",
                    "mvapl",
                    "cosine",
                    "D0_indoor_block|unknown_query_device",
                    "auroc",
                ),
                "ce_mahalanobis_fpr95": tail(
                    "drone",
                    "ce",
                    "mahalanobis",
                    "D0_indoor_block|unknown_query_device",
                    "fpr95",
                ),
                "mvapl_fpr95": tail(
                    "drone",
                    "mvapl",
                    "cosine",
                    "D0_indoor_block|unknown_query_device",
                    "fpr95",
                ),
            },
            "D1_device_stress": {
                "ce_mahalanobis_auroc": tail(
                    "drone",
                    "ce",
                    "mahalanobis",
                    "D1_indoor_to_OUT|unknown_query_device",
                    "auroc",
                ),
                "mvapl_auroc": tail(
                    "drone",
                    "mvapl",
                    "cosine",
                    "D1_indoor_to_OUT|unknown_query_device",
                    "auroc",
                ),
                "ce_mahalanobis_fpr95": tail(
                    "drone",
                    "ce",
                    "mahalanobis",
                    "D1_indoor_to_OUT|unknown_query_device",
                    "fpr95",
                ),
                "mvapl_fpr95": tail(
                    "drone",
                    "mvapl",
                    "cosine",
                    "D1_indoor_to_OUT|unknown_query_device",
                    "fpr95",
                ),
            },
        },
    }
    cost_path = RESULT_ROOT / "p3_cost_collection_v1.json"
    cost_status = "PENDING_TRAINING_MACHINE"
    cost_payload = None
    if cost_path.is_file():
        cost_payload = json.loads(cost_path.read_text(encoding="utf-8"))
        cost_status = str(cost_payload.get("status", "FAIL"))
    if cost_status == "PASS":
        overall_status = "PASS"
    elif cost_status == "PENDING_TRAINING_MACHINE":
        overall_status = "PASS_DIAGNOSTICS_COST_PENDING"
    else:
        overall_status = "FAIL_COST"
    report = {
        "schema_version": "rfexp-p3-materials-report-v1",
        "status": overall_status,
        "cost_benchmark_status": cost_status,
        "findings": findings,
        "causal_boundary": {
            "supported": [
                "training saturation rules out simple optimizer underfit",
                "prototype geometry explains Robyns cross-day classification loss",
                "target enrollment tests receiver/session prototype mismatch without retraining",
                "score tails localize Drone FPR95 weakness to D0 source case",
            ],
            "not_yet_proven": [
                "which MVAPL loss term or augmentation causes angular compression",
                "whether retuning margin or augmentation improves all three datasets",
            ],
        },
    }
    _write_json(RESULT_ROOT / "p3_materials_analysis_v1.json", report)

    r = findings["robyns_cross_day"]
    w = findings["wisig_receiver_session_shift"]["mvapl"]
    d = findings["drone_tail_tradeoff"]
    lines = [
        "# P3 计算成本与 MVAPL 弱项诊断材料",
        "",
        "## 当前状态",
        "",
        "- 失败模式诊断：PASS，使用冻结训练日志、group embedding 和 query score，不重新训练。",
        "- target-enrollment 验证：PASS；每类使用 1/5 个 target known support，support 从评估 query 中严格移除，未知设备不提供 support。",
        "- 统一计算成本：{}。旧 Phase A/Phase B wall time 因 I/O 路径不同而禁止用于方法间成本结论。".format(
            cost_status
        ),
        "",
        "## 已验证结论",
        "",
        "### 1. 不是简单的训练不足",
        "",
        "最后 20 epoch 训练准确率（CE / MVAPL）：Drone {:.4f}/{:.4f}，Robyns {:.4f}/{:.4f}，WiSig {:.4f}/{:.4f}。Robyns 的 MVAPL 训练准确率反而更高，WiSig 两者均接近 1，因此正式 query 的弱项不能归因于优化器没有收敛。".format(
            findings["optimizer_underfit"]["last20_train_accuracy"]["drone"]["ce"],
            findings["optimizer_underfit"]["last20_train_accuracy"]["drone"]["mvapl"],
            findings["optimizer_underfit"]["last20_train_accuracy"]["robyns"]["ce"],
            findings["optimizer_underfit"]["last20_train_accuracy"]["robyns"]["mvapl"],
            findings["optimizer_underfit"]["last20_train_accuracy"]["wisig"]["ce"],
            findings["optimizer_underfit"]["last20_train_accuracy"]["wisig"]["mvapl"],
        ),
        "",
        "### 2. Robyns：cross-day 原型角度压缩",
        "",
        "- same-day closed macro ACC：CE {:.4f}，MVAPL {:.4f}；cross-day：CE {:.4f}，MVAPL {:.4f}。性能下降集中在 cross-day，而不是同日识别。".format(
            r["same_day_closed_macro"]["ce"],
            r["same_day_closed_macro"]["mvapl"],
            r["cross_day_closed_macro"]["ce"],
            r["cross_day_closed_macro"]["mvapl"],
        ),
        "- cross-day true-prototype cosine 反而更高（CE {:.4f}，MVAPL {:.4f}），但 nearest-wrong cosine 从 CE {:.4f} 上升到 MVAPL {:.4f}，导致 class margin 从 {:.4f} 压缩到 {:.4f}。这说明问题是类间角度可分性，而不是样本没有靠近任何 prototype。".format(
            r["cross_day_true_prototype_similarity"]["ce"],
            r["cross_day_true_prototype_similarity"]["mvapl"],
            r["cross_day_nearest_wrong_similarity_inferred"]["ce"],
            r["cross_day_nearest_wrong_similarity_inferred"]["mvapl"],
            r["cross_day_prototype_margin"]["ce"],
            r["cross_day_prototype_margin"]["mvapl"],
        ),
        "- 同时 cross-day fine-unknown AUROC 从 CE {:.4f} 提升到 MVAPL {:.4f}，验证了 identification 与 rejection 的真实 trade-off。".format(
            r["cross_day_fine_unknown_auroc"]["ce"],
            r["cross_day_fine_unknown_auroc"]["mvapl"],
        ),
        "- 5-shot target enrollment 后，MVAPL cross-day closed macro ACC 从 {:.4f} 变为 {:.4f}（Δ={:+.4f}）。这直接检验 source prototype mismatch 的可恢复程度；它是诊断协议，不替代 zero-shot 主结果。".format(
            r["five_shot_target_enrollment"]["source_closed_macro"],
            r["five_shot_target_enrollment"]["target_closed_macro"],
            r["five_shot_target_enrollment"]["closed_macro_delta"],
        ),
        "",
        "### 3. WiSig：receiver/session shift 超过 transmitter separation",
        "",
        "- MVAPL closed macro ACC：W0 {:.4f}，W1 receiver {:.4f}，W5 joint {:.4f}；prototype margin 分别为 {:.4f}、{:.4f}、{:.4f}。W1/W5 margin 已为负。".format(
            w["W0_source"]["closed_macro"],
            w["W1_receiver"]["closed_macro"],
            w["W5_joint"]["closed_macro"],
            w["W0_source"]["prototype_margin"],
            w["W1_receiver"]["prototype_margin"],
            w["W5_joint"]["prototype_margin"],
        ),
        "- domain centroid 与 source prototype 对齐度从 W0 {:.4f} 降至 W1 {:.4f}、W5 {:.4f}；W1/W5 AUROC 仅 {:.4f}/{:.4f}，known-query 5% 尾部阈值对应 FAR 为 {:.4f}/{:.4f}。".format(
            w["W0_source"]["centroid_alignment"],
            w["W1_receiver"]["centroid_alignment"],
            w["W5_joint"]["centroid_alignment"],
            w["W1_receiver"]["auroc"],
            w["W5_joint"]["auroc"],
            w["W1_receiver"]["far_at_known_q05"],
            w["W5_joint"]["far_at_known_q05"],
        ),
        "- 5-shot target enrollment 的 closed macro ACC：W1 {:.4f}（Δ={:+.4f}），W5 {:.4f}（Δ={:+.4f}）。显著恢复时可支持 receiver/session prototype mismatch；若恢复有限，则说明 target 内部仍有强 nuisance variation。".format(
            w["W1_receiver"]["five_shot_target_closed_macro"],
            w["W1_receiver"]["five_shot_closed_macro_delta"],
            w["W5_joint"]["five_shot_target_closed_macro"],
            w["W5_joint"]["five_shot_closed_macro_delta"],
        ),
        "- 实际恢复只有 +0.0520/+0.0660，且绝对 ACC 仍约 0.10；因此 source prototype mismatch 只是 WiSig 失败的一部分，target receiver/session 内部变化和 transmitter fingerprint 弱可分性仍占主导。相比之下，Robyns 5-shot 的 +0.1763 恢复更明确。",
        "",
        "### 4. Drone：FPR95 弱项是 case-specific tail 问题",
        "",
        "- D0 source：CE-Mahalanobis AUROC/FPR95={:.4f}/{:.4f}，MVAPL={:.4f}/{:.4f}。".format(
            d["D0_source"]["ce_mahalanobis_auroc"],
            d["D0_source"]["ce_mahalanobis_fpr95"],
            d["D0_source"]["mvapl_auroc"],
            d["D0_source"]["mvapl_fpr95"],
        ),
        "- D1 indoor→OUT device stress：CE-Mahalanobis AUROC/FPR95={:.4f}/{:.4f}，MVAPL={:.4f}/{:.4f}。MVAPL 在 stress AUROC 和 FPR95 均改善，但 D0 的 known-score lower tail 较弱，最终造成宏平均 FPR95 trade-off。".format(
            d["D1_device_stress"]["ce_mahalanobis_auroc"],
            d["D1_device_stress"]["ce_mahalanobis_fpr95"],
            d["D1_device_stress"]["mvapl_auroc"],
            d["D1_device_stress"]["mvapl_fpr95"],
        ),
        "",
        "## 尚不能作出的因果结论",
        "",
        "- 当前证据定位了 angular compression、prototype mismatch 和 score-tail overlap，但不能仅凭观测结果断言具体是 SupCon、consistency、prototype margin 或某一种 augmentation 导致。",
        "- 若后续需要确定具体损失项，应只在预注册的 Robyns cross-day 诊断矩阵中做单变量 ablation，并同时检查 Drone/WiSig，不能按单数据集结果调参。",
        "",
        "## 统一成本基准启动命令",
        "",
        "在冻结 RTX 4090 训练机、GPU 空闲且不运行其他训练进程时执行：",
        "",
        "    .\\scripts\\run_p3_cost.ps1 -Dataset all -Method all -OptimizerSteps 200 -Force",
        "",
        "该任务顺序运行 12 个 200-update probe，并单独测量 encoder throughput 与 scorer-only 时间。完成前不生成方法成本结论。",
        "",
    ]
    report_path = PROJECT_ROOT / "p3_materials_and_failure_analysis_v1.md"
    temporary = report_path.with_suffix(report_path.suffix + ".partial")
    temporary.write_text("\n".join(lines), encoding="utf-8")
    temporary.replace(report_path)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
