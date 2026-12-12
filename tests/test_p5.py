from __future__ import annotations

import ast
import copy
import unittest
from pathlib import Path

import yaml

from tools.analyze_p5_sensitivity import _decision, _write_report


ROOT = Path(__file__).resolve().parents[1]


class P5Tests(unittest.TestCase):
    def test_generated_config_has_only_frozen_midpoint(self) -> None:
        path = ROOT / "configs/generated/p5_mvapl_ce_aug_weight_025_v1.yaml"
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        base = yaml.safe_load(
            (ROOT / "configs/experiment_v1.yaml").read_text(encoding="utf-8")
        )
        self.assertEqual(config["training"]["methods"]["mvapl"]["ce_aug_weight"], 0.25)
        self.assertEqual(config["p5_sensitivity"]["existing_endpoints"], [0.0, 0.5])
        self.assertFalse(Path(config["paths"]["output_dir"]).is_absolute())
        self.assertFalse(config["p5_sensitivity"]["query_metrics_select_checkpoint"])

        expected = copy.deepcopy(base)
        expected["schema_version"] = config["schema_version"]
        expected["paths"]["output_dir"] = config["paths"]["output_dir"]
        expected["training"]["methods"]["mvapl"]["ce_aug_weight"] = 0.25
        expected["p5_sensitivity"] = config["p5_sensitivity"]
        self.assertEqual(config, expected)

    def test_all_p5_python_sources_parse_as_python38(self) -> None:
        for relative in (
            "tools/build_p5_config.py",
            "tools/analyze_p5_sensitivity.py",
        ):
            ast.parse(
                (ROOT / relative).read_text(encoding="utf-8"),
                filename=relative,
                feature_version=(3, 8),
            )

    def test_decision_requires_every_guardrail(self) -> None:
        cases = {
            "drone": (
                "D0_indoor_block|unknown_query_device",
                "D1_indoor_to_OUT|unknown_query_device",
            ),
            "robyns": ("R1_cross_day|unknown_query_device_fine",),
            "wisig": ("W0_source|unknown_query_device",),
        }
        rows = []
        for dataset, names in cases.items():
            for case in names:
                for weight in ("0.00", "0.25", "0.50"):
                    rows.append(
                        {
                            "ce_aug_weight": weight,
                            "dataset": dataset,
                            "case": case,
                            "closed_macro_acc": 0.80,
                            "auroc": 0.80,
                            "fpr95": 0.20,
                        }
                    )
        for weight in ("0.00", "0.25", "0.50"):
            rows.append(
                {
                    "ce_aug_weight": weight,
                    "dataset": "drone",
                    "case": "D1_indoor_to_OUT|unknown_query_background",
                    "closed_macro_acc": 0.80,
                    "auroc": 0.80,
                    "fpr95": 0.20,
                }
            )
            for case in (
                "R0_same_day|unknown_query_device_fine",
                "R0_same_day|unknown_query_hardware",
                "R1_cross_day|unknown_query_hardware",
            ):
                rows.append(
                    {
                        "ce_aug_weight": weight,
                        "dataset": "robyns",
                        "case": case,
                        "closed_macro_acc": 0.80,
                        "auroc": 0.80,
                        "fpr95": 0.20,
                    }
                )
            for case in (
                "W1_receiver|unknown_query_device",
                "W2_time_1|unknown_query_device",
                "W3_time_2|unknown_query_device",
                "W4_time_3|unknown_query_device",
                "W5_joint|unknown_query_device",
            ):
                rows.append(
                    {
                        "ce_aug_weight": weight,
                        "dataset": "wisig",
                        "case": case,
                        "closed_macro_acc": 0.80,
                        "auroc": 0.80,
                        "fpr95": 0.20,
                    }
                )
        for row in rows:
            row["oscr"] = 0.70
            if (
                row["ce_aug_weight"] == "0.25"
                and row["dataset"] == "robyns"
                and row["case"] == "R1_cross_day|unknown_query_device_fine"
            ):
                row["closed_macro_acc"] += 0.04
        passing = _decision(rows)
        self.assertTrue(passing["pass"])
        for row in rows:
            if (
                row["ce_aug_weight"] == "0.25"
                and row["dataset"] == "wisig"
                and row["case"] == "W0_source|unknown_query_device"
            ):
                row["closed_macro_acc"] -= 0.06
        failing = _decision(rows)
        self.assertFalse(failing["pass"])
        self.assertFalse(failing["checks"]["wisig_w0_closed_guard"])

        report_path = ROOT / "artifacts/results/p5_synthetic_report_test.md"
        _write_report(
            report_path,
            "screen",
            rows,
            {"decision": failing},
        )
        report = report_path.read_text(encoding="utf-8")
        self.assertIn("**STOP:**", report)
        self.assertIn("| `wisig_w0_closed_delta` | -0.0600 | FAIL |", report)
        self.assertIn("closes model tuning", report)
        report_path.unlink()


if __name__ == "__main__":
    unittest.main()
