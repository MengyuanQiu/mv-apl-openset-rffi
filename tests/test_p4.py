from __future__ import annotations

import ast
import unittest
from pathlib import Path

import numpy as np
import yaml

from tools.analyze_p4_causal_ablation import _development_analysis
from tools.run_p4_posthoc_geometry import (
    _diagonal_mahalanobis_score,
    _fit_diagonal_mahalanobis,
    fit_centered,
    fit_pc1_removed,
    fit_whitening,
)


ROOT = Path(__file__).resolve().parents[1]


class P4TransformTests(unittest.TestCase):
    def setUp(self) -> None:
        random = np.random.RandomState(7)
        self.fit = random.normal(size=(64, 12))
        self.query = random.normal(size=(23, 12))

    def _assert_transform(self, fitter) -> None:
        transform_a, diagnostics_a = fitter(self.fit)
        transform_b, diagnostics_b = fitter(self.fit.copy())
        output_a = transform_a(self.query)
        output_b = transform_b(self.query)
        self.assertEqual(output_a.shape, self.query.shape)
        self.assertTrue(np.all(np.isfinite(output_a)))
        np.testing.assert_allclose(np.linalg.norm(output_a, axis=1), 1.0, atol=1e-7)
        np.testing.assert_allclose(output_a, output_b, atol=1e-12)
        self.assertEqual(diagnostics_a, diagnostics_b)

    def test_centered_transform_is_deterministic_and_normalized(self) -> None:
        self._assert_transform(fit_centered)

    def test_pc1_transform_is_deterministic_and_normalized(self) -> None:
        self._assert_transform(fit_pc1_removed)

    def test_whitening_transform_is_deterministic_and_normalized(self) -> None:
        self._assert_transform(lambda values: fit_whitening(values, 1e-4))

    def test_transform_does_not_fit_on_query_batch(self) -> None:
        transform, _ = fit_pc1_removed(self.fit)
        first = transform(self.query)
        extended = transform(np.concatenate([self.query, self.query * 3.0], axis=0))
        np.testing.assert_allclose(first, extended[: len(self.query)], atol=1e-12)

    def test_diagonal_mahalanobis_is_finite(self) -> None:
        labels = np.repeat(np.arange(4), 16)
        means = np.stack([self.fit[labels == label].mean(axis=0) for label in range(4)])
        precision, diagnostics = _fit_diagonal_mahalanobis(
            self.fit, labels, means, 1e-4
        )
        scores, predictions = _diagonal_mahalanobis_score(self.query, means, precision)
        self.assertEqual(scores.shape, (len(self.query),))
        self.assertEqual(predictions.shape, (len(self.query),))
        self.assertTrue(np.all(np.isfinite(scores)))
        self.assertGreaterEqual(diagnostics["fit_precision_condition"], 1.0)

    def test_python38_ast_compatibility(self) -> None:
        sources = (
            "tools/run_p4_posthoc_geometry.py",
            "tools/report_p4_diagnosis.py",
            "tools/build_p4_ablation_configs.py",
            "tools/analyze_p4_causal_ablation.py",
            "tools/report_p4_development.py",
            "tools/report_p4_confirmation.py",
        )
        for relative in sources:
            ast.parse(
                (ROOT / relative).read_text(encoding="utf-8"),
                filename=relative,
                feature_version=(3, 8),
            )

    def test_development_rule_is_explicit(self) -> None:
        rows = [
            {
                "stage_variant": "original",
                "dataset": "robyns",
                "seed": 42,
                "case": "R1_cross_day|unknown_query_device_fine",
                "closed_macro_acc": 0.70,
                "auroc": 0.75,
                "oscr": 0.60,
                "prototype_margin": 0.03,
                "last20_train_accuracy": 0.98,
            },
            {
                "stage_variant": "original",
                "dataset": "robyns",
                "seed": 42,
                "case": "R0_same_day|unknown_query_device_fine",
                "closed_macro_acc": 0.95,
            },
            {
                "stage_variant": "candidate",
                "dataset": "robyns",
                "seed": 42,
                "case": "R1_cross_day|unknown_query_device_fine",
                "closed_macro_acc": 0.76,
                "auroc": 0.74,
                "oscr": 0.65,
                "prototype_margin": 0.08,
                "last20_train_accuracy": 0.97,
            },
            {
                "stage_variant": "candidate",
                "dataset": "robyns",
                "seed": 42,
                "case": "R0_same_day|unknown_query_device_fine",
                "closed_macro_acc": 0.95,
            },
        ]
        result = _development_analysis(rows, ["candidate"])
        self.assertEqual(result["passing_variants"], ["candidate"])
        self.assertEqual(result["exploratory_recommended_variant"], "candidate")

    def test_generated_ablation_configs_are_relative_and_labeled(self) -> None:
        matrix = yaml.safe_load(
            (ROOT / "configs/p4_mvapl_diagnosis_v1.yaml").read_text(encoding="utf-8")
        )
        for variant in matrix["causal_ablation"]["variants"]:
            if variant == "original":
                continue
            path = ROOT / "configs/generated/p4_mvapl_{}_v1.yaml".format(variant)
            config = yaml.safe_load(path.read_text(encoding="utf-8"))
            self.assertFalse(Path(config["paths"]["output_dir"]).is_absolute())
            self.assertEqual(config["p4_ablation"]["variant"], variant)
            self.assertFalse(config["p4_ablation"]["query_metrics_select_checkpoint"])


if __name__ == "__main__":
    unittest.main()
