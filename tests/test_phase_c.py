from __future__ import annotations

import unittest

import numpy as np

from rfexp.bootstrap import BOOTSTRAP_METRICS, paired_bootstrap_case, weighted_open_set_metrics
from rfexp.cached_analysis import reconstruct_scorer, threshold_from_known_validation
from rfexp.metrics import open_set_metrics


class BootstrapMetricTests(unittest.TestCase):
    def test_unit_weights_match_frozen_metric_implementation(self) -> None:
        known_scores = np.asarray([0.91, 0.75, 0.44, 0.21], dtype=np.float64)
        unknown_scores = np.asarray([0.80, 0.41, 0.10], dtype=np.float64)
        known_labels = np.asarray([0, 0, 1, 1], dtype=np.int64)
        predictions = np.asarray([0, 1, 1, 1], dtype=np.int64)
        expected = open_set_metrics(
            known_scores,
            unknown_scores,
            known_labels,
            predictions,
            validation_threshold=0.5,
        )
        observed = weighted_open_set_metrics(
            known_scores,
            unknown_scores,
            known_labels,
            predictions,
            np.ones((1, len(known_scores)), dtype=np.uint16),
            np.ones((1, len(unknown_scores)), dtype=np.uint16),
        )
        for metric in BOOTSTRAP_METRICS:
            self.assertAlmostEqual(float(observed[metric][0]), float(expected[metric]), places=12)

    def test_identical_methods_have_zero_paired_delta(self) -> None:
        data = {
            "known_scores": np.asarray([0.8, 0.7, 0.4, 0.3]),
            "unknown_scores": np.asarray([0.6, 0.2, 0.1]),
            "known_labels": np.asarray([0, 0, 1, 1]),
            "known_predictions": np.asarray([0, 0, 1, 0]),
            "unknown_devices": np.asarray(["u1", "u1", "u2"]),
        }
        result = paired_bootstrap_case(
            data, data, replicates=37, random_seed=123, chunk_size=11
        )
        for metric in BOOTSTRAP_METRICS:
            np.testing.assert_array_equal(
                result["raw_delta"][metric], np.zeros(37, dtype=np.float64)
            )
            np.testing.assert_array_equal(
                result["favorable_delta"][metric], np.zeros(37, dtype=np.float64)
            )


class CachedSensitivityTests(unittest.TestCase):
    def test_threshold_uses_only_known_validation_partition(self) -> None:
        partitions = np.asarray(["val", "val", "known_query", "unknown_query_device"])
        scores_a = np.asarray([0.2, 0.8, -100.0, 100.0])
        scores_b = np.asarray([0.2, 0.8, 100.0, -100.0])
        self.assertEqual(
            threshold_from_known_validation(scores_a, partitions, 0.05),
            threshold_from_known_validation(scores_b, partitions, 0.05),
        )

    def test_cached_native_scorer_uses_saved_logits(self) -> None:
        grouped = {
            "partition": np.asarray(["prototype", "prototype", "val"]),
            "label": np.asarray([0, 1, 0]),
            "features": np.asarray([[1.0, 0.0], [0.0, 1.0], [0.8, 0.2]], dtype=np.float32),
            "native_logits": np.asarray([[1.0, -1.0], [-2.0, 3.0], [0.4, 0.2]], dtype=np.float32),
        }
        scores, predictions = reconstruct_scorer(grouped, "arpl_native")
        np.testing.assert_allclose(scores, np.asarray([1.0, 3.0, 0.4]), atol=1e-7)
        np.testing.assert_array_equal(predictions, np.asarray([0, 1, 0]))


if __name__ == "__main__":
    unittest.main()
