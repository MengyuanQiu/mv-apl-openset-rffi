from __future__ import annotations

import unittest

import numpy as np

from rfexp.cost_benchmark import _benchmark_scorers, _fixed_rows, _summary
from tools.run_p3_target_enrollment_diagnostic import _support_mask


class CostBenchmarkTests(unittest.TestCase):
    def test_fixed_rows_cycles_to_requested_workload(self) -> None:
        values = np.asarray([[1.0], [2.0], [3.0]], dtype=np.float32)
        observed = _fixed_rows(values, 8)
        np.testing.assert_array_equal(
            observed[:, 0],
            np.asarray([1.0, 2.0, 3.0, 1.0, 2.0, 3.0, 1.0, 2.0]),
        )

    def test_timing_summary_is_finite(self) -> None:
        result = _summary([0.1, 0.2, 0.3])
        self.assertEqual(result["repeats"], 3)
        self.assertAlmostEqual(result["median_seconds"], 0.2)
        self.assertGreaterEqual(result["std_seconds"], 0.0)

    def test_all_ce_scorers_execute_on_synthetic_cache(self) -> None:
        grouped = {
            "partition": np.asarray(
                ["prototype", "prototype", "prototype", "prototype", "known_query"]
            ),
            "label": np.asarray([0, 0, 1, 1, 0], dtype=np.int64),
            "features": np.asarray(
                [
                    [1.0, 0.0],
                    [0.9, 0.1],
                    [0.0, 1.0],
                    [0.1, 0.9],
                    [0.8, 0.2],
                ],
                dtype=np.float32,
            ),
        }
        result = _benchmark_scorers(
            grouped,
            method="ce",
            score_groups=9,
            warmup=0,
            repeats=1,
        )
        self.assertEqual(set(result["scorers"]), {"cosine", "mahalanobis"})
        for timing in result["scorers"].values():
            self.assertGreater(timing["groups_per_second"], 0.0)


class TargetEnrollmentTests(unittest.TestCase):
    def test_support_is_deterministic_balanced_and_removable(self) -> None:
        group_ids = np.asarray(["a0", "a1", "a2", "b0", "b1", "b2"])
        labels = np.asarray([0, 0, 0, 1, 1, 1])
        known = np.ones(6, dtype=bool)
        first = _support_mask("demo", "domain", group_ids, labels, known, 1)
        second = _support_mask("demo", "domain", group_ids, labels, known, 1)
        np.testing.assert_array_equal(first, second)
        self.assertEqual(int(np.count_nonzero(first)), 2)
        self.assertEqual(int(np.count_nonzero(first & (labels == 0))), 1)
        self.assertEqual(int(np.count_nonzero(first & (labels == 1))), 1)
        self.assertEqual(int(np.count_nonzero(known & ~first)), 4)


if __name__ == "__main__":
    unittest.main()
