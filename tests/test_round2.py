from __future__ import annotations

import ast
import unittest
from pathlib import Path

import numpy as np

from tools.build_round2_chronology import build_index
from tools.build_round2_p2_matrix import (
    DEFAULT_BASE,
    HELDOUT_VIEWS,
    _formal_document,
    _load_yaml,
    _variant_specs,
    verify,
)
from tools.compute_primary_oscr import open_set_classification_rate
from tools.run_round2_p3_scorer_decomposition import (
    _class_means,
    cluster_rows,
    fit_shared_mahalanobis,
    paired_analysis,
    score_cosine,
    score_mahalanobis,
    summary_rows,
)
from tools.run_round2_p3_arpl_style import (
    ARPLStyleLoRaModel,
    HELDOUT_VIEWS as P3_ARPL_HELDOUT_VIEWS,
    SEEDS as P3_ARPL_SEEDS,
    SPLITS as P3_ARPL_SPLITS,
    validate_protocol as validate_arpl_protocol,
)
from tools.run_round2_core_bootstrap import (
    METHODS,
    aggregate_clusters,
    analyze_setting,
    bootstrap_interval,
)


ROOT = Path(__file__).resolve().parents[1]


def _row(method: str, split: str, seed: int, view: str, offset: float) -> dict:
    return {
        "method": method,
        "split_id": split,
        "seed": str(seed),
        "heldout_view": view,
        "source_heldout_view": view,
        "closed_set_target_acc": str(0.80 + offset),
        "open_set_AUROC": str(0.70 + offset),
        "open_set_FPR95": str(0.40 - offset),
        "open_set_EER": str(0.30 - offset),
        "unseen_enrollment_acc": str(0.60 + offset),
    }


class Round2PlanTests(unittest.TestCase):
    def test_sources_parse_as_python38(self) -> None:
        for relative in (
            "tools/run_round2_core_bootstrap.py",
            "tools/build_round2_chronology.py",
            "tools/build_round2_p2_matrix.py",
            "tools/compute_primary_oscr.py",
            "tools/collect_round2_p2.py",
            "tools/analyze_round2_p2.py",
            "tools/run_round2_p3_scorer_decomposition.py",
            "tools/analyze_round2_p3.py",
            "tools/run_round2_p3_arpl_style.py",
        ):
            ast.parse(
                (ROOT / relative).read_text(encoding="utf-8"),
                filename=relative,
                feature_version=(3, 8),
            )

    def test_p3_2_arpl_style_protocol_and_matrix(self) -> None:
        import yaml

        config_path = ROOT / "configs/generated/round2_p3/primary_arpl_style_v1.yaml"
        stress_path = ROOT / "configs/generated/round2_p3/primary_stress_v1.yaml"
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        stress = yaml.safe_load(stress_path.read_text(encoding="utf-8"))
        validate_arpl_protocol(config, stress)
        self.assertFalse(Path(config["paths"]["source_root"]).is_absolute())
        self.assertFalse(Path(config["paths"]["output_dir"]).is_absolute())
        self.assertEqual(
            len(P3_ARPL_SPLITS) * len(P3_ARPL_HELDOUT_VIEWS) * len(P3_ARPL_SEEDS),
            54,
        )
        self.assertEqual(config["arpl"]["implementation_label"], "ARPL-style controlled baseline")
        self.assertFalse(config["arpl"]["confusing_sample_generator"])

    def test_p3_2_arpl_model_and_loss_are_finite(self) -> None:
        import torch

        model_cfg = {
            "embedding_dim": 16,
            "head": "arpl_reciprocal_point",
            "input_norm": "instance_zscore",
            "frontend": {"enabled": False, "in_ch": 2, "base_dim": 8},
            "backend": {
                "arch": "ref_resnet",
                "base_dim": 8,
                "mixstyle": False,
                "mix_p_start": 0.0,
                "mix_alpha": 0.4,
                "dropout": 0.0,
            },
        }
        arpl_cfg = {"reciprocal_points_per_class": 1, "temperature": 1.0, "radius_init": 0.0}
        model = ARPLStyleLoRaModel(model_cfg, arpl_cfg, num_classes=3)
        x = torch.randn(6, 2, 256)
        labels = torch.tensor([0, 1, 2, 0, 1, 2], dtype=torch.long)
        z, logits = model(x)
        loss = torch.nn.functional.cross_entropy(logits, labels) + 0.1 * model.head.radius_loss(z.float(), labels)
        self.assertEqual(tuple(logits.shape), (6, 3))
        self.assertTrue(bool(torch.isfinite(loss)))

    @unittest.skipUnless(
        (ROOT / "Article/revision_materials/round2_revision_plan_20260904.md").is_file(),
        "Requires internal revision_materials archive layout",
    )
    def test_plan_freezes_expanded_sensitivity(self) -> None:
        plan = (ROOT / "Article/revision_materials/round2_revision_plan_20260904.md").read_text(
            encoding="utf-8"
        )
        self.assertIn("90 new training runs", plan)
        self.assertIn("Probability-only and magnitude-only sensitivity", plan)
        self.assertIn("Known ACC, AUROC, FPR@95TPR, EER, and OSCR", plan)
        self.assertIn("derived audit index only", plan)
        self.assertIn("P6 — Submission-package and portal audit", plan)
        self.assertIn("P2 CLOSED", plan)
        self.assertIn("Encoder × scorer decomposition", plan)

    def test_p3_scorers_are_finite_and_classify_toy_data(self) -> None:
        features = np.asarray(
            [
                [1.0, 0.0],
                [0.9, 0.1],
                [0.0, 1.0],
                [0.1, 0.9],
            ],
            dtype=np.float32,
        )
        features /= np.linalg.norm(features, axis=1, keepdims=True)
        labels = np.asarray([0, 0, 1, 1], dtype=np.int64)
        classes, means = _class_means(features, labels)
        precision = fit_shared_mahalanobis(
            features, labels, classes, means
        )
        cosine_prediction, cosine_scores = score_cosine(
            features, classes, means
        )
        maha_prediction, maha_scores = score_mahalanobis(
            features, classes, means, precision
        )
        np.testing.assert_array_equal(cosine_prediction, labels)
        np.testing.assert_array_equal(maha_prediction, labels)
        self.assertTrue(np.all(np.isfinite(cosine_scores)))
        self.assertTrue(np.all(np.isfinite(maha_scores)))

    def test_p3_analysis_keeps_54_matched_checkpoint_clusters(self) -> None:
        rows = []
        methods = (
            "CE_cosine",
            "CE_mahalanobis",
            "MVAPL_cosine",
            "MVAPL_mahalanobis",
        )
        offsets = {method: index * 0.01 for index, method in enumerate(methods)}
        for method in methods:
            encoder, scorer = method.rsplit("_", 1)
            for split in ("s0", "s1", "s2"):
                for seed in (42, 2024, 3407):
                    for heldout in ("A", "B", "C", "D", "E", "F"):
                        for setting, query_views in (
                            ("Main", (heldout,)),
                            (
                                "Stress",
                                (
                                    "B_antenna",
                                    "F_antenna",
                                    "F_walk",
                                    "moving_office",
                                    "moving_meeting_room",
                                ),
                            ),
                        ):
                            for query_view in query_views:
                                offset = offsets[method]
                                rows.append(
                                    {
                                        "setting": setting,
                                        "encoder": encoder,
                                        "scorer": scorer,
                                        "method_scorer": method,
                                        "split_id": split,
                                        "seed": seed,
                                        "source_heldout_view": heldout,
                                        "query_view": query_view,
                                        "scorer_known_acc": 0.70 + offset,
                                        "open_set_AUROC": 0.60 + offset,
                                        "open_set_FPR95": 0.50 - offset,
                                        "open_set_EER": 0.40 - offset,
                                        "oscr": 0.50 + offset,
                                    }
                                )
        self.assertEqual(len(cluster_rows(rows, "Main")["CE_cosine"]), 54)
        self.assertEqual(len(cluster_rows(rows, "Stress")["CE_cosine"]), 54)
        self.assertEqual(len(summary_rows(rows)), 8)
        paired, detail = paired_analysis(rows, 10000)
        self.assertEqual(len(paired), 2 * 4 * 5)
        self.assertEqual(len(detail), 2 * 4 * 5 * 54)

    @unittest.skipUnless(
        (ROOT / DEFAULT_BASE).resolve().is_file(),
        "Requires sibling DZZ base config archive",
    )
    def test_p2_matrix_is_exactly_90_runs(self) -> None:
        specs = _variant_specs()
        self.assertEqual(len(specs), 15)
        self.assertEqual(len(specs) * len(HELDOUT_VIEWS), 90)
        base = _load_yaml((ROOT / DEFAULT_BASE).resolve())
        documents = {
            spec["variant_id"]: _formal_document(base, spec) for spec in specs
        }
        low = documents["probability_low"]["methods"][0]["pv_sipl"]["augmentation"]
        high = documents["magnitude_high"]["methods"][0]["pv_sipl"]["augmentation"]
        self.assertEqual(low["phase_rotation"]["p"], 0.25)
        self.assertEqual(low["time_shift"]["p"], 0.15)
        self.assertEqual(low["cfo"]["cfo_range"], [-0.01, 0.01])
        self.assertEqual(high["phase_rotation"]["p"], 0.5)
        self.assertEqual(high["amplitude_scaling"]["scale_range"], [0.775, 1.30])
        self.assertEqual(high["awgn"]["snr_db_range"], [12.0, 30.0])
        for document in documents.values():
            self.assertFalse(Path(document["paths"]["source_root"]).is_absolute())
            self.assertFalse(Path(document["paths"]["output_dir"]).is_absolute())

    def test_oscr_contract(self) -> None:
        perfect = open_set_classification_rate(
            [0.9, 0.8], [True, True], [0.2, 0.1]
        )
        all_wrong = open_set_classification_rate(
            [0.9, 0.8], [False, False], [0.2, 0.1]
        )
        self.assertAlmostEqual(perfect, 1.0)
        self.assertAlmostEqual(all_wrong, 0.0)

    @unittest.skipUnless(
        (ROOT / DEFAULT_BASE).resolve().is_file(),
        "Requires sibling DZZ base config archive",
    )
    def test_p2_freeze_manifest_verifies(self) -> None:
        manifest = verify(
            ROOT / "configs/generated/round2_p2/round2_p2_manifest_v1.json"
        )
        self.assertEqual(manifest["status"], "FROZEN")
        self.assertEqual(manifest["formal_run_count"], 90)

    def test_bootstrap_is_deterministic(self) -> None:
        values = np.asarray([0.01, 0.02, 0.03, 0.04], dtype=float)
        first = bootstrap_interval(values, 10000, 123)
        second = bootstrap_interval(values, 10000, 123)
        self.assertEqual(first, second)
        self.assertGreater(first[1], 0.0)

    def test_main_and_stress_keep_checkpoint_clusters(self) -> None:
        main_rows = []
        stress_rows = []
        views = ("A", "B", "C", "D", "E", "F")
        seeds = (42, 2024, 3407)
        splits = ("s0", "s1", "s2")
        offsets = {
            METHODS[0]: 0.00,
            METHODS[1]: 0.01,
            METHODS[2]: 0.02,
        }
        for method in METHODS:
            for split in splits:
                for seed in seeds:
                    for view in views:
                        main_rows.append(_row(method, split, seed, view, offsets[method]))
                        for _ in range(5):
                            stress_rows.append(_row(method, split, seed, view, offsets[method]))
        main = aggregate_clusters(main_rows, "Main")
        stress = aggregate_clusters(stress_rows, "Stress")
        for method in METHODS:
            self.assertEqual(len(main[method]), 54)
            self.assertEqual(len(stress[method]), 54)
        aggregate, detail = analyze_setting(main, "Main", 10000)
        self.assertEqual(len(aggregate), 10)
        self.assertEqual(len(detail), 2 * 5 * 54)
        a5_auroc = next(
            row
            for row in aggregate
            if row["comparison"] == "A5 - A2" and row["metric"] == "open_set_AUROC"
        )
        self.assertAlmostEqual(a5_auroc["raw_delta_primary_minus_baseline"], 0.02)
        self.assertGreater(a5_auroc["favorable_ci95_low"], 0.0)

    @unittest.skipUnless(
        (ROOT / "artifacts/results/phase_a_freeze_v1.json").is_file(),
        "Requires full local artifacts/results archive layout",
    )
    def test_chronology_is_explicitly_derived(self) -> None:
        index = build_index(ROOT)
        self.assertIn("derived audit index", index["artifact_role"])
        self.assertTrue(index["checks"]["all_evidence_present"])
        self.assertTrue(index["checks"]["filesystem_timestamp_order_consistent"])


if __name__ == "__main__":
    unittest.main()
