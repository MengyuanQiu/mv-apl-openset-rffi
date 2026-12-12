"""Regression checks for the round 3 preflight and locked enrollment protocol."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tools import run_round3_t02_t03_frozen_eval as ev
from tools import run_round3_primary_lora_train as train
try:
    from tools.verify_round3_transfer_sizes import verify
except ImportError:
    verify = None


class Round3GateTests(unittest.TestCase):
    def test_locked_threshold_and_correct_accept_are_distinct(self):
        # All enrolled prototypes and queries have the same embedding. Every
        # query is accepted by the frozen threshold, but identities can be wrong.
        z = np.tile([[1.0, 0.0]], (6, 1)).astype(np.float32)
        u = np.tile([[1.0, 0.0]], (4, 1)).astype(np.float32)
        rows = ev._compute_t03_enrollment_for_view(
            z, np.arange(6), u, np.arange(6, 10), np.arange(6), z,
            {d: np.tile(u[0], (50, 1)) for d in range(6, 10)},
            0.0, "s0", "A", 42,
        )
        self.assertEqual([r["enroll_k"] for r in rows], list(ev.ENROLL_SIZES))
        for row in rows:
            self.assertEqual(row["locked_rank_tau_q05"], 0.0)
            self.assertEqual(row["t4b_tar_new2"], 1.0)
            self.assertEqual(row["t4b_correct_accept_new2"], 0.0)

    def test_missing_and_duplicate_evaluation_units_fail(self):
        units = [("s0", "A", 42)]
        rec = {"method_key": "A4", "split_id": "s0", "heldout_view": "A", "seed": 42,
               "views": {name: {} for name in ["Main"] + ["Stress:" + v for v in ev.STRESS_VIEWS]}}
        ev.validate_unit_matrix([rec], ["A4"], units)
        for rows in ([], [rec, rec]):
            with self.assertRaises(ValueError):
                ev.validate_unit_matrix(rows, ["A4"], units)

    def test_t04_matched_jobs_and_missing_train_result(self):
        jobs = train._build_task_jobs("t04")
        self.assertEqual(len(jobs), 36)
        counts = {}
        for j in jobs:
            key = (j["split_id"], j["heldout_view"], j["seed"])
            counts.setdefault(key, set()).add(j["variant"])
        self.assertEqual(len(counts), 12)
        self.assertTrue(all(v == {"a5_matched_full", "leaveout_awgn", "leaveout_shift"} for v in counts.values()))
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "Missing 36 jobs"):
                train.aggregate_task("t04", Path(tmp))

    def test_custom_checkpoint_paths_rebuild_method_specs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            custom_dzz = root / "custom_dzz"
            custom_a4c = root / "custom_a4c"
            specs = ev.build_method_specs(custom_dzz, custom_a4c)
            self.assertEqual(specs["A1"][1], custom_dzz / "A1_sampler_matched_supcon_aopl")
            self.assertEqual(specs["A5"][1], custom_dzz / "A5_mv_aug_positive_weighted")
            self.assertEqual(specs["A4C"][1], custom_a4c)

    def test_t01_public_mode_runs_on_frozen_csvs(self):
        from tools import run_round3_t01_stats as t01

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "t01_out"
            t01.main(["--mode", "public", "--out-dir", str(out_dir)])
            for fn in (
                "t01_18cluster_paired_bootstrap.csv",
                "t01_18cluster_paired_bootstrap.json",
                "t01_variance_decomposition.csv",
                "t01_per_view_summary.csv",
                "t01_per_split_summary.csv",
                "t01_manifest.json",
            ):
                self.assertTrue((out_dir / fn).is_file(), msg="Missing {}".format(fn))

    @unittest.skipIf(verify is None, "Internal transfer-size staging script omitted from public release")
    def test_transfer_exact_size_and_partial_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            payload = root / "file.bin"
            payload.write_bytes(b"123")
            manifest = root / "files.csv"
            manifest.write_text("path,bytes\nfile.bin,3\n", encoding="utf-8")
            verify(root, manifest)
            payload.with_name("file.bin.part").touch()
            with self.assertRaises(SystemExit):
                verify(root, manifest)
            payload.with_name("file.bin.part").unlink()
            payload.write_bytes(b"12")
            with self.assertRaises(SystemExit):
                verify(root, manifest)


if __name__ == "__main__":
    unittest.main()

