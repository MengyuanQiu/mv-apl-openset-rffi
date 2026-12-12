from __future__ import annotations

import collections
import unittest
from pathlib import Path

import yaml

from rfbench.common import ensure_portable_relative, is_known_role, read_manifest


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class FrozenManifestTests(unittest.TestCase):
    def test_manifest_contracts(self) -> None:
        expected = {
            "drone_manifest_v1.csv": (113_312, 8192),
            "robyns_manifest_v1.csv": (95_328, 1024),
            "wisig_manifest_v1.csv": (22_750, 256),
        }
        for name, (expected_rows, expected_length) in expected.items():
            with self.subTest(manifest=name):
                rows = read_manifest(PROJECT_ROOT / name)
                self.assertEqual(len(rows), expected_rows)
                self.assertEqual({int(row["length"]) for row in rows}, {expected_length})
                group_partitions: dict[str, set[str]] = collections.defaultdict(set)
                unknown_in_fit = 0
                for row in rows:
                    group_partitions[row["group_id"]].add(row["partition"])
                    if not is_known_role(row["device_role"]) and row["partition"] in {
                        "train", "val", "prototype"
                    }:
                        unknown_in_fit += 1
                self.assertEqual(sum(len(parts) > 1 for parts in group_partitions.values()), 0)
                self.assertEqual(unknown_in_fit, 0)

    def test_config_paths_are_relative(self) -> None:
        config = yaml.safe_load((PROJECT_ROOT / "configs" / "prepare_v1.yaml").read_text(encoding="utf-8"))
        ensure_portable_relative(config["preprocessing"], field="preprocessing")
        for section in ("manifests", "outputs"):
            for key, value in config[section].items():
                ensure_portable_relative(value, field=f"{section}.{key}")

        experiment = yaml.safe_load(
            (PROJECT_ROOT / "configs" / "experiment_v1.yaml").read_text(encoding="utf-8")
        )
        ensure_portable_relative(experiment["paths"]["output_dir"], field="paths.output_dir")
        for key, dataset in experiment["datasets"].items():
            ensure_portable_relative(dataset["h5"], field=f"datasets.{key}.h5")

    def test_training_environment_lock_matches_experiment(self) -> None:
        experiment = yaml.safe_load(
            (PROJECT_ROOT / "configs" / "experiment_v1.yaml").read_text(encoding="utf-8")
        )
        environment = yaml.safe_load(
            (PROJECT_ROOT / "configs" / "training_environment_lock_v1.yaml").read_text(encoding="utf-8")
        )
        self.assertEqual(environment["python"], experiment["runtime"]["python_major_minor"])
        self.assertEqual(environment["pytorch"]["torch"], experiment["runtime"]["torch_version"])
        self.assertEqual(str(environment["pytorch"]["cuda_runtime"]), experiment["runtime"]["cuda_runtime"])
        self.assertEqual(environment["pytorch"]["cudnn"], experiment["runtime"]["cudnn_version"])
        self.assertEqual(environment["runtime_policy"]["amp_fp16"], experiment["runtime"]["amp"])
        self.assertEqual(
            environment["runtime_policy"]["cudnn_deterministic"],
            experiment["runtime"]["cudnn_deterministic"],
        )
        self.assertEqual(
            environment["runtime_policy"]["cudnn_benchmark"],
            experiment["runtime"]["cudnn_benchmark"],
        )
        self.assertEqual(environment["runtime_policy"]["allow_tf32"], experiment["runtime"]["allow_tf32"])
        self.assertEqual(environment["runtime_policy"]["dataloader_workers"], experiment["training"]["num_workers"])
        self.assertEqual(environment["runtime_policy"]["pin_memory"], experiment["training"]["pin_memory"])

        for dataset_name, frozen in environment["frozen_batches"].items():
            sampler = experiment["datasets"][dataset_name]["sampler"]
            self.assertEqual(frozen["classes_per_microbatch"], sampler["classes_per_microbatch"])
            self.assertEqual(frozen["anchors_per_class"], sampler["anchors_per_class"])
            self.assertEqual(frozen["gradient_accumulation"], sampler["gradient_accumulation"])
            self.assertEqual(
                frozen["microbatch_anchors"],
                sampler["classes_per_microbatch"] * sampler["anchors_per_class"],
            )
            self.assertEqual(
                frozen["effective_anchors"],
                frozen["microbatch_anchors"] * sampler["gradient_accumulation"],
            )
            self.assertEqual(frozen["evaluation_batch"], experiment["evaluation"]["batch_size"][dataset_name])

        performance = environment["phase_b_performance_io_candidate"]
        for dataset_name in ("drone", "robyns", "wisig"):
            io_config = experiment["datasets"][dataset_name]["io"]
            frozen_io = performance[dataset_name]
            self.assertEqual(frozen_io["h5_cache_mib_per_worker"], io_config["h5_cache_mib"])
            self.assertEqual(frozen_io["training_workers"], io_config["training_workers"])
            self.assertEqual(frozen_io["evaluation_workers"], io_config["evaluation_workers"])


if __name__ == "__main__":
    unittest.main()
