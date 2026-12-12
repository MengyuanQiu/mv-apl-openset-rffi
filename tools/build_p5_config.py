from __future__ import annotations

import argparse

import yaml

from rfexp.config import PROJECT_ROOT, load_config
from rfexp.utils import atomic_json, atomic_yaml


def build() -> str:
    base_path = PROJECT_ROOT / "configs/experiment_v1.yaml"
    loaded = load_config(base_path)
    config = {key: value for key, value in loaded.items() if not key.startswith("_")}
    config = yaml.safe_load(yaml.safe_dump(config, sort_keys=False))
    config["schema_version"] = "rfexp-p5-ce-aug-sensitivity-v1"
    config["paths"]["output_dir"] = (
        "artifacts/p5_sensitivity_runs/ce_aug_weight_025"
    )
    config["training"]["methods"]["mvapl"]["ce_aug_weight"] = 0.25
    config["p5_sensitivity"] = {
        "parameter": "training.methods.mvapl.ce_aug_weight",
        "value": 0.25,
        "existing_endpoints": [0.0, 0.5],
        "base_config": "configs/experiment_v1.yaml",
        "only_changed_training_hyperparameter": True,
        "query_metrics_select_checkpoint": False,
    }
    relative = "configs/generated/p5_mvapl_ce_aug_weight_025_v1.yaml"
    atomic_yaml(PROJECT_ROOT / relative, config)
    atomic_json(
        PROJECT_ROOT / "artifacts/results/p5_config_manifest_v1.json",
        {
            "schema_version": "rfexp-p5-config-manifest-v1",
            "status": "PASS",
            "config": relative,
            "parameter": "training.methods.mvapl.ce_aug_weight",
            "value": 0.25,
            "existing_endpoints": [0.0, 0.5],
        },
    )
    return relative


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the single frozen P5 midpoint config.")
    parser.parse_args()
    print("[p5-config] {}".format(build()))


if __name__ == "__main__":
    main()

