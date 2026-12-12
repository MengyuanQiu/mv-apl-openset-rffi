from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict

import yaml

from rfexp.config import PROJECT_ROOT, load_config
from rfexp.utils import atomic_json, atomic_yaml


def build_configs(matrix_path: Path) -> Dict[str, str]:
    matrix = yaml.safe_load(matrix_path.read_text(encoding="utf-8"))
    base_path = PROJECT_ROOT / matrix["source"]["experiment_config"]
    loaded = load_config(base_path)
    base = {key: value for key, value in loaded.items() if not key.startswith("_")}
    output: Dict[str, str] = {}
    generated_root = PROJECT_ROOT / "configs/generated"
    generated_root.mkdir(parents=True, exist_ok=True)

    for variant, changes in matrix["causal_ablation"]["variants"].items():
        if variant == "original":
            continue
        config = yaml.safe_load(yaml.safe_dump(base, sort_keys=False))
        config["schema_version"] = "rfexp-p4-ablation-config-v1"
        config["paths"]["output_dir"] = "artifacts/p4_ablation_runs/{}".format(variant)
        config["training"]["methods"]["mvapl"].update(
            changes.get("training.methods.mvapl", {})
        )
        config["augmentation"].update(changes.get("augmentation", {}))
        config["p4_ablation"] = {
            "variant": variant,
            "base_config": matrix["source"]["experiment_config"],
            "single_variable_changes": changes,
            "query_metrics_select_checkpoint": False,
        }
        relative = "configs/generated/p4_mvapl_{}_v1.yaml".format(variant)
        atomic_yaml(PROJECT_ROOT / relative, config)
        output[variant] = relative

    manifest_path = PROJECT_ROOT / "artifacts/results/p4_ablation_config_manifest_v1.json"
    atomic_json(
        manifest_path,
        {
            "schema_version": "rfexp-p4-ablation-config-manifest-v1",
            "status": "PASS",
            "matrix": matrix_path.relative_to(PROJECT_ROOT).as_posix(),
            "base_config": matrix["source"]["experiment_config"],
            "configs": output,
            "development_seed": matrix["causal_ablation"]["development_seed"],
            "confirmation_seeds": matrix["causal_ablation"]["confirmation_seeds"],
        },
    )
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Build frozen P4 single-variable MV-APL configs.")
    parser.add_argument("--matrix", default="configs/p4_mvapl_diagnosis_v1.yaml")
    args = parser.parse_args()
    configs = build_configs(PROJECT_ROOT / args.matrix)
    for variant, path in sorted(configs.items()):
        print("[p4-config] {}: {}".format(variant, path))


if __name__ == "__main__":
    main()

