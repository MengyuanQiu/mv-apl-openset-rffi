from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _require_relative(value: str, field: str) -> Path:
    path = Path(value)
    if path.is_absolute() or path.drive:
        raise ValueError(f"{field} must be project-relative, got {value!r}")
    return path


def load_config(path: Path) -> dict[str, Any]:
    config_path = path if path.is_absolute() else PROJECT_ROOT / path
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("Experiment config root must be a mapping")
    for dataset_name, dataset_cfg in config.get("datasets", {}).items():
        _require_relative(str(dataset_cfg["h5"]), f"datasets.{dataset_name}.h5")
    _require_relative(str(config["paths"]["output_dir"]), "paths.output_dir")
    config["_config_path"] = config_path.relative_to(PROJECT_ROOT).as_posix()
    return config


def resolved_dataset_config(config: dict[str, Any], dataset: str) -> dict[str, Any]:
    if dataset not in config.get("datasets", {}):
        raise ValueError(f"Unknown dataset={dataset}; available={sorted(config.get('datasets', {}))}")
    result = copy.deepcopy(config["datasets"][dataset])
    result["key"] = dataset
    result["h5_path"] = PROJECT_ROOT / _require_relative(str(result["h5"]), f"datasets.{dataset}.h5")
    return result


def output_root(config: dict[str, Any]) -> Path:
    return PROJECT_ROOT / _require_relative(str(config["paths"]["output_dir"]), "paths.output_dir")

