from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import yaml


REQUIRED_MANIFEST_FIELDS = {
    "dataset", "sample_id", "group_id", "device_id", "device_role",
    "domain_id", "partition", "source_path", "source_locator", "length",
    "sample_sha256", "split_version",
}


def sha256_file(path: Path, block_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(block_size):
            digest.update(block)
    return digest.hexdigest()


def natural_key(value: str) -> tuple[object, ...]:
    return tuple(int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", value))


def ensure_portable_relative(value: str, *, field: str) -> Path:
    if not value:
        raise ValueError(f"{field} must not be empty")
    if re.match(r"^[A-Za-z]:[\\/]", value) or value.startswith(("/", "\\\\")):
        raise ValueError(f"{field} must be relative and portable, got: {value}")
    return Path(value.replace("\\", "/"))


def resolve_from_project(project_root: Path, value: str, *, field: str) -> Path:
    return (project_root / ensure_portable_relative(value, field=field)).resolve()


def load_config(config_path: str | Path) -> tuple[dict[str, Any], Path, Path]:
    path = Path(config_path)
    if not path.is_absolute():
        path = (Path.cwd() / path).resolve()
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"Configuration must be a mapping: {path}")
    project_root = path.parent.parent.resolve()
    for section in ("manifests", "outputs"):
        for key, value in config.get(section, {}).items():
            if isinstance(value, str):
                ensure_portable_relative(value, field=f"{section}.{key}")
    return config, path, project_root


def read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = REQUIRED_MANIFEST_FIELDS - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Manifest {path} is missing fields: {sorted(missing)}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"Manifest is empty: {path}")
    sample_ids = [row["sample_id"] for row in rows]
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError(f"Manifest contains duplicate sample_id values: {path}")
    for row in rows:
        ensure_portable_relative(row["source_path"], field="manifest.source_path")
        expected = hashlib.sha256(row["sample_id"].encode("utf-8")).hexdigest()
        if row["sample_sha256"] != expected:
            raise ValueError(f"sample_sha256 mismatch for {row['sample_id']}")
    return rows


def select_smoke_groups(
    rows: list[dict[str, str]], groups_per_cell: int | None
) -> list[dict[str, str]]:
    if groups_per_cell is None:
        return rows
    if groups_per_cell <= 0:
        raise ValueError("groups_per_cell must be positive")
    selected: dict[tuple[str, str], list[str]] = defaultdict(list)
    selected_sets: dict[tuple[str, str], set[str]] = defaultdict(set)
    for row in rows:
        cell = (row["partition"], row["domain_id"])
        group = row["group_id"]
        if group not in selected_sets[cell] and len(selected[cell]) < groups_per_cell:
            selected[cell].append(group)
            selected_sets[cell].add(group)
    allowed = {(cell, group) for cell, groups in selected.items() for group in groups}
    return [row for row in rows if ((row["partition"], row["domain_id"]), row["group_id"]) in allowed]


def instance_zscore_iq(x: np.ndarray, epsilon: float = 1.0e-6) -> np.ndarray:
    array = np.asarray(x, dtype=np.float32)
    if array.ndim != 2 or array.shape[0] != 2:
        raise ValueError(f"Expected I/Q shape [2,L], got {array.shape}")
    mean = array.mean(axis=1, keepdims=True, dtype=np.float64)
    std = array.std(axis=1, keepdims=True, dtype=np.float64)
    normalized = ((array - mean) / np.maximum(std, float(epsilon))).astype(np.float32, copy=False)
    if not np.isfinite(normalized).all():
        raise ValueError("Non-finite value after instance z-score")
    return normalized


def is_known_role(role: str) -> bool:
    return role == "known" or role.startswith("known_")


def safe_h5_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_") or "unnamed"


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
