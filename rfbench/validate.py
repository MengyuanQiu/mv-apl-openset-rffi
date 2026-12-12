from __future__ import annotations

import collections
import hashlib
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from .common import is_known_role, write_json


def _decode(values: np.ndarray) -> list[str]:
    return [value.decode("utf-8") if isinstance(value, bytes) else str(value) for value in values]


def validate_h5(path: Path, *, report_path: Path | None = None) -> dict[str, Any]:
    failures: list[str] = []
    with h5py.File(path, "r") as handle:
        required = {"X", "y", "device_index", "sample_index", "meta", "indices", "vocabulary"}
        missing = required - set(handle.keys())
        if missing:
            failures.append(f"missing root objects: {sorted(missing)}")
        if failures:
            result = {"path": str(path), "status": "FAIL", "failures": failures}
            if report_path:
                write_json(report_path, result)
            return result

        x = handle["X"]
        y = np.asarray(handle["y"])
        n = int(x.shape[0])
        if x.ndim != 3 or x.shape[1] != 2:
            failures.append(f"X must have shape [N,2,L], got {x.shape}")
        for name in ("y", "device_index", "sample_index"):
            if handle[name].shape != (n,):
                failures.append(f"{name} shape mismatch: {handle[name].shape}")
        if not bool(handle.attrs.get("complete", False)):
            failures.append("complete attribute is not true")
        if int(handle.attrs.get("sample_count", -1)) != n:
            failures.append("sample_count attribute mismatch")

        meta = handle["meta"]
        expected_meta = {
            "sample_id", "group_id", "device_id", "device_role", "domain_id",
            "partition", "source_path", "source_locator", "sample_sha256",
        }
        if expected_meta - set(meta.keys()):
            failures.append(f"missing metadata arrays: {sorted(expected_meta - set(meta.keys()))}")
        for name in expected_meta & set(meta.keys()):
            if meta[name].shape != (n,):
                failures.append(f"meta/{name} shape mismatch")

        sample_ids = _decode(np.asarray(meta["sample_id"]))
        groups = _decode(np.asarray(meta["group_id"]))
        partitions = _decode(np.asarray(meta["partition"]))
        roles = _decode(np.asarray(meta["device_role"]))
        hashes = _decode(np.asarray(meta["sample_sha256"]))
        if not all(len(values) == n for values in (sample_ids, groups, partitions, roles, hashes)):
            failures.append("decoded metadata lengths do not match X")
        if len(sample_ids) != len(set(sample_ids)):
            failures.append("duplicate sample_id values")
        bad_hashes = sum(
            hashlib.sha256(sample_id.encode("utf-8")).hexdigest() != digest
            for sample_id, digest in zip(sample_ids, hashes)
        )
        if bad_hashes:
            failures.append(f"sample hash mismatches: {bad_hashes}")

        group_partitions: dict[str, set[str]] = collections.defaultdict(set)
        for group, partition in zip(groups, partitions):
            group_partitions[group].add(partition)
        crossing = sum(len(values) > 1 for values in group_partitions.values())
        if crossing:
            failures.append(f"groups crossing partitions: {crossing}")

        bad_known = sum(is_known_role(role) and label < 0 for role, label in zip(roles, y))
        bad_unknown = sum((not is_known_role(role)) and label >= 0 for role, label in zip(roles, y))
        if bad_known:
            failures.append(f"known samples with negative y: {bad_known}")
        if bad_unknown:
            failures.append(f"unknown samples with non-negative y: {bad_unknown}")

        partition_indices: list[np.ndarray] = []
        for dataset in handle["indices/partition"].values():
            partition_indices.append(np.asarray(dataset, dtype=np.int64))
        if partition_indices:
            combined = np.concatenate(partition_indices)
            if len(combined) != n or not np.array_equal(np.sort(combined), np.arange(n)):
                failures.append("partition indices are not a disjoint cover of all samples")

        check_count = min(128, n)
        check_indices = np.unique(np.linspace(0, n - 1, check_count, dtype=np.int64))
        checked = np.asarray(x[check_indices], dtype=np.float32)
        if not np.isfinite(checked).all():
            failures.append("non-finite values in sampled X rows")
        means = checked.mean(axis=2)
        stds = checked.std(axis=2)
        max_abs_mean = float(np.max(np.abs(means)))
        min_std = float(np.min(stds))
        max_std = float(np.max(stds))
        if max_abs_mean > 5.0e-4:
            failures.append(f"instance-zscore mean check failed: {max_abs_mean:.6g}")
        if min_std < 0.90 or max_std > 1.10:
            failures.append(f"instance-zscore std check failed: range={min_std:.6g}..{max_std:.6g}")

        result = {
            "path": str(path),
            "status": "PASS" if not failures else "FAIL",
            "failures": failures,
            "schema_version": str(handle.attrs.get("schema_version", "")),
            "dataset_name": str(handle.attrs.get("dataset_name", "")),
            "samples": n,
            "shape": list(x.shape),
            "dtype": str(x.dtype),
            "unique_groups": len(group_partitions),
            "partition_counts": dict(collections.Counter(partitions)),
            "known_samples": int(np.sum(y >= 0)),
            "unknown_samples": int(np.sum(y < 0)),
            "normalization_check": {
                "sampled_rows": int(len(check_indices)),
                "max_abs_channel_mean": max_abs_mean,
                "channel_std_min": min_std,
                "channel_std_max": max_std,
            },
        }
    if report_path is not None:
        write_json(report_path, result)
    return result
