from __future__ import annotations

import collections
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from .common import is_known_role, natural_key, safe_h5_name


class PortableH5Writer:
    """Atomic writer for the shared X/y plus rich-metadata HDF5 schema."""

    def __init__(
        self,
        output_path: Path,
        rows: list[dict[str, str]],
        signal_length: int,
        *,
        dataset_name: str,
        schema_version: str,
        manifest_sha256: str,
        preprocessing_sha256: str,
        compression: str | None,
        compression_level: int,
        chunk_samples: int,
        write_batch_size: int,
        selection_mode: str,
        force: bool,
    ) -> None:
        self.output_path = output_path
        self.partial_path = output_path.with_suffix(output_path.suffix + ".partial")
        self.rows = rows
        self.signal_length = int(signal_length)
        self.write_batch_size = int(write_batch_size)
        self.position = 0
        self.buffer_x: list[np.ndarray] = []
        self.buffer_rows: list[dict[str, str]] = []

        output_path.parent.mkdir(parents=True, exist_ok=True)
        if output_path.exists():
            if not force:
                raise FileExistsError(f"Output exists; use --force to replace: {output_path}")
            output_path.unlink()
        if self.partial_path.exists():
            if not force:
                raise FileExistsError(f"Partial output exists; inspect it or use --force: {self.partial_path}")
            self.partial_path.unlink()

        device_ids = sorted({row["device_id"] for row in rows}, key=natural_key)
        known_ids = sorted(
            {row["device_id"] for row in rows if is_known_role(row["device_role"])}, key=natural_key
        )
        self.device_map = {device_id: index for index, device_id in enumerate(device_ids)}
        self.known_map = {device_id: index for index, device_id in enumerate(known_ids)}

        self.file = h5py.File(self.partial_path, "w")
        n = len(rows)
        chunk_n = max(1, min(int(chunk_samples), n))
        compression_kwargs: dict[str, Any] = {}
        if compression and compression.lower() != "none":
            compression_kwargs["compression"] = compression
            if compression == "gzip":
                compression_kwargs["compression_opts"] = int(compression_level)
        self.x = self.file.create_dataset(
            "X",
            shape=(n, 2, self.signal_length),
            dtype="float32",
            chunks=(chunk_n, 2, self.signal_length),
            shuffle=True,
            fletcher32=True,
            **compression_kwargs,
        )
        self.y = self.file.create_dataset("y", shape=(n,), dtype="int32")
        self.device_index = self.file.create_dataset("device_index", shape=(n,), dtype="int32")
        self.file.create_dataset("sample_index", data=np.arange(n, dtype=np.int64))

        string_dtype = h5py.string_dtype(encoding="utf-8")
        meta = self.file.create_group("meta")
        self.string_datasets = {
            name: meta.create_dataset(name, shape=(n,), dtype=string_dtype)
            for name in (
                "sample_id", "group_id", "device_id", "device_role", "domain_id",
                "partition", "source_path", "source_locator", "sample_sha256",
            )
        }
        vocab = self.file.create_group("vocabulary")
        vocab.create_dataset("device_id", data=np.asarray(device_ids, dtype=object), dtype=string_dtype)
        vocab.create_dataset("known_device_id", data=np.asarray(known_ids, dtype=object), dtype=string_dtype)
        self.file.attrs.update(
            {
                "schema_version": schema_version,
                "dataset_name": dataset_name,
                "sample_count": n,
                "channels": 2,
                "signal_length": self.signal_length,
                "normalization": "instance_zscore_per_iq_channel",
                "manifest_sha256": manifest_sha256,
                "preprocessing_sha256": preprocessing_sha256,
                "split_version": rows[0]["split_version"],
                "selection_mode": selection_mode,
                "complete": False,
            }
        )

    def append(self, row: dict[str, str], x: np.ndarray) -> None:
        array = np.asarray(x, dtype=np.float32)
        if array.shape != (2, self.signal_length):
            raise ValueError(
                f"Signal shape mismatch for {row['sample_id']}: {array.shape}; "
                f"expected {(2, self.signal_length)}"
            )
        if not np.isfinite(array).all():
            raise ValueError(f"Non-finite signal: {row['sample_id']}")
        self.buffer_x.append(array)
        self.buffer_rows.append(row)
        if len(self.buffer_x) >= self.write_batch_size:
            self.flush()

    def flush(self) -> None:
        if not self.buffer_x:
            return
        start = self.position
        end = start + len(self.buffer_x)
        self.x[start:end] = np.stack(self.buffer_x, axis=0)
        self.y[start:end] = np.asarray(
            [self.known_map.get(row["device_id"], -1) for row in self.buffer_rows], dtype=np.int32
        )
        self.device_index[start:end] = np.asarray(
            [self.device_map[row["device_id"]] for row in self.buffer_rows], dtype=np.int32
        )
        for name, dataset in self.string_datasets.items():
            dataset[start:end] = np.asarray([row[name] for row in self.buffer_rows], dtype=object)
        self.position = end
        self.buffer_x.clear()
        self.buffer_rows.clear()

    def finalize(self) -> None:
        self.flush()
        if self.position != len(self.rows):
            raise ValueError(f"Wrote {self.position} samples but expected {len(self.rows)}")
        index_root = self.file.create_group("indices")
        for field in ("partition", "domain_id"):
            group = index_root.create_group("domain" if field == "domain_id" else field)
            buckets: dict[str, list[int]] = collections.defaultdict(list)
            for index, row in enumerate(self.rows):
                buckets[row[field]].append(index)
            for value, indices in sorted(buckets.items()):
                dataset = group.create_dataset(safe_h5_name(value), data=np.asarray(indices, dtype=np.int64))
                dataset.attrs["value"] = value
        self.file.attrs["complete"] = True
        self.file.flush()
        self.file.close()
        self.partial_path.replace(self.output_path)

    def abort(self) -> None:
        try:
            self.file.close()
        except Exception:
            pass

    def __enter__(self) -> "PortableH5Writer":
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        if exc_type is None:
            self.finalize()
        else:
            self.abort()
