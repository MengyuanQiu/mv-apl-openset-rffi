from __future__ import annotations

import collections
import gc
import gzip
import pickle
import re
import struct
from pathlib import Path
from typing import Any, Callable

import h5py
import numpy as np

from .bsonlite import parse_document
from .common import (
    instance_zscore_iq,
    load_config,
    read_manifest,
    resolve_from_project,
    select_smoke_groups,
    sha256_file,
    write_json,
)
from .h5io import PortableH5Writer


DATASET_KEYS = ("drone", "robyns", "wisig")


def _writer_options(config: dict[str, Any]) -> dict[str, Any]:
    storage = config.get("storage", {})
    return {
        "schema_version": str(config.get("schema_version", "rfbench-h5-v1")),
        "compression": storage.get("compression", "lzf"),
        "compression_level": int(storage.get("compression_level", 4)),
        "chunk_samples": int(storage.get("chunk_samples", 32)),
        "write_batch_size": int(storage.get("write_batch_size", 64)),
    }


def _make_writer(
    config: dict[str, Any],
    project_root: Path,
    config_path: Path,
    dataset_key: str,
    rows: list[dict[str, str]],
    output_path: Path,
    signal_length: int,
    manifest_path: Path,
    selection_mode: str,
    force: bool,
) -> PortableH5Writer:
    preprocessing_path = resolve_from_project(
        project_root, str(config["preprocessing"]), field="preprocessing"
    )
    options = _writer_options(config)
    return PortableH5Writer(
        output_path,
        rows,
        signal_length,
        dataset_name=str(config["datasets"][dataset_key]["name"]),
        manifest_sha256=sha256_file(manifest_path),
        preprocessing_sha256=sha256_file(preprocessing_path),
        selection_mode=selection_mode,
        force=force,
        **options,
    )


def _progress(dataset: str, current: int, total: int, every: int = 1000) -> None:
    if current == total or current % every == 0:
        print(f"[{dataset}] {current}/{total}", flush=True)


def _prepare_drone(
    writer: PortableH5Writer,
    rows: list[dict[str, str]],
    project_root: Path,
    epsilon: float,
) -> None:
    current_path: Path | None = None
    current_h5: h5py.File | None = None
    try:
        for index, row in enumerate(rows, start=1):
            path = resolve_from_project(project_root, row["source_path"], field="manifest.source_path")
            if path != current_path:
                if current_h5 is not None:
                    current_h5.close()
                if not path.is_file():
                    raise FileNotFoundError(f"Drone source file not found: {row['source_path']}")
                current_h5 = h5py.File(path, "r")
                current_path = path
                if set(current_h5.keys()) != {"I", "Q"}:
                    raise ValueError(f"Unexpected Drone HDF5 keys in {row['source_path']}")
            assert current_h5 is not None
            start = int(row["start"])
            length = int(row["length"])
            stop = start + length
            i = np.asarray(current_h5["I"][0, start:stop], dtype=np.float32)
            q = np.asarray(current_h5["Q"][0, start:stop], dtype=np.float32)
            if i.size != length or q.size != length:
                raise ValueError(f"Short Drone window: {row['sample_id']}")
            writer.append(row, instance_zscore_iq(np.stack([i, q]), epsilon))
            _progress("drone", index, len(rows))
    finally:
        if current_h5 is not None:
            current_h5.close()


_BSON_INDEX = re.compile(r"bson_document_index=(\d+)\|oid=([0-9a-f]+)")


def _prepare_robyns(
    writer: PortableH5Writer,
    rows: list[dict[str, str]],
    project_root: Path,
    epsilon: float,
) -> None:
    by_path: dict[str, list[dict[str, str]]] = collections.OrderedDict()
    for row in rows:
        by_path.setdefault(row["source_path"], []).append(row)
    written = 0
    for portable_path, path_rows in by_path.items():
        path = resolve_from_project(project_root, portable_path, field="manifest.source_path")
        if not path.is_file():
            raise FileNotFoundError(f"Robyns BSON source not found: {portable_path}")
        wanted: dict[int, tuple[dict[str, str], str]] = {}
        for row in path_rows:
            match = _BSON_INDEX.fullmatch(row["source_locator"])
            if not match:
                raise ValueError(f"Invalid Robyns locator: {row['source_locator']}")
            wanted[int(match.group(1))] = (row, match.group(2))
        remaining = len(wanted)
        document_index = 0
        with gzip.open(path, "rb") as stream:
            while remaining:
                length_bytes = stream.read(4)
                if not length_bytes:
                    raise EOFError(f"Selected Robyns documents were not found in {portable_path}")
                length = struct.unpack("<i", length_bytes)[0]
                rest = stream.read(length - 4)
                if len(rest) != length - 4:
                    raise EOFError(f"Truncated BSON document in {portable_path}")
                if document_index in wanted:
                    row, expected_oid = wanted[document_index]
                    record = parse_document(length_bytes + rest)
                    if record.get("_id") != expected_oid:
                        raise ValueError(f"Robyns ObjectId mismatch at document {document_index}")
                    if record.get("field") != "preamble":
                        raise ValueError(f"Non-preamble Robyns sample selected: {row['sample_id']}")
                    chirp = record.get("chirp")
                    if not isinstance(chirp, bytes):
                        raise ValueError(f"Missing chirp bytes: {row['sample_id']}")
                    complex_iq = np.frombuffer(chirp, dtype="<c8")
                    if complex_iq.size != int(row["length"]):
                        raise ValueError(
                            f"Robyns symbol length mismatch for {row['sample_id']}: {complex_iq.size}"
                        )
                    x = np.stack([complex_iq.real, complex_iq.imag]).astype(np.float32, copy=False)
                    writer.append(row, instance_zscore_iq(x, epsilon))
                    written += 1
                    remaining -= 1
                    _progress("robyns", written, len(rows))
                document_index += 1


_WISIG_LOCATOR = re.compile(r"tx=(\d+)\|rx=(\d+)\|date=(\d+)\|eq=(\d+)\|packet=(\d+)")


def _prepare_wisig(
    writer: PortableH5Writer,
    rows: list[dict[str, str]],
    project_root: Path,
    epsilon: float,
) -> None:
    source_paths = {row["source_path"] for row in rows}
    if len(source_paths) != 1:
        raise ValueError(f"WiSig manifest must reference one pickle, got {sorted(source_paths)}")
    portable_path = next(iter(source_paths))
    path = resolve_from_project(project_root, portable_path, field="manifest.source_path")
    if not path.is_file():
        raise FileNotFoundError(f"WiSig pickle not found: {portable_path}")
    print(f"[wisig] loading {portable_path}", flush=True)
    with path.open("rb") as stream:
        source = pickle.load(stream)
    data = source["data"]
    try:
        for index, row in enumerate(rows, start=1):
            match = _WISIG_LOCATOR.fullmatch(row["source_locator"])
            if not match:
                raise ValueError(f"Invalid WiSig locator: {row['source_locator']}")
            tx_i, rx_i, date_i, eq_i, packet_i = (int(value) for value in match.groups())
            if eq_i != 0:
                raise ValueError(f"Primary WiSig manifest must use non-equalized data: {row['sample_id']}")
            packet = np.asarray(data[tx_i][rx_i][date_i][eq_i][packet_i], dtype=np.float32)
            if packet.shape != (int(row["length"]), 2):
                raise ValueError(f"WiSig packet shape mismatch for {row['sample_id']}: {packet.shape}")
            writer.append(row, instance_zscore_iq(packet.T, epsilon))
            _progress("wisig", index, len(rows))
    finally:
        del data, source
        gc.collect()


PREPARERS: dict[str, Callable[[PortableH5Writer, list[dict[str, str]], Path, float], None]] = {
    "drone": _prepare_drone,
    "robyns": _prepare_robyns,
    "wisig": _prepare_wisig,
}


def prepare_one(
    dataset_key: str,
    config_path: str | Path,
    *,
    smoke_groups_per_cell: int | None,
    force: bool,
) -> Path:
    if dataset_key not in DATASET_KEYS:
        raise ValueError(f"Unknown dataset {dataset_key}; choose from {DATASET_KEYS}")
    config, resolved_config, project_root = load_config(config_path)
    manifest_path = resolve_from_project(
        project_root, str(config["manifests"][dataset_key]), field=f"manifests.{dataset_key}"
    )
    all_rows = read_manifest(manifest_path)
    rows = select_smoke_groups(all_rows, smoke_groups_per_cell)
    if not rows:
        raise ValueError(f"Smoke selection is empty for {dataset_key}")
    dataset_cfg = config["datasets"][dataset_key]
    output_value = str(config["outputs"][dataset_key])
    output_path = resolve_from_project(project_root, output_value, field=f"outputs.{dataset_key}")
    selection_mode = "full"
    if smoke_groups_per_cell is not None:
        selection_mode = f"smoke_groups_per_partition_domain={smoke_groups_per_cell}"
        output_path = output_path.with_name(output_path.stem + "_smoke" + output_path.suffix)
    epsilon = float(config.get("normalization", {}).get("epsilon", 1.0e-6))
    print(
        f"[{dataset_key}] manifest={manifest_path.relative_to(project_root)} "
        f"selected={len(rows)}/{len(all_rows)} output={output_path.relative_to(project_root)}",
        flush=True,
    )
    with _make_writer(
        config,
        project_root,
        resolved_config,
        dataset_key,
        rows,
        output_path,
        int(dataset_cfg["signal_length"]),
        manifest_path,
        selection_mode,
        force,
    ) as writer:
        PREPARERS[dataset_key](writer, rows, project_root, epsilon)
    summary = {
        "dataset": dataset_key,
        "selection_mode": selection_mode,
        "manifest": str(manifest_path.relative_to(project_root)).replace("\\", "/"),
        "manifest_sha256": sha256_file(manifest_path),
        "output": str(output_path.relative_to(project_root)).replace("\\", "/"),
        "output_sha256": sha256_file(output_path),
        "samples": len(rows),
        "signal_length": int(dataset_cfg["signal_length"]),
        "partition_counts": dict(collections.Counter(row["partition"] for row in rows)),
        "domain_counts": dict(collections.Counter(row["domain_id"] for row in rows)),
    }
    write_json(output_path.with_suffix(".summary.json"), summary)
    return output_path
