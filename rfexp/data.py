from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterator, Sequence

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset, Sampler


def _decode(values: np.ndarray) -> np.ndarray:
    return np.asarray(
        [value.decode("utf-8") if isinstance(value, bytes) else str(value) for value in values],
        dtype=object,
    )


def infer_view_id(dataset: str, source_locator: str, group_id: str, domain_id: str) -> str:
    if dataset == "drone":
        match = re.search(r"_(IN_S[012]|OUT)_", source_locator)
        return match.group(1) if match else domain_id
    if dataset == "wisig":
        match = re.search(r"(?:^|\|)rx=([^|]+)", source_locator)
        return "rx=" + match.group(1) if match else domain_id
    if dataset == "robyns":
        parts = group_id.split("|")
        return parts[1] if len(parts) > 1 else domain_id
    return domain_id


class H5Metadata:
    def __init__(
        self,
        path: Path,
        dataset: str,
        h5_cache_mib: int = 1,
        h5_cache_slots: int = 521,
    ) -> None:
        self.path = Path(path)
        self.dataset = str(dataset)
        self.h5_cache_mib = max(1, int(h5_cache_mib))
        self.h5_cache_slots = max(521, int(h5_cache_slots))
        with h5py.File(self.path, "r") as handle:
            self.sample_count = int(handle["X"].shape[0])
            self.signal_length = int(handle["X"].shape[2])
            self.labels = np.asarray(handle["y"], dtype=np.int64)
            self.sample_ids = _decode(np.asarray(handle["meta/sample_id"]))
            self.group_ids = _decode(np.asarray(handle["meta/group_id"]))
            self.device_ids = _decode(np.asarray(handle["meta/device_id"]))
            self.device_roles = _decode(np.asarray(handle["meta/device_role"]))
            self.domain_ids = _decode(np.asarray(handle["meta/domain_id"]))
            self.partitions = _decode(np.asarray(handle["meta/partition"]))
            self.source_locators = _decode(np.asarray(handle["meta/source_locator"]))
            self.known_devices = _decode(np.asarray(handle["vocabulary/known_device_id"])).tolist()
        self.view_ids = np.asarray(
            [
                infer_view_id(dataset, str(locator), str(group), str(domain))
                for locator, group, domain in zip(self.source_locators, self.group_ids, self.domain_ids)
            ],
            dtype=object,
        )

    def indices(
        self,
        partitions: str | Sequence[str] | None = None,
        domains: str | Sequence[str] | None = None,
        roles: str | Sequence[str] | None = None,
    ) -> np.ndarray:
        mask = np.ones(self.sample_count, dtype=bool)
        for values, selected in (
            (self.partitions, partitions),
            (self.domain_ids, domains),
            (self.device_roles, roles),
        ):
            if selected is None:
                continue
            choices = [selected] if isinstance(selected, str) else list(selected)
            mask &= np.isin(values, choices)
        return np.flatnonzero(mask).astype(np.int64)


class _LazyH5Mixin:
    def __init__(self, h5_path: Path, h5_cache_mib: int, h5_cache_slots: int) -> None:
        self.h5_path = Path(h5_path)
        self.h5_cache_mib = max(1, int(h5_cache_mib))
        self.h5_cache_slots = max(521, int(h5_cache_slots))
        self._h5: h5py.File | None = None

    def _signals(self) -> h5py.Dataset:
        if self._h5 is None:
            self._h5 = h5py.File(
                self.h5_path,
                "r",
                rdcc_nbytes=self.h5_cache_mib * 1024 * 1024,
                rdcc_nslots=self.h5_cache_slots,
                rdcc_w0=0.75,
            )
        return self._h5["X"]

    def _read_signal_rows(self, indices: Sequence[int]) -> np.ndarray:
        requested = np.asarray(indices, dtype=np.int64)
        if requested.ndim != 1 or len(requested) == 0:
            raise ValueError("H5 batch indices must be a non-empty vector")
        unique, inverse = np.unique(requested, return_inverse=True)
        values = np.asarray(self._signals()[unique], dtype=np.float32)
        return np.asarray(values[inverse], dtype=np.float32)

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_h5"] = None
        return state

    def close(self) -> None:
        if self._h5 is not None:
            self._h5.close()
            self._h5 = None

    def __del__(self) -> None:
        self.close()


class IndexedSignalDataset(_LazyH5Mixin, Dataset):
    def __init__(self, metadata: H5Metadata, indices: np.ndarray) -> None:
        _LazyH5Mixin.__init__(
            self,
            metadata.path,
            metadata.h5_cache_mib,
            metadata.h5_cache_slots,
        )
        self.metadata = metadata
        self.indices_array = np.asarray(indices, dtype=np.int64)

    def __len__(self) -> int:
        return int(len(self.indices_array))

    def __getitem__(self, item: int) -> dict[str, Any]:
        global_index = int(self.indices_array[item])
        x = np.asarray(self._signals()[global_index], dtype=np.float32)
        return {
            "x": torch.from_numpy(x),
            "y": int(self.metadata.labels[global_index]),
            "index": global_index,
        }

    def __getitems__(self, items: Sequence[int]) -> list[dict[str, Any]]:
        positions = np.asarray(items, dtype=np.int64)
        global_indices = self.indices_array[positions]
        signals = self._read_signal_rows(global_indices.tolist())
        return [
            {
                "x": torch.from_numpy(signals[row]),
                "y": int(self.metadata.labels[global_index]),
                "index": int(global_index),
            }
            for row, global_index in enumerate(global_indices)
        ]


class PositivePairDataset(_LazyH5Mixin, Dataset):
    """Reads pair requests generated from the frozen known-only train partition."""

    def __init__(self, metadata: H5Metadata) -> None:
        _LazyH5Mixin.__init__(
            self,
            metadata.path,
            metadata.h5_cache_mib,
            metadata.h5_cache_slots,
        )
        self.metadata = metadata
        train = metadata.indices(partitions="train")
        if len(train) == 0:
            raise ValueError("No train samples")
        if np.any(metadata.labels[train] < 0):
            raise ValueError("Unknown samples entered the train partition")
        self.train_indices = train
        self.class_indices: dict[int, np.ndarray] = {}
        for label in sorted(set(int(value) for value in metadata.labels[train])):
            self.class_indices[label] = train[metadata.labels[train] == label]
        expected = list(range(len(metadata.known_devices)))
        if sorted(self.class_indices) != expected:
            raise ValueError(f"Train labels do not cover known vocabulary: {sorted(self.class_indices)} vs {expected}")

    def __len__(self) -> int:
        return int(len(self.train_indices))

    def __getitem__(self, request: tuple[int, int, int]) -> dict[str, Any]:
        anchor_index, pair_index, label = (int(value) for value in request)
        if int(self.metadata.labels[anchor_index]) != label or int(self.metadata.labels[pair_index]) != label:
            raise RuntimeError("Pair request label mismatch")
        if self.metadata.group_ids[anchor_index] == self.metadata.group_ids[pair_index]:
            raise RuntimeError("Positive pair crosses no independent group boundary")
        signals = self._signals()
        return {
            "x_a": torch.from_numpy(np.asarray(signals[anchor_index], dtype=np.float32)),
            "x_b": torch.from_numpy(np.asarray(signals[pair_index], dtype=np.float32)),
            "y": label,
            "anchor_index": anchor_index,
            "pair_index": pair_index,
            "view_a": str(self.metadata.view_ids[anchor_index]),
            "view_b": str(self.metadata.view_ids[pair_index]),
        }

    def __getitems__(
        self, requests: Sequence[tuple[int, int, int]]
    ) -> list[dict[str, Any]]:
        normalized = [
            tuple(int(value) for value in request)
            for request in requests
        ]
        if not normalized:
            return []
        flat_indices = []
        for anchor_index, pair_index, label in normalized:
            if (
                int(self.metadata.labels[anchor_index]) != label
                or int(self.metadata.labels[pair_index]) != label
            ):
                raise RuntimeError("Pair request label mismatch")
            if self.metadata.group_ids[anchor_index] == self.metadata.group_ids[pair_index]:
                raise RuntimeError("Positive pair crosses no independent group boundary")
            flat_indices.extend((anchor_index, pair_index))
        signals = self._read_signal_rows(flat_indices)
        return [
            {
                "x_a": torch.from_numpy(signals[2 * row]),
                "x_b": torch.from_numpy(signals[2 * row + 1]),
                "y": label,
                "anchor_index": anchor_index,
                "pair_index": pair_index,
                "view_a": str(self.metadata.view_ids[anchor_index]),
                "view_b": str(self.metadata.view_ids[pair_index]),
            }
            for row, (anchor_index, pair_index, label) in enumerate(normalized)
        ]

    def select_pair(self, anchor_index: int, label: int, rng: np.random.RandomState) -> int:
        candidates = self.class_indices[label]
        anchor_group = self.metadata.group_ids[anchor_index]
        anchor_view = self.metadata.view_ids[anchor_index]
        different_group = candidates[self.metadata.group_ids[candidates] != anchor_group]
        if len(different_group) == 0:
            raise RuntimeError(f"Class {label} has no cross-group positive candidate")
        cross_view = different_group[self.metadata.view_ids[different_group] != anchor_view]
        pool = cross_view if len(cross_view) else different_group
        return int(pool[int(rng.randint(0, len(pool)))])


class BalancedPairBatchSampler(Sampler):
    def __init__(
        self,
        dataset: PositivePairDataset,
        classes_per_batch: int,
        anchors_per_class: int,
        batches_per_epoch: int,
        seed: int,
        epoch: int,
    ) -> None:
        self.dataset = dataset
        self.labels = np.asarray(sorted(dataset.class_indices), dtype=np.int64)
        self.classes_per_batch = min(int(classes_per_batch), len(self.labels))
        self.anchors_per_class = int(anchors_per_class)
        self.batches_per_epoch = int(batches_per_epoch)
        self.seed = int(seed)
        self.epoch = int(epoch)
        if self.classes_per_batch <= 0 or self.anchors_per_class <= 0 or self.batches_per_epoch <= 0:
            raise ValueError("Sampler dimensions must be positive")

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.batches_per_epoch

    def __iter__(self) -> Iterator[list[tuple[int, int, int]]]:
        rng = np.random.RandomState((self.seed + 1000003 * self.epoch) % (2**32 - 1))
        class_order = rng.permutation(self.labels)
        class_count = len(class_order)
        for batch_index in range(self.batches_per_epoch):
            start = (batch_index * self.classes_per_batch) % class_count
            positions = (start + np.arange(self.classes_per_batch)) % class_count
            batch_labels = class_order[positions]
            requests: list[tuple[int, int, int]] = []
            for label_value in batch_labels:
                label = int(label_value)
                pool = self.dataset.class_indices[label]
                replace = len(pool) < self.anchors_per_class
                anchors = rng.choice(pool, size=self.anchors_per_class, replace=replace)
                for anchor_value in anchors:
                    anchor = int(anchor_value)
                    pair = self.dataset.select_pair(anchor, label, rng)
                    requests.append((anchor, pair, label))
            yield requests
