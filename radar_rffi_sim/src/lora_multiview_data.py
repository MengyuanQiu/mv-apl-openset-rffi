from __future__ import annotations

import argparse
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .baseline_common import load_yaml, resolve_path, write_json


DEFAULT_VIEWS = {
    "residential": "Dataset/Test/dataset_residential.h5",
    "A": "Dataset/Test/channel_problem/A.h5",
    "B": "Dataset/Test/channel_problem/B.h5",
    "C": "Dataset/Test/channel_problem/C.h5",
    "D": "Dataset/Test/channel_problem/D.h5",
    "E": "Dataset/Test/channel_problem/E.h5",
    "F": "Dataset/Test/channel_problem/F.h5",
}

DEFAULT_DEVICE_SPLITS = {
    "s0": {"known": [31, 32, 33, 34, 35, 36], "unknown": [37, 38, 39, 40]},
    "s1": {"known": [31, 33, 35, 37, 39, 40], "unknown": [32, 34, 36, 38]},
    "s2": {"known": [32, 34, 36, 37, 38, 40], "unknown": [31, 33, 35, 39]},
}


@dataclass(frozen=True)
class PacketPlan:
    train_count: int = 120
    val_offset: int = 120
    val_count: int = 40
    proto_offset: int = 160
    proto_count: int = 40
    heldout_query_count: int = 200
    unseen_enroll_count: int = 50


def packet_plan_from_cfg(cfg: dict[str, Any]) -> PacketPlan:
    p = cfg.get("packet_plan", {})
    return PacketPlan(
        train_count=int(p.get("train_count", 120)),
        val_offset=int(p.get("val_offset", 120)),
        val_count=int(p.get("val_count", 40)),
        proto_offset=int(p.get("proto_offset", 160)),
        proto_count=int(p.get("proto_count", 40)),
        heldout_query_count=int(p.get("heldout_query_count", 200)),
        unseen_enroll_count=int(p.get("unseen_enroll_count", 50)),
    )


class LoRaMultiViewStore:
    def __init__(self, source_root: Path, views: dict[str, str], normalize: str = "instance_zscore") -> None:
        self.source_root = Path(source_root)
        self.views = dict(views)
        self.normalize = str(normalize)
        self.meta: dict[str, dict[str, Any]] = {}
        self._files: dict[str, h5py.File] = {}
        for view, rel_path in self.views.items():
            path = self.source_root / rel_path
            if not path.exists():
                raise FileNotFoundError(f"Missing LoRa view {view}: {path}")
            with h5py.File(path, "r") as h5:
                labels = np.asarray(h5["label"]).reshape(-1).astype(np.int64)
                data_shape = tuple(int(x) for x in h5["data"].shape)
            if len(data_shape) != 2:
                raise ValueError(f"Expected 2D data in {path}, got {data_shape}")
            transpose = data_shape[0] != len(labels) and data_shape[1] == len(labels)
            total_len = data_shape[0] if transpose else data_shape[1]
            if total_len % 2 != 0:
                raise ValueError(f"Expected concatenated I/Q length in {path}, got {total_len}")
            by_device = {int(d): np.flatnonzero(labels == int(d)).astype(np.int64) for d in np.unique(labels)}
            self.meta[view] = {
                "path": path,
                "labels": labels,
                "shape": data_shape,
                "transpose": bool(transpose),
                "length": int(total_len // 2),
                "by_device": by_device,
            }

    def close(self) -> None:
        for h5 in self._files.values():
            h5.close()
        self._files = {}

    def _file(self, view: str) -> h5py.File:
        if view not in self._files:
            self._files[view] = h5py.File(self.meta[view]["path"], "r")
        return self._files[view]

    def packet_count(self, view: str, device: int) -> int:
        return int(len(self.meta[view]["by_device"].get(int(device), [])))

    def packet_positions(self, view: str, device: int, offset: int, count: int) -> np.ndarray:
        n = self.packet_count(view, device)
        start = min(max(int(offset), 0), n)
        end = min(start + max(int(count), 0), n)
        return np.arange(start, end, dtype=np.int64)

    def read(self, view: str, device: int, packet_pos: int) -> torch.Tensor:
        indices = self.meta[view]["by_device"].get(int(device))
        if indices is None or len(indices) == 0:
            raise KeyError(f"Device {device} not present in view {view}")
        pos = int(packet_pos) % len(indices)
        h5_index = int(indices[pos])
        h5 = self._file(view)
        raw = h5["data"][:, h5_index] if self.meta[view]["transpose"] else h5["data"][h5_index]
        length = int(self.meta[view]["length"])
        x = np.stack([raw[:length], raw[length:]], axis=0).astype(np.float32)
        if self.normalize == "instance_zscore":
            x = (x - x.mean(axis=1, keepdims=True)) / (x.std(axis=1, keepdims=True) + 1e-6)
        elif self.normalize == "power":
            x = x / np.sqrt(np.mean(x * x) + 1e-8)
        elif self.normalize not in {"none", "identity"}:
            raise ValueError(f"Unknown normalize={self.normalize}")
        return torch.from_numpy(x.astype(np.float32))

    def audit(self, devices: list[int], sample_per_device: int = 4) -> dict[str, Any]:
        out: dict[str, Any] = {"source_root": str(self.source_root), "views": {}}
        for view in self.views:
            meta = self.meta[view]
            rows = []
            sample_means, sample_stds, hashes = [], [], []
            for device in devices:
                count = self.packet_count(view, device)
                rows.append({"device": int(device), "packets": int(count)})
                for pos in range(min(sample_per_device, count)):
                    x = self.read(view, device, pos).numpy()
                    sample_means.append(float(x.mean()))
                    sample_stds.append(float(x.std()))
                    hashes.append(hashlib.sha1(np.ascontiguousarray(x[:, : min(x.shape[1], 256)]).tobytes()).hexdigest())
            labels = meta["labels"]
            out["views"][view] = {
                "path": str(meta["path"]),
                "data_shape": list(meta["shape"]),
                "iq_length": int(meta["length"]),
                "label_min": int(labels.min()),
                "label_max": int(labels.max()),
                "labels_unique": [int(x) for x in sorted(np.unique(labels).tolist())],
                "per_device_packets": rows,
                "sample_mean_min": float(np.min(sample_means)) if sample_means else None,
                "sample_mean_max": float(np.max(sample_means)) if sample_means else None,
                "sample_std_min": float(np.min(sample_stds)) if sample_stds else None,
                "sample_std_max": float(np.max(sample_stds)) if sample_stds else None,
                "duplicate_sample_hashes": int(len(hashes) - len(set(hashes))),
                "nan_inf_checked_samples": int(len(hashes)),
            }
        return out


class PairTrainingDataset(Dataset):
    def __init__(
        self,
        store: LoRaMultiViewStore,
        known_devices: list[int],
        label_map: dict[int, int],
        train_views: list[str],
        method: str,
        packet_plan: PacketPlan,
        samples_per_epoch: int,
        seed: int,
    ) -> None:
        self.store = store
        self.known_devices = [int(x) for x in known_devices]
        self.label_map = dict(label_map)
        self.train_views = list(train_views)
        self.target_views = [v for v in self.train_views if v != "residential"]
        self.method = str(method)
        self.packet_plan = packet_plan
        self.samples_per_epoch = int(samples_per_epoch)
        self.seed = int(seed)
        if "residential" not in self.train_views:
            raise ValueError("Training views must include residential reference view")
        if self.method in {"residential_target", "target_target"} and not self.target_views:
            raise ValueError(f"Method {self.method} needs at least one target training view")

    def __len__(self) -> int:
        return self.samples_per_epoch

    def _rng(self, idx: int) -> np.random.Generator:
        return np.random.default_rng(self.seed + idx * 104729)

    def _sample_packet(self, rng: np.random.Generator, view: str, device: int) -> int:
        positions = self.store.packet_positions(view, device, 0, self.packet_plan.train_count)
        if len(positions) == 0:
            raise ValueError(f"No training packets for device={device} view={view}")
        return int(rng.choice(positions))

    def _sample_pair_views(self, rng: np.random.Generator) -> tuple[str, str]:
        if self.method == "residential_target":
            return "residential", str(rng.choice(self.target_views))
        if self.method == "target_target":
            if len(self.target_views) == 1:
                return self.target_views[0], self.target_views[0]
            return tuple(rng.choice(self.target_views, size=2, replace=False).tolist())  # type: ignore[return-value]
        if self.method in {"random_view", "supcon_device", "aopl_full", "triplet_device", "arcface", "cosface", "center_radius"}:
            if len(self.train_views) == 1:
                return self.train_views[0], self.train_views[0]
            return tuple(rng.choice(self.train_views, size=2, replace=False).tolist())  # type: ignore[return-value]
        if self.method == "ce":
            view = str(rng.choice(self.train_views))
            return view, view
        raise ValueError(f"Unknown method={self.method}")

    def __getitem__(self, idx: int):
        rng = self._rng(int(idx))
        device = self.known_devices[int(idx) % len(self.known_devices)]
        view_a, view_b = self._sample_pair_views(rng)
        pos_a = self._sample_packet(rng, view_a, device)
        pos_b = self._sample_packet(rng, view_b, device)
        if view_a == view_b and pos_b == pos_a:
            count = max(1, self.store.packet_count(view_b, device))
            pos_b = (pos_b + 1) % count
        x_a = self.store.read(view_a, device, pos_a)
        x_b = self.store.read(view_b, device, pos_b)
        y = int(self.label_map[int(device)])
        return x_a, x_b, torch.tensor(y, dtype=torch.long), view_a, view_b


class EvalPacketDataset(Dataset):
    def __init__(self, store: LoRaMultiViewStore, rows: list[dict[str, int]], label_map: dict[int, int] | None = None) -> None:
        self.store = store
        self.rows = list(rows)
        self.label_map = dict(label_map or {})

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        row = self.rows[int(idx)]
        device = int(row["device"])
        x = self.store.read(str(row["view"]), device, int(row["packet_pos"]))
        y = int(self.label_map.get(device, device))
        meta = torch.tensor([device, int(row["packet_pos"])], dtype=torch.long)
        return x, torch.tensor(y, dtype=torch.long), meta


def make_eval_rows(store: LoRaMultiViewStore, view: str, devices: list[int], offset: int, count: int) -> list[dict[str, int]]:
    rows: list[dict[str, int]] = []
    for device in devices:
        for pos in store.packet_positions(view, int(device), offset, count):
            rows.append({"view": view, "device": int(device), "packet_pos": int(pos)})
    return rows


def get_views(cfg: dict[str, Any]) -> dict[str, str]:
    return {str(k): str(v) for k, v in cfg.get("views", DEFAULT_VIEWS).items()}


def get_device_splits(cfg: dict[str, Any]) -> dict[str, dict[str, list[int]]]:
    return {
        str(k): {"known": [int(x) for x in v["known"]], "unknown": [int(x) for x in v["unknown"]]}
        for k, v in cfg.get("device_splits", DEFAULT_DEVICE_SPLITS).items()
    }


def make_label_map(known_devices: list[int]) -> dict[int, int]:
    return {int(device): idx for idx, device in enumerate(sorted(int(x) for x in known_devices))}


def train_views_for_heldout(all_views: list[str], heldout_view: str) -> list[str]:
    views = [v for v in all_views if v != heldout_view]
    if "residential" not in views:
        views.insert(0, "residential")
    return views


def run_audit(config_path: Path, output_dir: Path) -> None:
    cfg = load_yaml(config_path)
    root = resolve_path(cfg["paths"]["source_root"], config_path.parent)
    views = get_views(cfg["data"])
    devices = sorted({d for split in get_device_splits(cfg["data"]).values() for key in ("known", "unknown") for d in split[key]})
    store = LoRaMultiViewStore(root, views, normalize=str(cfg["data"].get("normalize", "instance_zscore")))
    audit = store.audit(devices)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "lora_multiview_data_audit.json", audit)
    rows = []
    for view, info in audit["views"].items():
        for row in info["per_device_packets"]:
            rows.append({"view": view, **row})
    pd.DataFrame(rows).to_csv(output_dir / "lora_multiview_packet_counts.csv", index=False)
    heldout_views = [str(v) for v in cfg["data"].get("heldout_views", [])]
    train_views = {str(v) for v in cfg["data"].get("train_views", [])}
    stress_rows = []
    for view in heldout_views:
        if view not in views or view in {"A", "B", "C", "D", "E", "F"} and not train_views:
            continue
        available = {
            int(device)
            for device in devices
            if store.packet_count(view, int(device)) > 0
        }
        for split_id, split in get_device_splits(cfg["data"]).items():
            known = [int(x) for x in split["known"]]
            unknown = [int(x) for x in split["unknown"]]
            known_available = [d for d in known if d in available]
            unknown_available = [d for d in unknown if d in available]
            counts = {str(d): store.packet_count(view, d) for d in sorted(available)}
            used_metrics = ["registered_TAR", "unauthorized_FAR", "EER", "AUROC"]
            if len(unknown_available) >= 2:
                used_metrics.append("new_enrollment_acc")
            stress_rows.append(
                {
                    "stress_file": view,
                    "split_id": split_id,
                    "available_devices_31_40": " ".join(str(d) for d in sorted(available)),
                    "known_devices_available": " ".join(str(d) for d in known_available),
                    "unknown_devices_available": " ".join(str(d) for d in unknown_available),
                    "n_available": len(available),
                    "n_known_available": len(known_available),
                    "n_unknown_available": len(unknown_available),
                    "samples_per_device": ";".join(f"{d}:{counts[str(d)]}" for d in sorted(available)),
                    "used_metrics": " ".join(used_metrics),
                }
            )
    if stress_rows:
        pd.DataFrame(stress_rows).to_csv(output_dir / "stress_data_audit.csv", index=False)
    store.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit public LoRa device-level multi-view data.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    run_audit(Path(args.config).resolve(), Path(args.output_dir).resolve())


if __name__ == "__main__":
    main()
