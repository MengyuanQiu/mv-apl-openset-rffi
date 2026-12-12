from __future__ import annotations

import argparse
import csv
import json
import os
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch
from sklearn.covariance import LedoitWolf
from torch.utils.data import DataLoader

from .config import PROJECT_ROOT, load_config, output_root, resolved_dataset_config
from .data import H5Metadata, IndexedSignalDataset
from .metrics import device_macro_metrics, open_set_metrics
from .models import ARPLModel, build_model
from .utils import atomic_json


def _run_dir(config: dict[str, Any], dataset: str, method: str, seed: int, smoke: bool) -> Path:
    root = PROJECT_ROOT / "artifacts/smoke_runs" if smoke else output_root(config)
    return root / dataset / method / f"seed_{int(seed)}"


def _aggregate_groups(
    metadata: H5Metadata,
    indices: np.ndarray,
    features: np.ndarray,
    native_logits: np.ndarray | None,
) -> dict[str, np.ndarray]:
    positions: OrderedDict[str, list[int]] = OrderedDict()
    for local_index, global_index in enumerate(indices):
        positions.setdefault(str(metadata.group_ids[int(global_index)]), []).append(local_index)
    group_ids: list[str] = []
    aggregated_features: list[np.ndarray] = []
    aggregated_native: list[np.ndarray] = []
    labels: list[int] = []
    devices: list[str] = []
    roles: list[str] = []
    domains: list[str] = []
    partitions: list[str] = []
    sample_counts: list[int] = []
    for group_id, local_positions in positions.items():
        local = np.asarray(local_positions, dtype=np.int64)
        global_rows = indices[local]
        for values, name in (
            (metadata.labels, "label"),
            (metadata.device_ids, "device"),
            (metadata.device_roles, "role"),
            (metadata.domain_ids, "domain"),
            (metadata.partitions, "partition"),
        ):
            if len(set(values[global_rows].tolist())) != 1:
                raise RuntimeError(f"Group {group_id} has inconsistent {name}")
        feature = features[local].mean(axis=0)
        norm = float(np.linalg.norm(feature))
        if norm > 0:
            feature = feature / norm
        group_ids.append(group_id)
        aggregated_features.append(feature.astype(np.float32, copy=False))
        if native_logits is not None:
            aggregated_native.append(native_logits[local].mean(axis=0).astype(np.float32, copy=False))
        labels.append(int(metadata.labels[int(global_rows[0])]))
        devices.append(str(metadata.device_ids[int(global_rows[0])]))
        roles.append(str(metadata.device_roles[int(global_rows[0])]))
        domains.append(str(metadata.domain_ids[int(global_rows[0])]))
        partitions.append(str(metadata.partitions[int(global_rows[0])]))
        sample_counts.append(len(local_positions))
    result = {
        "group_id": np.asarray(group_ids, dtype=object),
        "features": np.stack(aggregated_features),
        "label": np.asarray(labels, dtype=np.int64),
        "device_id": np.asarray(devices, dtype=object),
        "device_role": np.asarray(roles, dtype=object),
        "domain_id": np.asarray(domains, dtype=object),
        "partition": np.asarray(partitions, dtype=object),
        "sample_count": np.asarray(sample_counts, dtype=np.int64),
    }
    if native_logits is not None:
        result["native_logits"] = np.stack(aggregated_native)
    return result


def _extract(
    model: torch.nn.Module,
    metadata: H5Metadata,
    indices: np.ndarray,
    device: torch.device,
    batch_size: int,
    workers: int,
    include_native: bool,
) -> tuple[dict[str, np.ndarray], float]:
    dataset = IndexedSignalDataset(metadata, indices)
    loader = DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=False,
        num_workers=int(workers),
        pin_memory=device.type == "cuda",
    )
    features: list[np.ndarray] = []
    native_logits: list[np.ndarray] = []
    started = time.perf_counter()
    model.eval()
    with torch.no_grad():
        for batch in loader:
            x = batch["x"].to(device, non_blocking=True)
            z, logits = model(x)
            features.append(torch.nn.functional.normalize(z, dim=1).cpu().numpy().astype(np.float32))
            if include_native:
                native_logits.append(logits.cpu().numpy().astype(np.float32))
    elapsed = time.perf_counter() - started
    dataset.close()
    return _aggregate_groups(
        metadata,
        indices,
        np.concatenate(features),
        np.concatenate(native_logits) if native_logits else None,
    ), elapsed


def _class_means(features: np.ndarray, labels: np.ndarray, num_classes: int) -> np.ndarray:
    means = []
    for label in range(num_classes):
        selected = features[labels == label]
        if len(selected) == 0:
            raise ValueError(f"Prototype split has no samples for class {label}")
        mean = selected.mean(axis=0)
        mean /= max(float(np.linalg.norm(mean)), 1e-12)
        means.append(mean)
    return np.stack(means).astype(np.float32)


def _cosine_score(features: np.ndarray, means: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    similarity = features @ means.T
    prediction = similarity.argmax(axis=1).astype(np.int64)
    return similarity.max(axis=1).astype(np.float64), prediction


def _fit_mahalanobis(features: np.ndarray, labels: np.ndarray, means: np.ndarray) -> np.ndarray:
    residuals = features - means[labels]
    estimator = LedoitWolf(assume_centered=True).fit(residuals)
    return np.asarray(estimator.precision_, dtype=np.float64)


def _mahalanobis_score(
    features: np.ndarray,
    means: np.ndarray,
    precision: np.ndarray,
    chunk_size: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    scores: list[np.ndarray] = []
    predictions: list[np.ndarray] = []
    for start in range(0, len(features), chunk_size):
        chunk = np.asarray(features[start : start + chunk_size], dtype=np.float64)
        delta = chunk[:, None, :] - means[None, :, :]
        distance = np.einsum("ncd,de,nce->nc", delta, precision, delta, optimize=True)
        predictions.append(distance.argmin(axis=1).astype(np.int64))
        scores.append((-distance.min(axis=1)).astype(np.float64))
    return np.concatenate(scores), np.concatenate(predictions)


def _native_score(logits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return logits.max(axis=1).astype(np.float64), logits.argmax(axis=1).astype(np.int64)


def _write_embeddings(path: Path, grouped: dict[str, np.ndarray]) -> None:
    temporary = path.with_suffix(path.suffix + ".partial")
    string_dtype = h5py.string_dtype(encoding="utf-8")
    with h5py.File(temporary, "w") as handle:
        handle.create_dataset("features", data=grouped["features"], compression="lzf")
        for key in ("label", "sample_count"):
            handle.create_dataset(key, data=grouped[key])
        for key in ("group_id", "device_id", "device_role", "domain_id", "partition"):
            handle.create_dataset(key, data=grouped[key].astype(object), dtype=string_dtype)
        if "native_logits" in grouped:
            handle.create_dataset("native_logits", data=grouped["native_logits"], compression="lzf")
        handle.attrs["complete"] = True
    os.replace(temporary, path)


def _domain_cases(dataset: str, grouped: dict[str, np.ndarray]) -> list[tuple[str, np.ndarray, np.ndarray]]:
    cases: list[tuple[str, np.ndarray, np.ndarray]] = []
    partitions = grouped["partition"]
    domains = grouped["domain_id"]
    known_query = partitions == "known_query"
    unknown_partitions = sorted(set(str(value) for value in partitions if str(value).startswith("unknown_query")))
    for domain in sorted(set(str(value) for value in domains[known_query])):
        known_mask = known_query & (domains == domain)
        for unknown_partition in unknown_partitions:
            unknown_mask = (partitions == unknown_partition) & (domains == domain)
            if np.any(unknown_mask):
                cases.append((f"{domain}|{unknown_partition}", known_mask, unknown_mask))
        if dataset == "drone" and domain == "D1_indoor_to_OUT":
            background = (partitions == "unknown_query_background") & (domains == "D1_background")
            if np.any(background):
                cases.append(("D1_indoor_to_OUT|unknown_query_background", known_mask, background))
    return cases


def evaluate(
    config_path: Path,
    dataset: str,
    method: str,
    seed: int,
    *,
    cpu: bool = False,
    smoke: bool = False,
    scorers: str | None = None,
) -> Path:
    config = load_config(config_path)
    dataset_cfg = resolved_dataset_config(config, dataset)
    method_cfg = config["training"]["methods"][method]
    run_dir = _run_dir(config, dataset, method, seed, smoke)
    checkpoint_path = run_dir / "final_model.pt"
    if not checkpoint_path.exists():
        raise FileNotFoundError(checkpoint_path)
    device = torch.device("cpu" if cpu or not torch.cuda.is_available() else "cuda")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    io_cfg = dataset_cfg.get("io", {})
    metadata = H5Metadata(
        dataset_cfg["h5_path"],
        dataset,
        h5_cache_mib=int(io_cfg.get("h5_cache_mib", 1)),
        h5_cache_slots=int(io_cfg.get("h5_cache_slots", 521)),
    )
    model = build_model(method, len(metadata.known_devices), config["model"], method_cfg).to(device)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    selected_indices = metadata.indices(
        partitions=[
            "val",
            "prototype",
            "known_query",
            "unknown_query_device",
            "unknown_query_device_fine",
            "unknown_query_hardware",
            "unknown_query_background",
        ]
    )
    if smoke:
        selected_groups: dict[tuple[str, str], list[int]] = {}
        for index in selected_indices:
            key = (
                str(metadata.partitions[int(index)]),
                str(metadata.domain_ids[int(index)]),
                str(metadata.device_ids[int(index)]),
            )
            selected_groups.setdefault(key, [])
            if len(selected_groups[key]) < 1 or metadata.group_ids[int(index)] == metadata.group_ids[selected_groups[key][0]]:
                selected_groups[key].append(int(index))
        selected_indices = np.asarray([row for values in selected_groups.values() for row in values], dtype=np.int64)
    include_native = method == "arpl"
    evaluation_workers = (
        0
        if smoke
        else int(io_cfg.get("evaluation_workers", config["evaluation"].get("num_workers", 0)))
    )
    grouped, inference_seconds = _extract(
        model,
        metadata,
        selected_indices,
        device,
        int(config["evaluation"]["batch_size"][dataset]) if not smoke else 8,
        evaluation_workers,
        include_native,
    )
    prototype_mask = grouped["partition"] == "prototype"
    val_mask = grouped["partition"] == "val"
    means = _class_means(grouped["features"][prototype_mask], grouped["label"][prototype_mask], len(metadata.known_devices))
    scorer_names = (
        [value.strip() for value in scorers.split(",") if value.strip()]
        if scorers
        else (["cosine", "mahalanobis"] if method == "ce" else (["cosine", "arpl_native"] if method == "arpl" else ["cosine"]))
    )
    precision = None
    if "mahalanobis" in scorer_names:
        precision = _fit_mahalanobis(grouped["features"][prototype_mask], grouped["label"][prototype_mask], means)

    all_scores: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for scorer in scorer_names:
        if scorer == "cosine":
            all_scores[scorer] = _cosine_score(grouped["features"], means)
        elif scorer == "mahalanobis":
            if precision is None:
                raise RuntimeError("Mahalanobis precision was not fitted")
            all_scores[scorer] = _mahalanobis_score(grouped["features"], means, precision)
        elif scorer == "arpl_native":
            if "native_logits" not in grouped:
                raise ValueError("ARPL native scorer requires native logits")
            all_scores[scorer] = _native_score(grouped["native_logits"])
        else:
            raise ValueError(f"Unknown scorer={scorer}")

    metrics: dict[str, Any] = {
        "schema_version": "rfexp-metrics-v1",
        "dataset": dataset,
        "method": method,
        "seed": int(seed),
        "aggregation": "packet" if dataset == "wisig" else ("frame" if dataset == "robyns" else "mat_file"),
        "scorers": {},
    }
    score_rows: list[dict[str, Any]] = []
    quantile = float(config["evaluation"].get("threshold_known_quantile", 0.05))
    cases = _domain_cases(dataset, grouped)
    for scorer, (scores, predictions) in all_scores.items():
        validation_threshold = float(np.quantile(scores[val_mask], quantile))
        scorer_metrics: dict[str, Any] = {"validation_threshold": validation_threshold, "cases": {}}
        for case_name, known_mask, unknown_mask in cases:
            pooled = open_set_metrics(
                scores[known_mask],
                scores[unknown_mask],
                grouped["label"][known_mask],
                predictions[known_mask],
                validation_threshold,
            )
            macro = device_macro_metrics(
                scores[known_mask],
                scores[unknown_mask],
                grouped["device_id"][unknown_mask],
                grouped["label"][known_mask],
                predictions[known_mask],
                validation_threshold,
            )
            scorer_metrics["cases"][case_name] = {"pooled": pooled, "device_macro": macro}
        metrics["scorers"][scorer] = scorer_metrics
        query_mask = np.asarray([str(value).endswith("query") or str(value).startswith("unknown_query") for value in grouped["partition"]])
        for index in np.flatnonzero(query_mask):
            score_rows.append(
                {
                    "group_id": grouped["group_id"][index],
                    "device_id": grouped["device_id"][index],
                    "device_role": grouped["device_role"][index],
                    "domain_id": grouped["domain_id"][index],
                    "partition": grouped["partition"][index],
                    "true_label": int(grouped["label"][index]),
                    "scorer": scorer,
                    "knownness_score": float(scores[index]),
                    "predicted_label": int(predictions[index]),
                    "sample_count": int(grouped["sample_count"][index]),
                }
            )

    run_dir.mkdir(parents=True, exist_ok=True)
    if bool(config["evaluation"].get("save_embeddings", True)):
        _write_embeddings(run_dir / "embeddings.h5", grouped)
    scores_path = run_dir / "scores_by_domain.csv"
    temporary_scores = scores_path.with_suffix(scores_path.suffix + ".partial")
    with temporary_scores.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(score_rows[0]))
        writer.writeheader()
        writer.writerows(score_rows)
    os.replace(temporary_scores, scores_path)
    atomic_json(run_dir / "metrics_by_domain.json", metrics)
    cost_path = run_dir / "cost.json"
    cost = json.loads(cost_path.read_text(encoding="utf-8")) if cost_path.exists() else {}
    cost["evaluation_inference_seconds"] = inference_seconds
    cost["evaluation_signal_count"] = int(len(selected_indices))
    cost["evaluation_group_count"] = int(len(grouped["group_id"]))
    cost["evaluation_seconds_per_signal"] = inference_seconds / float(max(1, len(selected_indices)))
    atomic_json(cost_path, cost)
    metadata_path = run_dir / "evaluation_manifest.json"
    atomic_json(
        metadata_path,
        {
            "schema_version": "rfexp-evaluation-v1",
            "dataset": dataset,
            "method": method,
            "seed": int(seed),
            "smoke": bool(smoke),
            "checkpoint": checkpoint_path.relative_to(PROJECT_ROOT).as_posix(),
            "scorers": scorer_names,
            "signal_count": int(len(selected_indices)),
            "group_count": int(len(grouped["group_id"])),
            "status": "complete",
        },
    )
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate frozen external RF benchmark checkpoints.")
    parser.add_argument("--config", default="configs/experiment_v1.yaml")
    parser.add_argument("--dataset", required=True, choices=("drone", "robyns", "wisig"))
    parser.add_argument("--method", required=True, choices=("ce", "aopl", "mvapl", "arpl"))
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--scorers")
    args = parser.parse_args()
    run_dir = evaluate(
        Path(args.config),
        args.dataset,
        args.method,
        args.seed,
        cpu=args.cpu,
        smoke=args.smoke,
        scorers=args.scorers,
    )
    print(f"[eval] complete: {run_dir.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
