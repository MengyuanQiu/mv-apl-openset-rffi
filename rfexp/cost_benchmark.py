from __future__ import annotations

import argparse
import json
import math
import os
import platform
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence, Tuple

import h5py
import numpy as np
import torch

from .cached_analysis import load_grouped_embeddings
from .config import PROJECT_ROOT, load_config, resolved_dataset_config
from .evaluate import (
    _class_means,
    _cosine_score,
    _fit_mahalanobis,
    _mahalanobis_score,
    _native_score,
)
from .models import build_model, parameter_count
from .utils import (
    atomic_json,
    configure_torch_runtime,
    environment_deviations,
    environment_report,
)


METHOD_SCORERS = {
    "ce": ("cosine", "mahalanobis"),
    "aopl": ("cosine",),
    "mvapl": ("cosine",),
    "arpl": ("arpl_native", "cosine"),
}


def _summary(values: Sequence[float]) -> Dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean_seconds": float(np.mean(array)),
        "median_seconds": float(np.median(array)),
        "minimum_seconds": float(np.min(array)),
        "maximum_seconds": float(np.max(array)),
        "std_seconds": float(np.std(array, ddof=1)) if len(array) > 1 else 0.0,
        "repeats": int(len(array)),
    }


def _time_cpu(
    operation: Callable[[], Any], warmup: int, repeats: int
) -> Dict[str, float]:
    for _ in range(int(warmup)):
        operation()
    values = []
    for _ in range(int(repeats)):
        started = time.perf_counter()
        operation()
        values.append(time.perf_counter() - started)
    return _summary(values)


def _load_fixed_batch(
    h5_path: Path, train_indices: np.ndarray, batch_size: int
) -> np.ndarray:
    selected = np.asarray(train_indices[: int(batch_size)], dtype=np.int64)
    if len(selected) != int(batch_size):
        raise ValueError("Not enough train signals for the inference batch")
    selected.sort()
    with h5py.File(h5_path, "r") as handle:
        batch = np.asarray(handle["X"][selected], dtype=np.float32)
    return batch


def _benchmark_encoder(
    model: torch.nn.Module,
    batch: torch.Tensor,
    device: torch.device,
    logical_signals: int,
    warmup_batches: int,
) -> Dict[str, Any]:
    model.eval()
    amp_enabled = device.type == "cuda"
    with torch.no_grad():
        for _ in range(int(warmup_batches)):
            with torch.cuda.amp.autocast(enabled=amp_enabled):
                model.encode(batch)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        started = time.perf_counter()
        processed = 0
        timed_batches = 0
        while processed < int(logical_signals):
            current = min(len(batch), int(logical_signals) - processed)
            with torch.cuda.amp.autocast(enabled=amp_enabled):
                model.encode(batch[:current])
            processed += current
            timed_batches += 1
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - started
    return {
        "logical_signal_count": int(processed),
        "batch_size": int(len(batch)),
        "timed_batches": int(timed_batches),
        "warmup_batches": int(warmup_batches),
        "elapsed_seconds": float(elapsed),
        "signals_per_second": float(processed) / max(float(elapsed), 1e-12),
        "milliseconds_per_signal": 1000.0 * float(elapsed) / float(processed),
        "input_resident_on_device": True,
        "includes_h5_io": False,
        "includes_host_to_device_copy": False,
        "peak_cuda_memory_allocated_bytes": (
            int(torch.cuda.max_memory_allocated(device))
            if device.type == "cuda"
            else 0
        ),
        "peak_cuda_memory_reserved_bytes": (
            int(torch.cuda.max_memory_reserved(device))
            if device.type == "cuda"
            else 0
        ),
    }


def _fixed_rows(values: np.ndarray, count: int) -> np.ndarray:
    if len(values) == 0:
        raise ValueError("Cannot benchmark an empty score array")
    indices = np.arange(int(count), dtype=np.int64) % len(values)
    return np.asarray(values[indices])


def _benchmark_scorers(
    grouped: Dict[str, np.ndarray],
    method: str,
    score_groups: int,
    warmup: int,
    repeats: int,
) -> Dict[str, Any]:
    prototype_mask = grouped["partition"] == "prototype"
    labels = grouped["label"][prototype_mask].astype(np.int64)
    num_classes = int(labels.max()) + 1
    prototype_features = grouped["features"][prototype_mask]
    fit_cosine = _time_cpu(
        lambda: _class_means(prototype_features, labels, num_classes),
        warmup,
        repeats,
    )
    means = _class_means(prototype_features, labels, num_classes)
    features = _fixed_rows(grouped["features"], score_groups)
    results: Dict[str, Any] = {}
    if "cosine" in METHOD_SCORERS[method]:
        timing = _time_cpu(
            lambda: _cosine_score(features, means), warmup, repeats
        )
        timing["groups_per_second"] = float(score_groups) / max(
            timing["median_seconds"], 1e-12
        )
        timing["fit_class_means"] = fit_cosine
        results["cosine"] = timing
    if "mahalanobis" in METHOD_SCORERS[method]:
        fit_mahalanobis = _time_cpu(
            lambda: _fit_mahalanobis(
                prototype_features, labels, means
            ),
            warmup,
            repeats,
        )
        precision = _fit_mahalanobis(prototype_features, labels, means)
        timing = _time_cpu(
            lambda: _mahalanobis_score(features, means, precision),
            warmup,
            repeats,
        )
        timing["groups_per_second"] = float(score_groups) / max(
            timing["median_seconds"], 1e-12
        )
        timing["fit_covariance"] = fit_mahalanobis
        results["mahalanobis"] = timing
    if "arpl_native" in METHOD_SCORERS[method]:
        if "native_logits" not in grouped:
            raise ValueError("ARPL native logits missing from frozen embeddings")
        logits = _fixed_rows(grouped["native_logits"], score_groups)
        timing = _time_cpu(
            lambda: _native_score(logits), warmup, repeats
        )
        timing["groups_per_second"] = float(score_groups) / max(
            timing["median_seconds"], 1e-12
        )
        results["arpl_native"] = timing
    return {
        "backend": "numpy_cpu",
        "processor": platform.processor(),
        "logical_group_count": int(score_groups),
        "embedding_dim": int(grouped["features"].shape[1]),
        "known_class_count": int(num_classes),
        "scorers": results,
    }


def benchmark(
    config_path: Path,
    dataset: str,
    method: str,
    seed: int,
    probe_name: str,
    logical_signals: int,
    warmup_batches: int,
    scorer_groups: int,
    scorer_warmup: int,
    scorer_repeats: int,
    cpu: bool,
    allow_environment_mismatch: bool,
) -> Path:
    config = load_config(config_path)
    dataset_cfg = resolved_dataset_config(config, dataset)
    device = torch.device(
        "cpu" if cpu or not torch.cuda.is_available() else "cuda"
    )
    configure_torch_runtime(config["runtime"], device)
    deviations = environment_deviations(config["runtime"], device)
    if deviations and not allow_environment_mismatch:
        raise RuntimeError(
            "P3 benchmark environment differs from frozen lock: "
            + "; ".join(deviations)
        )
    probe_run = (
        PROJECT_ROOT
        / "artifacts/probe_runs"
        / probe_name
        / dataset
        / method
        / "seed_{}".format(seed)
    )
    checkpoint_path = probe_run / "final_model.pt"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    method_cfg = config["training"]["methods"][method]
    model = build_model(
        method,
        int(dataset_cfg["known_classes"]),
        config["model"],
        method_cfg,
    ).to(device)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    h5_path = Path(dataset_cfg["h5_path"])
    with h5py.File(h5_path, "r") as handle:
        partitions = np.asarray(handle["meta/partition"])
    train_indices = np.flatnonzero(
        np.asarray(
            [
                value.decode("utf-8") if isinstance(value, bytes) else str(value)
                for value in partitions
            ]
        )
        == "train"
    )
    batch_size = min(
        int(config["evaluation"]["batch_size"][dataset]),
        int(logical_signals),
    )
    batch_np = _load_fixed_batch(h5_path, train_indices, batch_size)
    batch = torch.from_numpy(batch_np).to(device, non_blocking=False)
    encoder = _benchmark_encoder(
        model, batch, device, logical_signals, warmup_batches
    )
    formal_embeddings = (
        PROJECT_ROOT
        / "artifacts/runs"
        / dataset
        / method
        / "seed_{}".format(seed)
        / "embeddings.h5"
    )
    grouped = load_grouped_embeddings(formal_embeddings)
    scorers = _benchmark_scorers(
        grouped,
        method,
        scorer_groups,
        scorer_warmup,
        scorer_repeats,
    )
    result = {
        "schema_version": "rfexp-p3-cost-benchmark-v1",
        "status": "PASS",
        "dataset": dataset,
        "method": method,
        "seed": int(seed),
        "probe_name": probe_name,
        "environment": environment_report(device),
        "environment_deviations": deviations,
        "parameters": parameter_count(model),
        "encoder_inference": encoder,
        "scorer_only": scorers,
        "integrity": {
            "training_partition_input_only": True,
            "query_metrics_computed": False,
            "formal_embedding_cache_used_for_scorer_workload_only": True,
            "checkpoint": checkpoint_path.relative_to(PROJECT_ROOT).as_posix(),
            "formal_embeddings": formal_embeddings.relative_to(
                PROJECT_ROOT
            ).as_posix(),
        },
    }
    output = (
        PROJECT_ROOT
        / "artifacts/probe_results/p3_cost_v1"
        / "{}_{}_seed_{}.json".format(dataset, method, seed)
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(output, result)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(
        description="P3 encoder and scorer-only computational cost benchmark."
    )
    parser.add_argument("--config", default="configs/experiment_v1.yaml")
    parser.add_argument(
        "--dataset", required=True, choices=("drone", "robyns", "wisig")
    )
    parser.add_argument(
        "--method", required=True, choices=("ce", "aopl", "mvapl", "arpl")
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--probe-name", default="p3_cost_v1")
    parser.add_argument("--logical-signals", type=int, default=4096)
    parser.add_argument("--warmup-batches", type=int, default=10)
    parser.add_argument("--scorer-groups", type=int, default=10000)
    parser.add_argument("--scorer-warmup", type=int, default=1)
    parser.add_argument("--scorer-repeats", type=int, default=5)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--allow-environment-mismatch", action="store_true")
    args = parser.parse_args()
    output = benchmark(
        Path(args.config),
        args.dataset,
        args.method,
        args.seed,
        args.probe_name,
        args.logical_signals,
        args.warmup_batches,
        args.scorer_groups,
        args.scorer_warmup,
        args.scorer_repeats,
        args.cpu,
        args.allow_environment_mismatch,
    )
    print("[p3-cost] complete: {}".format(output.relative_to(PROJECT_ROOT)))


if __name__ == "__main__":
    main()
