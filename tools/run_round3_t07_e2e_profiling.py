from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rfexp.models import ClosedSetModel, parameter_count  # noqa: E402


OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "round3_r2" / "t07_profiling"

DATASET_SPECS: Tuple[Dict[str, Any], ...] = (
    {
        "dataset": "primary_lora",
        "signal_length": 8192,
        "prototype_count": 6,
        "batch_sizes": (1, 64, 128),
        "native_batch_size": 128,
    },
    {
        "dataset": "drone",
        "signal_length": 8192,
        "prototype_count": 12,
        "batch_sizes": (1, 64),
        "native_batch_size": 64,
    },
    {
        "dataset": "robyns",
        "signal_length": 1024,
        "prototype_count": 12,
        "batch_sizes": (1, 64, 256),
        "native_batch_size": 256,
    },
    {
        "dataset": "wisig",
        "signal_length": 256,
        "prototype_count": 100,
        "batch_sizes": (1, 64, 512),
        "native_batch_size": 512,
    },
)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        raise ValueError("Refusing to write empty CSV: {}".format(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    with tmp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _cosine_score_batch(z: np.ndarray, protos: np.ndarray) -> np.ndarray:
    zn = z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-8)
    return (zn @ protos.T).max(axis=1)


def _mahalanobis_score_batch(z: np.ndarray, means: np.ndarray, inv_cov: np.ndarray) -> np.ndarray:
    # z: [B, D], means: [C, D], inv_cov: [D, D]
    z_prec = z @ inv_cov
    z_quad = np.sum(z_prec * z, axis=1, keepdims=True)
    m_quad = np.sum((means @ inv_cov) * means, axis=1)[None, :]
    cross = z_prec @ means.T
    dists = np.maximum(0.0, z_quad + m_quad - 2.0 * cross)
    return -dists.min(axis=1)


@torch.no_grad()
def benchmark_one_setting(
    dataset: str,
    signal_length: int,
    prototype_count: int,
    batch_size: int,
    native_batch_size: int,
    device: torch.device,
    warmup_iters: int,
    timed_iters: int,
    amp: bool,
) -> Dict[str, Any]:
    rng = np.random.RandomState(20261205)
    model = ClosedSetModel(
        num_classes=int(prototype_count),
        embedding_dim=512,
        base_dim=64,
        dropout=0.3,
    ).to(device)
    model.eval()
    params = int(parameter_count(model))

    x_cpu = torch.from_numpy(
        rng.standard_normal((int(batch_size), 2, int(signal_length))).astype(np.float32)
    )
    if device.type == "cuda":
        x_cpu = x_cpu.pin_memory()
    x_gpu_fixed = x_cpu.to(device)

    protos = rng.standard_normal((int(prototype_count), 512)).astype(np.float32)
    protos /= np.linalg.norm(protos, axis=1, keepdims=True) + 1e-8
    means = rng.standard_normal((int(prototype_count), 512)).astype(np.float32)
    inv_cov = np.eye(512, dtype=np.float32)
    z_dummy = rng.standard_normal((int(batch_size), 512)).astype(np.float32)

    use_amp = bool(amp and device.type == "cuda")

    # Warmup GPU
    for _ in range(int(warmup_iters)):
        xb = x_cpu.to(device, non_blocking=False)
        with torch.cuda.amp.autocast(enabled=use_amp):
            zb = model.encode(xb, normalize=True)
        _ = zb.cpu().numpy()
        _ = _cosine_score_batch(z_dummy, protos)
        _ = _mahalanobis_score_batch(z_dummy, means, inv_cov)
    _sync(device)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    # 1. H2D copy latency
    h2d_times: List[float] = []
    for _ in range(int(timed_iters)):
        _sync(device)
        t0 = time.perf_counter()
        _ = x_cpu.to(device, non_blocking=False)
        _sync(device)
        h2d_times.append(time.perf_counter() - t0)

    # 2. Encoder forward only (resident on GPU)
    enc_times: List[float] = []
    for _ in range(int(timed_iters)):
        _sync(device)
        t0 = time.perf_counter()
        with torch.cuda.amp.autocast(enabled=use_amp):
            _ = model.encode(x_gpu_fixed, normalize=True)
        _sync(device)
        enc_times.append(time.perf_counter() - t0)

    # 3. D2H copy latency
    z_gpu = model.encode(x_gpu_fixed, normalize=True)
    _sync(device)
    d2h_times: List[float] = []
    for _ in range(int(timed_iters)):
        _sync(device)
        t0 = time.perf_counter()
        _ = z_gpu.cpu().numpy()
        _sync(device)
        d2h_times.append(time.perf_counter() - t0)

    # 4. CPU Cosine Scorer latency
    cos_times: List[float] = []
    for _ in range(int(timed_iters)):
        t0 = time.perf_counter()
        _ = _cosine_score_batch(z_dummy, protos)
        cos_times.append(time.perf_counter() - t0)

    # 5. CPU Mahalanobis Scorer latency
    maha_times: List[float] = []
    for _ in range(int(timed_iters)):
        t0 = time.perf_counter()
        _ = _mahalanobis_score_batch(z_dummy, means, inv_cov)
        maha_times.append(time.perf_counter() - t0)

    # 6. Full End-to-End Cosine (H2D -> Encoder -> D2H -> Cosine)
    e2e_cos_times: List[float] = []
    for _ in range(int(timed_iters)):
        _sync(device)
        t0 = time.perf_counter()
        xb = x_cpu.to(device, non_blocking=False)
        with torch.cuda.amp.autocast(enabled=use_amp):
            zb = model.encode(xb, normalize=True)
        z_np = zb.cpu().numpy()
        _ = _cosine_score_batch(z_np, protos)
        _sync(device)
        e2e_cos_times.append(time.perf_counter() - t0)

    # 7. Full End-to-End Mahalanobis (H2D -> Encoder -> D2H -> Mahalanobis)
    e2e_maha_times: List[float] = []
    for _ in range(int(timed_iters)):
        _sync(device)
        t0 = time.perf_counter()
        xb = x_cpu.to(device, non_blocking=False)
        with torch.cuda.amp.autocast(enabled=use_amp):
            zb = model.encode(xb, normalize=True)
        z_np = zb.cpu().numpy()
        _ = _mahalanobis_score_batch(z_np, means, inv_cov)
        _sync(device)
        e2e_maha_times.append(time.perf_counter() - t0)

    peak_alloc_mib = (
        float(torch.cuda.max_memory_allocated(device)) / float(2**20)
        if device.type == "cuda"
        else 0.0
    )

    def _med_ms_per_sig(samples: Sequence[float]) -> float:
        return 1000.0 * float(np.median(samples)) / float(batch_size)

    def _mean_ms_per_sig(samples: Sequence[float]) -> float:
        return 1000.0 * float(np.mean(samples)) / float(batch_size)

    def _med_ms_per_batch(samples: Sequence[float]) -> float:
        return 1000.0 * float(np.median(samples))

    e2e_cos_med_sig = _med_ms_per_sig(e2e_cos_times)
    e2e_maha_med_sig = _med_ms_per_sig(e2e_maha_times)

    return {
        "dataset": dataset,
        "signal_length": int(signal_length),
        "prototype_count": int(prototype_count),
        "parameters": params,
        "batch_size": int(batch_size),
        "is_native_batch_size": int(batch_size == native_batch_size),
        "amp_enabled": int(use_amp),
        "timed_iters": int(timed_iters),
        "h2d_ms_per_batch_median": _med_ms_per_batch(h2d_times),
        "encoder_ms_per_batch_median": _med_ms_per_batch(enc_times),
        "d2h_ms_per_batch_median": _med_ms_per_batch(d2h_times),
        "cosine_scorer_ms_per_batch_median": _med_ms_per_batch(cos_times),
        "mahalanobis_scorer_ms_per_batch_median": _med_ms_per_batch(maha_times),
        "e2e_cosine_ms_per_batch_median": _med_ms_per_batch(e2e_cos_times),
        "e2e_mahalanobis_ms_per_batch_median": _med_ms_per_batch(e2e_maha_times),
        "h2d_ms_per_signal_median": _med_ms_per_sig(h2d_times),
        "encoder_ms_per_signal_median": _med_ms_per_sig(enc_times),
        "d2h_ms_per_signal_median": _med_ms_per_sig(d2h_times),
        "cosine_scorer_ms_per_signal_median": _med_ms_per_sig(cos_times),
        "mahalanobis_scorer_ms_per_signal_median": _med_ms_per_sig(maha_times),
        "e2e_cosine_ms_per_signal_median": e2e_cos_med_sig,
        "e2e_cosine_ms_per_signal_mean": _mean_ms_per_sig(e2e_cos_times),
        "e2e_mahalanobis_ms_per_signal_median": e2e_maha_med_sig,
        "e2e_cosine_signals_per_sec": 1000.0 / max(e2e_cos_med_sig, 1e-12),
        "e2e_mahalanobis_signals_per_sec": 1000.0 / max(e2e_maha_med_sig, 1e-12),
        "peak_gpu_allocated_mib": peak_alloc_mib,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 2 T07 End-to-End Inference Profiling (H2D + Encoder + D2H + Scorer).")
    parser.add_argument("--smoke", action="store_true", help="Fast local smoke test (few iterations, marks output as non-formal)")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    is_rtx4090 = (not args.smoke) and ("4090" in gpu_name)

    warmup = 3 if args.smoke else int(args.warmup)
    iters = 5 if args.smoke else int(args.iters)
    specs = DATASET_SPECS[:1] if args.smoke else DATASET_SPECS

    rows: List[Dict[str, Any]] = []
    for spec in specs:
        bs_list = (1, 64) if args.smoke else spec["batch_sizes"]
        for bs in bs_list:
            row = benchmark_one_setting(
                dataset=str(spec["dataset"]),
                signal_length=int(spec["signal_length"]),
                prototype_count=int(spec["prototype_count"]),
                batch_size=int(bs),
                native_batch_size=int(spec["native_batch_size"]),
                device=device,
                warmup_iters=warmup,
                timed_iters=iters,
                amp=not args.no_amp,
            )
            rows.append(row)

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "is_smoke": bool(args.smoke),
        "is_formal_rtx4090_benchmark": False,
        "is_rtx4090_microbenchmark": bool(is_rtx4090),
        "benchmark_protocol": "synthetic_shape_matched_not_deployment",
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "cuda_runtime": torch.version.cuda,
            "gpu_name": gpu_name,
        },
        "rows": rows,
    }

    if args.smoke:
        out_json = OUTPUT_DIR / "smoke_local_profile.json"
        _atomic_write_text(out_json, json.dumps(payload, indent=2))
        print("T07 smoke test passed on {} -> {}".format(gpu_name, out_json))
    else:
        _write_csv(OUTPUT_DIR / "t07_synthetic_microbenchmark.csv", rows)
        _atomic_write_text(OUTPUT_DIR / "t07_synthetic_microbenchmark.json", json.dumps(payload, indent=2))
        print("T07 synthetic microbenchmark completed on {} ({} rows).".format(gpu_name, len(rows)))


if __name__ == "__main__":
    main()
