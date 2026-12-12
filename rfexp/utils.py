from __future__ import annotations

import csv
import hashlib
import json
import os
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml


def set_seed(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def atomic_yaml(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(yaml.safe_dump(value, sort_keys=False, allow_unicode=True), encoding="utf-8")
    os.replace(temporary, path)


def atomic_torch_save(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    torch.save(value, temporary)
    os.replace(temporary, path)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError("Cannot write empty CSV")
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def environment_report(device: torch.device) -> dict[str, Any]:
    report = {
        "python": sys.version,
        "torch": torch.__version__,
        "numpy": np.__version__,
        "device": str(device),
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_runtime": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version() if torch.cuda.is_available() else None,
    }
    if device.type == "cuda":
        report["cuda_device_name"] = torch.cuda.get_device_name(device)
        report["cuda_version"] = torch.version.cuda
    return report


def configure_torch_runtime(config: dict[str, Any], device: torch.device) -> None:
    torch.backends.cudnn.deterministic = bool(config.get("cudnn_deterministic", True))
    torch.backends.cudnn.benchmark = bool(config.get("cudnn_benchmark", False))
    allow_tf32 = bool(config.get("allow_tf32", True))
    if hasattr(torch.backends.cuda.matmul, "allow_tf32"):
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32
    if hasattr(torch.backends.cudnn, "allow_tf32"):
        torch.backends.cudnn.allow_tf32 = allow_tf32


def environment_deviations(expected: dict[str, Any], device: torch.device) -> list[str]:
    deviations: list[str] = []
    actual_python = f"{sys.version_info.major}.{sys.version_info.minor}"
    if actual_python != str(expected.get("python_major_minor")):
        deviations.append(f"python={actual_python}, expected={expected.get('python_major_minor')}")
    if torch.__version__ != str(expected.get("torch_version")):
        deviations.append(f"torch={torch.__version__}, expected={expected.get('torch_version')}")
    if device.type != "cuda":
        deviations.append("CUDA device is required for a formal run")
        return deviations
    if str(torch.version.cuda) != str(expected.get("cuda_runtime")):
        deviations.append(f"torch CUDA={torch.version.cuda}, expected={expected.get('cuda_runtime')}")
    actual_cudnn = torch.backends.cudnn.version()
    if int(actual_cudnn or -1) != int(expected.get("cudnn_version", -1)):
        deviations.append(f"cuDNN={actual_cudnn}, expected={expected.get('cudnn_version')}")
    gpu_name = torch.cuda.get_device_name(device)
    if str(expected.get("gpu_name_contains", "")) not in gpu_name:
        deviations.append(f"GPU={gpu_name}, expected substring={expected.get('gpu_name_contains')}")
    total_gib = torch.cuda.get_device_properties(device).total_memory / float(1024**3)
    if total_gib < float(expected.get("minimum_gpu_memory_gib", 0.0)):
        deviations.append(f"GPU memory={total_gib:.2f} GiB, minimum={expected.get('minimum_gpu_memory_gib')} GiB")
    return deviations
