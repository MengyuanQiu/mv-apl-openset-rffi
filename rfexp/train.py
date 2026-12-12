from __future__ import annotations

import argparse
import json
import math
import re
import time
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .augment import RFAugment
from .config import PROJECT_ROOT, load_config, output_root, resolved_dataset_config
from .data import BalancedPairBatchSampler, H5Metadata, PositivePairDataset
from .losses import prototype_margin_loss, supervised_contrastive, weighted_positive_contrastive
from .models import ARPLModel, build_model, parameter_count
from .utils import (
    atomic_json,
    atomic_torch_save,
    atomic_yaml,
    configure_torch_runtime,
    environment_deviations,
    environment_report,
    set_seed,
    sha256_file,
    write_csv,
)


METHODS = ("ce", "aopl", "mvapl", "arpl")


def _view_tensor(view_a: list[str], view_b: list[str], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    vocabulary = {value: index for index, value in enumerate(sorted(set(view_a + view_b)))}
    a = torch.tensor([vocabulary[value] for value in view_a], dtype=torch.long, device=device)
    b = torch.tensor([vocabulary[value] for value in view_b], dtype=torch.long, device=device)
    return a, b


def _method_loss(
    method: str,
    model: nn.Module,
    batch: dict[str, Any],
    device: torch.device,
    method_cfg: dict[str, Any],
    augmenter: RFAugment,
) -> tuple[torch.Tensor, dict[str, float]]:
    x_a = batch["x_a"].to(device, non_blocking=True)
    x_b = batch["x_b"].to(device, non_blocking=True)
    labels = batch["y"].to(device, non_blocking=True)
    z_a, logits_a = model(x_a)
    z_b, logits_b = model(x_b)
    if method == "arpl":
        temperature = max(float(method_cfg.get("temperature", 1.0)), 1e-6)
        ce = 0.5 * (
            F.cross_entropy(logits_a / temperature, labels)
            + F.cross_entropy(logits_b / temperature, labels)
        )
    else:
        ce = 0.5 * (F.cross_entropy(logits_a, labels) + F.cross_entropy(logits_b, labels))
    loss = ce
    supcon = z_a.new_zeros(())
    margin = z_a.new_zeros(())
    augmented_ce = z_a.new_zeros(())
    consistency = z_a.new_zeros(())
    radius = z_a.new_zeros(())

    if method == "aopl":
        supcon = supervised_contrastive(
            torch.stack([z_a, z_b], dim=1), labels, float(method_cfg.get("temperature", 0.1))
        )
        margin = prototype_margin_loss(
            torch.stack([z_a, z_b], dim=1), labels, float(method_cfg.get("proto_margin", 0.1))
        )
        loss = ce + float(method_cfg.get("w_supcon", 0.1)) * supcon + float(
            method_cfg.get("w_proto_margin", 0.05)
        ) * margin
    elif method == "mvapl":
        x_a_aug = augmenter(x_a)
        x_b_aug = augmenter(x_b)
        z_a_aug, logits_a_aug = model(x_a_aug)
        z_b_aug, logits_b_aug = model(x_b_aug)
        augmented_ce = 0.5 * (
            F.cross_entropy(logits_a_aug, labels) + F.cross_entropy(logits_b_aug, labels)
        )
        view_a, view_b = _view_tensor(list(batch["view_a"]), list(batch["view_b"]), device)
        all_features = torch.cat([z_a, z_b, z_a_aug, z_b_aug], dim=0)
        all_labels = torch.cat([labels, labels, labels, labels], dim=0)
        all_views = torch.cat([view_a, view_b, view_a, view_b], dim=0)
        augmented_flags = torch.cat(
            [torch.zeros_like(labels), torch.zeros_like(labels), torch.ones_like(labels), torch.ones_like(labels)],
            dim=0,
        )
        supcon = weighted_positive_contrastive(
            all_features,
            all_labels,
            all_views,
            augmented_flags,
            temperature=float(method_cfg.get("temperature", 0.07)),
        )
        margin = prototype_margin_loss(
            torch.stack([z_a, z_b, z_a_aug, z_b_aug], dim=1),
            labels,
            float(method_cfg.get("proto_margin", 0.1)),
        )
        with torch.cuda.amp.autocast(enabled=False):
            z_a_fp32 = F.normalize(z_a.float(), dim=1)
            z_b_fp32 = F.normalize(z_b.float(), dim=1)
            z_a_aug_fp32 = F.normalize(z_a_aug.float(), dim=1)
            z_b_aug_fp32 = F.normalize(z_b_aug.float(), dim=1)
            consistency = 0.5 * (
                (1.0 - F.cosine_similarity(z_a_fp32, z_a_aug_fp32, dim=1)).mean()
                + (1.0 - F.cosine_similarity(z_b_fp32, z_b_aug_fp32, dim=1)).mean()
            )
        loss = (
            ce
            + float(method_cfg.get("ce_aug_weight", 0.5)) * augmented_ce
            + float(method_cfg.get("w_supcon", 0.1)) * supcon
            + float(method_cfg.get("w_proto_margin", 0.05)) * margin
            + float(method_cfg.get("consistency_weight", 0.05)) * consistency
        )
    elif method == "arpl":
        if not isinstance(model, ARPLModel):
            raise TypeError("ARPL method requires ARPLModel")
        with torch.cuda.amp.autocast(enabled=False):
            radius = 0.5 * (
                model.head.radius_loss(z_a.float(), labels)
                + model.head.radius_loss(z_b.float(), labels)
            )
        loss = ce + float(method_cfg.get("radius_weight", 0.1)) * radius
    elif method != "ce":
        raise ValueError(f"Unknown method={method}")

    accuracy = 0.5 * (
        (logits_a.argmax(dim=1) == labels).float().mean() + (logits_b.argmax(dim=1) == labels).float().mean()
    )
    metrics = {
        "loss": float(loss.detach().cpu()),
        "ce": float(ce.detach().cpu()),
        "ce_aug": float(augmented_ce.detach().cpu()),
        "supcon": float(supcon.detach().cpu()),
        "proto_margin": float(margin.detach().cpu()),
        "consistency": float(consistency.detach().cpu()),
        "arpl_radius": float(radius.detach().cpu()),
        "accuracy": float(accuracy.detach().cpu()),
    }
    return loss, metrics


def _lr_lambda(step: int, total: int, warmup: int, minimum_ratio: float) -> float:
    if warmup > 0 and step < warmup:
        return 0.01 + 0.99 * float(step + 1) / float(warmup)
    progress = float(step - warmup) / float(max(1, total - warmup))
    progress = min(max(progress, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return float(minimum_ratio) + (1.0 - float(minimum_ratio)) * cosine


def _resolve_training_schedule(
    train_cfg: dict[str, Any],
    smoke: bool,
    probe: bool,
    max_optimizer_steps: Optional[int],
) -> tuple[int, int]:
    epochs = 1 if smoke or probe else int(train_cfg["epochs"])
    updates_per_epoch = 2 if smoke else int(train_cfg["optimizer_updates_per_epoch"])
    if probe and max_optimizer_steps is None:
        updates_per_epoch = 10
    if max_optimizer_steps is not None:
        requested_updates = int(max_optimizer_steps)
        if requested_updates <= 0:
            raise ValueError("max_optimizer_steps must be positive")
        # A probe is a single bounded benchmark, so the requested number is
        # exact even when it is larger than the formal 42 updates/epoch. For a
        # non-probe run, --max-optimizer-steps remains a true upper bound.
        updates_per_epoch = (
            requested_updates
            if probe
            else min(updates_per_epoch, requested_updates)
        )
        epochs = 1
    return epochs, updates_per_epoch


def _run_dir(
    config: dict[str, Any],
    dataset: str,
    method: str,
    seed: int,
    smoke: bool,
    probe: bool,
    probe_name: str | None,
) -> Path:
    if smoke:
        root = PROJECT_ROOT / "artifacts/smoke_runs"
    elif probe:
        root = PROJECT_ROOT / "artifacts/probe_runs"
        if probe_name:
            if re.fullmatch(r"[A-Za-z0-9_-]+", probe_name) is None:
                raise ValueError("probe_name must use only letters, digits, underscore, or hyphen")
            root = root / probe_name
    else:
        root = output_root(config)
    return root / dataset / method / f"seed_{int(seed)}"


def train(
    config_path: Path,
    dataset: str,
    method: str,
    seed: int,
    *,
    cpu: bool = False,
    smoke: bool = False,
    probe: bool = False,
    max_optimizer_steps: int | None = None,
    num_workers_override: int | None = None,
    h5_cache_mib_override: int | None = None,
    probe_name: str | None = None,
    profile_timing: bool = False,
    force: bool = False,
    allow_environment_mismatch: bool = False,
) -> Path:
    if method not in METHODS:
        raise ValueError(f"Unknown method={method}; available={METHODS}")
    config = load_config(config_path)
    dataset_cfg = resolved_dataset_config(config, dataset)
    train_cfg = config["training"]
    method_cfg = train_cfg["methods"][method]
    if smoke and probe:
        raise ValueError("--smoke and --probe are mutually exclusive")
    run_dir = _run_dir(config, dataset, method, seed, smoke, probe, probe_name)
    checkpoint_path = run_dir / "final_model.pt"
    completed_manifest = run_dir / "run_manifest.json"
    if checkpoint_path.exists() and completed_manifest.exists() and not force:
        existing = json.loads(completed_manifest.read_text(encoding="utf-8"))
        if existing.get("status") == "complete":
            print(f"[train] skip completed run: {run_dir.relative_to(PROJECT_ROOT)}")
            return run_dir

    device = torch.device("cpu" if cpu or not torch.cuda.is_available() else "cuda")
    configure_torch_runtime(config["runtime"], device)
    deviations = environment_deviations(config["runtime"], device)
    if deviations and not smoke and not allow_environment_mismatch:
        raise RuntimeError("Formal-run environment differs from frozen lock: " + "; ".join(deviations))
    set_seed(seed)
    io_cfg = dict(dataset_cfg.get("io", {}))
    if h5_cache_mib_override is not None:
        if int(h5_cache_mib_override) <= 0:
            raise ValueError("h5_cache_mib_override must be positive")
        io_cfg["h5_cache_mib"] = int(h5_cache_mib_override)
    metadata = H5Metadata(
        dataset_cfg["h5_path"],
        dataset,
        h5_cache_mib=int(io_cfg.get("h5_cache_mib", 1)),
        h5_cache_slots=int(io_cfg.get("h5_cache_slots", 521)),
    )
    if metadata.signal_length != int(dataset_cfg["signal_length"]):
        raise ValueError("Configured signal length differs from H5")
    pair_dataset = PositivePairDataset(metadata)
    num_classes = len(metadata.known_devices)
    if num_classes != int(dataset_cfg["known_classes"]):
        raise ValueError("Configured known class count differs from H5")

    model = build_model(method, num_classes, config["model"], method_cfg).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(method_cfg["lr"]), weight_decay=float(train_cfg["weight_decay"])
    )
    epochs, updates_per_epoch = _resolve_training_schedule(
        train_cfg, smoke, probe, max_optimizer_steps
    )
    sampler_cfg = dataset_cfg["sampler"]
    if smoke:
        classes_per_microbatch = min(2, num_classes)
        anchors_per_class = 1
        accumulation = 1
    else:
        classes_per_microbatch = int(sampler_cfg["classes_per_microbatch"])
        anchors_per_class = int(sampler_cfg["anchors_per_class"])
        accumulation = int(sampler_cfg["gradient_accumulation"])
    if smoke:
        loader_workers = 0
    elif num_workers_override is not None:
        loader_workers = int(num_workers_override)
    else:
        loader_workers = int(io_cfg.get("training_workers", train_cfg.get("num_workers", 0)))
    if loader_workers < 0:
        raise ValueError("num_workers must be non-negative")
    prefetch_factor = int(io_cfg.get("prefetch_factor", 2))
    if prefetch_factor <= 0:
        raise ValueError("prefetch_factor must be positive")
    microbatches_per_epoch = updates_per_epoch * accumulation
    total_updates = epochs * updates_per_epoch
    warmup_updates = 0 if smoke else int(train_cfg["warmup_epochs"]) * int(train_cfg["optimizer_updates_per_epoch"])
    minimum_ratio = float(train_cfg["min_lr"]) / float(method_cfg["lr"])
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step: _lr_lambda(step, total_updates, warmup_updates, minimum_ratio),
    )
    amp_enabled = device.type == "cuda" and bool(config["runtime"].get("amp", True)) and not smoke
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)
    augmenter = RFAugment(config["augmentation"], dataset)

    summary_path = dataset_cfg["h5_path"].with_suffix(".summary.json")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    run_dir.mkdir(parents=True, exist_ok=True)
    public_config = {key: value for key, value in config.items() if not key.startswith("_")}
    atomic_yaml(run_dir / "resolved_config.yaml", public_config)
    environment = environment_report(device)
    environment["frozen_environment_deviations"] = deviations
    atomic_json(run_dir / "environment.json", environment)
    run_manifest = {
        "schema_version": "rfexp-run-v1",
        "status": "running",
        "dataset": dataset,
        "method": method,
        "seed": int(seed),
        "smoke": bool(smoke),
        "probe": bool(probe),
        "config": config["_config_path"],
        "config_sha256": sha256_file(PROJECT_ROOT / config["_config_path"]),
        "h5": Path(dataset_cfg["h5"]).as_posix(),
        "h5_recorded_sha256": summary["output_sha256"],
        "manifest": summary["manifest"],
        "manifest_sha256": summary["manifest_sha256"],
        "known_devices": metadata.known_devices,
        "epochs": epochs,
        "updates_per_epoch": updates_per_epoch,
        "gradient_accumulation": accumulation,
        "classes_per_microbatch": classes_per_microbatch,
        "anchors_per_class": anchors_per_class,
        "performance_io": {
            "h5_cache_mib": metadata.h5_cache_mib,
            "h5_cache_slots": metadata.h5_cache_slots,
            "loader_workers": loader_workers,
            "prefetch_factor": prefetch_factor if loader_workers > 0 else None,
            "persistent_workers": bool(loader_workers > 0),
            "batch_h5_read": True,
            "vectorized_circular_shift": True,
        },
        "profile_timing": bool(profile_timing),
        "probe_name": probe_name,
    }
    atomic_json(run_dir / "run_manifest.json", run_manifest)

    history: list[dict[str, Any]] = []
    global_update = 0
    started = time.perf_counter()
    timing = {
        "data_wait_seconds": 0.0,
        "forward_backward_seconds": 0.0,
        "optimizer_seconds": 0.0,
        "profiled_microbatches": 0,
    }
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    batch_sampler = BalancedPairBatchSampler(
        pair_dataset,
        classes_per_batch=classes_per_microbatch,
        anchors_per_class=anchors_per_class,
        batches_per_epoch=microbatches_per_epoch,
        seed=seed,
        epoch=0,
    )
    loader_arguments: dict[str, Any] = {
        "dataset": pair_dataset,
        "batch_sampler": batch_sampler,
        "num_workers": loader_workers,
        "pin_memory": bool(train_cfg.get("pin_memory", True)) and device.type == "cuda",
    }
    if loader_workers > 0:
        loader_arguments["prefetch_factor"] = prefetch_factor
        loader_arguments["persistent_workers"] = True
    loader = DataLoader(**loader_arguments)

    def synchronize_for_profile() -> None:
        if profile_timing and device.type == "cuda":
            torch.cuda.synchronize(device)

    for epoch in range(epochs):
        batch_sampler.set_epoch(epoch)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        epoch_metrics: list[dict[str, float]] = []
        iterator = iter(loader)
        for microbatch_index in range(len(batch_sampler)):
            wait_started = time.perf_counter()
            batch = next(iterator)
            if profile_timing:
                timing["data_wait_seconds"] += time.perf_counter() - wait_started
            synchronize_for_profile()
            compute_started = time.perf_counter()
            with torch.cuda.amp.autocast(enabled=amp_enabled):
                loss, metrics = _method_loss(method, model, batch, device, method_cfg, augmenter)
                scaled_loss = loss / float(accumulation)
            scaler.scale(scaled_loss).backward()
            synchronize_for_profile()
            if profile_timing:
                timing["forward_backward_seconds"] += time.perf_counter() - compute_started
                timing["profiled_microbatches"] += 1
            epoch_metrics.append(metrics)
            if (microbatch_index + 1) % accumulation == 0:
                synchronize_for_profile()
                optimizer_started = time.perf_counter()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(train_cfg["grad_clip"]))
                scale_before_step = float(scaler.get_scale())
                scaler.step(optimizer)
                scaler.update()
                scale_after_step = float(scaler.get_scale())
                optimizer.zero_grad(set_to_none=True)
                # GradScaler skips optimizer.step() when it detects non-finite
                # gradients. Advancing the scheduler in that case both emits a
                # misleading warning and consumes an LR step that never updated
                # model weights. A scale decrease is GradScaler's public signal
                # that the optimizer step was skipped.
                if scale_after_step >= scale_before_step:
                    scheduler.step()
                global_update += 1
                synchronize_for_profile()
                if profile_timing:
                    timing["optimizer_seconds"] += time.perf_counter() - optimizer_started
        row: dict[str, Any] = {"epoch": epoch + 1, "optimizer_updates": global_update}
        for key in epoch_metrics[0]:
            row[key] = sum(item[key] for item in epoch_metrics) / float(len(epoch_metrics))
        row["lr"] = float(optimizer.param_groups[0]["lr"])
        history.append(row)
        print(
            f"[train] dataset={dataset} method={method} seed={seed} epoch={epoch + 1}/{epochs} "
            f"loss={row['loss']:.5f} acc={row['accuracy']:.4f} updates={global_update}"
        )

    elapsed = time.perf_counter() - started
    worker_shutdown_started = time.perf_counter()
    shutdown_workers = getattr(iterator, "_shutdown_workers", None)
    if callable(shutdown_workers):
        shutdown_workers()
    del iterator
    del loader
    pair_dataset.close()
    worker_shutdown_seconds = time.perf_counter() - worker_shutdown_started
    checkpoint = {
        "schema_version": "rfexp-checkpoint-v1",
        "model_state": model.state_dict(),
        "method": method,
        "dataset": dataset,
        "seed": int(seed),
        "known_devices": metadata.known_devices,
        "model_config": config["model"],
        "method_config": method_cfg,
        "signal_length": metadata.signal_length,
        "final_optimizer_update": global_update,
    }
    atomic_torch_save(checkpoint_path, checkpoint)
    write_csv(run_dir / "train_metrics.csv", history)
    cost = {
        "parameters": parameter_count(model),
        "elapsed_seconds": elapsed,
        "optimizer_updates": global_update,
        "seconds_per_optimizer_update": elapsed / float(max(1, global_update)),
        "peak_cuda_memory_bytes": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0,
        "peak_cuda_memory_reserved_bytes": int(torch.cuda.max_memory_reserved(device)) if device.type == "cuda" else 0,
        "performance_io": run_manifest["performance_io"],
    }
    if profile_timing:
        timing["worker_shutdown_seconds"] = worker_shutdown_seconds
        measured = (
            timing["data_wait_seconds"]
            + timing["forward_backward_seconds"]
            + timing["optimizer_seconds"]
        )
        timing["unattributed_seconds"] = max(0.0, elapsed - measured)
        cost["profile_timing"] = timing
    atomic_json(run_dir / "cost.json", cost)
    run_manifest["status"] = "complete"
    run_manifest["checkpoint"] = checkpoint_path.relative_to(PROJECT_ROOT).as_posix()
    run_manifest["elapsed_seconds"] = elapsed
    atomic_json(run_dir / "run_manifest.json", run_manifest)
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Train frozen external RF benchmark methods.")
    parser.add_argument("--config", default="configs/experiment_v1.yaml")
    parser.add_argument("--dataset", required=True, choices=("drone", "robyns", "wisig"))
    parser.add_argument("--method", required=True, choices=METHODS)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--max-optimizer-steps", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--h5-cache-mib", type=int)
    parser.add_argument("--probe-name")
    parser.add_argument("--profile-timing", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--allow-environment-mismatch", action="store_true")
    args = parser.parse_args()
    run_dir = train(
        Path(args.config),
        args.dataset,
        args.method,
        args.seed,
        cpu=args.cpu,
        smoke=args.smoke,
        probe=args.probe,
        max_optimizer_steps=args.max_optimizer_steps,
        num_workers_override=args.num_workers,
        h5_cache_mib_override=args.h5_cache_mib,
        probe_name=args.probe_name,
        profile_timing=args.profile_timing,
        force=args.force,
        allow_environment_mismatch=args.allow_environment_mismatch,
    )
    print(f"[train] complete: {run_dir.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
