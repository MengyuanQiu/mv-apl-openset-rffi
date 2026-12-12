from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rfexp.config import load_config, resolved_dataset_config  # noqa: E402
from rfexp.data import BalancedPairBatchSampler, H5Metadata, PositivePairDataset  # noqa: E402
from rfexp.evaluate import (  # noqa: E402
    _class_means,
    _cosine_score,
    _domain_cases,
    _extract,
)
from rfexp.metrics import device_macro_metrics, open_set_metrics  # noqa: E402
from rfexp.models import ClosedSetModel, parameter_count  # noqa: E402
from rfexp.train import _lr_lambda, _resolve_training_schedule  # noqa: E402
from rfexp.utils import (  # noqa: E402
    atomic_json,
    configure_torch_runtime,
    environment_report,
    set_seed,
)


OUTPUT_ROOT = PROJECT_ROOT / "artifacts" / "round3_r2" / "t06_logitnorm_external"
SMOKE_ROOT = PROJECT_ROOT / "artifacts" / "round3_r2" / "_smoke" / "t06_external"
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "experiment_v1.yaml"
DATASETS: Tuple[str, ...] = ("drone", "robyns", "wisig")
SEEDS: Tuple[int, ...] = (42, 2024, 3407)
TAU_LN = 0.04


def _rel(path: Path) -> str:
    return os.path.relpath(str(path.resolve()), str(PROJECT_ROOT.resolve())).replace("\\", "/")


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


def _score_native_logits(logits: np.ndarray) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    preds = logits.argmax(axis=1).astype(np.int64)
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    probs = exp / (exp.sum(axis=1, keepdims=True) + 1e-12)
    return {
        "native_msp": (probs.max(axis=1).astype(np.float64), preds),
        "native_maxlogit": (logits.max(axis=1).astype(np.float64), preds),
        "native_energy": ((np.log(exp.sum(axis=1) + 1e-12) + logits.max(axis=1)).astype(np.float64), preds),
    }


def train_and_eval_one(
    config: Dict[str, Any],
    dataset: str,
    seed: int,
    out_root: Path,
    device: torch.device,
    smoke: bool,
    lr: float,
    tau_ln: float,
    no_amp: bool,
) -> Path:
    run_dir = out_root / dataset / "logitnorm_tau004" / ("seed_{}".format(int(seed)))
    metrics_path = run_dir / "metrics_by_domain.json"
    ckpt_path = run_dir / "final_model.pt"
    if (not smoke) and metrics_path.exists() and ckpt_path.exists():
        print("[t06-ext] skip completed: {}".format(_rel(run_dir)), flush=True)
        return run_dir

    configure_torch_runtime(config["runtime"], device)
    set_seed(seed)
    dataset_cfg = resolved_dataset_config(config, dataset)
    train_cfg = config["training"]
    io_cfg = dict(dataset_cfg.get("io", {}))
    metadata = H5Metadata(
        dataset_cfg["h5_path"],
        dataset,
        h5_cache_mib=int(io_cfg.get("h5_cache_mib", 1)),
        h5_cache_slots=int(io_cfg.get("h5_cache_slots", 521)),
    )
    pair_dataset = PositivePairDataset(metadata)
    num_classes = len(metadata.known_devices)

    model = ClosedSetModel(
        num_classes=num_classes,
        embedding_dim=int(config["model"]["embedding_dim"]),
        base_dim=int(config["model"]["base_dim"]),
        dropout=float(config["model"]["dropout"]),
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(lr),
        weight_decay=float(train_cfg["weight_decay"]),
    )

    if smoke:
        epochs, updates_per_epoch = 2, 4
        classes_per_microbatch = min(2, num_classes)
        anchors_per_class = 1
        accumulation = 1
        loader_workers = 0
    else:
        epochs, updates_per_epoch = _resolve_training_schedule(train_cfg, False, False, None)
        sampler_cfg = dataset_cfg["sampler"]
        classes_per_microbatch = int(sampler_cfg["classes_per_microbatch"])
        anchors_per_class = int(sampler_cfg["anchors_per_class"])
        accumulation = int(sampler_cfg["gradient_accumulation"])
        loader_workers = int(io_cfg.get("training_workers", train_cfg.get("num_workers", 0)))

    microbatches_per_epoch = updates_per_epoch * accumulation
    total_updates = epochs * updates_per_epoch
    warmup_updates = 0 if smoke else int(train_cfg["warmup_epochs"]) * int(train_cfg["optimizer_updates_per_epoch"])
    minimum_ratio = float(train_cfg["min_lr"]) / float(lr)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step: _lr_lambda(step, total_updates, warmup_updates, minimum_ratio),
    )

    amp_enabled = (device.type == "cuda") and bool(config["runtime"].get("amp", True)) and (not no_amp)
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)

    batch_sampler = BalancedPairBatchSampler(
        pair_dataset,
        classes_per_batch=classes_per_microbatch,
        anchors_per_class=anchors_per_class,
        batches_per_epoch=microbatches_per_epoch,
        seed=seed,
        epoch=0,
    )
    loader_kwargs: Dict[str, Any] = {
        "dataset": pair_dataset,
        "batch_sampler": batch_sampler,
        "num_workers": loader_workers,
        "pin_memory": bool(train_cfg.get("pin_memory", True)) and device.type == "cuda",
    }
    if loader_workers > 0:
        loader_kwargs["prefetch_factor"] = int(io_cfg.get("prefetch_factor", 2))
        loader_kwargs["persistent_workers"] = True
    loader = DataLoader(**loader_kwargs)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    global_update = 0
    last_loss = 0.0
    last_acc = 0.0

    for epoch in range(epochs):
        batch_sampler.set_epoch(epoch)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        ep_losses: List[float] = []
        ep_accs: List[float] = []
        iterator = iter(loader)
        for mb_idx in range(len(batch_sampler)):
            batch = next(iterator)
            x_a = batch["x_a"].to(device, non_blocking=True)
            x_b = batch["x_b"].to(device, non_blocking=True)
            labels = batch["y"].to(device, non_blocking=True)
            with torch.cuda.amp.autocast(enabled=amp_enabled):
                _, logits_a = model(x_a)
                _, logits_b = model(x_b)
                with torch.cuda.amp.autocast(enabled=False):
                    la_f = logits_a.float()
                    lb_f = logits_b.float()
                    la_norm = la_f / (float(tau_ln) * la_f.norm(p=2, dim=-1, keepdim=True).clamp_min(1e-7))
                    lb_norm = lb_f / (float(tau_ln) * lb_f.norm(p=2, dim=-1, keepdim=True).clamp_min(1e-7))
                    loss = 0.5 * (F.cross_entropy(la_norm, labels) + F.cross_entropy(lb_norm, labels))
                scaled_loss = loss / float(accumulation)
            scaler.scale(scaled_loss).backward()
            acc = 0.5 * float(
                ((logits_a.argmax(1) == labels).float().mean() + (logits_b.argmax(1) == labels).float().mean()).detach().cpu()
            )
            ep_losses.append(float(loss.detach().cpu()))
            ep_accs.append(acc)
            if (mb_idx + 1) % accumulation == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(train_cfg["grad_clip"]))
                s_before = float(scaler.get_scale())
                scaler.step(optimizer)
                scaler.update()
                if float(scaler.get_scale()) >= s_before:
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_update += 1
        last_loss = float(np.mean(ep_losses))
        last_acc = float(np.mean(ep_accs))
        if epoch in (0, 1) or (epoch + 1) % 50 == 0 or (epoch + 1) == epochs:
            print(
                "[t06-ext] dataset={} seed={} epoch={}/{} loss={:.4f} acc={:.4f}".format(
                    dataset, seed, epoch + 1, epochs, last_loss, last_acc
                ),
                flush=True,
            )

    # Persistent workers serve every epoch and are closed once, after the loop.
    shutdown = getattr(iterator, "_shutdown_workers", None)
    if callable(shutdown):
        shutdown()

    elapsed_sec = time.perf_counter() - started
    peak_bytes = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
    pair_dataset.close()

    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "dataset": dataset,
            "method": "logitnorm_tau004",
            "seed": int(seed),
            "tau_ln": float(tau_ln),
            "lr": float(lr),
            "known_devices": metadata.known_devices,
        },
        ckpt_path,
    )

    # Evaluate across frozen partitions & domain cases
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
        selected_groups: Dict[Tuple[str, str, str], List[int]] = {}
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

    eval_bs = 8 if smoke else int(config["evaluation"]["batch_size"][dataset])
    eval_workers = 0 if smoke else int(io_cfg.get("evaluation_workers", 0))
    grouped, infer_sec = _extract(model, metadata, selected_indices, device, eval_bs, eval_workers, include_native=True)

    proto_mask = grouped["partition"] == "prototype"
    val_mask = grouped["partition"] == "val"
    means = _class_means(grouped["features"][proto_mask], grouped["label"][proto_mask], num_classes)

    all_scores: Dict[str, Tuple[np.ndarray, np.ndarray]] = {"cosine": _cosine_score(grouped["features"], means)}
    all_scores.update(_score_native_logits(grouped["native_logits"]))

    quantile = float(config["evaluation"].get("threshold_known_quantile", 0.05))
    cases = _domain_cases(dataset, grouped)
    metrics_payload: Dict[str, Any] = {
        "schema_version": "round3-logitnorm-ext-v1",
        "dataset": dataset,
        "method": "logitnorm_tau004",
        "seed": int(seed),
        "tau_ln": float(tau_ln),
        "scorers": {},
    }
    for scorer, (scores, preds) in all_scores.items():
        tau_val = float(np.quantile(scores[val_mask], quantile))
        case_map: Dict[str, Any] = {}
        for case_name, known_mask, unknown_mask in cases:
            pooled = open_set_metrics(scores[known_mask], scores[unknown_mask], grouped["label"][known_mask], preds[known_mask], tau_val)
            macro = device_macro_metrics(
                scores[known_mask],
                scores[unknown_mask],
                grouped["device_id"][unknown_mask],
                grouped["label"][known_mask],
                preds[known_mask],
                tau_val,
            )
            case_map[case_name] = {"pooled": pooled, "device_macro": macro}
        metrics_payload["scorers"][scorer] = {"validation_threshold": tau_val, "cases": case_map}

    atomic_json(metrics_path, metrics_payload)
    atomic_json(
        run_dir / "cost.json",
        {
            "dataset": dataset,
            "method": "logitnorm_tau004",
            "seed": int(seed),
            "parameters": int(parameter_count(model)),
            "epochs": int(epochs),
            "optimizer_updates": int(global_update),
            "elapsed_seconds": float(elapsed_sec),
            "seconds_per_optimizer_update": float(elapsed_sec) / max(1, global_update),
            "peak_cuda_memory_bytes": int(peak_bytes),
            "evaluation_inference_seconds": float(infer_sec),
            "final_train_loss": last_loss,
            "final_train_acc": last_acc,
            "environment": environment_report(device),
        },
    )
    return run_dir


def aggregate_external(out_root: Path) -> None:
    """Aggregate external LogitNorm runs into domain-level and dataset-level summaries."""
    files = sorted(out_root.glob("*/logitnorm_tau004/seed_*/metrics_by_domain.json"))
    if not files:
        print("No metrics_by_domain.json under {}".format(out_root))
        return

    detail_rows: List[Dict[str, Any]] = []
    metric_keys = (
        "closed_macro_acc",
        "auroc",
        "fpr95",
        "eer",
        "oscr",
        "val_calibrated_tar",
        "val_calibrated_far",
    )
    for fp in files:
        payload = json.loads(fp.read_text(encoding="utf-8"))
        dataset = str(payload["dataset"])
        seed = int(payload["seed"])
        for scorer, s_obj in payload["scorers"].items():
            for case_name, c_obj in s_obj["cases"].items():
                dm = c_obj["device_macro"]
                row = {
                    "dataset": dataset,
                    "method": "logitnorm_tau004",
                    "seed": seed,
                    "scorer": scorer,
                    "case": case_name,
                    "is_background_case": int("background" in case_name),
                }
                for mk in metric_keys:
                    row[mk] = float(dm[mk])
                detail_rows.append(row)

    _write_csv(out_root / "t06_external_logitnorm_domain_detail.csv", detail_rows)
    df = pd.DataFrame(detail_rows)

    # Dataset-level equal-physical-case aggregate (exclude background RF from Drone physical average)
    df_phys = df[df["is_background_case"] == 0]
    per_seed = df_phys.groupby(["dataset", "method", "scorer", "seed"], as_index=False)[list(metric_keys)].mean()
    sum_rows: List[Dict[str, Any]] = []
    for (dataset, scorer), grp in per_seed.groupby(["dataset", "scorer"]):
        row_s: Dict[str, Any] = {
            "dataset": dataset,
            "method": "logitnorm_tau004",
            "scorer": scorer,
            "seed_count": int(len(grp)),
        }
        for mk in metric_keys:
            vals = grp[mk].to_numpy(dtype=np.float64)
            row_s[mk + "_mean"] = float(np.mean(vals))
            row_s[mk + "_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        sum_rows.append(row_s)

    _write_csv(out_root / "t06_external_logitnorm_summary.csv", sum_rows)
    atomic_json(out_root / "t06_external_logitnorm_summary.json", {"rows": sum_rows})
    print("Aggregated external LogitNorm -> {} summary rows.".format(len(sum_rows)))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 3 T06 External 3-Dataset LogitNorm runner.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--datasets", default="drone,robyns,wisig")
    parser.add_argument("--seeds", default="42,2024,3407")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--tau-ln", type=float, default=TAU_LN)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--aggregate-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_root = SMOKE_ROOT if args.smoke else OUTPUT_ROOT
    if args.aggregate_only:
        aggregate_external(out_root)
        return

    config = load_config(Path(args.config))
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    if args.smoke:
        ds_list = ["robyns"]
        seed_list = [42]
    else:
        ds_list = [d.strip() for d in args.datasets.split(",") if d.strip()]
        seed_list = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    for ds in ds_list:
        for sd in seed_list:
            train_and_eval_one(
                config=config,
                dataset=ds,
                seed=sd,
                out_root=out_root,
                device=device,
                smoke=bool(args.smoke),
                lr=float(args.lr),
                tau_ln=float(args.tau_ln),
                no_amp=bool(args.no_amp),
            )

    aggregate_external(out_root)


if __name__ == "__main__":
    main()
