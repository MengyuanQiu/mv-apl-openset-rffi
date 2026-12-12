from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REFERENCE_ROOT = (PROJECT_ROOT.parent / "DZZ/dataset").resolve()
if str(REFERENCE_ROOT) not in sys.path:
    sys.path.insert(0, str(REFERENCE_ROOT))

from radar_rffi_sim.src.baseline_common import load_yaml, resolve_path, seed_worker, set_global_seed  # noqa: E402
from radar_rffi_sim.src.lora_legacy_models import LoRaLegacyModel  # noqa: E402
from radar_rffi_sim.src.lora_multiview_data import (  # noqa: E402
    EvalPacketDataset,
    LoRaMultiViewStore,
    PairTrainingDataset,
    get_device_splits,
    get_views,
    make_eval_rows,
    make_label_map,
    packet_plan_from_cfg,
    train_views_for_heldout,
)
from radar_rffi_sim.src.lora_multiview_eval import extract_outputs  # noqa: E402
from rfexp.models import ARPLHead
from tools.run_round2_p3_scorer_decomposition import (
    METRICS,
    STRESS_VIEWS,
    _bootstrap,
    _class_means,
    _seed_for,
    _unit_rows,
    cluster_rows,
    metric_row,
    score_cosine,
    summary_rows,
)

SCHEMA = "round2-p3-arpl-style-v1"
CONFIG_RELATIVE = Path("configs/generated/round2_p3/primary_arpl_style_v1.yaml")
STRESS_CONFIG_RELATIVE = Path("configs/generated/round2_p3/primary_stress_v1.yaml")
MANIFEST_RELATIVE = Path("configs/generated/round2_p3/p3_2_arpl_style_manifest_v1.json")
P3_DETAIL_RELATIVE = Path("Article/revision_materials/round2_results/p3/round2_p3_scorer_decomposition_detail_v1.csv")
RESULT_ROOT_RELATIVE = Path("Article/revision_materials/round2_results/p3")
SPLITS = ("s0", "s1", "s2")
HELDOUT_VIEWS = ("A", "B", "C", "D", "E", "F")
SEEDS = (42, 2024, 3407)
SCORERS = ("native", "cosine")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _relative_text(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return (Path("..") / resolved.relative_to(PROJECT_ROOT.parent.resolve())).as_posix()


def _resolve_project_relative(value: str) -> Path:
    path = Path(value)
    if path.is_absolute():
        raise ValueError("Frozen project paths must remain relative: {}".format(value))
    return (PROJECT_ROOT / path).resolve()


def _atomic_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(value, encoding="utf-8")
    temporary.replace(path)


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    _atomic_text(path, json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        raise ValueError("Refusing to write empty CSV: {}".format(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _read_csv(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return [dict(row) for row in csv.DictReader(stream)]


def _loader(dataset: Any, batch_size: int, shuffle: bool, workers: int, seed: int) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    return DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=bool(shuffle),
        num_workers=int(workers),
        pin_memory=torch.cuda.is_available(),
        worker_init_fn=seed_worker,
        generator=generator,
        drop_last=False,
    )


class ARPLStyleLoRaModel(nn.Module):
    """Reference LoRa encoder with the validated reciprocal-point head."""

    def __init__(self, model_cfg: Mapping[str, Any], arpl_cfg: Mapping[str, Any], num_classes: int) -> None:
        super().__init__()
        legacy_model_cfg = dict(model_cfg)
        legacy_model_cfg["head"] = "linear"
        base = LoRaLegacyModel({"model": legacy_model_cfg}, int(num_classes))
        self.input_norm_mode = base.input_norm_mode
        self.input_norm = base.input_norm
        self.use_frontend = base.use_frontend
        self.frontend = base.frontend
        self.backend = base.backend
        self.head = ARPLHead(
            num_classes=int(num_classes),
            embedding_dim=int(model_cfg.get("embedding_dim", 512)),
            points_per_class=int(arpl_cfg.get("reciprocal_points_per_class", 1)),
            temperature=float(arpl_cfg.get("temperature", 1.0)),
            radius_init=float(arpl_cfg.get("radius_init", 0.0)),
        )

    def set_mix_p(self, probability: float) -> None:
        self.backend.set_mix_p(float(probability))

    def preprocess(self, x: torch.Tensor) -> torch.Tensor:
        if self.input_norm_mode == "instance_zscore":
            return self.input_norm(x)
        if self.input_norm_mode in {"none", "identity"}:
            return x
        raise ValueError("Unknown input_norm={}".format(self.input_norm_mode))

    def encode(self, x: torch.Tensor, normalize: bool = True) -> torch.Tensor:
        z = self.backend(self.frontend(self.preprocess(x)))
        return F.normalize(z, dim=1) if normalize else z

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.backend(self.frontend(self.preprocess(x)))
        return z, self.head(z)


def build_model(config: Mapping[str, Any], num_classes: int) -> ARPLStyleLoRaModel:
    return ARPLStyleLoRaModel(config["model"], config["arpl"], int(num_classes))


def validate_protocol(config: Mapping[str, Any], stress: Mapping[str, Any]) -> None:
    for name, cfg in (("ARPL", config), ("Stress", stress)):
        if Path(str(cfg["paths"]["source_root"])).is_absolute():
            raise ValueError("{} source_root must remain relative".format(name))
    if Path(str(config["paths"]["output_dir"])).is_absolute():
        raise ValueError("ARPL output_dir must remain relative")
    if config["data"]["device_splits"] != stress["data"]["device_splits"]:
        raise ValueError("ARPL and Stress identity splits differ")
    if config["data"]["packet_plan"] != stress["data"]["packet_plan"]:
        raise ValueError("ARPL and Stress packet plans differ")
    if tuple(config["splits"]) != SPLITS:
        raise ValueError("Unexpected ARPL split matrix")
    if tuple(str(value) for value in config["data"]["heldout_views"]) != HELDOUT_VIEWS:
        raise ValueError("Unexpected ARPL held-out views")
    if tuple(int(value) for value in config["seeds"]) != SEEDS:
        raise ValueError("Unexpected ARPL seeds")
    arpl = config["arpl"]
    if str(arpl.get("implementation_label")) != "ARPL-style controlled baseline":
        raise ValueError("The bounded ARPL-style label is mandatory")
    if bool(arpl.get("confusing_sample_generator", True)):
        raise ValueError("P3.2 must not claim or enable the complete ARPL generator")
    if int(arpl.get("reciprocal_points_per_class", 0)) != 1:
        raise ValueError("P3.2 freezes one reciprocal point per known class")
    if str(config["train"].get("sampler_mode")) != "random_view":
        raise ValueError("P3.2 freezes the paired random-view sampler")
    if bool(config["model"]["backend"].get("mixstyle", True)):
        raise ValueError("P3.2 must not enable MixStyle")
    for split_id, split in config["data"]["device_splits"].items():
        known = {int(value) for value in split["known"]}
        unknown = {int(value) for value in split["unknown"]}
        if known & unknown:
            raise ValueError("Known/unknown overlap in {}".format(split_id))


def _formal_environment_check(config: Mapping[str, Any]) -> Dict[str, Any]:
    runtime = config["runtime"]
    observed = {
        "python_major_minor": "{}.{}".format(sys.version_info.major, sys.version_info.minor),
        "python_full": platform.python_version(),
        "torch_version": str(torch.__version__),
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_runtime": str(torch.version.cuda),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "",
    }
    expected = {
        "python_major_minor": str(runtime["python_major_minor"]),
        "torch_version": str(runtime["torch_version"]),
        "cuda_runtime": str(runtime["cuda_runtime"]),
        "gpu_name_contains": str(runtime["gpu_name_contains"]),
    }
    checks = {
        "python": observed["python_major_minor"] == expected["python_major_minor"],
        "torch": observed["torch_version"] == expected["torch_version"],
        "cuda": observed["cuda_available"],
        "cuda_runtime": observed["cuda_runtime"] == expected["cuda_runtime"],
        "gpu": expected["gpu_name_contains"] in observed["gpu_name"],
    }
    if not all(checks.values()):
        raise RuntimeError("Formal P3.2 environment mismatch: expected={} observed={} checks={}".format(expected, observed, checks))
    return {"expected": expected, "observed": observed, "checks": checks}


def _run_dir(config_path: Path, config: Mapping[str, Any], split_id: str, heldout: str, seed: int, output_root: str) -> Path:
    if output_root:
        root_value = Path(output_root)
        if root_value.is_absolute():
            raise ValueError("--output-root must be project-relative")
        root = (PROJECT_ROOT / root_value).resolve()
    else:
        root = resolve_path(config["paths"]["output_dir"], config_path.parent)
    return root / "split_{}".format(split_id) / "heldout_{}".format(heldout) / "seed_{:03d}".format(int(seed))


def _validation_dataset(store: LoRaMultiViewStore, known: List[int], label_map: Mapping[int, int], train_views: Sequence[str], plan: Any, probe: bool) -> EvalPacketDataset:
    rows = []
    count = min(int(plan.val_count), 2) if probe else int(plan.val_count)
    for view in train_views:
        rows.extend(make_eval_rows(store, str(view), known, int(plan.val_offset), count))
    return EvalPacketDataset(store, rows, dict(label_map))


@torch.no_grad()
def _validation_metrics(model: nn.Module, loader: DataLoader, device: torch.device) -> Dict[str, float]:
    model.eval()
    losses, features, labels = [], [], []
    correct = total = 0
    for x, y, _ in loader:
        x = x.to(device, non_blocking=True)
        y_device = y.to(device, non_blocking=True)
        z, logits = model(x)
        losses.append(float(F.cross_entropy(logits, y_device).detach().cpu()))
        correct += int((logits.argmax(dim=1) == y_device).sum().detach().cpu())
        total += int(y_device.numel())
        features.append(F.normalize(z, dim=1).cpu().numpy())
        labels.append(y.numpy())
    z_all = np.concatenate(features, axis=0)
    y_all = np.concatenate(labels, axis=0)
    enroll, query = [], []
    for label in sorted(np.unique(y_all).tolist()):
        indices = np.flatnonzero(y_all == label)
        midpoint = len(indices) // 2
        if midpoint > 0 and midpoint < len(indices):
            enroll.append(indices[:midpoint])
            query.append(indices[midpoint:])
    proto_accuracy = float("nan")
    if enroll and query:
        enroll_index = np.concatenate(enroll)
        query_index = np.concatenate(query)
        classes, prototypes = _class_means(z_all[enroll_index], y_all[enroll_index])
        prediction, _ = score_cosine(z_all[query_index], classes, prototypes)
        proto_accuracy = float(np.mean(prediction == y_all[query_index]))
    return {"val_loss": float(np.mean(losses)), "val_acc": float(correct / max(total, 1)), "val_proto_accuracy": proto_accuracy}


def _atomic_checkpoint(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    torch.save(dict(payload), temporary)
    temporary.replace(path)


def _checkpoint_payload(model: nn.Module, config: Mapping[str, Any], split_id: str, heldout: str, seed: int, label_map: Mapping[int, int], epoch: int, selection_value: float, kind: str) -> Dict[str, Any]:
    return {
        "schema_version": SCHEMA,
        "implementation_label": "ARPL-style controlled baseline",
        "model_state": model.state_dict(),
        "model_cfg": config["model"],
        "arpl_cfg": config["arpl"],
        "num_classes": len(label_map),
        "label_map": {int(key): int(value) for key, value in label_map.items()},
        "split_id": split_id,
        "heldout_view": heldout,
        "seed": int(seed),
        "epoch": int(epoch),
        "selection_metric": str(config["train"]["selection_metric"]),
        "selection_value": float(selection_value),
        "checkpoint_kind": kind,
    }

def train_one(config_path: Path, stress_path: Path, split_id: str, heldout: str, seed: int, cpu: bool, force: bool, probe_steps: int, output_root: str) -> Path:
    config = load_yaml(config_path)
    stress = load_yaml(stress_path)
    validate_protocol(config, stress)
    if split_id not in SPLITS or heldout not in HELDOUT_VIEWS or int(seed) not in SEEDS:
        raise ValueError("Run is outside the frozen 3 x 6 x 3 matrix")
    formal = int(probe_steps) <= 0
    environment = _formal_environment_check(config) if formal else None
    if formal and cpu:
        raise ValueError("Formal P3.2 training is frozen to CUDA; --cpu is probe-only")
    run_dir = _run_dir(config_path, config, split_id, heldout, seed, output_root)
    final_path = run_dir / "final_model.pt"
    if final_path.exists() and not force:
        print("[p3.2] skip existing {}".format(_relative_text(final_path)), flush=True)
        return run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    set_global_seed(int(seed), deterministic=bool(config["runtime"].get("deterministic", False)))
    device = torch.device("cuda" if torch.cuda.is_available() and not cpu else "cpu")
    if not cpu and device.type != "cuda":
        raise RuntimeError("CUDA was requested but is unavailable")
    data_cfg = config["data"]
    split = get_device_splits(data_cfg)[split_id]
    known = [int(value) for value in split["known"]]
    unknown = [int(value) for value in split["unknown"]]
    label_map = make_label_map(known)
    views = get_views(data_cfg)
    train_views = train_views_for_heldout(list(views.keys()), heldout)
    plan = packet_plan_from_cfg(data_cfg)
    store = LoRaMultiViewStore(
        resolve_path(config["paths"]["source_root"], config_path.parent),
        views,
        normalize=str(data_cfg.get("normalize", "instance_zscore")),
    )
    try:
        train_cfg = config["train"]
        train_dataset = PairTrainingDataset(
            store,
            known,
            label_map,
            train_views,
            method=str(train_cfg["sampler_mode"]),
            packet_plan=plan,
            samples_per_epoch=int(train_cfg["samples_per_epoch"]),
            seed=int(seed),
        )
        workers = int(config["runtime"].get("num_workers", 0))
        train_loader = _loader(train_dataset, int(train_cfg["batch_size"]), False, workers, seed)
        val_loader = _loader(
            _validation_dataset(store, known, label_map, train_views, plan, not formal),
            int(config["eval"]["batch_size"]),
            False,
            workers,
            seed,
        )
        model = build_model(config, len(label_map)).to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=float(train_cfg["lr"]),
            weight_decay=float(train_cfg["weight_decay"]),
        )
        epochs = int(train_cfg["epochs"])
        warmup = int(train_cfg["warmup_epochs"])
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[
                torch.optim.lr_scheduler.LinearLR(
                    optimizer,
                    start_factor=float(train_cfg["warmup_start_factor"]),
                    total_iters=warmup,
                ),
                torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer,
                    T_max=max(1, epochs - warmup),
                    eta_min=float(train_cfg["min_lr"]),
                ),
            ],
            milestones=[warmup],
        )
        history = []
        best = -float("inf")
        best_epoch = 0
        updates = 0
        started = time.time()
        max_epochs = 1 if not formal else epochs
        checkpoint_epochs = {int(value) for value in train_cfg.get("checkpoint_epochs", [])}
        temperature = max(float(config["arpl"]["temperature"]), 1e-6)
        radius_weight = float(config["arpl"]["radius_weight"])
        for epoch in range(1, max_epochs + 1):
            model.train()
            losses, ce_losses, radius_losses, accuracies = [], [], [], []
            for x_a, x_b, labels, _, _ in train_loader:
                x_a = x_a.to(device, non_blocking=True)
                x_b = x_b.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                z_a, logits_a = model(x_a)
                z_b, logits_b = model(x_b)
                ce_loss = 0.5 * (
                    F.cross_entropy(logits_a / temperature, labels)
                    + F.cross_entropy(logits_b / temperature, labels)
                )
                radius_loss = 0.5 * (
                    model.head.radius_loss(z_a.float(), labels)
                    + model.head.radius_loss(z_b.float(), labels)
                )
                loss = ce_loss + radius_weight * radius_loss
                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite P3.2 loss")
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), float(train_cfg["grad_clip"]))
                optimizer.step()
                updates += 1
                losses.append(float(loss.detach().cpu()))
                ce_losses.append(float(ce_loss.detach().cpu()))
                radius_losses.append(float(radius_loss.detach().cpu()))
                accuracies.append(float((logits_a.argmax(dim=1) == labels).float().mean().detach().cpu()))
                if probe_steps > 0 and updates >= int(probe_steps):
                    break
            validation = _validation_metrics(model, val_loader, device)
            selection = float(validation["val_proto_accuracy"])
            row = {
                "epoch": epoch,
                "updates": updates,
                "lr": float(optimizer.param_groups[0]["lr"]),
                "train_loss": float(np.mean(losses)),
                "train_ce": float(np.mean(ce_losses)),
                "train_radius": float(np.mean(radius_losses)),
                "train_acc": float(np.mean(accuracies)),
                **validation,
            }
            history.append(row)
            _write_csv(run_dir / "history.csv", history)
            print(
                "[p3.2] split={} heldout={} seed={} epoch={}/{} loss={:.5f} val_proto={:.4f} updates={}".format(
                    split_id, heldout, seed, epoch, max_epochs, row["train_loss"], selection, updates
                ),
                flush=True,
            )
            if selection > best:
                best, best_epoch = selection, epoch
                _atomic_checkpoint(
                    run_dir / "best_model.pt",
                    _checkpoint_payload(model, config, split_id, heldout, seed, label_map, epoch, selection, "best"),
                )
            if formal and epoch in checkpoint_epochs:
                _atomic_checkpoint(
                    run_dir / "checkpoint_epoch_{:03d}.pt".format(epoch),
                    _checkpoint_payload(
                        model,
                        config,
                        split_id,
                        heldout,
                        seed,
                        label_map,
                        epoch,
                        selection,
                        "epoch_{:03d}".format(epoch),
                    ),
                )
            scheduler.step()
            if probe_steps > 0 and updates >= int(probe_steps):
                break
        final_epoch = int(history[-1]["epoch"])
        final_selection = float(history[-1]["val_proto_accuracy"])
        _atomic_checkpoint(
            final_path,
            _checkpoint_payload(model, config, split_id, heldout, seed, label_map, final_epoch, final_selection, "final"),
        )
        status = "PASS" if formal else "PROBE"
        _atomic_json(
            run_dir / "resolved_run.json",
            {
                "schema_version": SCHEMA,
                "status": status,
                "config": _relative_text(config_path),
                "split_id": split_id,
                "heldout_view": heldout,
                "seed": int(seed),
                "known_devices": known,
                "unknown_devices": unknown,
                "train_views": train_views,
                "device": str(device),
                "formal_environment": environment,
                "implementation_label": str(config["arpl"]["implementation_label"]),
                "confusing_sample_generator": False,
            },
        )
        _atomic_json(
            run_dir / "summary.json",
            {
                "schema_version": SCHEMA,
                "status": status,
                "split_id": split_id,
                "heldout_view": heldout,
                "seed": int(seed),
                "run_dir": _relative_text(run_dir),
                "best_epoch": best_epoch,
                "best_val_proto_accuracy": best,
                "final_epoch": final_epoch,
                "final_val_proto_accuracy": final_selection,
                "optimizer_updates": updates,
                "elapsed_sec": float(time.time() - started),
                "parameter_count": int(sum(parameter.numel() for parameter in model.parameters())),
            },
        )
    finally:
        store.close()
    return run_dir


def _load_checkpoint(path: Path, device: torch.device) -> Tuple[ARPLStyleLoRaModel, Dict[str, Any]]:
    checkpoint = torch.load(path, map_location=device)
    if checkpoint.get("schema_version") != SCHEMA:
        raise ValueError("Unexpected P3.2 checkpoint schema")
    model = build_model(
        {"model": checkpoint["model_cfg"], "arpl": checkpoint["arpl_cfg"]},
        int(checkpoint["num_classes"]),
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, checkpoint


def _extract(model: nn.Module, store: LoRaMultiViewStore, rows: Sequence[Mapping[str, Any]], label_map: Mapping[int, int], device: torch.device, batch_size: int, workers: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    dataset = EvalPacketDataset(store, list(rows), dict(label_map))
    features, logits, labels, _ = extract_outputs(model, dataset, device, batch_size, workers)
    return _unit_rows(features), np.asarray(logits, dtype=np.float64), np.asarray(labels, dtype=np.int64)

def evaluate_one(config_path: Path, stress_path: Path, checkpoint_path: Path, cpu: bool, force: bool, probe: bool) -> Path:
    config = load_yaml(config_path)
    stress = load_yaml(stress_path)
    validate_protocol(config, stress)
    device = torch.device("cuda" if torch.cuda.is_available() and not cpu else "cpu")
    model, checkpoint = _load_checkpoint(checkpoint_path, device)
    result_path = checkpoint_path.parent / "p3_2_eval.json"
    checkpoint_hash = _sha256(checkpoint_path)
    if result_path.exists() and not force:
        cached = json.loads(result_path.read_text(encoding="utf-8"))
        if cached.get("checkpoint_sha256") == checkpoint_hash:
            print("[p3.2] skip existing {}".format(_relative_text(result_path)), flush=True)
            return result_path
    split_id = str(checkpoint["split_id"])
    heldout = str(checkpoint["heldout_view"])
    seed = int(checkpoint["seed"])
    data_cfg = stress["data"]
    split = get_device_splits(data_cfg)[split_id]
    known = [int(value) for value in split["known"]]
    unknown = [int(value) for value in split["unknown"]]
    label_map = make_label_map(known)
    plan = packet_plan_from_cfg(data_cfg)
    views = get_views(data_cfg)
    train_views = train_views_for_heldout(list(get_views(config["data"]).keys()), heldout)
    workers = int(config["runtime"].get("num_workers", 0))
    batch_size = int(config["eval"]["batch_size"])
    proto_count = min(int(plan.proto_count), 2) if probe else int(plan.proto_count)
    val_count = min(int(plan.val_count), 2) if probe else int(plan.val_count)
    query_count = min(int(plan.heldout_query_count), 2) if probe else int(plan.heldout_query_count)
    store = LoRaMultiViewStore(
        resolve_path(stress["paths"]["source_root"], stress_path.parent),
        views,
        normalize=str(data_cfg.get("normalize", "instance_zscore")),
    )
    try:
        proto_rows = make_eval_rows(store, "residential", known, int(plan.proto_offset), proto_count)
        val_rows = []
        for view in train_views:
            val_rows.extend(make_eval_rows(store, view, known, int(plan.val_offset), val_count))
        proto_features, _, proto_labels = _extract(
            model, store, proto_rows, label_map, device, batch_size, workers
        )
        validation_features, validation_logits, _ = _extract(
            model, store, val_rows, label_map, device, batch_size, workers
        )
        classes, prototypes = _class_means(proto_features, proto_labels)
        _, validation_cosine = score_cosine(validation_features, classes, prototypes)
        validation_by_scorer = {
            "native": validation_logits.max(axis=1),
            "cosine": validation_cosine,
        }
        rows = []
        query_specs = [("Main", heldout)] + [("Stress", view) for view in STRESS_VIEWS]
        for setting, query_view in query_specs:
            known_rows = make_eval_rows(store, query_view, known, 0, query_count)
            unknown_rows = make_eval_rows(store, query_view, unknown, 0, query_count)
            known_features, known_logits, known_labels = _extract(
                model, store, known_rows, label_map, device, batch_size, workers
            )
            unknown_features, unknown_logits, _ = _extract(
                model, store, unknown_rows, {}, device, batch_size, workers
            )
            for scorer in SCORERS:
                if scorer == "native":
                    known_prediction = known_logits.argmax(axis=1)
                    known_scores = known_logits.max(axis=1)
                    unknown_scores = unknown_logits.max(axis=1)
                else:
                    known_prediction, known_scores = score_cosine(known_features, classes, prototypes)
                    _, unknown_scores = score_cosine(unknown_features, classes, prototypes)
                rows.append(
                    metric_row(
                        "ARPL",
                        scorer,
                        split_id,
                        seed,
                        heldout,
                        setting,
                        query_view,
                        known_labels,
                        known_prediction,
                        known_scores,
                        unknown_scores,
                        validation_by_scorer[scorer],
                        float(config["eval"]["validation_known_quantile"]),
                    )
                )
    finally:
        store.close()
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    result = {
        "schema_version": SCHEMA,
        "status": "PROBE" if probe else "PASS",
        "created_at_utc": _utc_now(),
        "checkpoint": _relative_text(checkpoint_path),
        "checkpoint_sha256": checkpoint_hash,
        "implementation_label": "ARPL-style controlled baseline",
        "split_id": split_id,
        "source_heldout_view": heldout,
        "seed": seed,
        "fit_contract": {
            "native_score": "maximum reciprocal-point logit",
            "cosine_score": "prototype cosine",
            "prototype_fit": "known residential prototype split only",
            "threshold_calibration": "known validation views only",
            "target_or_unknown_used_for_fit": False,
            "confusing_sample_generator": False,
        },
        "counts": {"prototype": len(proto_rows), "known_validation": len(val_rows), "rows": len(rows)},
        "rows": rows,
    }
    _atomic_json(result_path, result)
    print("[p3.2] evaluation complete {}".format(_relative_text(result_path)), flush=True)
    return result_path


def _paired_against_mvapl(rows: Sequence[Mapping[str, Any]], replicates: int) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    aggregate, detail = [], []
    comparisons = (
        ("MVAPL_cosine", "ARPL_native", "MV-APL cosine - ARPL-style native"),
        ("MVAPL_cosine", "ARPL_cosine", "MV-APL cosine - ARPL-style cosine"),
    )
    for setting in ("Main", "Stress"):
        clustered = cluster_rows(rows, setting)
        for primary, baseline, label in comparisons:
            keys = set(clustered.get(primary, {}))
            if keys != set(clustered.get(baseline, {})) or len(keys) != 54:
                raise ValueError("Unmatched {} clusters for {}".format(setting, label))
            ordered = sorted(keys)
            for metric, metric_label, higher_is_better in METRICS:
                primary_values = np.asarray(
                    [clustered[primary][key][metric] for key in ordered], dtype=np.float64
                )
                baseline_values = np.asarray(
                    [clustered[baseline][key][metric] for key in ordered], dtype=np.float64
                )
                raw = primary_values - baseline_values
                favorable = raw if higher_is_better else -raw
                raw_point, raw_low, raw_high = _bootstrap(
                    raw, replicates, _seed_for("p3.2", setting, label, metric, "raw")
                )
                fav_point, fav_low, fav_high = _bootstrap(
                    favorable, replicates, _seed_for("p3.2", setting, label, metric, "favorable")
                )
                aggregate.append(
                    {
                        "setting": setting,
                        "comparison": label,
                        "primary": primary,
                        "baseline": baseline,
                        "metric": metric,
                        "metric_label": metric_label,
                        "higher_is_better": int(higher_is_better),
                        "clusters": len(ordered),
                        "primary_mean": float(np.mean(primary_values)),
                        "baseline_mean": float(np.mean(baseline_values)),
                        "raw_delta": raw_point,
                        "raw_ci95_low": raw_low,
                        "raw_ci95_high": raw_high,
                        "favorable_delta": fav_point,
                        "favorable_ci95_low": fav_low,
                        "favorable_ci95_high": fav_high,
                        "favorable_win_rate": float(np.mean(favorable > 0.0)),
                        "favorable_ci_excludes_zero": int(fav_low > 0.0 or fav_high < 0.0),
                        "replicates": int(replicates),
                    }
                )
                for index, key in enumerate(ordered):
                    detail.append(
                        {
                            "setting": setting,
                            "comparison": label,
                            "split_id": key[0],
                            "seed": key[1],
                            "source_heldout_view": key[2],
                            "metric": metric,
                            "primary_value": float(primary_values[index]),
                            "baseline_value": float(baseline_values[index]),
                            "raw_delta": float(raw[index]),
                            "favorable_delta": float(favorable[index]),
                        }
                    )
    return aggregate, detail

def collect(config_path: Path, stress_path: Path, output_root: str, replicates: int) -> None:
    config = load_yaml(config_path)
    validate_protocol(config, load_yaml(stress_path))
    root = _run_dir(config_path, config, "s0", "A", 42, output_root).parents[2]
    result_paths = sorted(root.glob("split_*/heldout_*/seed_*/p3_2_eval.json"))
    if len(result_paths) != 54:
        raise ValueError("P3.2 collection requires 54 evaluations, found {}".format(len(result_paths)))
    rows, keys, checkpoint_hashes = [], set(), {}
    for path in result_paths:
        result = json.loads(path.read_text(encoding="utf-8"))
        if result.get("schema_version") != SCHEMA or result.get("status") != "PASS":
            raise ValueError("Invalid formal P3.2 result: {}".format(path))
        key = (str(result["split_id"]), str(result["source_heldout_view"]), int(result["seed"]))
        if key in keys:
            raise ValueError("Duplicate P3.2 cluster {}".format(key))
        keys.add(key)
        if len(result.get("rows", [])) != 12:
            raise ValueError("Expected 12 rows in {}".format(path))
        rows.extend(result["rows"])
        checkpoint = _resolve_project_relative(str(result["checkpoint"]))
        if _sha256(checkpoint) != result["checkpoint_sha256"]:
            raise ValueError("Checkpoint hash drift: {}".format(checkpoint))
        checkpoint_hashes[result["checkpoint"]] = result["checkpoint_sha256"]
    mvapl_rows = [
        row
        for row in _read_csv(PROJECT_ROOT / P3_DETAIL_RELATIVE)
        if str(row["method_scorer"]) == "MVAPL_cosine"
    ]
    combined = list(rows) + mvapl_rows
    summaries = summary_rows(combined)
    paired, deltas = _paired_against_mvapl(combined, int(replicates))
    result_root = PROJECT_ROOT / RESULT_ROOT_RELATIVE
    paths = [
        result_root / "round2_p3_2_arpl_style_detail_v1.csv",
        result_root / "round2_p3_2_arpl_style_summary_v1.csv",
        result_root / "round2_p3_2_arpl_style_paired_v1.csv",
        result_root / "round2_p3_2_arpl_style_cluster_deltas_v1.csv",
    ]
    for path, values in zip(paths, (rows, summaries, paired, deltas)):
        _write_csv(path, values)
    _atomic_json(
        result_root / "round2_p3_2_arpl_style_results_manifest_v1.json",
        {
            "schema_version": SCHEMA,
            "status": "PASS",
            "created_at_utc": _utc_now(),
            "formal_run_count": len(keys),
            "detail_rows": len(rows),
            "main_rows": sum(row["setting"] == "Main" for row in rows),
            "stress_rows": sum(row["setting"] == "Stress" for row in rows),
            "paired_bootstrap_replicates": int(replicates),
            "checkpoint_hashes": checkpoint_hashes,
            "output_hashes": {_relative_text(path): _sha256(path) for path in paths},
        },
    )
    print("[p3.2] formal collection PASS runs=54 rows={}".format(len(rows)), flush=True)


def _frozen_files() -> List[Path]:
    return [
        PROJECT_ROOT / CONFIG_RELATIVE,
        PROJECT_ROOT / STRESS_CONFIG_RELATIVE,
        PROJECT_ROOT / "tools/run_round2_p3_arpl_style.py",
        PROJECT_ROOT / "scripts/run_round2_p3_2.ps1",
        PROJECT_ROOT / "scripts/invoke_round2_p3_2_child.ps1",
        PROJECT_ROOT / "Article/revision_materials/round2_results/p3/p3_2_arpl_style_protocol_v1.md",
        REFERENCE_ROOT / "radar_rffi_sim/src/baseline_common.py",
        REFERENCE_ROOT / "radar_rffi_sim/src/lora_legacy_models.py",
        REFERENCE_ROOT / "radar_rffi_sim/src/lora_multiview_data.py",
        REFERENCE_ROOT / "radar_rffi_sim/src/lora_multiview_eval.py",
        PROJECT_ROOT / "rfexp/models.py",
        PROJECT_ROOT / P3_DETAIL_RELATIVE,
    ]


def freeze(config_path: Path, stress_path: Path, manifest_path: Path) -> None:
    config = load_yaml(config_path)
    validate_protocol(config, load_yaml(stress_path))
    files = _frozen_files()
    missing = [path for path in files if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing frozen P3.2 files: {}".format(missing))
    expected_runs = []
    for split_id in SPLITS:
        for heldout in HELDOUT_VIEWS:
            for seed in SEEDS:
                run_dir = _run_dir(config_path, config, split_id, heldout, seed, "")
                expected_runs.append(
                    {
                        "split_id": split_id,
                        "heldout_view": heldout,
                        "seed": seed,
                        "checkpoint": _relative_text(run_dir / "final_model.pt"),
                        "evaluation": _relative_text(run_dir / "p3_2_eval.json"),
                    }
                )
    manifest = {
        "schema_version": SCHEMA,
        "status": "FROZEN",
        "created_at_utc": _utc_now(),
        "implementation_label": "ARPL-style controlled baseline",
        "formal_run_count": len(expected_runs),
        "matrix": {"splits": list(SPLITS), "heldout_views": list(HELDOUT_VIEWS), "seeds": list(SEEDS)},
        "formal_environment": config["runtime"],
        "protocol_guards": {
            "unknown_training_access": False,
            "heldout_training_access": False,
            "stress_training_access": False,
            "confusing_sample_generator": False,
            "checkpoint_for_comparison": "final_model.pt",
            "paired_clusters": 54,
        },
        "frozen_file_hashes": {_relative_text(path): _sha256(path) for path in files},
        "expected_runs": expected_runs,
    }
    _atomic_json(manifest_path, manifest)
    print("[p3.2] freeze PASS runs={}".format(len(expected_runs)), flush=True)


def verify_manifest(manifest_path: Path) -> Dict[str, Any]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != SCHEMA or manifest.get("status") != "FROZEN":
        raise ValueError("Invalid P3.2 freeze manifest")
    if int(manifest.get("formal_run_count", 0)) != 54 or len(manifest.get("expected_runs", [])) != 54:
        raise ValueError("P3.2 manifest does not freeze 54 runs")
    for relative, expected in manifest["frozen_file_hashes"].items():
        path = _resolve_project_relative(relative)
        if _sha256(path) != expected:
            raise ValueError("P3.2 frozen file drift: {}".format(relative))
    print("[p3.2] manifest verification PASS", flush=True)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the frozen P3.2 ARPL-style primary control.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--train", action="store_true")
    mode.add_argument("--eval", action="store_true")
    mode.add_argument("--collect", action="store_true")
    mode.add_argument("--freeze", action="store_true")
    mode.add_argument("--verify", action="store_true")
    parser.add_argument("--config", default=str(CONFIG_RELATIVE))
    parser.add_argument("--stress-config", default=str(STRESS_CONFIG_RELATIVE))
    parser.add_argument("--manifest", default=str(MANIFEST_RELATIVE))
    parser.add_argument("--split-id", choices=SPLITS)
    parser.add_argument("--heldout-view", choices=HELDOUT_VIEWS)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--output-root", default="")
    parser.add_argument("--probe-steps", type=int, default=0)
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--bootstrap-replicates", type=int, default=10000)
    args = parser.parse_args()
    config_path = _resolve_project_relative(args.config)
    stress_path = _resolve_project_relative(args.stress_config)
    manifest_path = _resolve_project_relative(args.manifest)
    if args.freeze:
        freeze(config_path, stress_path, manifest_path)
    elif args.verify:
        verify_manifest(manifest_path)
    elif args.collect:
        verify_manifest(manifest_path)
        collect(config_path, stress_path, args.output_root, args.bootstrap_replicates)
    elif args.train:
        if args.split_id is None or args.heldout_view is None or args.seed is None:
            parser.error("--train requires --split-id, --heldout-view, and --seed")
        if args.probe_steps <= 0:
            verify_manifest(manifest_path)
        train_one(
            config_path,
            stress_path,
            args.split_id,
            args.heldout_view,
            int(args.seed),
            args.cpu,
            args.force,
            int(args.probe_steps),
            args.output_root,
        )
    else:
        if not args.checkpoint:
            parser.error("--eval requires --checkpoint")
        if not args.probe:
            verify_manifest(manifest_path)
        evaluate_one(
            config_path,
            stress_path,
            _resolve_project_relative(args.checkpoint),
            args.cpu,
            args.force,
            args.probe,
        )


if __name__ == "__main__":
    main()
