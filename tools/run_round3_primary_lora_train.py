from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import os
import platform
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score
from torch import nn
from torch.nn import functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DZZ_DATASET_ROOT = (PROJECT_ROOT.parent / "DZZ" / "dataset").resolve()
for _p in (str(PROJECT_ROOT), str(DZZ_DATASET_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from radar_rffi_sim.src.lora_legacy_models import build_lora_legacy_model  # noqa: E402
from radar_rffi_sim.src.lora_multiview_data import (  # noqa: E402
    DEFAULT_DEVICE_SPLITS,
    PacketPlan,
    train_views_for_heldout,
)
from radar_rffi_sim.src.lora_multiview_eval import (  # noqa: E402
    _norm_rows,
    build_prototypes,
    fit_embedding_score_stats,
    predict_with_prototypes,
    score_embeddings,
    score_logits,
)
from radar_rffi_sim.src.lora_multiview_train import (  # noqa: E402
    pair_view_weighted_supcon,
    prototype_margin_loss,
    supervised_contrastive,
)
from radar_rffi_sim.src.rf_augment import RFAugment  # noqa: E402
from tools.run_round3_t02_t03_frozen_eval import (  # noqa: E402
    HELDOUT_VIEWS,
    SEEDS,
    SOURCE_VIEWS,
    SPLITS,
    STRESS_VIEWS,
    _aupr,
    _auroc,
    _bootstrap_ci,
    _eer,
    _fast_oscr,
    _forward_tensor,
    _fpr95,
    _gather_view_tensors,
    preload_lora_views,
)


OUTPUT_ROOTS: Dict[str, Path] = {
    "t04": PROJECT_ROOT / "artifacts" / "round3_r2" / "t04_aug_sens_v2",
    "t05": PROJECT_ROOT / "artifacts" / "round3_r2" / "t05_file_iso",
    "t06": PROJECT_ROOT / "artifacts" / "round3_r2" / "t06_logitnorm_primary",
}
SMOKE_ROOT = PROJECT_ROOT / "artifacts" / "round3_r2" / "_smoke"
PLAN = PacketPlan()

DEFAULT_METHOD_CFG: Dict[str, Any] = {
    "model": {
        "embedding_dim": 512,
        "head": "linear",
        "cosine_scale": 30.0,
        "input_norm": "instance_zscore",
        "frontend": {"enabled": False, "in_ch": 2, "base_dim": 64},
        "backend": {
            "arch": "ref_resnet",
            "base_dim": 64,
            "mixstyle": False,
            "mix_p_start": 0.0,
            "mix_p_min": 0.0,
            "mix_alpha": 0.4,
            "dropout": 0.3,
        },
    },
    "train": {
        "epochs": 200,
        "batch_size": 96,
        "samples_per_epoch": 4032,
        "lr": 3e-4,
        "min_lr": 1e-6,
        "weight_decay": 1e-4,
        "warmup_epochs": 10,
        "warmup_start_factor": 0.01,
        "grad_clip": 5.0,
    },
    "loss": {
        "w_supcon": 0.10,
        "w_proto_margin": 0.05,
        "supcon_temperature": 0.07,
        "proto_margin_m": 0.1,
    },
    "pv_sipl": {
        "enabled": True,
        "ce_aug_weight": 0.5,
        "consistency_weight": 0.05,
        "temperature": 0.07,
        "w_same_view": 1.0,
        "w_cross_view": 1.5,
        "w_aug": 1.5,
        "w_cross_view_aug": 2.0,
        "include_aug_in_supcon": True,
        "apply_margin_to_aug": True,
        "augmentation": {
            "enabled": True,
            "power_normalize_after_aug": True,
            "phase_rotation": {"enabled": True, "p": 0.5, "phase_range": [-3.1415926, 3.1415926]},
            "amplitude_scaling": {"enabled": True, "p": 0.5, "scale_range": [0.85, 1.2]},
            "cfo": {"enabled": True, "p": 0.5, "cfo_range": [-0.01, 0.01]},
            "awgn": {"enabled": True, "p": 0.5, "snr_db_range": [18.0, 35.0]},
            "multipath": {"enabled": False, "p": 0.3, "max_taps": 3, "delay_max": 5, "decay": 0.5},
            "time_shift": {"enabled": True, "p": 0.3, "max_shift": 4},
        },
    },
}


def _rel(path: Path) -> str:
    return os.path.relpath(str(path.resolve()), str(PROJECT_ROOT.resolve())).replace("\\", "/")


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


def _seed_for(*parts: object) -> int:
    payload = "|".join([str(p) for p in parts]).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "little")


def _set_seed(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def _cyclic_val_view(heldout: str) -> str:
    """Deterministic cyclic source validation view distinct from heldout and residential."""
    idx = HELDOUT_VIEWS.index(heldout)
    return HELDOUT_VIEWS[(idx + 1) % len(HELDOUT_VIEWS)]


def _build_task_jobs(task: str) -> List[Dict[str, Any]]:
    jobs: List[Dict[str, Any]] = []
    if task == "t04":
        for variant in ("a5_matched_full", "leaveout_awgn", "leaveout_shift"):
            for split_id in ("s1", "s2"):
                for heldout in HELDOUT_VIEWS:
                    jobs.append(
                        {
                            "task": "t04",
                            "variant": variant,
                            "split_id": split_id,
                            "heldout_view": heldout,
                            "seed": 42,
                        }
                    )
    elif task == "t05":
        for variant in ("A1_file_iso", "A2_file_iso", "A5_file_iso"):
            for heldout in HELDOUT_VIEWS:
                jobs.append(
                    {
                        "task": "t05",
                        "variant": variant,
                        "split_id": "s0",
                        "heldout_view": heldout,
                        "seed": 42,
                    }
                )
    elif task == "t06":
        for split_id in SPLITS:
            for heldout in HELDOUT_VIEWS:
                for seed in SEEDS:
                    jobs.append(
                        {
                            "task": "t06",
                            "variant": "logitnorm_tau004",
                            "split_id": split_id,
                            "heldout_view": heldout,
                            "seed": int(seed),
                        }
                    )
    else:
        raise ValueError("Unsupported task: {}".format(task))
    return jobs


def _variant_method_cfg(task: str, variant: str, train_views: Sequence[str]) -> Dict[str, Any]:
    cfg = copy.deepcopy(DEFAULT_METHOD_CFG)
    cfg["pv_sipl"]["view_vocab"] = list(train_views)
    if task == "t04":
        cfg["name"] = variant
        cfg["method_type"] = "aopl_full"
        if variant == "leaveout_awgn":
            cfg["pv_sipl"]["augmentation"]["awgn"]["enabled"] = False
        elif variant == "leaveout_shift":
            cfg["pv_sipl"]["augmentation"]["time_shift"]["enabled"] = False
        elif variant != "a5_matched_full":
            raise ValueError("Unknown t04 variant: {}".format(variant))
    elif task == "t05":
        cfg["name"] = variant
        cfg["method_type"] = "aopl_full"
        if variant == "A1_file_iso":
            cfg["pv_sipl"]["enabled"] = False
        elif variant == "A2_file_iso":
            cfg["pv_sipl"]["enabled"] = True
            cfg["pv_sipl"]["consistency_weight"] = 0.0
            cfg["pv_sipl"]["include_aug_in_supcon"] = False
            cfg["pv_sipl"]["apply_margin_to_aug"] = False
        elif variant == "A5_file_iso":
            cfg["pv_sipl"]["enabled"] = True
        else:
            raise ValueError("Unknown t05 variant: {}".format(variant))
    elif task == "t06":
        cfg["name"] = "logitnorm_tau004"
        cfg["method_type"] = "logitnorm"
        cfg["pv_sipl"]["enabled"] = False
        cfg["loss"]["w_supcon"] = 0.0
        cfg["loss"]["w_proto_margin"] = 0.0
        cfg["loss"]["logitnorm_tau"] = 0.04
    return cfg


def _sample_epoch_pairs(
    ram_store: Mapping[Tuple[str, int], torch.Tensor],
    train_views: Sequence[str],
    known_devs: Sequence[int],
    label_map: Mapping[int, int],
    samples_per_epoch: int,
    batch_size: int,
    train_count: int,
    rng: np.random.Generator,
) -> List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[str], List[str]]]:
    """Generate balanced paired batches directly from RAM tensors."""
    n_views = len(train_views)
    n_devs = len(known_devs)
    n_batches = int(samples_per_epoch) // int(batch_size)
    batches: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[str], List[str]]] = []

    for b_idx in range(n_batches):
        xa_list: List[torch.Tensor] = []
        xb_list: List[torch.Tensor] = []
        y_list: List[int] = []
        va_list: List[str] = []
        vb_list: List[str] = []
        for i in range(batch_size):
            global_i = b_idx * batch_size + i
            dev = int(known_devs[global_i % n_devs])
            if n_views >= 2:
                v_pair = rng.choice(n_views, size=2, replace=False)
                va, vb = str(train_views[int(v_pair[0])]), str(train_views[int(v_pair[1])])
            else:
                va = vb = str(train_views[0])
            pos_a = int(rng.integers(0, train_count))
            pos_b = int(rng.integers(0, train_count))
            if va == vb and pos_b == pos_a:
                pos_b = (pos_b + 1) % train_count
            xa_list.append(ram_store[(va, dev)][pos_a])
            xb_list.append(ram_store[(vb, dev)][pos_b])
            y_list.append(int(label_map[dev]))
            va_list.append(va)
            vb_list.append(vb)
        batches.append(
            (
                torch.stack(xa_list, dim=0),
                torch.stack(xb_list, dim=0),
                torch.tensor(y_list, dtype=torch.long),
                va_list,
                vb_list,
            )
        )
    return batches


def _compute_batch_loss(
    model: nn.Module,
    xb_tuple: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[str], List[str]],
    device: torch.device,
    method_cfg: Mapping[str, Any],
    rf_aug: Optional[RFAugment],
    view_vocab: Mapping[str, int],
    amp: bool,
) -> Tuple[torch.Tensor, float, int]:
    """Compute exact training loss and return (loss, batch_acc, effective_forward_samples)."""
    x_a, x_b, y, view_a, view_b = xb_tuple
    x_a = x_a.to(device, non_blocking=True)
    x_b = x_b.to(device, non_blocking=True)
    y = y.to(device, non_blocking=True)
    bsz = int(y.shape[0])
    mtype = str(method_cfg["method_type"])
    pv_cfg = method_cfg["pv_sipl"]
    pv_enabled = bool(pv_cfg["enabled"])
    loss_cfg = method_cfg["loss"]

    with torch.cuda.amp.autocast(enabled=amp):
        z_a, logits_a = model(x_a)
        z_b, logits_b = model(x_b)
        fwd_count = 2 * bsz

        if mtype == "logitnorm":
            tau_ln = max(float(loss_cfg.get("logitnorm_tau", 0.04)), 1e-6)
            with torch.cuda.amp.autocast(enabled=False):
                la_f = logits_a.float()
                lb_f = logits_b.float()
                la_norm = la_f / (tau_ln * la_f.norm(p=2, dim=-1, keepdim=True).clamp_min(1e-7))
                lb_norm = lb_f / (tau_ln * lb_f.norm(p=2, dim=-1, keepdim=True).clamp_min(1e-7))
                loss = 0.5 * (F.cross_entropy(la_norm, y) + F.cross_entropy(lb_norm, y))
            acc = 0.5 * float(((logits_a.argmax(1) == y).float().mean() + (logits_b.argmax(1) == y).float().mean()).detach().cpu())
            return loss, acc, fwd_count

        loss_ce = 0.5 * (F.cross_entropy(logits_a, y) + F.cross_entropy(logits_b, y))
        total = loss_ce
        z_views = [z_a, z_b]
        label_views = [y, y]

        if pv_enabled:
            assert rf_aug is not None
            x_a_aug = rf_aug(x_a.float())
            x_b_aug = rf_aug(x_b.float())
            z_a_aug, logits_a_aug = model(x_a_aug)
            z_b_aug, logits_b_aug = model(x_b_aug)
            fwd_count += 2 * bsz
            loss_ce_aug = 0.5 * (F.cross_entropy(logits_a_aug, y) + F.cross_entropy(logits_b_aug, y))
            total = total + float(pv_cfg["ce_aug_weight"]) * loss_ce_aug
            z_views.extend([z_a_aug, z_b_aug])
            label_views.extend([y, y])

            cons_w = float(pv_cfg.get("consistency_weight", 0.0))
            if cons_w > 0.0:
                with torch.cuda.amp.autocast(enabled=False):
                    zn_a = F.normalize(z_a.float(), dim=1)
                    zn_b = F.normalize(z_b.float(), dim=1)
                    zn_aa = F.normalize(z_a_aug.float(), dim=1)
                    zn_ba = F.normalize(z_b_aug.float(), dim=1)
                    loss_cons = 0.5 * (
                        (1.0 - F.cosine_similarity(zn_a, zn_aa, dim=1)).mean()
                        + (1.0 - F.cosine_similarity(zn_b, zn_ba, dim=1)).mean()
                    )
                total = total + cons_w * loss_cons

        # SupCon & prototype margin kept in FP32 matching rfexp/losses.py
        with torch.cuda.amp.autocast(enabled=False):
            if pv_enabled and bool(pv_cfg.get("include_aug_in_supcon", True)):
                all_feat = torch.cat([t.float() for t in z_views], dim=0)
                all_lbl = torch.cat(label_views, dim=0)
                va_ids = torch.tensor([view_vocab.get(v, -1) for v in view_a], dtype=torch.long, device=device)
                vb_ids = torch.tensor([view_vocab.get(v, -1) for v in view_b], dtype=torch.long, device=device)
                all_views = torch.cat([va_ids, vb_ids, va_ids, vb_ids], dim=0)
                all_aug = torch.cat(
                    [
                        torch.zeros_like(y, dtype=torch.long),
                        torch.zeros_like(y, dtype=torch.long),
                        torch.ones_like(y, dtype=torch.long),
                        torch.ones_like(y, dtype=torch.long),
                    ],
                    dim=0,
                )
                loss_sc = pair_view_weighted_supcon(
                    all_feat,
                    all_lbl,
                    all_views,
                    all_aug,
                    temperature=float(pv_cfg["temperature"]),
                    w_same_view=float(pv_cfg["w_same_view"]),
                    w_cross_view=float(pv_cfg["w_cross_view"]),
                    w_aug=float(pv_cfg["w_aug"]),
                    w_cross_view_aug=float(pv_cfg["w_cross_view_aug"]),
                )
            else:
                loss_sc = supervised_contrastive(
                    torch.stack([z_a.float(), z_b.float()], dim=1),
                    y,
                    float(loss_cfg["supcon_temperature"]),
                )

            if pv_enabled and bool(pv_cfg.get("apply_margin_to_aug", True)):
                z_margin_stack = torch.stack([t.float() for t in z_views], dim=1)
            else:
                z_margin_stack = torch.stack([z_a.float(), z_b.float()], dim=1)
            loss_pm, _ = prototype_margin_loss(
                z_margin_stack,
                y,
                float(loss_cfg["proto_margin_m"]),
            )
            total = total + float(loss_cfg["w_supcon"]) * loss_sc + float(loss_cfg["w_proto_margin"]) * loss_pm

    acc = 0.5 * float(((logits_a.argmax(1) == y).float().mean() + (logits_b.argmax(1) == y).float().mean()).detach().cpu())
    return total, acc, fwd_count


def _evaluate_trained_model(
    model: nn.Module,
    ram_store: Mapping[Tuple[str, int], torch.Tensor],
    split_id: str,
    heldout: str,
    val_views: Sequence[str],
    val_offset: int,
    val_count: int,
    device: torch.device,
    eval_batch_size: int,
) -> Dict[str, Any]:
    """Evaluate trained model on Main + all 5 Stress views using both prototype cosine and native classifier scorers."""
    model.eval()
    split_cfg = DEFAULT_DEVICE_SPLITS[split_id]
    known_devs = [int(d) for d in split_cfg["known"]]
    unknown_devs = [int(d) for d in split_cfg["unknown"]]
    label_map = {int(dev): idx for idx, dev in enumerate(sorted(known_devs))}

    # Prototypes from residential 160..199
    xp, yp_dev = _gather_view_tensors(ram_store, "residential", known_devs, PLAN.proto_offset, PLAN.proto_count)
    yp_idx = np.asarray([label_map[int(d)] for d in yp_dev], dtype=np.int64)
    zp_raw, _ = _forward_tensor(model, xp, device, eval_batch_size)
    rank_classes, rank_protos = build_prototypes(_norm_rows(zp_raw), yp_idx)
    emb_stats = fit_embedding_score_stats(zp_raw, yp_idx)

    # Known validation scores (for q05 threshold)
    val_xs: List[torch.Tensor] = []
    for vv in val_views:
        xv, _ = _gather_view_tensors(ram_store, vv, known_devs, val_offset, val_count)
        val_xs.append(xv)
    zv_raw, lv = _forward_tensor(model, torch.cat(val_xs, dim=0), device, eval_batch_size)
    val_cos = score_embeddings(zv_raw, emb_stats)["prototype_cosine"].astype(np.float64)
    val_logits = score_logits(lv)
    tau_cos = float(np.quantile(val_cos, 0.05))
    tau_native = {k: float(np.quantile(v.astype(np.float64), 0.05)) for k, v in val_logits.items()}

    # Unseen 50-packet enrollment prototypes
    xe, ye_dev = _gather_view_tensors(ram_store, "residential", unknown_devs, 0, PLAN.unseen_enroll_count)
    ze_raw, _ = _forward_tensor(model, xe, device, eval_batch_size)
    enr_classes, enr_protos = build_prototypes(_norm_rows(ze_raw), ye_dev)

    query_specs: List[Tuple[str, str]] = [("Main", heldout)] + [("Stress:" + sv, sv) for sv in STRESS_VIEWS]
    out: Dict[str, Any] = {"tau_cosine_q05": tau_cos, "views": {}}

    for tag, qv in query_specs:
        xk, yk_dev = _gather_view_tensors(ram_store, qv, known_devs, 0, PLAN.heldout_query_count)
        xu, yu_dev = _gather_view_tensors(ram_store, qv, unknown_devs, 0, PLAN.heldout_query_count)
        zk_raw, lk = _forward_tensor(model, xk, device, eval_batch_size)
        zu_raw, lu = _forward_tensor(model, xu, device, eval_batch_size)

        yk_idx = np.asarray([label_map[int(d)] for d in yk_dev], dtype=np.int64)
        closed_preds = np.argmax(lk, axis=1)
        closed_corr = closed_preds == yk_idx

        zk_norm = _norm_rows(zk_raw)
        zu_norm = _norm_rows(zu_raw)
        pred_idx, rank_k = predict_with_prototypes(zk_norm, rank_classes, rank_protos)
        _, rank_u = predict_with_prototypes(zu_norm, rank_classes, rank_protos)
        proto_corr = pred_idx == yk_idx

        op_k = score_embeddings(zk_raw, emb_stats)["prototype_cosine"].astype(np.float64)
        op_u = score_embeddings(zu_raw, emb_stats)["prototype_cosine"].astype(np.float64)

        pred_enr, _ = predict_with_prototypes(zu_norm, enr_classes, enr_protos)
        enr_acc = float(accuracy_score(yu_dev, pred_enr))

        cos_metrics = {
            "closed_set_target_acc": float(np.mean(closed_corr)),
            "prototype_known_acc": float(np.mean(proto_corr)),
            "open_set_AUROC": _auroc(rank_k.astype(np.float64), rank_u.astype(np.float64)),
            "open_set_AUPR": _aupr(rank_k.astype(np.float64), rank_u.astype(np.float64)),
            "open_set_FPR95": _fpr95(rank_k.astype(np.float64), rank_u.astype(np.float64)),
            "open_set_EER": _eer(rank_k.astype(np.float64), rank_u.astype(np.float64)),
            "OSCR": _fast_oscr(rank_k.astype(np.float64), proto_corr, rank_u.astype(np.float64)),
            "registered_TAR_q05": float(np.mean(op_k >= tau_cos)),
            "unauthorized_FAR_q05": float(np.mean(op_u >= tau_cos)),
            "unseen_enrollment_acc": enr_acc,
        }

        native_scores_k = score_logits(lk)
        native_scores_u = score_logits(lu)
        native_metrics: Dict[str, Dict[str, float]] = {}
        for s_name in ("msp", "maxlogit", "energy"):
            sk = native_scores_k[s_name].astype(np.float64)
            su = native_scores_u[s_name].astype(np.float64)
            tau_s = tau_native[s_name]
            native_metrics[s_name] = {
                "known_acc": float(np.mean(closed_corr)),
                "open_set_AUROC": _auroc(sk, su),
                "open_set_AUPR": _aupr(sk, su),
                "open_set_FPR95": _fpr95(sk, su),
                "open_set_EER": _eer(sk, su),
                "OSCR": _fast_oscr(sk, closed_corr, su),
                "registered_TAR_q05": float(np.mean(sk >= tau_s)),
                "unauthorized_FAR_q05": float(np.mean(su >= tau_s)),
            }

        out["views"][tag] = {"prototype_cosine": cos_metrics, "native": native_metrics}

    return out


def run_one_job(
    job: Mapping[str, Any],
    ram_store: Mapping[Tuple[str, int], torch.Tensor],
    out_root: Path,
    device: torch.device,
    smoke: bool,
    amp: bool,
    eval_batch_size: int,
) -> Dict[str, Any]:
    task = str(job["task"])
    variant = str(job["variant"])
    split_id = str(job["split_id"])
    heldout = str(job["heldout_view"])
    seed = int(job["seed"])

    run_dir = out_root / variant / ("split_" + split_id) / ("heldout_" + heldout) / ("seed_{:03d}".format(seed))
    eval_path = run_dir / "eval.json"
    summary_path = run_dir / "summary.json"
    ckpt_path = run_dir / "final_model.pt"
    if (not smoke) and eval_path.exists() and summary_path.exists() and ckpt_path.exists():
        return json.loads(eval_path.read_text(encoding="utf-8"))

    _set_seed(seed)
    split_cfg = DEFAULT_DEVICE_SPLITS[split_id]
    known_devs = [int(d) for d in split_cfg["known"]]
    label_map = {int(dev): idx for idx, dev in enumerate(sorted(known_devs))}

    if task == "t05":
        # Capture-file-isolated roles:
        # Proto = residential (160..199); Val = cyclic source view (0..199); Train = remaining 4 source views (0..119)
        val_view = _cyclic_val_view(heldout)
        train_views = [v for v in HELDOUT_VIEWS if v not in {heldout, val_view}]
        val_views = [val_view]
        val_offset, val_count = 0, 200
    else:
        train_views = train_views_for_heldout(list(SOURCE_VIEWS), heldout)
        val_views = list(train_views)
        val_offset, val_count = PLAN.val_offset, PLAN.val_count

    method_cfg = _variant_method_cfg(task, variant, train_views)
    train_cfg = method_cfg["train"]
    epochs = 2 if smoke else int(train_cfg["epochs"])
    batch_size = 16 if smoke else int(train_cfg["batch_size"])
    samples_per_epoch = 2 * batch_size if smoke else int(train_cfg["samples_per_epoch"])

    model = build_lora_legacy_model(method_cfg, num_classes=len(label_map)).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg["lr"]),
        weight_decay=float(train_cfg["weight_decay"]),
    )
    warmup = 0 if smoke else int(train_cfg["warmup_epochs"])
    if warmup > 0 and epochs > warmup:
        scheduler: Any = torch.optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[
                torch.optim.lr_scheduler.LinearLR(
                    optimizer, start_factor=float(train_cfg["warmup_start_factor"]), total_iters=warmup
                ),
                torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer, T_max=max(1, epochs - warmup), eta_min=float(train_cfg["min_lr"])
                ),
            ],
            milestones=[warmup],
        )
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, epochs), eta_min=float(train_cfg["min_lr"])
        )

    use_amp = bool(amp and device.type == "cuda")
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    rf_aug = RFAugment(method_cfg["pv_sipl"]["augmentation"]) if method_cfg["pv_sipl"]["enabled"] else None
    view_vocab = {str(v): idx for idx, v in enumerate(train_views)}
    grad_clip = float(train_cfg["grad_clip"])

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t_start = time.time()
    total_forward_samples = 0
    last_loss = 0.0
    last_acc = 0.0

    for epoch in range(1, epochs + 1):
        model.train()
        # Share the raw-packet sampling schedule across the T04 arms.
        sample_arm = "matched" if task == "t04" else variant
        rng = np.random.default_rng(_seed_for(task, sample_arm, split_id, heldout, seed, epoch))
        batches = _sample_epoch_pairs(
            ram_store, train_views, known_devs, label_map, samples_per_epoch, batch_size, PLAN.train_count, rng
        )
        ep_losses: List[float] = []
        ep_accs: List[float] = []
        any_stepped = False
        for xb_tuple in batches:
            optimizer.zero_grad(set_to_none=True)
            loss, acc, fwd_n = _compute_batch_loss(model, xb_tuple, device, method_cfg, rf_aug, view_vocab, use_amp)
            total_forward_samples += int(fwd_n)
            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scale_before = float(scaler.get_scale())
            scaler.step(optimizer)
            scaler.update()
            if float(scaler.get_scale()) >= scale_before:
                any_stepped = True
            ep_losses.append(float(loss.detach().cpu()))
            ep_accs.append(float(acc))
        if any_stepped:
            scheduler.step()
        last_loss = float(np.mean(ep_losses))
        last_acc = float(np.mean(ep_accs))
        if epoch == 1 or epoch % 50 == 0 or epoch == epochs:
            print(
                "[{}|{}|{}|{}|s{}] epoch {}/{} loss={:.4f} acc={:.4f}".format(
                    task, variant, split_id, heldout, seed, epoch, epochs, last_loss, last_acc
                ),
                flush=True,
            )

    elapsed_sec = time.time() - t_start
    peak_mib = float(torch.cuda.max_memory_allocated(device)) / float(2**20) if device.type == "cuda" else 0.0

    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "method_cfg": method_cfg,
            "method": variant,
            "method_type": str(method_cfg["method_type"]),
            "num_classes": len(label_map),
            "label_map": label_map,
            "split_id": split_id,
            "heldout_view": heldout,
            "seed": seed,
            "checkpoint_kind": "final",
        },
        ckpt_path,
    )

    eval_payload = _evaluate_trained_model(
        model,
        ram_store,
        split_id,
        heldout,
        val_views,
        val_offset,
        val_count,
        device,
        eval_batch_size=eval_batch_size,
    )
    eval_record = {
        "task": task,
        "variant": variant,
        "split_id": split_id,
        "heldout_view": heldout,
        "seed": seed,
        "train_views": train_views,
        "val_views": val_views,
        "checkpoint": _rel(ckpt_path),
        **eval_payload,
    }
    summary_record = {
        "task": task,
        "variant": variant,
        "split_id": split_id,
        "heldout_view": heldout,
        "seed": seed,
        "epochs": epochs,
        "elapsed_sec": elapsed_sec,
        "elapsed_min": elapsed_sec / 60.0,
        "total_forward_samples": total_forward_samples,
        "peak_gpu_allocated_mib": peak_mib,
        "amp_enabled": use_amp,
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "final_train_loss": last_loss,
        "final_train_acc": last_acc,
        "train_views": train_views,
        "val_views": val_views,
    }
    _atomic_write_text(summary_path, json.dumps(summary_record, indent=2))
    _atomic_write_text(eval_path, json.dumps(eval_record, indent=2))
    return eval_record


def aggregate_task(task: str, out_root: Path, smoke: bool = False) -> None:
    """Aggregate completed runs for t04/t05/t06 into unit and summary CSV/JSON files."""
    eval_files = sorted(out_root.glob("*/split_*/heldout_*/seed_*/eval.json"))
    expected = {
        (job["variant"], job["split_id"], job["heldout_view"], int(job["seed"]))
        for job in (_build_task_jobs(task)[:1] if smoke else _build_task_jobs(task))
    }
    seen = set()
    for path in eval_files:
        rec = json.loads(path.read_text(encoding="utf-8"))
        key = (rec["variant"], rec["split_id"], rec["heldout_view"], int(rec["seed"]))
        if rec["task"] != task or key not in expected or key in seen:
            raise ValueError("Unexpected or duplicate result: {}".format(path))
        for name in ("summary.json", "final_model.pt"):
            companion = path.with_name(name)
            if not companion.is_file() or companion.stat().st_size <= 0:
                raise ValueError("Missing or empty companion: {}".format(companion))
        seen.add(key)
    if expected != seen:
        missing = sorted(expected - seen)
        raise ValueError("Missing {} jobs; examples: {}".format(len(missing), missing[:5]))

    unit_rows: List[Dict[str, Any]] = []
    for ep in eval_files:
        rec = json.loads(ep.read_text(encoding="utf-8"))
        sp = ep.parent / "summary.json"
        summ = json.loads(sp.read_text(encoding="utf-8")) if sp.exists() else {}
        base = {
            "task": rec["task"],
            "variant": rec["variant"],
            "split_id": rec["split_id"],
            "heldout_view": rec["heldout_view"],
            "seed": int(rec["seed"]),
            "elapsed_sec": float(summ.get("elapsed_sec", np.nan)),
            "total_forward_samples": int(summ.get("total_forward_samples", 0)),
        }
        # Main cosine
        unit_rows.append(
            {
                **base,
                "setting": "Main",
                "query_view": "heldout_" + rec["heldout_view"],
                "scorer": "prototype_cosine",
                **rec["views"]["Main"]["prototype_cosine"],
            }
        )
        # Main native (for t06)
        if task == "t06":
            for s_name, s_vals in rec["views"]["Main"]["native"].items():
                unit_rows.append(
                    {
                        **base,
                        "setting": "Main",
                        "query_view": "heldout_" + rec["heldout_view"],
                        "scorer": "native_" + s_name,
                        "closed_set_target_acc": s_vals["known_acc"],
                        "prototype_known_acc": s_vals["known_acc"],
                        "open_set_AUROC": s_vals["open_set_AUROC"],
                        "open_set_AUPR": s_vals["open_set_AUPR"],
                        "open_set_FPR95": s_vals["open_set_FPR95"],
                        "open_set_EER": s_vals["open_set_EER"],
                        "OSCR": s_vals["OSCR"],
                        "registered_TAR_q05": s_vals["registered_TAR_q05"],
                        "unauthorized_FAR_q05": s_vals["unauthorized_FAR_q05"],
                        "unseen_enrollment_acc": np.nan,
                    }
                )
        # Stress views
        for sv in STRESS_VIEWS:
            unit_rows.append(
                {
                    **base,
                    "setting": "Stress",
                    "query_view": sv,
                    "scorer": "prototype_cosine",
                    **rec["views"]["Stress:" + sv]["prototype_cosine"],
                }
            )
            if task == "t06":
                for s_name, s_vals in rec["views"]["Stress:" + sv]["native"].items():
                    unit_rows.append(
                        {
                            **base,
                            "setting": "Stress",
                            "query_view": sv,
                            "scorer": "native_" + s_name,
                            "closed_set_target_acc": s_vals["known_acc"],
                            "prototype_known_acc": s_vals["known_acc"],
                            "open_set_AUROC": s_vals["open_set_AUROC"],
                            "open_set_AUPR": s_vals["open_set_AUPR"],
                            "open_set_FPR95": s_vals["open_set_FPR95"],
                            "open_set_EER": s_vals["open_set_EER"],
                            "OSCR": s_vals["OSCR"],
                            "registered_TAR_q05": s_vals["registered_TAR_q05"],
                            "unauthorized_FAR_q05": s_vals["unauthorized_FAR_q05"],
                            "unseen_enrollment_acc": np.nan,
                        }
                    )

    _write_csv(out_root / ("{}_unit_detail.csv".format(task)), unit_rows)
    df = pd.DataFrame(unit_rows)
    metric_cols = [
        "closed_set_target_acc",
        "prototype_known_acc",
        "open_set_AUROC",
        "open_set_AUPR",
        "open_set_FPR95",
        "open_set_EER",
        "OSCR",
        "registered_TAR_q05",
        "unauthorized_FAR_q05",
    ]
    df_u = df.groupby(["variant", "setting", "scorer", "split_id", "heldout_view", "seed"], as_index=False)[metric_cols].mean()
    df_c = df_u.groupby(["variant", "setting", "scorer", "split_id", "heldout_view"], as_index=False)[metric_cols].mean()

    sum_rows: List[Dict[str, Any]] = []
    for (variant, setting, scorer), grp in df_c.groupby(["variant", "setting", "scorer"]):
        row_s: Dict[str, Any] = {
            "task": task,
            "variant": variant,
            "setting": setting,
            "scorer": scorer,
            "cluster_count": int(len(grp)),
        }
        for col in metric_cols:
            vals = grp[col].to_numpy(dtype=np.float64)
            if len(vals) >= 2 and np.all(np.isfinite(vals)):
                m, _, lo, hi = _bootstrap_ci(vals, 10000, _seed_for(task, variant, setting, scorer, col))
            else:
                m = float(np.mean(vals))
                lo = hi = m
            row_s[col + "_mean"] = m
            row_s[col + "_ci95_low"] = lo
            row_s[col + "_ci95_high"] = hi
        sum_rows.append(row_s)

    _write_csv(out_root / ("{}_summary.csv".format(task)), sum_rows)
    _atomic_write_text(out_root / ("{}_summary.json".format(task)), json.dumps(sum_rows, indent=2))
    if task == "t04" and not smoke:
        keys = ["setting", "scorer", "split_id", "heldout_view", "seed"]
        anchor = df_u[df_u["variant"] == "a5_matched_full"]
        paired_rows = []
        for variant in ("leaveout_awgn", "leaveout_shift"):
            arm = df_u[df_u["variant"] == variant].merge(
                anchor, on=keys, suffixes=("_arm", "_a5"), validate="one_to_one"
            )
            if len(arm) != len(anchor):
                raise ValueError("Incomplete T04 pairs for {}".format(variant))
            for _, row in arm.iterrows():
                paired_rows.append({
                    "variant": variant,
                    **{key: row[key] for key in keys},
                    **{"delta_" + m: float(row[m + "_arm"] - row[m + "_a5"]) for m in metric_cols},
                })
        _write_csv(out_root / "t04_paired_arm_minus_full_a5.csv", paired_rows)
    print("Aggregated {} -> {} summary rows.".format(task, len(sum_rows)))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 3 Primary LoRa runner for T04, T05, and T06.")
    parser.add_argument("--task", required=True, choices=("t04", "t05", "t06"))
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--aggregate-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_root = (SMOKE_ROOT / (args.task + "_gate_v2")) if args.smoke else OUTPUT_ROOTS[args.task]
    if args.aggregate_only:
        aggregate_task(args.task, out_root, smoke=args.smoke)
        return

    jobs = _build_task_jobs(args.task)
    if args.smoke:
        jobs = jobs[:1]
    else:
        jobs = [j for idx, j in enumerate(jobs) if (idx % int(args.num_shards)) == int(args.shard_index)]

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print("Preloading 12 LoRa HDF5 views into RAM...", flush=True)
    ram_store = preload_lora_views()
    print("Running {} jobs for {} on {} (shard {}/{})".format(
        len(jobs), args.task, torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        args.shard_index, args.num_shards
    ), flush=True)

    for j in jobs:
        run_one_job(
            j,
            ram_store,
            out_root,
            device,
            smoke=bool(args.smoke),
            amp=not args.no_amp,
            eval_batch_size=int(args.eval_batch_size),
        )

    if args.smoke or int(args.num_shards) == 1:
        aggregate_task(args.task, out_root, smoke=args.smoke)


if __name__ == "__main__":
    main()
