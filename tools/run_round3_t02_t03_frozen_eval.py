from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score, roc_curve

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DZZ_DATASET_ROOT = (PROJECT_ROOT.parent / "DZZ" / "dataset").resolve()
for _p in (str(PROJECT_ROOT), str(DZZ_DATASET_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from radar_rffi_sim.src.lora_multiview_data import (  # noqa: E402
    DEFAULT_DEVICE_SPLITS,
    LoRaMultiViewStore,
    PacketPlan,
    train_views_for_heldout,
)
from radar_rffi_sim.src.lora_multiview_eval import (  # noqa: E402
    _norm_rows,
    build_prototypes,
    fit_embedding_score_stats,
    load_model,
    predict_with_prototypes,
    score_embeddings,
)


LORA_SOURCE_ROOT = PROJECT_ROOT.parent / "LIvePool_LoRa_DataSet"
DZZ_RUNS_ROOT = (
    PROJECT_ROOT.parent
    / "DZZ"
    / "dataset"
    / "radar_rffi_sim"
    / "runs_lora_iotj"
    / "iotj_pv_sipl_causal_ablation_full"
)
A4C_RUNS_ROOT = (
    PROJECT_ROOT
    / "artifacts"
    / "checkpoints"
    / "A4C_raw_target_only_uniform"
)

PROTOCOL_ID = "r3_t02t03_locked_rank_q05_v2"
CACHE_ROOT = PROJECT_ROOT / "artifacts" / "round3_r2" / (PROTOCOL_ID + "_cache")
T02_OUT_DIR = PROJECT_ROOT / "artifacts" / "round3_r2" / "t02_frozen_eval"
T03_OUT_DIR = PROJECT_ROOT / "artifacts" / "round3_r2" / "t03_enrollment"


def _resolve_frozen_csv(filename: str) -> Path:
    public_path = PROJECT_ROOT / "results" / "frozen_benchmark" / filename
    if public_path.is_file():
        return public_path
    return PROJECT_ROOT / "Article" / "revision_materials" / "source_results" / filename


MAIN_CSV = _resolve_frozen_csv("primary_ablation_main_v1.csv")
STRESS_CSV = _resolve_frozen_csv("primary_ablation_stress_v1.csv")
T01_OSCR_CSV = PROJECT_ROOT / "artifacts" / "round3_r2" / "t01_stats" / "t01_a5_unit_oscr_audit.csv"

VIEW_PATHS: Dict[str, str] = {
    "residential": "Dataset/Test/dataset_residential.h5",
    "A": "Dataset/Test/channel_problem/A.h5",
    "B": "Dataset/Test/channel_problem/B.h5",
    "C": "Dataset/Test/channel_problem/C.h5",
    "D": "Dataset/Test/channel_problem/D.h5",
    "E": "Dataset/Test/channel_problem/E.h5",
    "F": "Dataset/Test/channel_problem/F.h5",
    "B_antenna": "Dataset/Test/channel_problem/B_antenna.h5",
    "F_antenna": "Dataset/Test/channel_problem/F_antenna.h5",
    "F_walk": "Dataset/Test/channel_problem/F_walk.h5",
    "moving_meeting_room": "Dataset/Test/channel_problem/moving_meeting_room.h5",
    "moving_office": "Dataset/Test/channel_problem/moving_office.h5",
}

SOURCE_VIEWS: Tuple[str, ...] = ("residential", "A", "B", "C", "D", "E", "F")
HELDOUT_VIEWS: Tuple[str, ...] = ("A", "B", "C", "D", "E", "F")
STRESS_VIEWS: Tuple[str, ...] = (
    "B_antenna",
    "F_antenna",
    "F_walk",
    "moving_meeting_room",
    "moving_office",
)
SPLITS: Tuple[str, ...] = ("s0", "s1", "s2")
SEEDS: Tuple[int, ...] = (42, 2024, 3407)

def build_method_specs(dzz_runs_root: Path, a4c_runs_root: Path) -> Dict[str, Tuple[str, Path]]:
    return {
        "A1": ("A1_sampler_matched_supcon_aopl", dzz_runs_root / "A1_sampler_matched_supcon_aopl"),
        "A2": ("A2_sampler_aug_ce_no_pos", dzz_runs_root / "A2_sampler_aug_ce_no_pos"),
        "A5": ("A5_mv_aug_positive_weighted", dzz_runs_root / "A5_mv_aug_positive_weighted"),
        "A4": ("A4_mv_aug_positive_uniform", dzz_runs_root / "A4_mv_aug_positive_uniform"),
        "A4C": ("A4C_raw_target_only_uniform", a4c_runs_root),
    }


METHOD_SPECS: Dict[str, Tuple[str, Path]] = build_method_specs(DZZ_RUNS_ROOT, A4C_RUNS_ROOT)

ENROLL_SIZES: Tuple[int, ...] = (1, 5, 10, 20, 50)
ENROLL_SUBSET_REPEATS = 10
BOOTSTRAP_REPLICATES = 10000
BOOTSTRAP_BASE_SEED = 20261205
PLAN = PacketPlan()


def _rel(path: Path) -> str:
    return os.path.relpath(str(path.resolve()), str(PROJECT_ROOT.resolve())).replace("\\", "/")


def _seed_for(*parts: object) -> int:
    payload = "|".join([str(BOOTSTRAP_BASE_SEED)] + [str(p) for p in parts]).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "little")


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
    fieldnames = list(rows[0].keys())
    with tmp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def _bootstrap_ci(values: np.ndarray, replicates: int, seed: int) -> Tuple[float, float, float, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or len(arr) == 0 or not np.all(np.isfinite(arr)):
        raise ValueError("Bootstrap input must be non-empty finite 1D vector")
    rng = np.random.RandomState(int(seed))
    idx = rng.randint(0, len(arr), size=(int(replicates), len(arr)))
    means = arr[idx].mean(axis=1)
    q = np.quantile(means, [0.025, 0.975])
    std = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    return float(np.mean(arr)), std, float(q[0]), float(q[1])


def _eer(known_scores: np.ndarray, unknown_scores: np.ndarray) -> float:
    labels = np.concatenate([np.ones(len(known_scores), dtype=np.int64), np.zeros(len(unknown_scores), dtype=np.int64)])
    scores = np.concatenate([known_scores, unknown_scores])
    fpr, tpr, _ = roc_curve(labels, scores)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fpr - fnr)))
    return float(0.5 * (fpr[idx] + fnr[idx]))


def _fast_oscr(
    known_scores: np.ndarray,
    known_correct: np.ndarray,
    unknown_scores: np.ndarray,
) -> float:
    """Tie-aware vectorized OSCR matching tools.compute_primary_oscr.open_set_classification_rate."""
    known = np.asarray(known_scores, dtype=np.float64)
    correct = np.asarray(known_correct, dtype=bool)
    unknown = np.asarray(unknown_scores, dtype=np.float64)
    if known.ndim != 1 or unknown.ndim != 1 or correct.shape != known.shape:
        raise ValueError("OSCR inputs must be aligned 1-D vectors")
    if len(known) == 0 or len(unknown) == 0:
        raise ValueError("OSCR requires non-empty known and unknown queries")
    if not np.all(np.isfinite(known)) or not np.all(np.isfinite(unknown)):
        raise ValueError("OSCR scores must be finite")

    scores = np.concatenate([known, unknown])
    is_unknown = np.concatenate([np.zeros(len(known), dtype=np.float64), np.ones(len(unknown), dtype=np.float64)])
    is_correct = np.concatenate([correct.astype(np.float64), np.zeros(len(unknown), dtype=np.float64)])

    order = np.argsort(-scores, kind="mergesort")
    s_sorted = scores[order]
    cum_u = np.cumsum(is_unknown[order]) / float(len(unknown))
    cum_k = np.cumsum(is_correct[order]) / float(len(known))

    # Keep only the final index of each distinct-score tie group (matches threshold >= t)
    group_ends = np.flatnonzero(np.diff(s_sorted) != 0.0)
    ends = np.concatenate([group_ends, np.array([len(s_sorted) - 1], dtype=np.int64)])
    fpr = np.concatenate([np.array([0.0]), cum_u[ends]])
    ccr = np.concatenate([np.array([0.0]), cum_k[ends]])
    if fpr[-1] < 1.0:
        fpr = np.concatenate([fpr, np.array([1.0])])
        ccr = np.concatenate([ccr, np.array([float(np.mean(correct))])])
    return float(np.clip(np.trapz(ccr, fpr), 0.0, 1.0))


def _fpr95(known_scores: np.ndarray, unknown_scores: np.ndarray) -> float:
    threshold = float(np.quantile(known_scores, 0.05))
    return float(np.mean(unknown_scores >= threshold))


def _auroc(known_scores: np.ndarray, unknown_scores: np.ndarray) -> float:
    labels = np.concatenate([np.ones(len(known_scores), dtype=np.int64), np.zeros(len(unknown_scores), dtype=np.int64)])
    scores = np.concatenate([known_scores, unknown_scores])
    return float(roc_auc_score(labels, scores))


def _aupr(known_scores: np.ndarray, unknown_scores: np.ndarray) -> float:
    labels = np.concatenate([np.ones(len(known_scores), dtype=np.int64), np.zeros(len(unknown_scores), dtype=np.int64)])
    scores = np.concatenate([known_scores, unknown_scores])
    return float(average_precision_score(labels, scores))


def preload_lora_views() -> Dict[Tuple[str, int], torch.Tensor]:
    """Load and instance-zscore normalize all 12 LoRa HDF5 views once into CPU RAM."""
    store = LoRaMultiViewStore(LORA_SOURCE_ROOT, VIEW_PATHS, normalize="instance_zscore")
    tensors: Dict[Tuple[str, int], torch.Tensor] = {}
    try:
        for view in VIEW_PATHS:
            for dev in range(31, 41):
                cnt = store.packet_count(view, dev)
                if cnt == 0:
                    continue
                arr = torch.stack([store.read(view, dev, pos) for pos in range(cnt)], dim=0)
                tensors[(view, dev)] = arr.contiguous()
    finally:
        store.close()
    return tensors


@torch.no_grad()
def _forward_tensor(
    model: torch.nn.Module,
    x_cpu: torch.Tensor,
    device: torch.device,
    batch_size: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run batched forward pass on preloaded CPU tensor, returning (raw_emb, logits)."""
    z_parts: List[np.ndarray] = []
    l_parts: List[np.ndarray] = []
    n = int(x_cpu.shape[0])
    for start in range(0, n, batch_size):
        xb = x_cpu[start : start + batch_size].to(device, non_blocking=True)
        z_raw, logits = model(xb)
        z_parts.append(z_raw.cpu().numpy())
        l_parts.append(logits.cpu().numpy())
    return np.concatenate(z_parts, axis=0), np.concatenate(l_parts, axis=0)


def _gather_view_tensors(
    ram_store: Mapping[Tuple[str, int], torch.Tensor],
    view: str,
    devices: Sequence[int],
    offset: int,
    count: int,
) -> Tuple[torch.Tensor, np.ndarray]:
    xs: List[torch.Tensor] = []
    ys: List[np.ndarray] = []
    for dev in devices:
        full = ram_store[(view, int(dev))]
        sub = full[offset : offset + count]
        xs.append(sub)
        ys.append(np.full(int(sub.shape[0]), int(dev), dtype=np.int64))
    return torch.cat(xs, dim=0), np.concatenate(ys, axis=0)


def _compute_view_eval(
    z_known_raw: np.ndarray,
    logits_known: np.ndarray,
    y_known_dev: np.ndarray,
    z_unknown_raw: np.ndarray,
    y_unknown_dev: np.ndarray,
    label_map: Mapping[int, int],
    rank_classes: np.ndarray,
    rank_protos: np.ndarray,
    emb_stats: Mapping[str, np.ndarray],
    tau_q05: float,
) -> Dict[str, Any]:
    """Evaluate T02 ranking, operating, OSCR, and per-device metrics for one query view."""
    y_known_idx = np.asarray([label_map[int(d)] for d in y_known_dev], dtype=np.int64)
    closed_preds = np.argmax(logits_known, axis=1)
    closed_acc = float(accuracy_score(y_known_idx, closed_preds))

    z_known_norm = _norm_rows(z_known_raw)
    z_unknown_norm = _norm_rows(z_unknown_raw)
    pred_idx, rank_known_scores = predict_with_prototypes(z_known_norm, rank_classes, rank_protos)
    _, rank_unknown_scores = predict_with_prototypes(z_unknown_norm, rank_classes, rank_protos)

    op_known_scores = score_embeddings(z_known_raw, dict(emb_stats))["prototype_cosine"].astype(np.float64)
    op_unknown_scores = score_embeddings(z_unknown_raw, dict(emb_stats))["prototype_cosine"].astype(np.float64)

    known_correct = pred_idx == y_known_idx
    rank_k = rank_known_scores.astype(np.float64)
    rank_u = rank_unknown_scores.astype(np.float64)

    summary = {
        "closed_set_target_acc": closed_acc,
        "prototype_known_acc": float(np.mean(known_correct)),
        "open_set_AUROC": _auroc(rank_k, rank_u),
        "open_set_AUPR": _aupr(rank_k, rank_u),
        "open_set_FPR95": _fpr95(rank_k, rank_u),
        "open_set_EER": _eer(rank_k, rank_u),
        "OSCR": _fast_oscr(rank_k, known_correct, rank_u),
        "registered_TAR_q05": float(np.mean(op_known_scores >= tau_q05)),
        "unauthorized_FAR_q05": float(np.mean(op_unknown_scores >= tau_q05)),
    }

    # Per-device breakdowns
    idx_to_dev = {v: int(k) for k, v in label_map.items()}
    pred_dev = np.asarray([idx_to_dev[int(i)] for i in pred_idx], dtype=np.int64)
    per_device_known: List[Dict[str, Any]] = []
    for dev in sorted(set(int(d) for d in y_known_dev)):
        m = y_known_dev == dev
        per_device_known.append(
            {
                "device_id": int(dev),
                "n_queries": int(np.sum(m)),
                "proto_acc": float(np.mean(pred_dev[m] == dev)),
                "tar_q05": float(np.mean(op_known_scores[m] >= tau_q05)),
                "rank_score_mean": float(np.mean(rank_k[m])),
            }
        )

    per_device_unknown: List[Dict[str, Any]] = []
    for dev in sorted(set(int(d) for d in y_unknown_dev)):
        m = y_unknown_dev == dev
        u_sub = rank_u[m]
        per_device_unknown.append(
            {
                "device_id": int(dev),
                "n_queries": int(np.sum(m)),
                "far_q05": float(np.mean(op_unknown_scores[m] >= tau_q05)),
                "auroc_vs_known": _auroc(rank_k, u_sub),
                "fpr95_vs_known": _fpr95(rank_k, u_sub),
                "rank_score_mean": float(np.mean(u_sub)),
            }
        )

    return {
        "summary": summary,
        "per_device_known": per_device_known,
        "per_device_unknown": per_device_unknown,
        "z_known_norm": z_known_norm,
        "z_unknown_norm": z_unknown_norm,
        "op_known_scores": op_known_scores,
        "op_unknown_scores": op_unknown_scores,
    }


def _compute_t03_enrollment_for_view(
    z_known_norm: np.ndarray,
    y_known_dev: np.ndarray,
    z_unknown_norm: np.ndarray,
    y_unknown_dev: np.ndarray,
    orig_rank_classes_dev: np.ndarray,
    orig_rank_protos: np.ndarray,
    enroll_norm_by_dev: Mapping[int, np.ndarray],
    locked_rank_tau_q05: float,
    split_id: str,
    heldout: str,
    seed: int,
) -> List[Dict[str, Any]]:
    """Run Protocols 4-Orig, Task 4A (10-bank), and Task 4B (6+2 vs 2) across K in ENROLL_SIZES."""
    unknown_devs = sorted(enroll_norm_by_dev.keys())
    known_devs = [int(d) for d in orig_rank_classes_dev]
    all10_classes = np.asarray(known_devs + unknown_devs, dtype=np.int64)
    z_all10 = np.concatenate([z_known_norm, z_unknown_norm], axis=0)
    y_all10 = np.concatenate([y_known_dev, y_unknown_dev], axis=0)
    is_old_mask = np.concatenate([np.ones(len(y_known_dev), dtype=bool), np.zeros(len(y_unknown_dev), dtype=bool)])
    is_new_mask = ~is_old_mask

    pair_combos = list(itertools.combinations(unknown_devs, 2))
    out_rows: List[Dict[str, Any]] = []

    for k in ENROLL_SIZES:
        repeats = 1 if k == 50 else ENROLL_SUBSET_REPEATS
        accum: Dict[str, List[float]] = {
            "orig4_new_acc": [],
            "t4a_all10_acc": [],
            "t4a_old6_acc": [],
            "t4a_new4_acc": [],
            "t4a_new_to_old_err": [],
            "t4a_old_to_new_err": [],
            "t4b_bank8_known_acc": [],
            "t4b_bank8_old6_acc": [],
            "t4b_bank8_new2_acc": [],
            "t4b_auroc": [],
            "t4b_fpr95": [],
            "t4b_eer": [],
            "t4b_oscr": [],
            "t4b_tar_all": [],
            "t4b_tar_old6": [],
            "t4b_tar_new2": [],
            "t4b_far_rem2": [],
            "t4b_correct_accept_all": [],
            "t4b_correct_accept_old6": [],
            "t4b_correct_accept_new2": [],
        }

        for rep in range(repeats):
            rng = np.random.RandomState(_seed_for("t03", split_id, heldout, seed, k, rep))
            new_protos_map: Dict[int, np.ndarray] = {}
            for dev in unknown_devs:
                pool = enroll_norm_by_dev[dev]
                if k == int(pool.shape[0]):
                    chosen = pool
                else:
                    idx = rng.choice(int(pool.shape[0]), size=int(k), replace=False)
                    chosen = pool[idx]
                p = chosen.mean(axis=0)
                p = p / (np.linalg.norm(p) + 1e-8)
                new_protos_map[dev] = p.astype(np.float32)

            new4_classes = np.asarray(unknown_devs, dtype=np.int64)
            new4_protos = np.stack([new_protos_map[d] for d in unknown_devs], axis=0)

            # Protocol 4-Orig: closed-set among 4 new devices
            pred_orig4, _ = predict_with_prototypes(z_unknown_norm, new4_classes, new4_protos)
            accum["orig4_new_acc"].append(float(np.mean(pred_orig4 == y_unknown_dev)))

            # Task 4A: full 10-device bank competition (6 old + 4 new)
            bank10_protos = np.concatenate([orig_rank_protos, new4_protos], axis=0)
            pred_10, _ = predict_with_prototypes(z_all10, all10_classes, bank10_protos)
            accum["t4a_all10_acc"].append(float(np.mean(pred_10 == y_all10)))
            accum["t4a_old6_acc"].append(float(np.mean(pred_10[is_old_mask] == y_all10[is_old_mask])))
            accum["t4a_new4_acc"].append(float(np.mean(pred_10[is_new_mask] == y_all10[is_new_mask])))
            accum["t4a_new_to_old_err"].append(float(np.mean(np.isin(pred_10[is_new_mask], known_devs))))
            accum["t4a_old_to_new_err"].append(float(np.mean(np.isin(pred_10[is_old_mask], unknown_devs))))

            # Task 4B: incremental open-set (enroll 2 -> 8 bank, retain 2 unknown), average across C(4,2)=6 splits
            c_vals: Dict[str, List[float]] = {
                "known_acc": [],
                "old6_acc": [],
                "new2_acc": [],
                "auroc": [],
                "fpr95": [],
                "eer": [],
                "oscr": [],
                "tar_all": [],
                "tar_old6": [],
                "tar_new2": [],
                "far_rem2": [],
                "correct_accept_all": [],
                "correct_accept_old6": [],
                "correct_accept_new2": [],
            }
            for enroll2 in pair_combos:
                enroll2_set = set(enroll2)
                rem2 = [d for d in unknown_devs if d not in enroll2_set]
                m_new2 = np.isin(y_unknown_dev, list(enroll2))
                m_rem2 = np.isin(y_unknown_dev, rem2)

                bank8_classes = np.asarray(known_devs + list(enroll2), dtype=np.int64)
                bank8_protos = np.concatenate(
                    [orig_rank_protos, np.stack([new_protos_map[d] for d in enroll2], axis=0)],
                    axis=0,
                )

                z_b8_known = np.concatenate([z_known_norm, z_unknown_norm[m_new2]], axis=0)
                y_b8_known = np.concatenate([y_known_dev, y_unknown_dev[m_new2]], axis=0)
                z_b8_unk = z_unknown_norm[m_rem2]

                pred_b8_k, sc_b8_k = predict_with_prototypes(z_b8_known, bank8_classes, bank8_protos)
                _, sc_b8_u = predict_with_prototypes(z_b8_unk, bank8_classes, bank8_protos)

                n_old = len(y_known_dev)
                k_corr = pred_b8_k == y_b8_known
                sc_k64 = sc_b8_k.astype(np.float64)
                sc_u64 = sc_b8_u.astype(np.float64)

                c_vals["known_acc"].append(float(np.mean(k_corr)))
                c_vals["old6_acc"].append(float(np.mean(k_corr[:n_old])))
                c_vals["new2_acc"].append(float(np.mean(k_corr[n_old:])))
                c_vals["auroc"].append(_auroc(sc_k64, sc_u64))
                c_vals["fpr95"].append(_fpr95(sc_k64, sc_u64))
                c_vals["eer"].append(_eer(sc_k64, sc_u64))
                c_vals["oscr"].append(_fast_oscr(sc_k64, k_corr, sc_u64))
                accepted = sc_k64 >= locked_rank_tau_q05
                correct_accepted = accepted & k_corr
                c_vals["tar_all"].append(float(np.mean(accepted)))
                c_vals["tar_old6"].append(float(np.mean(accepted[:n_old])))
                c_vals["tar_new2"].append(float(np.mean(accepted[n_old:])))
                c_vals["far_rem2"].append(float(np.mean(sc_u64 >= locked_rank_tau_q05)))
                c_vals["correct_accept_all"].append(float(np.mean(correct_accepted)))
                c_vals["correct_accept_old6"].append(float(np.mean(correct_accepted[:n_old])))
                c_vals["correct_accept_new2"].append(float(np.mean(correct_accepted[n_old:])))

            accum["t4b_bank8_known_acc"].append(float(np.mean(c_vals["known_acc"])))
            accum["t4b_bank8_old6_acc"].append(float(np.mean(c_vals["old6_acc"])))
            accum["t4b_bank8_new2_acc"].append(float(np.mean(c_vals["new2_acc"])))
            accum["t4b_auroc"].append(float(np.mean(c_vals["auroc"])))
            accum["t4b_fpr95"].append(float(np.mean(c_vals["fpr95"])))
            accum["t4b_eer"].append(float(np.mean(c_vals["eer"])))
            accum["t4b_oscr"].append(float(np.mean(c_vals["oscr"])))
            accum["t4b_tar_all"].append(float(np.mean(c_vals["tar_all"])))
            accum["t4b_tar_old6"].append(float(np.mean(c_vals["tar_old6"])))
            accum["t4b_tar_new2"].append(float(np.mean(c_vals["tar_new2"])))
            accum["t4b_far_rem2"].append(float(np.mean(c_vals["far_rem2"])))
            for name in ("correct_accept_all", "correct_accept_old6", "correct_accept_new2"):
                accum["t4b_" + name].append(float(np.mean(c_vals[name])))

        row: Dict[str, Any] = {
            "enroll_k": int(k), "subset_repeats": int(repeats),
            "threshold_policy": "source_q05_locked_rank_cosine_6_to_8",
            "locked_rank_tau_q05": float(locked_rank_tau_q05),
        }
        for key, vals in accum.items():
            row[key] = float(np.mean(vals))
        out_rows.append(row)

    return out_rows


def evaluate_single_unit(
    method_key: str,
    split_id: str,
    heldout: str,
    seed: int,
    ram_store: Mapping[Tuple[str, int], torch.Tensor],
    device: torch.device,
    batch_size: int,
    include_t03: bool,
) -> Dict[str, Any]:
    """Evaluate one frozen checkpoint on Main + all 5 Stress views (T02 and optional T03)."""
    method_name, method_dir = METHOD_SPECS[method_key]
    ckpt_path = method_dir / ("split_" + split_id) / ("heldout_" + heldout) / ("seed_{:03d}".format(seed)) / "final_model.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError("Missing checkpoint: {}".format(ckpt_path))

    model, ckpt = load_model(ckpt_path, device)
    split_cfg = DEFAULT_DEVICE_SPLITS[split_id]
    known_devs = [int(d) for d in split_cfg["known"]]
    unknown_devs = [int(d) for d in split_cfg["unknown"]]
    label_map = {int(dev): idx for idx, dev in enumerate(sorted(known_devs))}
    train_views = train_views_for_heldout(list(SOURCE_VIEWS), heldout)

    # 1. Prototypes & known validation threshold
    x_proto, y_proto_dev = _gather_view_tensors(ram_store, "residential", known_devs, PLAN.proto_offset, PLAN.proto_count)
    y_proto_idx = np.asarray([label_map[int(d)] for d in y_proto_dev], dtype=np.int64)
    z_proto_raw, _ = _forward_tensor(model, x_proto, device, batch_size)

    rank_classes_idx, rank_protos = build_prototypes(_norm_rows(z_proto_raw), y_proto_idx)
    idx_to_dev = {v: k for k, v in label_map.items()}
    rank_classes_dev = np.asarray([idx_to_dev[int(i)] for i in rank_classes_idx], dtype=np.int64)
    emb_stats = fit_embedding_score_stats(z_proto_raw, y_proto_idx)

    val_xs: List[torch.Tensor] = []
    for tv in train_views:
        xv, _ = _gather_view_tensors(ram_store, tv, known_devs, PLAN.val_offset, PLAN.val_count)
        val_xs.append(xv)
    z_val_raw, _ = _forward_tensor(model, torch.cat(val_xs, dim=0), device, batch_size)
    val_scores = score_embeddings(z_val_raw, emb_stats)["prototype_cosine"].astype(np.float64)
    tau_q05 = float(np.quantile(val_scores, 0.05))

    # T02 preserves the published operating scorer. T03 uses unit-normalized
    # support embeddings and must calibrate the old bank with that same scorer.
    locked_rank_tau_q05 = None
    if include_t03:
        _, val_rank_scores = predict_with_prototypes(
            _norm_rows(z_val_raw), rank_classes_dev, rank_protos
        )
        if not len(val_rank_scores) or not np.isfinite(val_rank_scores).all():
            raise ValueError("T03 requires finite, non-empty source validation scores")
        locked_rank_tau_q05 = float(np.quantile(val_rank_scores.astype(np.float64), 0.05))

    # 2. Enrollment embeddings (for T03)
    enroll_norm_by_dev: Dict[int, np.ndarray] = {}
    if include_t03:
        x_enr, y_enr_dev = _gather_view_tensors(ram_store, "residential", unknown_devs, 0, PLAN.unseen_enroll_count)
        z_enr_raw, _ = _forward_tensor(model, x_enr, device, batch_size)
        z_enr_norm = _norm_rows(z_enr_raw)
        for dev in unknown_devs:
            enroll_norm_by_dev[int(dev)] = z_enr_norm[y_enr_dev == dev]

    # 3. Main + 5 Stress query views
    view_results: Dict[str, Any] = {}
    t03_rows: List[Dict[str, Any]] = []
    query_specs: List[Tuple[str, str]] = [("Main", heldout)] + [("Stress:" + sv, sv) for sv in STRESS_VIEWS]

    for tag, q_view in query_specs:
        xk, yk_dev = _gather_view_tensors(ram_store, q_view, known_devs, 0, PLAN.heldout_query_count)
        xu, yu_dev = _gather_view_tensors(ram_store, q_view, unknown_devs, 0, PLAN.heldout_query_count)
        zk_raw, lk = _forward_tensor(model, xk, device, batch_size)
        zu_raw, _ = _forward_tensor(model, xu, device, batch_size)

        res = _compute_view_eval(
            zk_raw,
            lk,
            yk_dev,
            zu_raw,
            yu_dev,
            label_map,
            rank_classes_idx,
            rank_protos,
            emb_stats,
            tau_q05,
        )
        view_results[tag] = {
            "summary": res["summary"],
            "per_device_known": res["per_device_known"],
            "per_device_unknown": res["per_device_unknown"],
        }

        if include_t03:
            assert locked_rank_tau_q05 is not None
            enr_rows = _compute_t03_enrollment_for_view(
                res["z_known_norm"],
                yk_dev,
                res["z_unknown_norm"],
                yu_dev,
                rank_classes_dev,
                rank_protos,
                enroll_norm_by_dev,
                locked_rank_tau_q05,
                split_id,
                heldout,
                seed,
            )
            setting_lbl = "Main" if tag == "Main" else "Stress"
            stress_lbl = "heldout_" + heldout if tag == "Main" else tag.split(":", 1)[1]
            for r in enr_rows:
                t03_rows.append(
                    {
                        "method_key": method_key,
                        "method": method_name,
                        "setting": setting_lbl,
                        "query_view": stress_lbl,
                        "split_id": split_id,
                        "heldout_view": heldout,
                        "seed": int(seed),
                        **r,
                    }
                )

    del model
    return {
        "method_key": method_key,
        "method": method_name,
        "split_id": split_id,
        "heldout_view": heldout,
        "seed": int(seed),
        "checkpoint": _rel(ckpt_path),
        "tau_q05": tau_q05,
        "views": view_results,
        "t03_rows": t03_rows,
    }


def _aggregate_paired_18c(
    df_units: pd.DataFrame,
    comparisons: Sequence[Tuple[str, str, str]],
    metrics: Sequence[Tuple[str, str, bool]],
    setting_label: str,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Aggregate 54 units into 18 (split_id, heldout_view) clusters and run paired bootstrap."""
    metric_cols = [m[0] for m in metrics]
    c18 = df_units.groupby(["method_key", "split_id", "heldout_view"], as_index=False)[metric_cols].mean()

    rows: List[Dict[str, Any]] = []
    payload: Dict[str, Any] = {}
    for p_key, b_key, comp_label in comparisons:
        p18 = c18[c18["method_key"] == p_key].set_index(["split_id", "heldout_view"]).sort_index()
        b18 = c18[c18["method_key"] == b_key].set_index(["split_id", "heldout_view"]).sort_index()
        if len(p18) != 18 or not p18.index.equals(b18.index):
            raise ValueError("Expected 18 matched clusters for {} ({})".format(comp_label, setting_label))

        for col, m_label, higher_is_better in metrics:
            raw_d = (p18[col] - b18[col]).to_numpy(dtype=np.float64)
            fav_d = raw_d if higher_is_better else -raw_d
            r_mean, r_std, r_lo, r_hi = _bootstrap_ci(
                raw_d, BOOTSTRAP_REPLICATES, _seed_for("agg", setting_label, comp_label, col, "raw")
            )
            f_mean, _, f_lo, f_hi = _bootstrap_ci(
                fav_d, BOOTSTRAP_REPLICATES, _seed_for("agg", setting_label, comp_label, col, "fav")
            )
            row = {
                "setting": setting_label,
                "comparison": comp_label,
                "primary": p_key,
                "baseline": b_key,
                "metric": col,
                "metric_label": m_label,
                "higher_is_better": int(higher_is_better),
                "clusters": 18,
                "primary_mean": float(p18[col].mean()),
                "baseline_mean": float(b18[col].mean()),
                "raw_delta_mean": r_mean,
                "raw_cluster_std": r_std,
                "raw_ci95_low": r_lo,
                "raw_ci95_high": r_hi,
                "favorable_delta_mean": f_mean,
                "favorable_ci95_low": f_lo,
                "favorable_ci95_high": f_hi,
                "cluster_win_rate": float(np.mean(fav_d > 0.0)),
                "ci18_excludes_zero": int(f_lo > 0.0 or f_hi < 0.0),
            }
            rows.append(row)
            payload["{}|{}|{}".format(setting_label, comp_label, col)] = row
    return rows, payload


def aggregate_all_results(cached_units: Sequence[Mapping[str, Any]], methods: Sequence[str]) -> None:
    """Aggregate cached unit results into T02 and T03 CSV/JSON deliverables."""
    T02_OUT_DIR.mkdir(parents=True, exist_ok=True)
    T03_OUT_DIR.mkdir(parents=True, exist_ok=True)

    main_rows: List[Dict[str, Any]] = []
    stress_rows: List[Dict[str, Any]] = []
    dev_k_rows: List[Dict[str, Any]] = []
    dev_u_rows: List[Dict[str, Any]] = []
    t03_all_rows: List[Dict[str, Any]] = []

    for rec in cached_units:
        mkey = str(rec["method_key"])
        mname = str(rec["method"])
        split_id = str(rec["split_id"])
        heldout = str(rec["heldout_view"])
        seed = int(rec["seed"])

        # Main
        m_view = rec["views"]["Main"]
        main_rows.append(
            {
                "method_key": mkey,
                "method": mname,
                "split_id": split_id,
                "heldout_view": heldout,
                "seed": seed,
                "tau_q05": float(rec["tau_q05"]),
                **m_view["summary"],
            }
        )
        for dk in m_view["per_device_known"]:
            dev_k_rows.append({"setting": "Main", "stress_view": "heldout_" + heldout, "method_key": mkey, "method": mname, "split_id": split_id, "heldout_view": heldout, "seed": seed, **dk})
        for du in m_view["per_device_unknown"]:
            dev_u_rows.append({"setting": "Main", "stress_view": "heldout_" + heldout, "method_key": mkey, "method": mname, "split_id": split_id, "heldout_view": heldout, "seed": seed, **du})

        # Stress
        for sv in STRESS_VIEWS:
            s_view = rec["views"]["Stress:" + sv]
            stress_rows.append(
                {
                    "method_key": mkey,
                    "method": mname,
                    "split_id": split_id,
                    "heldout_view": heldout,
                    "stress_view": sv,
                    "seed": seed,
                    "tau_q05": float(rec["tau_q05"]),
                    **s_view["summary"],
                }
            )
            for dk in s_view["per_device_known"]:
                dev_k_rows.append({"setting": "Stress", "stress_view": sv, "method_key": mkey, "method": mname, "split_id": split_id, "heldout_view": heldout, "seed": seed, **dk})
            for du in s_view["per_device_unknown"]:
                dev_u_rows.append({"setting": "Stress", "stress_view": sv, "method_key": mkey, "method": mname, "split_id": split_id, "heldout_view": heldout, "seed": seed, **du})

        t03_all_rows.extend(rec.get("t03_rows", []))

    df_main = pd.DataFrame(main_rows)
    df_stress = pd.DataFrame(stress_rows)
    _write_csv(T02_OUT_DIR / "t02_unit_metrics_main.csv", main_rows)
    _write_csv(T02_OUT_DIR / "t02_unit_metrics_stress.csv", stress_rows)

    metric_specs = (
        ("closed_set_target_acc", "Closed ACC", True),
        ("prototype_known_acc", "Known ACC (Proto)", True),
        ("open_set_AUROC", "AUROC", True),
        ("open_set_AUPR", "AUPR", True),
        ("open_set_FPR95", "FPR95", False),
        ("open_set_EER", "EER", False),
        ("OSCR", "OSCR", True),
        ("registered_TAR_q05", "TAR@q05", True),
        ("unauthorized_FAR_q05", "FAR@q05", False),
    )

    # A5/A2/A1 paired comparisons if all 3 are present and complete (54 units each)
    m_counts = df_main.groupby("method_key").size().to_dict()
    if all(m_counts.get(k, 0) == 54 for k in ("A1", "A2", "A5")):
        comps_core = (("A5", "A2", "A5 - A2"), ("A5", "A1", "A5 - A1"), ("A2", "A1", "A2 - A1"))
        m_cols = [m[0] for m in metric_specs]
        df_stress_unit = df_stress.groupby(["method_key", "split_id", "heldout_view", "seed"], as_index=False)[m_cols].mean()

        rows_m, pay_m = _aggregate_paired_18c(df_main, comps_core, metric_specs, "Main")
        rows_s, pay_s = _aggregate_paired_18c(df_stress_unit, comps_core, metric_specs, "Stress")
        all_core_rows = rows_m + rows_s
        _write_csv(T02_OUT_DIR / "t02_a5_a2_a1_oscr_18cluster_paired.csv", all_core_rows)
        _atomic_write_text(
            T02_OUT_DIR / "t02_a5_a2_a1_oscr_18cluster_paired.json",
            json.dumps({"Main": pay_m, "Stress": pay_s}, indent=2),
        )

        # Per-device comparison across A1, A2, A5
        df_dk = pd.DataFrame(dev_k_rows)
        df_du = pd.DataFrame(dev_u_rows)
        for setting_lbl, out_name in (("Main", "t02_per_device_comparison_main.csv"), ("Stress", "t02_per_device_comparison_stress.csv")):
            dev_rows: List[Dict[str, Any]] = []
            for mkey in ("A1", "A2", "A5"):
                for dev in range(31, 41):
                    sk = df_dk[(df_dk["setting"] == setting_lbl) & (df_dk["method_key"] == mkey) & (df_dk["device_id"] == dev)]
                    su = df_du[(df_du["setting"] == setting_lbl) & (df_du["method_key"] == mkey) & (df_du["device_id"] == dev)]
                    dev_rows.append(
                        {
                            "setting": setting_lbl,
                            "method_key": mkey,
                            "device_id": dev,
                            "known_units": int(sk[["split_id", "heldout_view", "seed"]].drop_duplicates().shape[0]),
                            "known_proto_acc_mean": float(sk["proto_acc"].mean()),
                            "known_tar_q05_mean": float(sk["tar_q05"].mean()),
                            "unknown_units": int(su[["split_id", "heldout_view", "seed"]].drop_duplicates().shape[0]),
                            "unknown_far_q05_mean": float(su["far_q05"].mean()),
                            "unknown_auroc_vs_known_mean": float(su["auroc_vs_known"].mean()),
                            "unknown_fpr95_vs_known_mean": float(su["fpr95_vs_known"].mean()),
                        }
                    )
            _write_csv(T02_OUT_DIR / out_name, dev_rows)

    # A4 vs A4C paired Stress (+ Main alignment) if both present with 54 units
    if all(m_counts.get(k, 0) == 54 for k in ("A4", "A4C")):
        m_cols = [m[0] for m in metric_specs]
        comps_a4 = (("A4", "A4C", "A4 - A4C"),)
        rows_a4_m, pay_a4_m = _aggregate_paired_18c(df_main, comps_a4, metric_specs, "Main")
        df_s_unit = df_stress.groupby(["method_key", "split_id", "heldout_view", "seed"], as_index=False)[m_cols].mean()
        rows_a4_s, pay_a4_s = _aggregate_paired_18c(df_s_unit, comps_a4, metric_specs, "Stress_Macro")
        all_a4_rows = rows_a4_m + rows_a4_s
        pay_all: Dict[str, Any] = {"Main": pay_a4_m, "Stress_Macro": pay_a4_s}
        for sv in STRESS_VIEWS:
            df_sv = df_stress[df_stress["stress_view"] == sv]
            r_sv, p_sv = _aggregate_paired_18c(df_sv, comps_a4, metric_specs, "Stress_" + sv)
            all_a4_rows.extend(r_sv)
            pay_all["Stress_" + sv] = p_sv
        _write_csv(T02_OUT_DIR / "t02_a4_a4c_stress_18cluster_paired.csv", all_a4_rows)
        _atomic_write_text(T02_OUT_DIR / "t02_a4_a4c_stress_18cluster_paired.json", json.dumps(pay_all, indent=2))

    # T03 aggregation
    if t03_all_rows:
        _write_csv(T03_OUT_DIR / "t03_enrollment_unit_detail.csv", t03_all_rows)
        df_t03 = pd.DataFrame(t03_all_rows)
        t03_metrics = [c for c in df_t03.columns if c.startswith(("orig4_", "t4a_", "t4b_"))]
        df_t03_u = df_t03.groupby(["method_key", "method", "setting", "split_id", "heldout_view", "seed", "enroll_k"], as_index=False)[t03_metrics].mean()
        df_t03_c = df_t03_u.groupby(["method_key", "method", "setting", "split_id", "heldout_view", "enroll_k"], as_index=False)[t03_metrics].mean()

        t03_summary_rows: List[Dict[str, Any]] = []
        for (mkey, mname, setting_lbl, k_val), grp in df_t03_c.groupby(["method_key", "method", "setting", "enroll_k"]):
            row_s: Dict[str, Any] = {
                "method_key": mkey,
                "method": mname,
                "setting": setting_lbl,
                "enroll_k": int(k_val),
                "cluster_count": int(len(grp)),
            }
            for col in t03_metrics:
                m, std, lo, hi = _bootstrap_ci(
                    grp[col].to_numpy(dtype=np.float64),
                    BOOTSTRAP_REPLICATES,
                    _seed_for("t03_sum", mkey, setting_lbl, k_val, col),
                )
                row_s[col + "_mean"] = m
                row_s[col + "_ci95_low"] = lo
                row_s[col + "_ci95_high"] = hi
            t03_summary_rows.append(row_s)

        _write_csv(T03_OUT_DIR / "t03_enrollment_summary_18cluster.csv", t03_summary_rows)
        _atomic_write_text(
            T03_OUT_DIR / "t03_enrollment_summary_18cluster.json",
            json.dumps(t03_summary_rows, indent=2),
        )

    # Verification audit against primary CSVs & T01 OSCR
    audit: Dict[str, Any] = {"methods_evaluated_counts": m_counts, "main_parity": {}, "stress_parity": {}}
    ref_main = pd.read_csv(MAIN_CSV)
    ref_stress = pd.read_csv(STRESS_CSV)
    for mkey in methods:
        mname = METHOD_SPECS[mkey][0]
        sub_m = df_main[df_main["method_key"] == mkey]
        ref_m = ref_main[ref_main["method"] == mname]
        if len(sub_m) and len(ref_m) == 54:
            mg = sub_m.merge(ref_m, on=["split_id", "heldout_view", "seed"], suffixes=("_t02", "_csv"))
            if len(mg) != len(sub_m):
                raise ValueError("Frozen Main reference keys differ for " + mkey)
            audit["main_parity"][mkey] = {
                "matched_units": int(len(mg)),
                "t02_auroc_mean": float(sub_m["open_set_AUROC"].mean()),
                "csv_auroc_mean": float(mg["open_set_AUROC_csv"].mean()),
                "max_abs_auroc_diff": float(np.max(np.abs(mg["open_set_AUROC_t02"] - mg["open_set_AUROC_csv"]))),
                "max_abs_proto_acc_diff": float(np.max(np.abs(mg["prototype_known_acc_t02"] - mg["prototype_known_acc_csv"]))),
                "t02_oscr_mean": float(sub_m["OSCR"].mean()),
            }
        sub_s = df_stress[df_stress["method_key"] == mkey]
        ref_s = ref_stress[ref_stress["method"] == mname]
        if len(sub_s) and len(ref_s) == 270:
            mg_s = sub_s.merge(
                ref_s,
                left_on=["split_id", "heldout_view", "stress_view", "seed"],
                right_on=["split_id", "source_heldout_view", "stress_view", "seed"],
                suffixes=("_t02", "_csv"),
            )
            if len(mg_s) != len(sub_s):
                raise ValueError("Frozen Stress reference keys differ for " + mkey)
            audit["stress_parity"][mkey] = {
                "matched_units": int(len(mg_s)),
                "t02_auroc_mean": float(sub_s["open_set_AUROC"].mean()),
                "csv_auroc_mean": float(mg_s["open_set_AUROC_csv"].mean()),
                "max_abs_auroc_diff": float(np.max(np.abs(mg_s["open_set_AUROC_t02"] - mg_s["open_set_AUROC_csv"]))),
                "t02_oscr_mean": float(sub_s["OSCR"].mean()),
            }

    if T01_OSCR_CSV.exists() and m_counts.get("A5", 0) == 54:
        t01 = pd.read_csv(T01_OSCR_CSV)
        t01_m = t01[t01["setting"] == "Main"]
        sub_a5 = df_main[df_main["method_key"] == "A5"].merge(t01_m, on=["split_id", "heldout_view", "seed"])
        audit["a5_t02_vs_t01_npz_main_oscr_max_diff"] = float(np.max(np.abs(sub_a5["OSCR"] - sub_a5["oscr_npz"])))

    _atomic_write_text(T02_OUT_DIR / "t02_verification_audit.json", json.dumps(audit, indent=2))
    print("Verification audit:")
    print(json.dumps(audit, indent=2))


def validate_unit_matrix(cached_units, methods, units):
    expected = {(m, split, view, seed) for m in methods for split, view, seed in units}
    seen = set()
    expected_views = {"Main"} | {"Stress:" + view for view in STRESS_VIEWS}
    expected_k_views = {("Main", "heldout_" + view, k)
                        for view in HELDOUT_VIEWS for k in ENROLL_SIZES}
    for rec in cached_units:
        key = (rec["method_key"], rec["split_id"], rec["heldout_view"], int(rec["seed"]))
        if key not in expected or key in seen:
            raise ValueError("Unexpected or duplicate evaluation unit: {}".format(key))
        if set(rec["views"]) != expected_views:
            raise ValueError("Incomplete evaluation views: {}".format(key))
        if key[0] in {"A1", "A2", "A5"}:
            rows = rec["t03_rows"]
            found = {(row["setting"], row["query_view"], row["enroll_k"]) for row in rows}
            want = {row for row in expected_k_views if row[1] == "heldout_" + key[2]}
            want |= {("Stress", view, k) for view in STRESS_VIEWS for k in ENROLL_SIZES}
            if (found != want or len(rows) != len(want)
                    or any("t4b_correct_accept_all" not in row or row.get("threshold_policy") !=
                           "source_q05_locked_rank_cosine_6_to_8" for row in rows)):
                raise ValueError("Incomplete or obsolete enrollment evaluation: {}".format(key))
        seen.add(key)
    if seen != expected:
        missing = sorted(expected - seen)
        raise ValueError("Missing {} evaluation units; examples: {}".format(len(missing), missing[:5]))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Stage 2 T02+T03 unified frozen-checkpoint evaluation.")
    parser.add_argument("--methods", default="A1,A2,A5,A4,A4C", help="Comma-separated method keys from A1,A2,A5,A4,A4C")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-units", type=int, default=0, help="If >0, evaluate at most this many (split,heldout,seed) units per method")
    parser.add_argument("--no-resume", action="store_true", help="Recompute units even if cache JSON already exists")
    parser.add_argument("--aggregate-only", action="store_true", help="Skip inference and aggregate existing unit caches")
    parser.add_argument("--check-replay", action="store_true", help="Require frozen Main/Stress AUROC parity for A2 and A5")
    parser.add_argument("--lora-root", default=None, help="Path to Liverpool LoRa dataset root (default: ../LIvePool_LoRa_DataSet)")
    parser.add_argument("--dzz-runs-root", default=None, help="Path to extracted A1/A2/A4/A5 checkpoints directory")
    parser.add_argument("--a4c-root", default=None, help="Path to extracted A4C_raw_target_only_uniform checkpoints directory")
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    global LORA_SOURCE_ROOT, DZZ_RUNS_ROOT, A4C_RUNS_ROOT, METHOD_SPECS
    if args.lora_root:
        LORA_SOURCE_ROOT = Path(args.lora_root).resolve()
    if args.dzz_runs_root:
        DZZ_RUNS_ROOT = Path(args.dzz_runs_root).resolve()
    if args.a4c_root:
        A4C_RUNS_ROOT = Path(args.a4c_root).resolve()
    METHOD_SPECS = build_method_specs(DZZ_RUNS_ROOT, A4C_RUNS_ROOT)
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    if not methods or len(methods) != len(set(methods)):
        raise ValueError("Use a nonempty list of unique methods")
    for m in methods:
        if m not in METHOD_SPECS:
            raise ValueError("Unknown method key: {}".format(m))

    units: List[Tuple[str, str, int]] = [
        (split_id, heldout, seed)
        for split_id in SPLITS
        for heldout in HELDOUT_VIEWS
        for seed in SEEDS
    ]
    if args.max_units > 0:
        units = units[: int(args.max_units)]

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    cached_units: List[Dict[str, Any]] = []

    global CACHE_ROOT, T02_OUT_DIR, T03_OUT_DIR
    if args.max_units > 0 or set(methods) != set(METHOD_SPECS):
        subset_root = CACHE_ROOT.parent / "_local_gate" / PROTOCOL_ID
        CACHE_ROOT = subset_root / "units"
        T02_OUT_DIR = subset_root / "t02"
        T03_OUT_DIR = subset_root / "t03"
    if not args.aggregate_only:
        t_start = time.time()
        print("Preloading 12 LoRa HDF5 views into RAM...")
        ram_store = preload_lora_views()
        print("Preloaded {} (view, device) tensors in {:.2f}s.".format(len(ram_store), time.time() - t_start))

        total_tasks = len(methods) * len(units)
        done = 0
        for mkey in methods:
            include_t03 = mkey in {"A1", "A2", "A5"}
            for split_id, heldout, seed in units:
                cache_path = CACHE_ROOT / mkey / ("{}_{}_{}.json".format(split_id, heldout, seed))
                if (not args.no_resume) and cache_path.exists():
                    rec = json.loads(cache_path.read_text(encoding="utf-8"))
                else:
                    t_u = time.time()
                    rec = evaluate_single_unit(
                        mkey,
                        split_id,
                        heldout,
                        seed,
                        ram_store,
                        device,
                        int(args.batch_size),
                        include_t03=include_t03,
                    )
                    _atomic_write_text(cache_path, json.dumps(rec))
                    if done < 5 or (done + 1) % 10 == 0 or (done + 1) == total_tasks:
                        print(
                            "[{}/{}] {} {}/{}/{} finished in {:.2f}s (Main AUROC={:.4f}, OSCR={:.4f})".format(
                                done + 1,
                                total_tasks,
                                mkey,
                                split_id,
                                heldout,
                                seed,
                                time.time() - t_u,
                                rec["views"]["Main"]["summary"]["open_set_AUROC"],
                                rec["views"]["Main"]["summary"]["OSCR"],
                            ),
                            flush=True,
                        )
                cached_units.append(rec)
                done += 1
        print("All inference completed in {:.2f}s.".format(time.time() - t_start))
    else:
        for mkey in methods:
            for split_id, heldout, seed in units:
                cache_path = CACHE_ROOT / mkey / ("{}_{}_{}.json".format(split_id, heldout, seed))
                if cache_path.exists():
                    cached_units.append(json.loads(cache_path.read_text(encoding="utf-8")))

    validate_unit_matrix(cached_units, methods, units)
    aggregate_all_results(cached_units, methods)
    if args.check_replay:
        audit = json.loads((T02_OUT_DIR / "t02_verification_audit.json").read_text(encoding="utf-8"))
        for method in ("A2", "A5"):
            for stage, expected_count in (("main_parity", len(units)), ("stress_parity", len(units) * len(STRESS_VIEWS))):
                check = audit[stage].get(method, {})
                diff = float(check.get("max_abs_auroc_diff", np.nan))
                if check.get("matched_units") != expected_count or not np.isfinite(diff) or diff > 0.001:
                    raise ValueError("Frozen AUROC replay mismatch: {} {}: {}".format(method, stage, check))
        print("Frozen replay gate passed for A2/A5: matched Main/Stress AUROC differences <= 0.001.")


if __name__ == "__main__":
    main()
