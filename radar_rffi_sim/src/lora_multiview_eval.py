from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score, roc_curve
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .baseline_common import load_yaml, resolve_path, write_json
from .lora_legacy_models import build_lora_legacy_model
from .lora_multiview_data import (
    EvalPacketDataset,
    LoRaMultiViewStore,
    get_device_splits,
    get_views,
    make_eval_rows,
    make_label_map,
    packet_plan_from_cfg,
    train_views_for_heldout,
)


def _loader(ds, batch_size: int, workers: int = 0) -> DataLoader:
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=workers, pin_memory=torch.cuda.is_available())


@torch.no_grad()
def extract(model, ds, device: torch.device, batch_size: int, workers: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    z_parts, y_parts, meta_parts = [], [], []
    for x, y, meta in _loader(ds, batch_size, workers):
        z = model.encode(x.to(device, non_blocking=True), normalize=True)
        z_parts.append(z.cpu().numpy())
        y_parts.append(y.numpy())
        meta_parts.append(meta.numpy())
    if not z_parts:
        return np.empty((0, 1)), np.empty((0,), dtype=np.int64), np.empty((0, 2), dtype=np.int64)
    return np.concatenate(z_parts), np.concatenate(y_parts), np.concatenate(meta_parts)


@torch.no_grad()
def extract_outputs(model, ds, device: torch.device, batch_size: int, workers: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    z_parts, logits_parts, y_parts, meta_parts = [], [], [], []
    for x, y, meta in _loader(ds, batch_size, workers):
        z_raw, logits = model(x.to(device, non_blocking=True))
        z_parts.append(z_raw.cpu().numpy())
        logits_parts.append(logits.cpu().numpy())
        y_parts.append(y.numpy())
        meta_parts.append(meta.numpy())
    if not z_parts:
        return (
            np.empty((0, 1), dtype=np.float32),
            np.empty((0, 1), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
            np.empty((0, 2), dtype=np.int64),
        )
    return np.concatenate(z_parts), np.concatenate(logits_parts), np.concatenate(y_parts), np.concatenate(meta_parts)


@torch.no_grad()
def classifier_accuracy(model, ds, device: torch.device, batch_size: int, workers: int) -> dict[str, float]:
    preds, labels = [], []
    for x, y, _ in _loader(ds, batch_size, workers):
        _, logits = model(x.to(device, non_blocking=True))
        preds.append(logits.argmax(dim=1).cpu().numpy())
        labels.append(y.numpy())
    if not labels:
        return {"closed_set_target_acc": float("nan"), "closed_set_macro_f1": float("nan")}
    y = np.concatenate(labels)
    pred = np.concatenate(preds)
    return {
        "closed_set_target_acc": float(accuracy_score(y, pred)),
        "closed_set_macro_f1": float(f1_score(y, pred, average="macro")),
    }


def build_prototypes(z: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    classes = np.array(sorted(int(x) for x in np.unique(y)), dtype=np.int64)
    if len(classes) == 0:
        return classes, np.empty((0, z.shape[1] if z.ndim == 2 else 1), dtype=np.float32)
    protos = []
    for cls in classes:
        p = z[y == cls].mean(axis=0)
        p = p / (np.linalg.norm(p) + 1e-8)
        protos.append(p)
    return classes, np.stack(protos).astype(np.float32)


def predict_with_prototypes(z: np.ndarray, classes: np.ndarray, protos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if len(z) == 0 or len(classes) == 0 or len(protos) == 0:
        return np.empty((0,), dtype=np.int64), np.empty((0,), dtype=np.float32)
    z = z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-8)
    scores = z @ protos.T
    idx = scores.argmax(axis=1)
    return classes[idx], scores.max(axis=1)


def fpr95(known_scores: np.ndarray, unknown_scores: np.ndarray) -> float:
    if len(known_scores) == 0 or len(unknown_scores) == 0:
        return float("nan")
    threshold = np.quantile(known_scores, 0.05)
    return float(np.mean(unknown_scores >= threshold))


def eer_score(known_scores: np.ndarray, unknown_scores: np.ndarray) -> float:
    if len(known_scores) == 0 or len(unknown_scores) == 0:
        return float("nan")
    labels = np.concatenate([np.ones(len(known_scores), dtype=np.int64), np.zeros(len(unknown_scores), dtype=np.int64)])
    scores = np.concatenate([known_scores, unknown_scores])
    fpr, tpr, _ = roc_curve(labels, scores)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fpr - fnr)))
    return float((fpr[idx] + fnr[idx]) / 2.0)


def open_metrics(known_scores: np.ndarray, unknown_scores: np.ndarray) -> dict[str, float]:
    if len(known_scores) == 0 or len(unknown_scores) == 0:
        return {
            "open_set_AUROC": float("nan"),
            "open_set_AUPR": float("nan"),
            "open_set_FPR95": float("nan"),
            "open_set_EER": float("nan"),
            "known_score_mean": float(np.mean(known_scores)) if len(known_scores) else float("nan"),
            "unknown_score_mean": float(np.mean(unknown_scores)) if len(unknown_scores) else float("nan"),
        }
    labels = np.concatenate([np.ones(len(known_scores), dtype=np.int64), np.zeros(len(unknown_scores), dtype=np.int64)])
    scores = np.concatenate([known_scores, unknown_scores])
    return {
        "open_set_AUROC": float(roc_auc_score(labels, scores)),
        "open_set_AUPR": float(average_precision_score(labels, scores)),
        "open_set_FPR95": fpr95(known_scores, unknown_scores),
        "open_set_EER": eer_score(known_scores, unknown_scores),
        "known_score_mean": float(np.mean(known_scores)),
        "unknown_score_mean": float(np.mean(unknown_scores)),
    }


def _norm_rows(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)


def fit_embedding_score_stats(z: np.ndarray, y: np.ndarray) -> dict[str, np.ndarray]:
    classes = np.array(sorted(int(x) for x in np.unique(y)), dtype=np.int64)
    if len(classes) == 0:
        dim = z.shape[1] if z.ndim == 2 else 1
        return {
            "classes": classes,
            "means": np.empty((0, dim), dtype=np.float32),
            "protos": np.empty((0, dim), dtype=np.float32),
            "var": np.empty((0, dim), dtype=np.float32),
        }
    means = np.stack([z[y == cls].mean(axis=0) for cls in classes], axis=0).astype(np.float32)
    protos = _norm_rows(means).astype(np.float32)
    variances = []
    for cls, mean in zip(classes, means):
        d = z[y == cls] - mean
        variances.append(d.var(axis=0) + 1e-4)
    return {"classes": classes, "means": means, "protos": protos, "var": np.stack(variances).astype(np.float32)}


def score_embeddings(z: np.ndarray, stats: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    if len(z) == 0 or len(stats["means"]) == 0:
        empty = np.empty((0,), dtype=np.float32)
        return {"prototype_cosine": empty, "prototype_euclidean": empty, "diag_mahalanobis": empty}
    zn = _norm_rows(z)
    cosine = (zn @ stats["protos"].T).max(axis=1)
    euclidean = -np.stack([np.sum((z - mean) ** 2, axis=1) for mean in stats["means"]], axis=1).min(axis=1)
    diag_maha = -np.stack(
        [np.sum(((z - mean) ** 2) / var, axis=1) for mean, var in zip(stats["means"], stats["var"])],
        axis=1,
    ).min(axis=1)
    return {
        "prototype_cosine": cosine,
        "prototype_euclidean": euclidean,
        "diag_mahalanobis": diag_maha,
    }


def score_logits(logits: np.ndarray) -> dict[str, np.ndarray]:
    if len(logits) == 0:
        empty = np.empty((0,), dtype=np.float32)
        return {"msp": empty, "maxlogit": empty, "energy": empty}
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    prob = exp / (exp.sum(axis=1, keepdims=True) + 1e-12)
    return {
        "msp": prob.max(axis=1),
        "maxlogit": logits.max(axis=1),
        "energy": np.log(np.exp(shifted).sum(axis=1) + 1e-12) + logits.max(axis=1),
    }


def fit_openmax_lite(logits: np.ndarray, y: np.ndarray) -> dict[str, np.ndarray]:
    classes = np.array(sorted(int(x) for x in np.unique(y)), dtype=np.int64)
    if len(classes) == 0:
        dim = logits.shape[1] if logits.ndim == 2 else 1
        return {"classes": classes, "means": np.empty((0, dim), dtype=np.float32), "scales": np.empty((0,), dtype=np.float32)}
    means = np.stack([logits[y == cls].mean(axis=0) for cls in classes], axis=0).astype(np.float32)
    scales = []
    for cls, mean in zip(classes, means):
        d = np.linalg.norm(logits[y == cls] - mean, axis=1)
        scales.append(float(np.quantile(d, 0.95) + 1e-6))
    return {"classes": classes, "means": means, "scales": np.asarray(scales, dtype=np.float32)}


def score_openmax_lite(logits: np.ndarray, stats: dict[str, np.ndarray]) -> np.ndarray:
    if len(logits) == 0 or len(stats["means"]) == 0:
        return np.empty((0,), dtype=np.float32)
    d = np.stack([np.linalg.norm(logits - mean, axis=1) / scale for mean, scale in zip(stats["means"], stats["scales"])], axis=1)
    return -d.min(axis=1)


def safe_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) == 0 or len(y_pred) == 0:
        return float("nan")
    return float(accuracy_score(y_true, y_pred))


def score_family(score_name: str) -> str:
    if score_name in {"prototype_cosine", "prototype_euclidean", "diag_mahalanobis"}:
        return "embedding"
    if score_name in {"msp", "maxlogit", "energy", "openmax_known_calibration"}:
        return "classifier"
    return "unknown"


def metric_record(score_name: str, known_scores: np.ndarray, unknown_scores: np.ndarray) -> dict[str, float | str]:
    m = open_metrics(known_scores, unknown_scores)
    return {
        "score": score_name,
        "score_family": score_family(score_name),
        "auroc": m["open_set_AUROC"],
        "aupr": m["open_set_AUPR"],
        "fpr95": m["open_set_FPR95"],
        "eer": m["open_set_EER"],
        "known_score_mean": m["known_score_mean"],
        "unknown_score_mean": m["unknown_score_mean"],
    }


def operating_metrics(
    score_name: str,
    val_known_scores: np.ndarray,
    test_known_scores: np.ndarray,
    test_unknown_scores: np.ndarray,
) -> dict[str, float | str]:
    if len(val_known_scores) == 0:
        tau = float("nan")
        tar = frr = far = float("nan")
    else:
        tau = float(np.quantile(val_known_scores, 0.05))
        tar = float(np.mean(test_known_scores >= tau)) if len(test_known_scores) else float("nan")
        frr = float(1.0 - tar) if not np.isnan(tar) else float("nan")
        far = float(np.mean(test_unknown_scores >= tau)) if len(test_unknown_scores) else float("nan")
    return {
        "score": score_name,
        "score_family": score_family(score_name),
        "threshold_policy": "known_val_q05",
        "threshold": tau,
        "registered_TAR": tar,
        "registered_FRR": frr,
        "unauthorized_FAR": far,
        "eer": eer_score(test_known_scores, test_unknown_scores),
    }


def threshold_sweep_records(
    score_name: str,
    val_known_scores: np.ndarray,
    test_known_scores: np.ndarray,
    test_unknown_scores: np.ndarray,
) -> list[dict[str, float | str]]:
    rows: list[dict[str, float | str]] = []
    if len(test_known_scores) == 0 or len(test_unknown_scores) == 0:
        return rows
    for target_far in [0.01, 0.05, 0.10]:
        threshold = float(np.quantile(test_unknown_scores, 1.0 - target_far))
        rows.append(
            {
                "score": score_name,
                "score_family": score_family(score_name),
                "policy": f"TAR_at_FAR_{target_far:g}",
                "target": float(target_far),
                "threshold": threshold,
                "registered_TAR": float(np.mean(test_known_scores >= threshold)),
                "unauthorized_FAR": float(np.mean(test_unknown_scores >= threshold)),
            }
        )
    for target_tar in [0.90, 0.95]:
        threshold = float(np.quantile(test_known_scores, 1.0 - target_tar))
        rows.append(
            {
                "score": score_name,
                "score_family": score_family(score_name),
                "policy": f"FAR_at_TAR_{target_tar:g}",
                "target": float(target_tar),
                "threshold": threshold,
                "registered_TAR": float(np.mean(test_known_scores >= threshold)),
                "unauthorized_FAR": float(np.mean(test_unknown_scores >= threshold)),
            }
        )
    if len(val_known_scores) > 0:
        threshold = float(np.quantile(val_known_scores, 0.05))
        rows.append(
            {
                "score": score_name,
                "score_family": score_family(score_name),
                "policy": "known_val_q05_transfer",
                "target": 0.05,
                "threshold": threshold,
                "registered_TAR": float(np.mean(test_known_scores >= threshold)),
                "unauthorized_FAR": float(np.mean(test_unknown_scores >= threshold)),
            }
        )
    return rows


def roc_records(score_name: str, known_scores: np.ndarray, unknown_scores: np.ndarray, max_points: int = 400) -> list[dict[str, float | str]]:
    if len(known_scores) == 0 or len(unknown_scores) == 0:
        return []
    labels = np.concatenate([np.ones(len(known_scores), dtype=np.int64), np.zeros(len(unknown_scores), dtype=np.int64)])
    scores = np.concatenate([known_scores, unknown_scores])
    fpr, tpr, thresholds = roc_curve(labels, scores)
    if len(fpr) > max_points:
        keep = np.unique(np.linspace(0, len(fpr) - 1, max_points).round().astype(np.int64))
        fpr, tpr, thresholds = fpr[keep], tpr[keep], thresholds[keep]
    return [
        {
            "score": score_name,
            "score_family": score_family(score_name),
            "fpr": float(fp),
            "tpr": float(tp),
            "fnr": float(1.0 - tp),
            "threshold": float(th),
        }
        for fp, tp, th in zip(fpr, tpr, thresholds)
    ]


def score_distribution_records(
    score_name: str,
    val_known_scores: np.ndarray,
    test_known_scores: np.ndarray,
    test_unknown_scores: np.ndarray,
) -> list[dict[str, float | str]]:
    rows: list[dict[str, float | str]] = []
    for split_name, values in [
        ("val_known", val_known_scores),
        ("test_known", test_known_scores),
        ("test_unknown", test_unknown_scores),
    ]:
        for value in values:
            rows.append(
                {
                    "score": score_name,
                    "score_family": score_family(score_name),
                    "score_split": split_name,
                    "value": float(value),
                }
            )
    return rows


def cosine_hierarchy(z: np.ndarray, meta: np.ndarray, max_pairs: int, seed: int) -> dict[str, float]:
    if len(z) < 2:
        return {"same_device_cosine_mean": float("nan"), "different_device_cosine_mean": float("nan"), "SD_DD_gap": float("nan")}
    rng = np.random.default_rng(seed)
    devices = meta[:, 0]

    def sample(kind: str) -> np.ndarray:
        vals = []
        attempts = 0
        while len(vals) < max_pairs and attempts < max_pairs * 80:
            i, j = rng.integers(0, len(z), size=2)
            if i == j:
                attempts += 1
                continue
            ok = devices[i] == devices[j] if kind == "same" else devices[i] != devices[j]
            if ok:
                vals.append(float(np.dot(z[i], z[j])))
            attempts += 1
        return np.asarray(vals, dtype=np.float32)

    same = sample("same")
    diff = sample("diff")
    same_mean = float(np.mean(same)) if len(same) else float("nan")
    diff_mean = float(np.mean(diff)) if len(diff) else float("nan")
    return {"same_device_cosine_mean": same_mean, "different_device_cosine_mean": diff_mean, "SD_DD_gap": same_mean - diff_mean}


def load_model(checkpoint: Path, device: torch.device):
    ckpt = torch.load(checkpoint, map_location=device)
    model = build_lora_legacy_model(ckpt["method_cfg"], int(ckpt["num_classes"])).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt


def evaluate_checkpoint(
    config_path: Path,
    checkpoint: Path,
    output_dir: Path,
    batch_size: int = 128,
    workers: int = 0,
    cpu: bool = False,
) -> dict[str, Any]:
    cfg = load_yaml(config_path)
    device = torch.device("cuda" if torch.cuda.is_available() and not cpu else "cpu")
    model, ckpt = load_model(checkpoint, device)
    data_cfg = cfg["data"]
    plan = packet_plan_from_cfg(data_cfg)
    split_cfg = get_device_splits(data_cfg)[str(ckpt["split_id"])]
    known = [int(x) for x in split_cfg["known"]]
    unknown = [int(x) for x in split_cfg["unknown"]]
    label_map = make_label_map(known)
    views = get_views(data_cfg)
    store = LoRaMultiViewStore(
        resolve_path(cfg["paths"]["source_root"], config_path.parent),
        views,
        normalize=str(data_cfg.get("normalize", "instance_zscore")),
    )
    heldout = str(ckpt["heldout_view"])

    all_view_names = list(views.keys())
    train_views = [str(v) for v in data_cfg.get("train_views", train_views_for_heldout(all_view_names, heldout))]
    known_query_rows = make_eval_rows(store, heldout, known, 0, plan.heldout_query_count)
    unknown_query_rows = make_eval_rows(store, heldout, unknown, 0, plan.heldout_query_count)
    proto_rows = make_eval_rows(store, "residential", known, plan.proto_offset, plan.proto_count)
    unseen_enroll_rows = make_eval_rows(store, "residential", unknown, 0, plan.unseen_enroll_count)
    val_rows = []
    for view in train_views:
        val_rows.extend(make_eval_rows(store, view, known, plan.val_offset, plan.val_count))

    known_ds = EvalPacketDataset(store, known_query_rows, label_map)
    unknown_ds = EvalPacketDataset(store, unknown_query_rows, {})
    proto_ds = EvalPacketDataset(store, proto_rows, label_map)
    unseen_enroll_ds = EvalPacketDataset(store, unseen_enroll_rows, {})
    val_ds = EvalPacketDataset(store, val_rows, label_map)

    closed = classifier_accuracy(model, known_ds, device, batch_size, workers)
    z_proto_raw, logits_proto, y_proto, _ = extract_outputs(model, proto_ds, device, batch_size, workers)
    z_known_raw, logits_known, y_known, meta_known = extract_outputs(model, known_ds, device, batch_size, workers)
    z_unknown_raw, logits_unknown, _, meta_unknown = extract_outputs(model, unknown_ds, device, batch_size, workers)
    z_val_raw, logits_val, y_val, _ = extract_outputs(model, val_ds, device, batch_size, workers)
    z_proto = _norm_rows(z_proto_raw)
    z_known = _norm_rows(z_known_raw)
    z_unknown = _norm_rows(z_unknown_raw)
    classes, protos = build_prototypes(z_proto, y_proto)
    pred_known, known_scores = predict_with_prototypes(z_known, classes, protos)
    _, unknown_scores = predict_with_prototypes(z_unknown, classes, protos)
    metrics = {
        **closed,
        "prototype_known_acc": safe_accuracy(y_known, pred_known),
        **open_metrics(known_scores, unknown_scores),
    }

    z_unseen_enroll, _, meta_unseen_enroll = extract(model, unseen_enroll_ds, device, batch_size, workers)
    unseen_classes, unseen_protos = build_prototypes(z_unseen_enroll, meta_unseen_enroll[:, 0])
    pred_unseen, _ = predict_with_prototypes(z_unknown, unseen_classes, unseen_protos)
    metrics["unseen_enrollment_acc"] = safe_accuracy(meta_unknown[:, 0], pred_unseen)
    metrics.update(cosine_hierarchy(z_known, meta_known, int(cfg.get("eval", {}).get("max_pairs", 5000)), int(ckpt["seed"])))
    metrics["collapse_flag"] = bool(
        metrics["prototype_known_acc"] < 0.30
        or metrics["open_set_AUROC"] < 0.60
        or metrics["unseen_enrollment_acc"] < 0.35
    )

    emb_stats = fit_embedding_score_stats(z_proto_raw, y_proto)
    val_emb_scores = score_embeddings(z_val_raw, emb_stats)
    known_emb_scores = score_embeddings(z_known_raw, emb_stats)
    unknown_emb_scores = score_embeddings(z_unknown_raw, emb_stats)
    val_logit_scores = score_logits(logits_val)
    known_logit_scores = score_logits(logits_known)
    unknown_logit_scores = score_logits(logits_unknown)
    openmax_stats = fit_openmax_lite(logits_val, y_val)
    val_scores = {**val_emb_scores, **val_logit_scores, "openmax_known_calibration": score_openmax_lite(logits_val, openmax_stats)}
    known_score_sets = {**known_emb_scores, **known_logit_scores, "openmax_known_calibration": score_openmax_lite(logits_known, openmax_stats)}
    unknown_score_sets = {**unknown_emb_scores, **unknown_logit_scores, "openmax_known_calibration": score_openmax_lite(logits_unknown, openmax_stats)}
    score_rows = []
    operating_rows = []
    threshold_rows = []
    roc_rows = []
    distribution_rows = []
    for score_name in sorted(known_score_sets):
        score_rows.append(metric_record(score_name, known_score_sets[score_name], unknown_score_sets[score_name]))
        op = operating_metrics(score_name, val_scores[score_name], known_score_sets[score_name], unknown_score_sets[score_name])
        op["new_enrollment_acc"] = metrics["unseen_enrollment_acc"] if score_family(score_name) == "embedding" else float("nan")
        operating_rows.append(op)
        threshold_rows.extend(threshold_sweep_records(score_name, val_scores[score_name], known_score_sets[score_name], unknown_score_sets[score_name]))
        roc_rows.extend(roc_records(score_name, known_score_sets[score_name], unknown_score_sets[score_name]))
        if score_name == "prototype_cosine":
            distribution_rows.extend(score_distribution_records(score_name, val_scores[score_name], known_score_sets[score_name], unknown_score_sets[score_name]))

    result = {
        "checkpoint": str(checkpoint),
        "method": ckpt["method"],
        "split_id": ckpt["split_id"],
        "seed": int(ckpt["seed"]),
        "heldout_view": heldout,
        "checkpoint_kind": ckpt.get("checkpoint_kind", "best"),
        "known_devices": known,
        "unknown_devices": unknown,
        "metrics": metrics,
        "score_baselines": score_rows,
        "operating_metrics": operating_rows,
        "threshold_sweep": threshold_rows,
        "counts": {
            "known_query": len(known_query_rows),
            "unknown_query": len(unknown_query_rows),
            "known_proto": len(proto_rows),
            "unseen_enroll": len(unseen_enroll_rows),
            "known_validation": len(val_rows),
        },
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "lora_multiview_eval.json", result)
    pd.DataFrame([{k: v for k, v in {**{kk: result[kk] for kk in ["method", "split_id", "seed", "heldout_view"]}, **metrics}.items()}]).to_csv(
        output_dir / "lora_multiview_eval.csv", index=False
    )
    score_df = pd.DataFrame(score_rows)
    for key in ["method", "split_id", "seed", "heldout_view", "checkpoint_kind"]:
        score_df.insert(0, key, result[key])
    score_df.to_csv(output_dir / "lora_multiview_score_baselines.csv", index=False)
    op_df = pd.DataFrame(operating_rows)
    for key in ["method", "split_id", "seed", "heldout_view", "checkpoint_kind"]:
        op_df.insert(0, key, result[key])
    op_df.to_csv(output_dir / "lora_multiview_operating_metrics.csv", index=False)
    threshold_df = pd.DataFrame(threshold_rows)
    for key in ["method", "split_id", "seed", "heldout_view", "checkpoint_kind"]:
        threshold_df.insert(0, key, result[key])
    threshold_df.to_csv(output_dir / "lora_multiview_threshold_sweep.csv", index=False)
    roc_df = pd.DataFrame(roc_rows)
    for key in ["method", "split_id", "seed", "heldout_view", "checkpoint_kind"]:
        roc_df.insert(0, key, result[key])
    roc_df.to_csv(output_dir / "lora_multiview_roc_points.csv", index=False)
    dist_df = pd.DataFrame(distribution_rows)
    for key in ["method", "split_id", "seed", "heldout_view", "checkpoint_kind"]:
        dist_df.insert(0, key, result[key])
    dist_df.to_csv(output_dir / "lora_multiview_score_distribution.csv", index=False)
    store.close()
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    checkpoint = Path(args.checkpoint).resolve()
    out = Path(args.output_dir).resolve() if args.output_dir else checkpoint.parent / "eval"
    evaluate_checkpoint(Path(args.config).resolve(), checkpoint, out, args.batch_size, args.num_workers, args.cpu)


if __name__ == "__main__":
    main()
