from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np
import torch
from sklearn.covariance import LedoitWolf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REFERENCE_DATASET_ROOT = (PROJECT_ROOT.parent / "DZZ/dataset").resolve()
if str(REFERENCE_DATASET_ROOT) not in sys.path:
    sys.path.insert(0, str(REFERENCE_DATASET_ROOT))

from radar_rffi_sim.src.baseline_common import load_yaml, resolve_path  # noqa: E402
from radar_rffi_sim.src.lora_multiview_data import (  # noqa: E402
    EvalPacketDataset,
    LoRaMultiViewStore,
    get_device_splits,
    get_views,
    make_eval_rows,
    make_label_map,
    packet_plan_from_cfg,
    train_views_for_heldout,
)
from radar_rffi_sim.src.lora_multiview_eval import (  # noqa: E402
    extract_outputs,
    load_model,
    open_metrics,
)

SCHEMA = "round2-p3-scorer-decomposition-v1"
ENCODER_ROOTS = {
    "CE": Path("../DZZ/dataset/radar_rffi_sim/runs_lora_iotj/iotj_aopl_main/CE"),
    "MVAPL": Path(
        "../DZZ/dataset/radar_rffi_sim/runs_lora_iotj/"
        "iotj_pv_sipl_causal_ablation_full/A5_mv_aug_positive_weighted"
    ),
}
SCORERS = ("cosine", "mahalanobis")
STRESS_VIEWS = (
    "B_antenna",
    "F_antenna",
    "F_walk",
    "moving_office",
    "moving_meeting_room",
)
METRICS = (
    ("scorer_known_acc", "Known ACC", True),
    ("open_set_AUROC", "AUROC", True),
    ("open_set_FPR95", "FPR95", False),
    ("open_set_EER", "EER", False),
    ("oscr", "OSCR", True),
)
COMPARISONS = (
    ("CE_mahalanobis", "CE_cosine", "CE: Mahalanobis - cosine"),
    ("MVAPL_cosine", "CE_cosine", "Encoder gain: MV-APL - CE at cosine"),
    ("MVAPL_cosine", "CE_mahalanobis", "MV-APL cosine - CE Mahalanobis"),
    ("MVAPL_mahalanobis", "MVAPL_cosine", "MV-APL: Mahalanobis - cosine"),
)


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


def _parse_filter(value: str) -> set:
    return {item.strip() for item in str(value).split(",") if item.strip()}


def _unit_rows(features: np.ndarray) -> np.ndarray:
    values = np.asarray(features, dtype=np.float32)
    return values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-8)


def _class_means(
    features: np.ndarray, labels: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    classes = np.asarray(sorted(int(value) for value in np.unique(labels)), dtype=np.int64)
    if len(classes) == 0:
        raise ValueError("Prototype split is empty")
    means = []
    for label in classes:
        selected = features[labels == label]
        if len(selected) == 0:
            raise ValueError("Missing prototype class {}".format(label))
        mean = selected.mean(axis=0)
        mean = mean / max(float(np.linalg.norm(mean)), 1e-8)
        means.append(mean)
    return classes, np.stack(means).astype(np.float32)


def fit_shared_mahalanobis(
    features: np.ndarray, labels: np.ndarray, classes: np.ndarray, means: np.ndarray
) -> np.ndarray:
    class_to_position = {int(label): index for index, label in enumerate(classes)}
    positions = np.asarray(
        [class_to_position[int(label)] for label in labels], dtype=np.int64
    )
    residuals = (
        np.asarray(features, dtype=np.float64)
        - np.asarray(means[positions], dtype=np.float64)
    )
    precision = np.asarray(
        LedoitWolf(assume_centered=True).fit(residuals).precision_, dtype=np.float64
    )
    if (
        precision.ndim != 2
        or precision.shape[0] != precision.shape[1]
        or not np.all(np.isfinite(precision))
    ):
        raise RuntimeError("Invalid Ledoit-Wolf precision matrix")
    return precision


def score_cosine(
    features: np.ndarray, classes: np.ndarray, means: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    similarity = (
        np.asarray(features, dtype=np.float32)
        @ np.asarray(means, dtype=np.float32).T
    )
    positions = similarity.argmax(axis=1)
    return classes[positions], similarity.max(axis=1).astype(np.float64)


def score_mahalanobis(
    features: np.ndarray,
    classes: np.ndarray,
    means: np.ndarray,
    precision: np.ndarray,
    chunk_size: int = 256,
) -> Tuple[np.ndarray, np.ndarray]:
    predictions = []
    scores = []
    for start in range(0, len(features), int(chunk_size)):
        chunk = np.asarray(features[start : start + int(chunk_size)], dtype=np.float64)
        delta = chunk[:, None, :] - np.asarray(means[None, :, :], dtype=np.float64)
        distance = np.einsum(
            "ncd,de,nce->nc", delta, precision, delta, optimize=True
        )
        positions = distance.argmin(axis=1)
        predictions.append(classes[positions])
        scores.append((-distance.min(axis=1)).astype(np.float64))
    return np.concatenate(predictions), np.concatenate(scores)


def open_set_classification_rate(
    known_scores: Sequence[float],
    known_correct: Sequence[bool],
    unknown_scores: Sequence[float],
) -> float:
    known = np.asarray(known_scores, dtype=np.float64)
    correct = np.asarray(known_correct, dtype=bool)
    unknown = np.asarray(unknown_scores, dtype=np.float64)
    if known.ndim != 1 or unknown.ndim != 1 or correct.shape != known.shape:
        raise ValueError("OSCR inputs must be aligned one-dimensional vectors")
    if len(known) == 0 or len(unknown) == 0:
        raise ValueError("OSCR requires non-empty known and unknown queries")
    thresholds = np.unique(np.concatenate([known, unknown]))[::-1]
    fpr = [0.0]
    ccr = [0.0]
    for threshold in thresholds:
        fpr.append(float(np.mean(unknown >= threshold)))
        ccr.append(float(np.mean(correct & (known >= threshold))))
    if fpr[-1] < 1.0:
        fpr.append(1.0)
        ccr.append(float(np.mean(correct)))
    order = np.argsort(np.asarray(fpr), kind="mergesort")
    area = float(np.trapz(np.asarray(ccr)[order], np.asarray(fpr)[order]))
    return float(np.clip(area, 0.0, 1.0))


def metric_row(
    encoder: str,
    scorer: str,
    split_id: str,
    seed: int,
    source_heldout_view: str,
    setting: str,
    query_view: str,
    y_known: np.ndarray,
    known_prediction: np.ndarray,
    known_scores: np.ndarray,
    unknown_scores: np.ndarray,
    validation_scores: np.ndarray,
    validation_quantile: float,
) -> Dict[str, Any]:
    correct = np.asarray(known_prediction) == np.asarray(y_known)
    metrics = open_metrics(known_scores, unknown_scores)
    threshold = float(np.quantile(validation_scores, validation_quantile))
    row = {
        "setting": setting,
        "encoder": encoder,
        "scorer": scorer,
        "method_scorer": "{}_{}".format(encoder, scorer),
        "split_id": split_id,
        "seed": int(seed),
        "source_heldout_view": source_heldout_view,
        "query_view": query_view,
        "scorer_known_acc": float(np.mean(correct)),
        "open_set_AUROC": float(metrics["open_set_AUROC"]),
        "open_set_FPR95": float(metrics["open_set_FPR95"]),
        "open_set_EER": float(metrics["open_set_EER"]),
        "oscr": open_set_classification_rate(known_scores, correct, unknown_scores),
        "known_score_mean": float(np.mean(known_scores)),
        "unknown_score_mean": float(np.mean(unknown_scores)),
        "validation_quantile": float(validation_quantile),
        "validation_threshold": threshold,
        "validation_threshold_known_TAR": float(np.mean(known_scores >= threshold)),
        "validation_threshold_unknown_FAR": float(np.mean(unknown_scores >= threshold)),
        "known_query_count": int(len(known_scores)),
        "unknown_query_count": int(len(unknown_scores)),
    }
    values = [float(row[name]) for name, _, _ in METRICS]
    if not np.all(np.isfinite(np.asarray(values, dtype=np.float64))):
        raise RuntimeError("Non-finite P3.1 endpoint")
    return row


def checkpoint_records(root: Path, encoder: str) -> List[Dict[str, Any]]:
    records = []
    for checkpoint in sorted(root.glob("split_*/heldout_*/seed_*/final_model.pt")):
        relative = checkpoint.relative_to(root).parts
        if len(relative) != 4:
            continue
        records.append(
            {
                "encoder": encoder,
                "split_id": relative[0].replace("split_", "", 1),
                "heldout_view": relative[1].replace("heldout_", "", 1),
                "seed": int(relative[2].replace("seed_", "", 1).lstrip("0") or "0"),
                "checkpoint": checkpoint,
            }
        )
    return records


def validate_protocol(main_cfg: Mapping[str, Any], stress_cfg: Mapping[str, Any]) -> None:
    main_data = main_cfg["data"]
    stress_data = stress_cfg["data"]
    if main_data["device_splits"] != stress_data["device_splits"]:
        raise ValueError("Main and Stress identity splits differ")
    if main_data["packet_plan"] != stress_data["packet_plan"]:
        raise ValueError("Main and Stress packet plans differ")
    if not set(main_data["views"]).issubset(set(stress_data["views"])):
        raise ValueError("Stress config does not contain all Main views")
    if set(STRESS_VIEWS) != set(stress_data["heldout_views"]):
        raise ValueError("Unexpected Stress query-view set")
    for name, cfg in (("Main", main_cfg), ("Stress", stress_cfg)):
        if Path(str(cfg["paths"]["source_root"])).is_absolute():
            raise ValueError(
                "{} P3 config must use a relative source_root".format(name)
            )


def _extract_features(
    model: torch.nn.Module,
    store: LoRaMultiViewStore,
    rows: Sequence[Any],
    label_map: Mapping[int, int],
    device: torch.device,
    batch_size: int,
    workers: int,
) -> Tuple[np.ndarray, np.ndarray]:
    dataset = EvalPacketDataset(store, rows, label_map)
    features, _, labels, _ = extract_outputs(
        model, dataset, device, batch_size, workers
    )
    return _unit_rows(features), np.asarray(labels, dtype=np.int64)


def evaluate_checkpoint(
    record: Mapping[str, Any],
    main_config: Path,
    stress_config: Path,
    output_root: Path,
    batch_size: int,
    workers: int,
    cpu: bool,
    force: bool,
) -> Dict[str, Any]:
    encoder = str(record["encoder"])
    split_id = str(record["split_id"])
    heldout = str(record["heldout_view"])
    seed = int(record["seed"])
    checkpoint_path = Path(record["checkpoint"]).resolve()
    result_path = (
        output_root
        / encoder
        / "split_{}".format(split_id)
        / "heldout_{}".format(heldout)
        / "seed_{}".format(seed)
        / "p3_scorer_decomposition.json"
    )
    checkpoint_hash = _sha256(checkpoint_path)
    if result_path.exists() and not force:
        cached = json.loads(result_path.read_text(encoding="utf-8"))
        if (
            cached.get("schema_version") == SCHEMA
            and cached.get("status") == "PASS"
            and cached.get("checkpoint_sha256") == checkpoint_hash
            and len(cached.get("rows", [])) == 12
        ):
            return cached

    main_cfg = load_yaml(main_config)
    stress_cfg = load_yaml(stress_config)
    validate_protocol(main_cfg, stress_cfg)
    device = torch.device("cuda" if torch.cuda.is_available() and not cpu else "cpu")
    model, checkpoint = load_model(checkpoint_path, device)
    for key, expected in (
        ("split_id", split_id),
        ("heldout_view", heldout),
        ("seed", seed),
    ):
        actual = checkpoint[key]
        if str(actual) != str(expected):
            raise ValueError(
                "Checkpoint {} mismatch: {} != {}".format(key, actual, expected)
            )

    data_cfg = stress_cfg["data"]
    plan = packet_plan_from_cfg(data_cfg)
    split = get_device_splits(data_cfg)[split_id]
    known_devices = [int(value) for value in split["known"]]
    unknown_devices = [int(value) for value in split["unknown"]]
    label_map = make_label_map(known_devices)
    main_views = get_views(main_cfg["data"])
    stress_views = get_views(data_cfg)
    train_views = train_views_for_heldout(list(main_views.keys()), heldout)
    validation_quantile = float(
        stress_cfg.get("eval", {}).get("validation_known_quantile", 0.05)
    )
    store = LoRaMultiViewStore(
        resolve_path(stress_cfg["paths"]["source_root"], stress_config.parent),
        stress_views,
        normalize=str(data_cfg.get("normalize", "instance_zscore")),
    )
    try:
        prototype_rows = make_eval_rows(
            store,
            "residential",
            known_devices,
            plan.proto_offset,
            plan.proto_count,
        )
        validation_rows = []
        for view in train_views:
            validation_rows.extend(
                make_eval_rows(
                    store, view, known_devices, plan.val_offset, plan.val_count
                )
            )
        prototype_features, prototype_labels = _extract_features(
            model,
            store,
            prototype_rows,
            label_map,
            device,
            batch_size,
            workers,
        )
        validation_features, _ = _extract_features(
            model,
            store,
            validation_rows,
            label_map,
            device,
            batch_size,
            workers,
        )
        classes, means = _class_means(prototype_features, prototype_labels)
        precision = fit_shared_mahalanobis(
            prototype_features, prototype_labels, classes, means
        )
        validation_by_scorer = {
            "cosine": score_cosine(validation_features, classes, means)[1],
            "mahalanobis": score_mahalanobis(
                validation_features, classes, means, precision
            )[1],
        }
        rows = []
        query_specs = [("Main", heldout)]
        query_specs.extend(("Stress", view) for view in STRESS_VIEWS)
        for setting, query_view in query_specs:
            known_rows = make_eval_rows(
                store,
                query_view,
                known_devices,
                0,
                plan.heldout_query_count,
            )
            unknown_rows = make_eval_rows(
                store,
                query_view,
                unknown_devices,
                0,
                plan.heldout_query_count,
            )
            known_features, known_labels = _extract_features(
                model,
                store,
                known_rows,
                label_map,
                device,
                batch_size,
                workers,
            )
            unknown_features, _ = _extract_features(
                model,
                store,
                unknown_rows,
                {},
                device,
                batch_size,
                workers,
            )
            for scorer in SCORERS:
                if scorer == "cosine":
                    known_prediction, known_scores = score_cosine(
                        known_features, classes, means
                    )
                    _, unknown_scores = score_cosine(
                        unknown_features, classes, means
                    )
                else:
                    known_prediction, known_scores = score_mahalanobis(
                        known_features, classes, means, precision
                    )
                    _, unknown_scores = score_mahalanobis(
                        unknown_features, classes, means, precision
                    )
                rows.append(
                    metric_row(
                        encoder,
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
                        validation_quantile,
                    )
                )
    finally:
        store.close()
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    result = {
        "schema_version": SCHEMA,
        "created_at_utc": _utc_now(),
        "status": "PASS",
        "encoder": encoder,
        "split_id": split_id,
        "seed": seed,
        "source_heldout_view": heldout,
        "checkpoint": _relative_text(checkpoint_path),
        "checkpoint_sha256": checkpoint_hash,
        "fit_contract": {
            "feature_space": "unit-normalized encoder embeddings",
            "class_means": "prototype split only",
            "shared_covariance": (
                "LedoitWolf(assume_centered=True), prototype residuals only"
            ),
            "threshold_calibration": "known validation only",
            "target_or_unknown_used_for_fit": False,
            "train_calibration_views": list(train_views),
        },
        "counts": {
            "prototype": len(prototype_rows),
            "known_validation": len(validation_rows),
            "rows": len(rows),
        },
        "rows": rows,
    }
    _atomic_json(result_path, result)
    return result


def _seed_for(*parts: object) -> int:
    payload = "|".join(str(part) for part in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "little")


def _bootstrap(
    values: np.ndarray, replicates: int, seed: int
) -> Tuple[float, float, float]:
    data = np.asarray(values, dtype=np.float64)
    random = np.random.RandomState(int(seed))
    indices = random.randint(0, len(data), size=(int(replicates), len(data)))
    means = data[indices].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return float(np.mean(data)), float(low), float(high)


def cluster_rows(
    rows: Iterable[Mapping[str, Any]], setting: str
) -> Dict[str, Dict[Tuple[str, int, str], Dict[str, float]]]:
    grouped: Dict[
        Tuple[str, Tuple[str, int, str]], List[Mapping[str, Any]]
    ] = {}
    for row in rows:
        if row["setting"] != setting:
            continue
        method = str(row["method_scorer"])
        key = (
            str(row["split_id"]),
            int(row["seed"]),
            str(row["source_heldout_view"]),
        )
        grouped.setdefault((method, key), []).append(row)
    clustered: Dict[
        str, Dict[Tuple[str, int, str], Dict[str, float]]
    ] = {}
    expected = 1 if setting == "Main" else len(STRESS_VIEWS)
    for (method, key), members in grouped.items():
        if len(members) != expected:
            raise ValueError(
                "{} {} {} has {} rows, expected {}".format(
                    setting, method, key, len(members), expected
                )
            )
        clustered.setdefault(method, {})[key] = {
            metric: float(np.mean([float(row[metric]) for row in members]))
            for metric, _, _ in METRICS
        }
    return clustered


def paired_analysis(
    rows: Sequence[Mapping[str, Any]], replicates: int
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    aggregate = []
    detail = []
    for setting in ("Main", "Stress"):
        clustered = cluster_rows(rows, setting)
        for primary, baseline, label in COMPARISONS:
            keys = set(clustered.get(primary, {}))
            if keys != set(clustered.get(baseline, {})) or len(keys) != 54:
                raise ValueError(
                    "Unmatched {} clusters for {}".format(setting, label)
                )
            ordered = sorted(keys)
            for metric, metric_label, higher_is_better in METRICS:
                primary_values = np.asarray(
                    [clustered[primary][key][metric] for key in ordered],
                    dtype=np.float64,
                )
                baseline_values = np.asarray(
                    [clustered[baseline][key][metric] for key in ordered],
                    dtype=np.float64,
                )
                raw = primary_values - baseline_values
                favorable = raw if higher_is_better else -raw
                raw_point, raw_low, raw_high = _bootstrap(
                    raw,
                    replicates,
                    _seed_for("p3.1", setting, label, metric, "raw"),
                )
                fav_point, fav_low, fav_high = _bootstrap(
                    favorable,
                    replicates,
                    _seed_for("p3.1", setting, label, metric, "favorable"),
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
                        "favorable_ci_excludes_zero": int(
                            fav_low > 0.0 or fav_high < 0.0
                        ),
                        "replicates": int(replicates),
                    }
                )
                for index, key in enumerate(ordered):
                    detail.append(
                        {
                            "setting": setting,
                            "comparison": label,
                            "primary": primary,
                            "baseline": baseline,
                            "split_id": key[0],
                            "seed": key[1],
                            "source_heldout_view": key[2],
                            "metric": metric,
                            "metric_label": metric_label,
                            "primary_value": float(primary_values[index]),
                            "baseline_value": float(baseline_values[index]),
                            "raw_delta": float(raw[index]),
                            "favorable_delta": float(favorable[index]),
                        }
                    )
    return aggregate, detail


def summary_rows(
    rows: Sequence[Mapping[str, Any]]
) -> List[Dict[str, Any]]:
    output = []
    for setting in ("Main", "Stress"):
        clustered = cluster_rows(rows, setting)
        for method in sorted(clustered):
            values = list(clustered[method].values())
            encoder, scorer = method.rsplit("_", 1)
            row = {
                "setting": setting,
                "encoder": encoder,
                "scorer": scorer,
                "clusters": len(values),
            }
            for metric, _, _ in METRICS:
                data = np.asarray(
                    [value[metric] for value in values], dtype=np.float64
                )
                row[metric + "_mean"] = float(np.mean(data))
                row[metric + "_std"] = float(np.std(data, ddof=1))
            output.append(row)
    return output


def render_latex(rows: Sequence[Mapping[str, Any]]) -> str:
    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        (
            "\\caption{Frozen encoder-by-scorer decomposition on the primary "
            "Main and Stress protocols. Values are mean $\\pm$ sample standard "
            "deviation over 54 matched checkpoint clusters; the five Stress "
            "views are macro-averaged within checkpoint. Mahalanobis uses a "
            "Ledoit--Wolf shared covariance fitted only from the frozen "
            "prototype split.}"
        ),
        "\\label{tab:p3_scorer_decomposition}",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{4.5pt}",
        "\\begin{tabular}{lllccccc}",
        "\\toprule",
        (
            "Setting & Encoder & Scorer & Known ACC & AUROC & FPR95 & EER "
            "& OSCR \\\\"
        ),
        "\\midrule",
    ]
    for index, row in enumerate(rows):
        if index and row["setting"] != rows[index - 1]["setting"]:
            lines.append("\\midrule")
        cells = [
            str(row["setting"]),
            str(row["encoder"]),
            str(row["scorer"]).title(),
        ]
        for metric, _, _ in METRICS:
            cells.append(
                "{:.4f} $\\pm$ {:.4f}".format(
                    float(row[metric + "_mean"]),
                    float(row[metric + "_std"]),
                )
            )
        lines.append(" & ".join(cells) + " \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""])
    return "\n".join(lines)


def freeze_manifest(
    main_config: Path,
    stress_config: Path,
    output: Path,
    launcher: Path,
) -> Dict[str, Any]:
    main_cfg = load_yaml(main_config)
    stress_cfg = load_yaml(stress_config)
    validate_protocol(main_cfg, stress_cfg)
    inputs = [
        Path(__file__).resolve(),
        main_config.resolve(),
        stress_config.resolve(),
        launcher.resolve(),
    ]
    checkpoint_counts = {}
    checkpoint_keys = {}
    checkpoint_inputs = []
    for encoder, relative_root in ENCODER_ROOTS.items():
        root = (PROJECT_ROOT / relative_root).resolve()
        records = checkpoint_records(root, encoder)
        keys = {
            (
                str(record["split_id"]),
                int(record["seed"]),
                str(record["heldout_view"]),
            )
            for record in records
        }
        if len(records) != 54 or len(keys) != 54:
            raise ValueError(
                "{} has {} checkpoints/{} keys; expected 54".format(
                    encoder, len(records), len(keys)
                )
            )
        checkpoint_counts[encoder] = len(records)
        checkpoint_keys[encoder] = sorted(
            "{}|{}|{}".format(split, seed, heldout)
            for split, seed, heldout in keys
        )
        for record in records:
            checkpoint_path = Path(record["checkpoint"]).resolve()
            checkpoint_inputs.append(
                {
                    "encoder": encoder,
                    "split_id": str(record["split_id"]),
                    "seed": int(record["seed"]),
                    "heldout_view": str(record["heldout_view"]),
                    "path": _relative_text(checkpoint_path),
                    "sha256": _sha256(checkpoint_path),
                    "size_bytes": checkpoint_path.stat().st_size,
                }
            )
    if checkpoint_keys["CE"] != checkpoint_keys["MVAPL"]:
        raise ValueError("CE and MVAPL checkpoint keys do not match")
    manifest = {
        "schema_version": "round2-p3-freeze-v1",
        "created_at_utc": _utc_now(),
        "status": "FROZEN",
        "design": (
            "2 encoders x 2 scorers x 54 matched checkpoints; "
            "Main plus 5 Stress views"
        ),
        "encoder_roots": {
            key: _relative_text((PROJECT_ROOT / value).resolve())
            for key, value in ENCODER_ROOTS.items()
        },
        "checkpoint_counts": checkpoint_counts,
        "matched_checkpoint_keys": checkpoint_keys["CE"],
        "checkpoints": checkpoint_inputs,
        "fit_contract": {
            "prototype_fits_class_means_and_shared_covariance": True,
            "known_validation_calibrates_fixed_threshold_only": True,
            "target_or_unknown_used_for_fit": False,
            "formal_A5_can_change": False,
        },
        "inputs": [
            {
                "path": _relative_text(path),
                "sha256": _sha256(path),
                "size_bytes": path.stat().st_size,
            }
            for path in inputs
        ],
    }
    _atomic_json(output, manifest)
    return manifest


def verify_freeze(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(
            "P3.1 freeze manifest is missing; run with --freeze first: {}".format(
                path
            )
        )
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("status") != "FROZEN":
        raise ValueError("P3.1 manifest is not FROZEN")
    for item in manifest["inputs"]:
        source = (PROJECT_ROOT / item["path"]).resolve()
        if not source.exists() or _sha256(source) != item["sha256"]:
            raise ValueError(
                "P3.1 frozen input changed: {}".format(item["path"])
            )
    for item in manifest["checkpoints"]:
        checkpoint = (PROJECT_ROOT / item["path"]).resolve()
        if not checkpoint.exists() or _sha256(checkpoint) != item["sha256"]:
            raise ValueError(
                "P3.1 frozen checkpoint changed: {}".format(item["path"])
            )
    return manifest


def collect_results(
    results: Sequence[Mapping[str, Any]],
    article_output: Path,
    manifest_path: Path,
    replicates: int,
) -> Dict[str, Any]:
    rows = [row for result in results for row in result["rows"]]
    expected = 108 * 12
    if len(rows) != expected:
        raise ValueError(
            "P3.1 has {} rows; expected {}".format(len(rows), expected)
        )
    article_output.mkdir(parents=True, exist_ok=True)
    detail_path = (
        article_output / "round2_p3_scorer_decomposition_detail_v1.csv"
    )
    summary_path = (
        article_output / "round2_p3_scorer_decomposition_summary_v1.csv"
    )
    paired_path = (
        article_output / "round2_p3_scorer_decomposition_paired_v1.csv"
    )
    paired_detail_path = (
        article_output
        / "round2_p3_scorer_decomposition_cluster_deltas_v1.csv"
    )
    table_path = (
        article_output / "round2_p3_scorer_decomposition_v1.tex"
    )
    summary = summary_rows(rows)
    paired, paired_detail = paired_analysis(rows, int(replicates))
    _write_csv(detail_path, rows)
    _write_csv(summary_path, summary)
    _write_csv(paired_path, paired)
    _write_csv(paired_detail_path, paired_detail)
    _atomic_text(table_path, render_latex(summary))
    outputs = [
        detail_path,
        summary_path,
        paired_path,
        paired_detail_path,
        table_path,
    ]
    manifest = {
        "schema_version": "round2-p3-analysis-v1",
        "created_at_utc": _utc_now(),
        "status": "PASS",
        "complete_checkpoints": len(results),
        "detail_rows": len(rows),
        "main_rows": sum(row["setting"] == "Main" for row in rows),
        "stress_rows": sum(row["setting"] == "Stress" for row in rows),
        "paired_bootstrap_replicates": int(replicates),
        "freeze_manifest": {
            "path": _relative_text(manifest_path),
            "sha256": _sha256(manifest_path),
        },
        "outputs": [
            {
                "path": _relative_text(path),
                "sha256": _sha256(path),
                "size_bytes": path.stat().st_size,
            }
            for path in outputs
        ],
    }
    _atomic_json(
        article_output / "round2_p3_scorer_decomposition_manifest_v1.json",
        manifest,
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Frozen CE/MV-APL x cosine/Mahalanobis Main/Stress decomposition."
        )
    )
    parser.add_argument(
        "--main-config",
        type=Path,
        default=Path(
            "configs/generated/round2_p3/primary_main_v1.yaml"
        ),
    )
    parser.add_argument(
        "--stress-config",
        type=Path,
        default=Path(
            "configs/generated/round2_p3/primary_stress_v1.yaml"
        ),
    )
    parser.add_argument(
        "--freeze-manifest",
        type=Path,
        default=Path(
            "configs/generated/round2_p3/round2_p3_manifest_v1.json"
        ),
    )
    parser.add_argument(
        "--launcher",
        type=Path,
        default=Path("scripts/run_round2_p3_1.ps1"),
    )
    parser.add_argument(
        "--artifact-output",
        type=Path,
        default=Path("artifacts/round2_p3_scorer_decomposition"),
    )
    parser.add_argument(
        "--article-output",
        type=Path,
        default=Path(
            "Article/revision_materials/round2_results/p3"
        ),
    )
    parser.add_argument("--encoders", default="")
    parser.add_argument("--splits", default="")
    parser.add_argument("--seeds", default="")
    parser.add_argument("--heldouts", default="")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--replicates", type=int, default=10000)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()

    main_config = args.main_config.resolve()
    stress_config = args.stress_config.resolve()
    freeze_path = args.freeze_manifest.resolve()
    if args.freeze:
        manifest = freeze_manifest(
            main_config,
            stress_config,
            freeze_path,
            args.launcher.resolve(),
        )
        print(
            "[round2-p3.1] freeze={} checkpoints={}".format(
                manifest["status"], manifest["checkpoint_counts"]
            )
        )
        return

    verify_freeze(freeze_path)
    encoder_filter = _parse_filter(args.encoders)
    split_filter = _parse_filter(args.splits)
    seed_filter = {int(value) for value in _parse_filter(args.seeds)}
    heldout_filter = _parse_filter(args.heldouts)
    records = []
    for encoder, relative_root in ENCODER_ROOTS.items():
        if encoder_filter and encoder not in encoder_filter:
            continue
        root = (PROJECT_ROOT / relative_root).resolve()
        for record in checkpoint_records(root, encoder):
            if split_filter and record["split_id"] not in split_filter:
                continue
            if seed_filter and record["seed"] not in seed_filter:
                continue
            if heldout_filter and record["heldout_view"] not in heldout_filter:
                continue
            records.append(record)
    records = sorted(
        records,
        key=lambda row: (
            row["encoder"],
            row["split_id"],
            row["heldout_view"],
            row["seed"],
        ),
    )
    if args.limit:
        records = records[: int(args.limit)]

    results = []
    for index, record in enumerate(records, start=1):
        print(
            (
                "[round2-p3.1] {}/{} encoder={} split={} "
                "heldout={} seed={}"
            ).format(
                index,
                len(records),
                record["encoder"],
                record["split_id"],
                record["heldout_view"],
                record["seed"],
            ),
            flush=True,
        )
        results.append(
            evaluate_checkpoint(
                record,
                main_config,
                stress_config,
                args.artifact_output.resolve(),
                int(args.batch_size),
                int(args.num_workers),
                bool(args.cpu),
                bool(args.force),
            )
        )

    filtered = any(
        (
            encoder_filter,
            split_filter,
            seed_filter,
            heldout_filter,
            args.limit,
        )
    )
    if len(results) == 108 and not filtered:
        manifest = collect_results(
            results,
            args.article_output.resolve(),
            freeze_path,
            int(args.replicates),
        )
        print(
            "[round2-p3.1] status={} detail_rows={}".format(
                manifest["status"], manifest["detail_rows"]
            )
        )
    elif args.allow_partial:
        print(
            "[round2-p3.1] partial checkpoints={}; collection skipped".format(
                len(results)
            )
        )
    else:
        raise RuntimeError(
            (
                "Filtered/partial run completed {} checkpoints; "
                "pass --allow-partial for a probe"
            ).format(len(results))
        )


if __name__ == "__main__":
    main()
