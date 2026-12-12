from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Sequence

import numpy as np
import torch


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
)
from radar_rffi_sim.src.lora_multiview_eval import (  # noqa: E402
    _norm_rows,
    build_prototypes,
    extract_outputs,
    load_model,
    predict_with_prototypes,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            block = stream.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _relative(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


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
    if not np.all(np.isfinite(known)) or not np.all(np.isfinite(unknown)):
        raise ValueError("OSCR scores must be finite")

    thresholds = np.unique(np.concatenate([known, unknown]))[::-1]
    fpr = [0.0]
    ccr = [0.0]
    for threshold in thresholds:
        fpr.append(float(np.mean(unknown >= threshold)))
        ccr.append(float(np.mean(correct & (known >= threshold))))
    if fpr[-1] < 1.0:
        fpr.append(1.0)
        ccr.append(float(np.mean(correct)))
    fpr_array = np.asarray(fpr, dtype=np.float64)
    ccr_array = np.asarray(ccr, dtype=np.float64)
    order = np.argsort(fpr_array, kind="mergesort")
    area = float(np.trapz(ccr_array[order], fpr_array[order]))
    return float(np.clip(area, 0.0, 1.0))


def compute(
    config_path: Path,
    checkpoint_path: Path,
    output_path: Path,
    batch_size: int = 128,
    workers: int = 0,
    cpu: bool = False,
) -> Dict[str, Any]:
    config_path = config_path.resolve()
    checkpoint_path = checkpoint_path.resolve()
    cfg = load_yaml(config_path)
    device = torch.device("cuda" if torch.cuda.is_available() and not cpu else "cpu")
    model, checkpoint = load_model(checkpoint_path, device)
    data_cfg = cfg["data"]
    plan = packet_plan_from_cfg(data_cfg)
    split_id = str(checkpoint["split_id"])
    split = get_device_splits(data_cfg)[split_id]
    known_devices = [int(value) for value in split["known"]]
    unknown_devices = [int(value) for value in split["unknown"]]
    label_map = make_label_map(known_devices)
    views = get_views(data_cfg)
    store = LoRaMultiViewStore(
        resolve_path(cfg["paths"]["source_root"], config_path.parent),
        views,
        normalize=str(data_cfg.get("normalize", "instance_zscore")),
    )
    try:
        heldout = str(checkpoint["heldout_view"])
        known_rows = make_eval_rows(
            store, heldout, known_devices, 0, plan.heldout_query_count
        )
        unknown_rows = make_eval_rows(
            store, heldout, unknown_devices, 0, plan.heldout_query_count
        )
        prototype_rows = make_eval_rows(
            store, "residential", known_devices, plan.proto_offset, plan.proto_count
        )
        known_ds = EvalPacketDataset(store, known_rows, label_map)
        unknown_ds = EvalPacketDataset(store, unknown_rows, {})
        prototype_ds = EvalPacketDataset(store, prototype_rows, label_map)
        z_prototype_raw, _, y_prototype, _ = extract_outputs(
            model, prototype_ds, device, batch_size, workers
        )
        z_known_raw, _, y_known, _ = extract_outputs(
            model, known_ds, device, batch_size, workers
        )
        z_unknown_raw, _, _, _ = extract_outputs(
            model, unknown_ds, device, batch_size, workers
        )
        classes, prototypes = build_prototypes(_norm_rows(z_prototype_raw), y_prototype)
        pred_known, known_scores = predict_with_prototypes(
            _norm_rows(z_known_raw), classes, prototypes
        )
        _, unknown_scores = predict_with_prototypes(
            _norm_rows(z_unknown_raw), classes, prototypes
        )
        known_correct = pred_known == y_known
        oscr = open_set_classification_rate(
            known_scores, known_correct, unknown_scores
        )
    finally:
        store.close()

    result = {
        "schema_version": "round2-primary-oscr-v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "PASS",
        "method": str(checkpoint["method"]),
        "split_id": split_id,
        "seed": int(checkpoint["seed"]),
        "heldout_view": str(checkpoint["heldout_view"]),
        "checkpoint_kind": str(checkpoint.get("checkpoint_kind", "unknown")),
        "score": "prototype_cosine",
        "oscr": oscr,
        "known_accuracy": float(np.mean(known_correct)),
        "counts": {
            "known_query": int(len(known_scores)),
            "unknown_query": int(len(unknown_scores)),
            "known_prototype": int(len(prototype_rows)),
        },
        "inputs": [
            {"path": _relative(config_path), "sha256": _sha256(config_path)},
            {"path": _relative(checkpoint_path), "sha256": _sha256(checkpoint_path)},
        ],
    }
    output_path = output_path.resolve()
    _atomic_text(output_path, json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    csv_path = output_path.with_suffix(".csv")
    temporary = csv_path.with_suffix(csv_path.suffix + ".partial")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "method",
                "split_id",
                "seed",
                "heldout_view",
                "checkpoint_kind",
                "score",
                "oscr",
                "known_accuracy",
            ],
        )
        writer.writeheader()
        writer.writerow({key: result[key] for key in writer.fieldnames})
    temporary.replace(csv_path)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute prototype-cosine OSCR.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    result = compute(
        args.config,
        args.checkpoint,
        args.output,
        batch_size=args.batch_size,
        workers=args.num_workers,
        cpu=args.cpu,
    )
    print(
        "[round2-oscr] heldout={} oscr={:.6f}".format(
            result["heldout_view"], result["oscr"]
        )
    )


if __name__ == "__main__":
    main()
