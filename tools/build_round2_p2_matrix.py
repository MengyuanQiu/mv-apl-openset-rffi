from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, MutableMapping, Sequence

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASE = Path("../DZZ/dataset/radar_rffi_sim/experiments/iotj_pv_sipl_causal_ablation_full.yaml")
DEFAULT_OUTPUT = Path("configs/generated/round2_p2")
FORMAL_METHOD = "A5_mv_aug_positive_weighted"
HELDOUT_VIEWS = ("A", "B", "C", "D", "E", "F")
FORMAL_SEED = 42
PI = 3.1415926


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
        return (Path("..") / resolved.relative_to(PROJECT_ROOT.parent.resolve())).as_posix()


def _atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        raise ValueError("Refusing to write an empty P2 matrix")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _load_yaml(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        loaded = yaml.safe_load(stream)
    if not isinstance(loaded, dict):
        raise ValueError("Expected a YAML mapping: {}".format(path))
    return loaded


def _dump_yaml(path: Path, document: Mapping[str, Any]) -> None:
    text = yaml.safe_dump(
        dict(document),
        sort_keys=False,
        allow_unicode=True,
        default_flow_style=False,
    )
    _atomic_text(path, text)


def _method(document: MutableMapping[str, Any]) -> MutableMapping[str, Any]:
    methods = [item for item in document["methods"] if item.get("name") == FORMAL_METHOD]
    if len(methods) != 1:
        raise ValueError("Expected exactly one {} method".format(FORMAL_METHOD))
    return methods[0]


def _augmentation(document: MutableMapping[str, Any]) -> MutableMapping[str, Any]:
    return _method(document)["pv_sipl"]["augmentation"]


def _set_probabilities(augmentation: MutableMapping[str, Any], factor: float) -> None:
    for name in ("phase_rotation", "amplitude_scaling", "cfo", "awgn", "time_shift"):
        default = 0.3 if name == "time_shift" else 0.5
        augmentation[name]["p"] = min(1.0, default * float(factor))


def _set_magnitudes(augmentation: MutableMapping[str, Any], level: str) -> None:
    if level == "low":
        augmentation["phase_rotation"]["phase_range"] = [-PI / 2.0, PI / 2.0]
        augmentation["amplitude_scaling"]["scale_range"] = [0.925, 1.10]
        augmentation["cfo"]["cfo_range"] = [-0.005, 0.005]
        augmentation["awgn"]["snr_db_range"] = [24.0, 40.0]
        augmentation["time_shift"]["max_shift"] = 2
    elif level == "high":
        augmentation["phase_rotation"]["phase_range"] = [-PI, PI]
        augmentation["amplitude_scaling"]["scale_range"] = [0.775, 1.30]
        augmentation["cfo"]["cfo_range"] = [-0.015, 0.015]
        augmentation["awgn"]["snr_db_range"] = [12.0, 30.0]
        augmentation["time_shift"]["max_shift"] = 6
    else:
        raise ValueError("Unknown magnitude level: {}".format(level))


def _variant_specs() -> List[Dict[str, str]]:
    specs = [
        {"variant_id": "temperature_005", "axis": "temperature", "level": "0.05"},
        {"variant_id": "temperature_010", "axis": "temperature", "level": "0.10"},
        {"variant_id": "prototype_margin_005", "axis": "prototype_margin", "level": "0.05"},
        {"variant_id": "prototype_margin_020", "axis": "prototype_margin", "level": "0.20"},
        {"variant_id": "joint_weak", "axis": "joint_augmentation", "level": "weak"},
        {"variant_id": "joint_strong", "axis": "joint_augmentation", "level": "strong"},
        {"variant_id": "leaveout_phase", "axis": "leave_one_out", "level": "phase_rotation"},
        {"variant_id": "leaveout_amplitude", "axis": "leave_one_out", "level": "amplitude_scaling"},
        {"variant_id": "leaveout_cfo", "axis": "leave_one_out", "level": "cfo"},
        {"variant_id": "leaveout_awgn", "axis": "leave_one_out", "level": "awgn"},
        {"variant_id": "leaveout_shift", "axis": "leave_one_out", "level": "time_shift"},
        {"variant_id": "probability_low", "axis": "probability_only", "level": "low"},
        {"variant_id": "probability_high", "axis": "probability_only", "level": "high"},
        {"variant_id": "magnitude_low", "axis": "magnitude_only", "level": "low"},
        {"variant_id": "magnitude_high", "axis": "magnitude_only", "level": "high"},
    ]
    if len(specs) != 15 or len({item["variant_id"] for item in specs}) != 15:
        raise AssertionError("The frozen P2 matrix must contain 15 unique variants")
    return specs


def _apply_variant(document: MutableMapping[str, Any], spec: Mapping[str, str]) -> None:
    method = _method(document)
    augmentation = _augmentation(document)
    axis = spec["axis"]
    level = spec["level"]
    if axis == "temperature":
        value = float(level)
        method["loss"]["supcon_temperature"] = value
        method["pv_sipl"]["temperature"] = value
    elif axis == "prototype_margin":
        method["loss"]["proto_margin_m"] = float(level)
    elif axis == "joint_augmentation":
        factor = 0.5 if level == "weak" else 1.5
        _set_probabilities(augmentation, factor)
        _set_magnitudes(augmentation, "low" if level == "weak" else "high")
    elif axis == "leave_one_out":
        augmentation[level]["enabled"] = False
    elif axis == "probability_only":
        _set_probabilities(augmentation, 0.5 if level == "low" else 1.5)
    elif axis == "magnitude_only":
        _set_magnitudes(augmentation, level)
    else:
        raise ValueError("Unknown P2 axis: {}".format(axis))


def _formal_document(base: Mapping[str, Any], spec: Mapping[str, str]) -> Dict[str, Any]:
    document = copy.deepcopy(dict(base))
    document["experiment"]["name"] = "round2_p2_{}_v1".format(spec["variant_id"])
    document["paths"] = {
        "source_root": "../../../../LIvePool_LoRa_DataSet",
        "output_dir": "../../../artifacts/round2_p2_runs",
    }
    document["seeds"] = [FORMAL_SEED]
    document["splits"] = ["s0"]
    document["data"]["heldout_views"] = list(HELDOUT_VIEWS)
    selected = [copy.deepcopy(item) for item in document["methods"] if item.get("name") == FORMAL_METHOD]
    document["methods"] = selected
    _apply_variant(document, spec)
    validate_formal_config(document)
    return document


def validate_formal_config(document: Mapping[str, Any]) -> None:
    for key in ("source_root", "output_dir"):
        value = str(document["paths"][key])
        if Path(value).is_absolute() or (len(value) > 1 and value[1] == ":"):
            raise ValueError("P2 path must be relative: {}".format(value))
    if document.get("splits") != ["s0"] or document.get("seeds") != [FORMAL_SEED]:
        raise ValueError("P2 is frozen to split s0 and seed 42")
    if tuple(document["data"].get("heldout_views", [])) != HELDOUT_VIEWS:
        raise ValueError("P2 must retain all six heldout views")
    methods = document.get("methods", [])
    if len(methods) != 1 or methods[0].get("name") != FORMAL_METHOD:
        raise ValueError("P2 must contain only frozen A5")
    method = methods[0]
    left = float(method["loss"]["supcon_temperature"])
    right = float(method["pv_sipl"]["temperature"])
    if left != right:
        raise ValueError("Duplicated temperature fields diverged: {} != {}".format(left, right))
    train = document["defaults"]["train"]
    expected = {
        "epochs": 200,
        "batch_size": 96,
        "samples_per_epoch": 4032,
        "patience": None,
        "selection_metric": "val_proto_accuracy",
    }
    for key, value in expected.items():
        if train.get(key) != value:
            raise ValueError("P2 changed frozen training field {}".format(key))


def _smoke_document(formal: Mapping[str, Any], cpu: bool) -> Dict[str, Any]:
    document = copy.deepcopy(dict(formal))
    suffix = "cpu" if cpu else "gpu"
    document["experiment"]["name"] = "round2_p2_smoke_{}_v1".format(suffix)
    document["runtime"]["cpu"] = bool(cpu)
    train = document["defaults"]["train"]
    train.update(
        {
            "epochs": 1,
            "batch_size": 16,
            "samples_per_epoch": 32,
            "warmup_epochs": 0,
            "checkpoint_epochs": [1],
            "diagnostic_samples": 24,
        }
    )
    document["data"]["heldout_views"] = ["A"]
    return document


def build(base_path: Path, output_dir: Path) -> Dict[str, Any]:
    base_path = base_path.resolve()
    output_dir = output_dir.resolve()
    base = _load_yaml(base_path)
    rows: List[Dict[str, Any]] = []
    generated: List[Path] = []
    first_document = None
    for spec in _variant_specs():
        document = _formal_document(base, spec)
        if first_document is None:
            first_document = document
        config_path = output_dir / "{}.yaml".format(spec["variant_id"])
        _dump_yaml(config_path, document)
        generated.append(config_path)
        config_relative = _relative(config_path)
        experiment_name = str(document["experiment"]["name"])
        for heldout in HELDOUT_VIEWS:
            run_dir = Path("artifacts/round2_p2_runs") / experiment_name / FORMAL_METHOD / "split_s0" / "heldout_{}".format(heldout) / "seed_042"
            rows.append(
                {
                    "variant_id": spec["variant_id"],
                    "axis": spec["axis"],
                    "level": spec["level"],
                    "config_path": config_relative,
                    "config_sha256": _sha256(config_path),
                    "experiment_name": experiment_name,
                    "method": FORMAL_METHOD,
                    "split_id": "s0",
                    "heldout_view": heldout,
                    "seed": FORMAL_SEED,
                    "run_dir": run_dir.as_posix(),
                }
            )
    if len(rows) != 90:
        raise AssertionError("Frozen P2 matrix must contain 90 runs")
    assert first_document is not None
    smoke_cpu_path = output_dir / "smoke_round2_p2_cpu.yaml"
    smoke_gpu_path = output_dir / "smoke_round2_p2_gpu.yaml"
    _dump_yaml(smoke_cpu_path, _smoke_document(first_document, cpu=True))
    _dump_yaml(smoke_gpu_path, _smoke_document(first_document, cpu=False))

    matrix_path = output_dir / "round2_p2_matrix_v1.csv"
    _write_csv(matrix_path, rows)
    dependencies = [
        base_path,
        PROJECT_ROOT / "tools/build_round2_p2_matrix.py",
        PROJECT_ROOT / "tools/compute_primary_oscr.py",
        PROJECT_ROOT / "tools/collect_round2_p2.py",
        PROJECT_ROOT / "scripts/invoke_round2_p2_child.ps1",
        PROJECT_ROOT / "scripts/run_round2_p2.ps1",
        PROJECT_ROOT.parent / "DZZ/dataset/radar_rffi_sim/src/baseline_common.py",
        PROJECT_ROOT.parent / "DZZ/dataset/radar_rffi_sim/src/lora_multiview_data.py",
        PROJECT_ROOT.parent / "DZZ/dataset/radar_rffi_sim/src/lora_multiview_eval.py",
        PROJECT_ROOT.parent / "DZZ/dataset/radar_rffi_sim/src/lora_multiview_train.py",
        PROJECT_ROOT.parent / "DZZ/dataset/radar_rffi_sim/src/lora_legacy_models.py",
        PROJECT_ROOT.parent / "DZZ/dataset/radar_rffi_sim/src/rf_augment.py",
    ]
    for path in dependencies:
        if not path.exists():
            raise FileNotFoundError(path)
    manifest = {
        "schema_version": "round2-p2-matrix-v1",
        "status": "FROZEN",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "formal_run_count": len(rows),
        "variant_count": len(generated),
        "heldout_views": list(HELDOUT_VIEWS),
        "split_id": "s0",
        "seed": FORMAL_SEED,
        "method": FORMAL_METHOD,
        "endpoints": ["Known ACC", "AUROC", "FPR@95TPR", "EER", "OSCR"],
        "enrollment_is_endpoint": False,
        "matrix": {"path": _relative(matrix_path), "sha256": _sha256(matrix_path)},
        "formal_configs": [
            {"path": _relative(path), "sha256": _sha256(path)} for path in generated
        ],
        "smoke_configs": [
            {"device": "cpu", "path": _relative(smoke_cpu_path), "sha256": _sha256(smoke_cpu_path)},
            {"device": "gpu", "path": _relative(smoke_gpu_path), "sha256": _sha256(smoke_gpu_path)},
        ],
        "dependencies": [
            {"path": _relative(path), "sha256": _sha256(path)} for path in dependencies
        ],
        "interpretation": "Local six-view sensitivity around the frozen A5 configuration; not population-level hyperparameter uncertainty.",
    }
    manifest_path = output_dir / "round2_p2_manifest_v1.json"
    _atomic_text(manifest_path, json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    return manifest


def verify(manifest_path: Path) -> Dict[str, Any]:
    manifest_path = manifest_path.resolve()
    with manifest_path.open("r", encoding="utf-8") as stream:
        manifest = json.load(stream)
    if manifest.get("schema_version") != "round2-p2-matrix-v1":
        raise ValueError("Unexpected P2 manifest schema")
    entries = [manifest["matrix"]]
    entries.extend(manifest.get("formal_configs", []))
    entries.extend(manifest.get("smoke_configs", []))
    entries.extend(manifest.get("dependencies", []))
    for entry in entries:
        path = (PROJECT_ROOT / str(entry["path"])).resolve()
        if not path.exists():
            raise FileNotFoundError(path)
        actual = _sha256(path)
        if actual != str(entry["sha256"]):
            raise ValueError("P2 freeze hash mismatch: {}".format(entry["path"]))
    matrix_path = (PROJECT_ROOT / str(manifest["matrix"]["path"])).resolve()
    with matrix_path.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 90 or len({row["variant_id"] for row in rows}) != 15:
        raise ValueError("P2 frozen matrix shape changed")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate and freeze the round-two P2 matrix.")
    parser.add_argument("--base-config", type=Path, default=DEFAULT_BASE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        manifest = verify(args.output_dir / "round2_p2_manifest_v1.json")
        action = "verified"
    else:
        manifest = build(args.base_config, args.output_dir)
        action = "frozen"
    print(
        "[round2-p2] {} status={} variants={} runs={}".format(
            action, manifest["status"], manifest["variant_count"], manifest["formal_run_count"]
        )
    )


if __name__ == "__main__":
    main()
