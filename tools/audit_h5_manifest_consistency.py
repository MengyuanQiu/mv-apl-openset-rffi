from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import h5py
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rfbench.common import is_known_role


DATASETS = {
    "drone": {
        "manifest": Path("drone_manifest_v1.csv"),
        "h5": Path("artifacts/h5/drone_rfb_dir_v1.h5"),
        "summary": Path("artifacts/h5/drone_rfb_dir_v1.summary.json"),
        "validation": Path("artifacts/h5/drone_rfb_dir_v1.validation.json"),
    },
    "robyns": {
        "manifest": Path("robyns_manifest_v1.csv"),
        "h5": Path("artifacts/h5/robyns_lora22_v1.h5"),
        "summary": Path("artifacts/h5/robyns_lora22_v1.summary.json"),
        "validation": Path("artifacts/h5/robyns_lora22_v1.validation.json"),
    },
    "wisig": {
        "manifest": Path("wisig_manifest_v1.csv"),
        "h5": Path("artifacts/h5/wisig_manytx_v1.h5"),
        "summary": Path("artifacts/h5/wisig_manytx_v1.summary.json"),
        "validation": Path("artifacts/h5/wisig_manytx_v1.validation.json"),
    },
}
META_FIELDS = (
    "sample_id",
    "group_id",
    "device_id",
    "device_role",
    "domain_id",
    "partition",
    "source_path",
    "source_locator",
    "sample_sha256",
)


def _decode(values: np.ndarray) -> list[str]:
    return [value.decode("utf-8") if isinstance(value, bytes) else str(value) for value in values]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def audit_dataset(name: str, spec: dict[str, Path]) -> dict[str, Any]:
    manifest_path = PROJECT_ROOT / spec["manifest"]
    h5_path = PROJECT_ROOT / spec["h5"]
    summary = _load_json(PROJECT_ROOT / spec["summary"])
    validation = _load_json(PROJECT_ROOT / spec["validation"])
    failures: list[str] = []

    manifest_digest = _sha256(manifest_path)
    if manifest_digest != summary.get("manifest_sha256"):
        failures.append("manifest SHA-256 differs from conversion summary")
    if validation.get("status") != "PASS":
        failures.append("saved H5 validation report is not PASS")

    with h5py.File(h5_path, "r") as handle:
        n = int(handle["X"].shape[0])
        metadata = {field: _decode(np.asarray(handle["meta"][field])) for field in META_FIELDS}
        labels = np.asarray(handle["y"], dtype=np.int64)
        sample_index = np.asarray(handle["sample_index"], dtype=np.int64)
        known_devices = _decode(np.asarray(handle["vocabulary/known_device_id"]))
        known_label = {device_id: index for index, device_id in enumerate(known_devices)}

        if n != int(summary.get("samples", -1)):
            failures.append("H5 sample count differs from conversion summary")
        if not np.array_equal(sample_index, np.arange(n, dtype=np.int64)):
            failures.append("sample_index is not the frozen manifest row order")

        mismatch_counts = {field: 0 for field in META_FIELDS}
        label_mismatches = 0
        rows = 0
        with manifest_path.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            for row_index, row in enumerate(reader):
                rows += 1
                if row_index >= n:
                    failures.append("manifest contains more rows than H5")
                    break
                for field in META_FIELDS:
                    if row[field] != metadata[field][row_index]:
                        mismatch_counts[field] += 1
                expected_label = known_label.get(row["device_id"], -1) if is_known_role(row["device_role"]) else -1
                if int(labels[row_index]) != expected_label:
                    label_mismatches += 1

        if rows != n:
            failures.append(f"manifest/H5 row-count mismatch: manifest={rows}, h5={n}")
        nonzero_mismatches = {field: count for field, count in mismatch_counts.items() if count}
        if nonzero_mismatches:
            failures.append(f"metadata differs from manifest: {nonzero_mismatches}")
        if label_mismatches:
            failures.append(f"label mapping mismatches: {label_mismatches}")

    return {
        "dataset": name,
        "status": "PASS" if not failures else "FAIL",
        "failures": failures,
        "manifest": spec["manifest"].as_posix(),
        "manifest_sha256": manifest_digest,
        "h5": spec["h5"].as_posix(),
        "h5_recorded_sha256": summary.get("output_sha256", ""),
        "samples": n,
        "manifest_rows": rows,
        "metadata_mismatches": {field: count for field, count in mismatch_counts.items() if count},
        "label_mismatches": label_mismatches,
        "known_label_count": len(known_devices),
        "saved_validation_status": validation.get("status", "MISSING"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit exact row/metadata/label agreement between frozen manifests and H5 files.")
    parser.add_argument(
        "--output",
        default="artifacts/audits/h5_manifest_consistency_v1.json",
        help="Project-relative JSON report path.",
    )
    args = parser.parse_args()
    output = Path(args.output)
    if output.is_absolute():
        raise ValueError("--output must be project-relative")

    results = [audit_dataset(name, spec) for name, spec in DATASETS.items()]
    report = {
        "schema_version": "h5-manifest-consistency-v1",
        "status": "PASS" if all(result["status"] == "PASS" for result in results) else "FAIL",
        "datasets": results,
    }
    output_path = PROJECT_ROOT / output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if report["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
