#!/usr/bin/env python3
"""Compute or verify SHA-256 digests of local third-party raw RF dataset archives without redistributing raw data.

Compatible with Python 3.8+. Run from the repository root when sibling raw dataset directories are present:
    python tools/compute_raw_dataset_sha256.py --output raw_source_files_v1.sha256
    python tools/compute_raw_dataset_sha256.py --verify raw_source_files_v1.sha256
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path
from typing import Iterable, List, Tuple

DEFAULT_SIBLING_DIRS = (
    "../LIvePool_LoRa_DataSet",
    "../twin_droneRF",
    "../lora-exported-datasets",
    "../WiSig RF Fingerprinting Dataset",
)
RAW_EXTENSIONS = {".h5", ".hdf5", ".mat", ".pkl", ".bson", ".gz", ".sigmf-data", ".sigmf-meta", ".csv", ".json"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(4 * 1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def collect_files(repo_root: Path, roots: Iterable[str]) -> List[Tuple[str, Path]]:
    found: List[Tuple[str, Path]] = []
    parent = repo_root.parent
    for rel_root in roots:
        target = (repo_root / rel_root).resolve()
        if not target.exists():
            print("[WARN] Sibling dataset directory not found, skipping: {}".format(target), file=sys.stderr)
            continue
        for p in sorted(target.rglob("*")):
            if not p.is_file():
                continue
            if p.suffix.lower() in RAW_EXTENSIONS or p.name.endswith(".bson.gz"):
                rel = p.relative_to(parent).as_posix()
                found.append((rel, p))
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("raw_source_files_v1.sha256"))
    parser.add_argument("--verify", type=Path, default=None, help="Verify against an existing .sha256 file")
    parser.add_argument("--roots", nargs="*", default=list(DEFAULT_SIBLING_DIRS))
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    parent = repo_root.parent

    if args.verify is not None:
        lines = [ln.strip() for ln in args.verify.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")]
        failures = 0
        for line in lines:
            expected, rel = line.split(None, 1)
            rel = rel.lstrip("*")
            fpath = parent / rel
            if not fpath.is_file():
                print("[MISSING] {}".format(rel))
                failures += 1
                continue
            actual = sha256_file(fpath)
            if actual.lower() != expected.lower():
                print("[MISMATCH] {} expected={} actual={}".format(rel, expected, actual))
                failures += 1
        if failures:
            raise SystemExit("Verification failed on {} file(s).".format(failures))
        print("[OK] Verified {} raw dataset files.".format(len(lines)))
        return

    items = collect_files(repo_root, args.roots)
    if not items:
        raise SystemExit("No raw dataset files found under specified sibling directories.")

    out_lines = []
    for rel, fpath in items:
        digest = sha256_file(fpath)
        out_lines.append("{}  {}".format(digest, rel))
    args.output.write_text("\n".join(out_lines) + "\n", encoding="utf-8", newline="\n")
    print("[OK] Wrote {} SHA-256 records to {}".format(len(out_lines), args.output))


if __name__ == "__main__":
    main()
