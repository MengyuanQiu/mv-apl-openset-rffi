from __future__ import annotations

import argparse
import json
from pathlib import Path

from .common import load_config, resolve_from_project, write_json
from .converters import DATASET_KEYS, prepare_one
from .validate import validate_h5


def _dataset_list(value: str) -> list[str]:
    return list(DATASET_KEYS) if value == "all" else [value]


def command_prepare(args: argparse.Namespace) -> None:
    for dataset in _dataset_list(args.dataset):
        output = prepare_one(
            dataset,
            args.config,
            smoke_groups_per_cell=args.smoke_groups_per_cell,
            force=args.force,
        )
        try:
            display = output.relative_to(Path.cwd()).as_posix()
        except ValueError:
            display = output.name
        print(f"[{dataset}] ready: {display}", flush=True)


def command_validate(args: argparse.Namespace) -> None:
    config, _config_path, project_root = load_config(args.config)
    failed = False
    for dataset in _dataset_list(args.dataset):
        output = resolve_from_project(
            project_root, str(config["outputs"][dataset]), field=f"outputs.{dataset}"
        )
        if args.smoke:
            output = output.with_name(output.stem + "_smoke" + output.suffix)
        report = output.with_suffix(".validation.json")
        result = validate_h5(output)
        result["path"] = output.relative_to(project_root).as_posix()
        write_json(report, result)
        print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)
        failed = failed or result["status"] != "PASS"
    if failed:
        raise SystemExit(2)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepare strict open-set RF datasets as portable HDF5.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare = subparsers.add_parser("prepare", help="Convert manifest-selected raw data to HDF5")
    prepare.add_argument("dataset", choices=("all",) + DATASET_KEYS)
    prepare.add_argument("--config", default="configs/prepare_v1.yaml")
    prepare.add_argument("--smoke-groups-per-cell", type=int)
    prepare.add_argument("--force", action="store_true")
    prepare.set_defaults(func=command_prepare)

    validate = subparsers.add_parser("validate", help="Validate generated HDF5 and leakage invariants")
    validate.add_argument("dataset", choices=("all",) + DATASET_KEYS)
    validate.add_argument("--config", default="configs/prepare_v1.yaml")
    validate.add_argument("--smoke", action="store_true")
    validate.set_defaults(func=command_validate)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
