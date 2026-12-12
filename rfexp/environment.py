from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .config import load_config
from .utils import configure_torch_runtime, environment_deviations, environment_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate the current host against the frozen training environment.")
    parser.add_argument("--config", default="configs/experiment_v1.yaml")
    parser.add_argument("--allow-mismatch", action="store_true")
    args = parser.parse_args()
    config = load_config(Path(args.config))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    configure_torch_runtime(config["runtime"], device)
    deviations = environment_deviations(config["runtime"], device)
    report = environment_report(device)
    for key, value in report.items():
        print(f"{key}: {value}")
    if deviations:
        print("Frozen-environment deviations:")
        for deviation in deviations:
            print(f"- {deviation}")
        if not args.allow_mismatch:
            raise SystemExit(1)
    else:
        print("Frozen training environment: PASS")


if __name__ == "__main__":
    main()

