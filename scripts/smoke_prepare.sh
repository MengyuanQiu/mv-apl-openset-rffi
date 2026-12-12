#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

dataset="${1:-all}"
groups="${2:-1}"
python scripts/check_python.py
python -m unittest discover -s tests -v
python -m rfbench.cli prepare "$dataset" --config configs/prepare_v1.yaml --smoke-groups-per-cell "$groups"
python -m rfbench.cli validate "$dataset" --config configs/prepare_v1.yaml --smoke
