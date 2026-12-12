from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from rfexp.config import PROJECT_ROOT
from rfexp.utils import atomic_json


def read_cost(tag: str, dataset: str, method: str, seed: int) -> dict[str, Any]:
    path = (
        PROJECT_ROOT
        / "artifacts/probe_runs"
        / tag
        / dataset
        / method
        / f"seed_{seed}"
        / "cost.json"
    )
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate single-vs-dual RF training probe.")
    parser.add_argument("--method", default="arpl")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--single-wall-seconds", type=float, required=True)
    parser.add_argument("--dual-wall-seconds", type=float, required=True)
    parser.add_argument("--minimum-makespan-speedup", type=float, default=1.20)
    parser.add_argument("--maximum-drone-slowdown", type=float, default=1.35)
    parser.add_argument("--formal", action="store_true")
    parser.add_argument("--minimum-updates", type=int, default=100)
    args = parser.parse_args()
    single_drone = read_cost("parallel_single_drone", "drone", args.method, args.seed)
    single_wisig = read_cost("parallel_single_wisig", "wisig", args.method, args.seed)
    dual_drone = read_cost("parallel_dual", "drone", args.method, args.seed)
    dual_wisig = read_cost("parallel_dual", "wisig", args.method, args.seed)
    makespan_speedup = args.single_wall_seconds / max(args.dual_wall_seconds, 1e-12)
    drone_slowdown = (
        float(dual_drone["seconds_per_optimizer_update"])
        / max(float(single_drone["seconds_per_optimizer_update"]), 1e-12)
    )
    wisig_slowdown = (
        float(dual_wisig["seconds_per_optimizer_update"])
        / max(float(single_wisig["seconds_per_optimizer_update"]), 1e-12)
    )
    checks = {
        "makespan_speedup": makespan_speedup >= args.minimum_makespan_speedup,
        "drone_slowdown": drone_slowdown <= args.maximum_drone_slowdown,
        "finite_costs": all(
            float(cost["seconds_per_optimizer_update"]) > 0.0
            for cost in (single_drone, single_wisig, dual_drone, dual_wisig)
        ),
        "minimum_updates": all(
            int(cost["optimizer_updates"]) >= args.minimum_updates
            for cost in (single_drone, single_wisig, dual_drone, dual_wisig)
        ),
    }
    core_passed = all(value for key, value in checks.items() if key != "minimum_updates")
    formal_passed = core_passed and checks["minimum_updates"]
    status = "PASS" if args.formal and formal_passed else ("DIAGNOSTIC" if not args.formal and core_passed else "FAIL")
    report = {
        "schema_version": "rfexp-parallel-probe-v1",
        "status": status,
        "formal_environment": bool(args.formal),
        "method": args.method,
        "seed": args.seed,
        "single_wall_seconds": args.single_wall_seconds,
        "dual_wall_seconds": args.dual_wall_seconds,
        "makespan_speedup": makespan_speedup,
        "drone_slowdown": drone_slowdown,
        "wisig_slowdown": wisig_slowdown,
        "thresholds": {
            "minimum_makespan_speedup": args.minimum_makespan_speedup,
            "maximum_drone_slowdown": args.maximum_drone_slowdown,
            "minimum_updates": args.minimum_updates,
        },
        "checks": checks,
        "costs": {
            "single_drone": single_drone,
            "single_wisig": single_wisig,
            "dual_drone": dual_drone,
            "dual_wisig": dual_wisig,
        },
    }
    output = PROJECT_ROOT / "artifacts/probe_results/parallel_training_probe_v1.json"
    atomic_json(output, report)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if status == "FAIL" or (args.formal and status != "PASS"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
