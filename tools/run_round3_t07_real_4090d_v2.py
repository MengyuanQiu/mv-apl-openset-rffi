"""T07 v2 interleaved real frozen-checkpoint receiver timing with prototype scaling."""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

import run_round3_t02_t03_frozen_eval as ev

SPLIT, VIEW, SEED = "s0", "A", 42
METHODS = ("A2", "A5")
BATCHES = (1, 32, 256)
PROTOTYPE_COUNTS = (6, 12, 100)
MEASURES = (
    "h2d",
    "encoder_forward_with_head",
    "d2h_embedding",
    "cpu_cosine_decision",
    "end_to_end",
)
OUT = ev.PROJECT_ROOT / "artifacts/round3_r2/t07_real_4090d_v2_interleaved"


def predict(z, classes, rank, operational, tau):
    norm = ev._norm_rows(z)
    ids = classes[(norm @ rank.T).argmax(axis=1)]
    scores = (norm @ operational.T).max(axis=1)
    return ids, scores, scores >= tau


def elapsed_ms(start):
    return (time.perf_counter_ns() - start) / 1e6


def build_proto_bank(rank_6, op_6, classes_6, raw_norm_rows, target_p):
    if target_p == 6:
        return classes_6, rank_6, op_6
    extra_n = int(target_p) - 6
    if extra_n <= 0:
        raise ValueError("Unsupported prototype count: {}".format(target_p))
    indices = np.linspace(0, len(raw_norm_rows) - 1, extra_n, dtype=int)
    extra = raw_norm_rows[indices]
    rank_p = np.vstack([rank_6, extra]).astype(rank_6.dtype, copy=False)
    op_p = np.vstack([op_6, extra]).astype(op_6.dtype, copy=False)
    classes_p = np.arange(target_p, dtype=np.int64)
    return classes_p, rank_p, op_p


@torch.inference_mode()
def benchmark_pair_interleaved(
    models,
    banks,
    taus,
    cpu_batches,
    device,
    warmup,
    repeats,
):
    gpu = device.type == "cuda"
    sync = torch.cuda.synchronize if gpu else (lambda: None)

    def run_e2e(method, x):
        classes, rank, op = banks[method]
        tau = taus[method]
        xb = x.to(device, non_blocking=False)
        z, _ = models[method](xb)
        return predict(z.cpu().numpy(), classes, rank, op, tau)

    # Warmup interleaved (A2 then A5)
    for i in range(warmup):
        x = cpu_batches[i % len(cpu_batches)]
        for method in METHODS:
            run_e2e(method, x)
    sync()

    records = {
        m: {phase: [] for phase in MEASURES}
        for m in METHODS
    }

    # Strictly interleaved end-to-end phase
    for i in range(repeats):
        x = cpu_batches[i % len(cpu_batches)]
        order = ("A2", "A5") if (i % 2 == 0) else ("A5", "A2")
        for slot, method in enumerate(order):
            start = time.perf_counter_ns()
            run_e2e(method, x)
            records[method]["end_to_end"].append((i, slot, elapsed_ms(start)))

    # Strictly interleaved component measurements (separated from end-to-end)
    for i in range(repeats):
        x = cpu_batches[i % len(cpu_batches)]
        order = ("A2", "A5") if (i % 2 == 0) else ("A5", "A2")
        for slot, method in enumerate(order):
            classes, rank, op = banks[method]
            tau = taus[method]
            start = time.perf_counter_ns()
            xb = x.to(device, non_blocking=False)
            sync()
            records[method]["h2d"].append((i, slot, elapsed_ms(start)))

            start = time.perf_counter_ns()
            z, _ = models[method](xb)
            sync()
            records[method]["encoder_forward_with_head"].append((i, slot, elapsed_ms(start)))

            start = time.perf_counter_ns()
            z_np = z.cpu().numpy()
            records[method]["d2h_embedding"].append((i, slot, elapsed_ms(start)))

            start = time.perf_counter_ns()
            predict(z_np, classes, rank, op, tau)
            records[method]["cpu_cosine_decision"].append((i, slot, elapsed_ms(start)))

    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-smoke", action="store_true")
    args = parser.parse_args()
    gpu = not args.cpu_smoke

    if gpu:
        if not torch.cuda.is_available() or "4090 D" not in torch.cuda.get_device_name(0):
            raise RuntimeError("Formal T07 v2 requires the designated RTX 4090 D")
        smi = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
            text=True,
        )
        if any(line.strip().isdigit() and int(line.strip()) != os.getpid() for line in smi.splitlines()):
            raise RuntimeError("Do not benchmark while another GPU job is active")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False

    device = torch.device("cuda:0" if gpu else "cpu")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

    with threadpool_limits(limits=1):
        ram = ev.preload_lora_views()
        known = sorted(map(int, ev.DEFAULT_DEVICE_SPLITS[SPLIT]["known"]))
        unknown = sorted(map(int, ev.DEFAULT_DEVICE_SPLITS[SPLIT]["unknown"]))
        sx, sy = ev._gather_view_tensors(ram, "residential", known, ev.PLAN.proto_offset, ev.PLAN.proto_count)
        train_views = ev.train_views_for_heldout(list(ev.SOURCE_VIEWS), VIEW)
        vx = torch.cat(
            [ev._gather_view_tensors(ram, v, known, ev.PLAN.val_offset, ev.PLAN.val_count)[0] for v in train_views]
        )
        queries = torch.stack(
            [ram[(VIEW, d)][i] for i in range(ev.PLAN.heldout_query_count) for d in known + unknown]
        ).float().contiguous()
        del ram

        models = {}
        taus = {}
        refs = {}
        banks_by_p = {p: {} for p in PROTOTYPE_COUNTS}

        for method in METHODS:
            _, path = ev.METHOD_SPECS[method]
            p = path / "split_s0/heldout_A/seed_042/final_model.pt"
            model, _ = ev.load_model(p, device)
            model.float().eval()
            raw, _ = ev._forward_tensor(model, sx, device, 256)
            raw_norm = ev._norm_rows(raw)
            classes_6, rank_6 = ev.build_prototypes(raw_norm, sy)
            stats = ev.fit_embedding_score_stats(raw, sy)
            vz, _ = ev._forward_tensor(model, vx, device, 256)
            tau = float(np.quantile(ev.score_embeddings(vz, stats)["prototype_cosine"].astype(np.float64), 0.05))
            z, _ = ev._forward_tensor(model, queries[:32], device, 32)
            ids, scores, accepted = predict(z, classes_6, rank_6, stats["protos"], tau)
            ref_ids, _ = ev.predict_with_prototypes(z, classes_6, rank_6)
            ref_scores = ev.score_embeddings(z, stats)["prototype_cosine"]
            assert len(classes_6) == 6 and np.array_equal(ids, ref_ids)
            assert np.allclose(scores, ref_scores, rtol=0, atol=1e-7)
            assert np.array_equal(accepted, ref_scores >= tau) and np.isfinite(scores).all()

            models[method] = model
            taus[method] = tau
            refs[method] = {
                "checkpoint": ev._rel(p),
                "calibration_count": len(vx),
                "q05_threshold": tau,
                "base_prototypes": len(classes_6),
                "embedding_dim": int(raw.shape[1]),
                "parity_packets": int(len(z)),
            }
            for target_p in PROTOTYPE_COUNTS:
                banks_by_p[target_p][method] = build_proto_bank(
                    rank_6, stats["protos"], classes_6, raw_norm, target_p
                )

        summary, samples = [], []
        warmup, repeats = (30, 150) if gpu else (1, 2)
        batch_list = BATCHES if gpu else (1, 32)
        p_list = PROTOTYPE_COUNTS if gpu else (6, 12)

        for target_p in p_list:
            for batch in batch_list:
                pool = [x for x in queries.split(batch) if len(x) == batch]
                if not pool:
                    raise ValueError("Insufficient real query packets for batch {}".format(batch))
                rec_pair = benchmark_pair_interleaved(
                    models, banks_by_p[target_p], taus, pool, device, warmup, repeats
                )
                for method in METHODS:
                    common = dict(method=method, batch=batch, prototypes=target_p, dtype="FP32")
                    for phase in MEASURES:
                        items = rec_pair[method][phase]
                        vals = np.array([x[2] for x in items], dtype=np.float64)
                        if not np.isfinite(vals).all() or np.min(vals) <= 0:
                            raise ValueError("Invalid timer result")
                        p50, p95, p99 = np.percentile(vals, [50, 95, 99])
                        mean_v = float(np.mean(vals))
                        std_v = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
                        summary.append(
                            dict(
                                common,
                                phase=phase,
                                batches=len(vals),
                                p50_ms_per_batch=float(p50),
                                p95_ms_per_batch=float(p95),
                                p99_ms_per_batch=float(p99),
                                mean_ms_per_batch=mean_v,
                                std_ms_per_batch=std_v,
                                serial_signals_per_second=(batch * 1000.0 / mean_v if phase == "end_to_end" else ""),
                            )
                        )
                        for rep, slot, ms in items:
                            samples.append(
                                dict(
                                    common,
                                    phase=phase,
                                    repetition=int(rep),
                                    order_slot=int(slot),
                                    ms_per_batch=float(ms),
                                )
                            )

        out = OUT if gpu else OUT.parent / "_local_gate" / "t07_v2_cpu_smoke"
        out.mkdir(parents=True, exist_ok=True)
        for name, rows in (("timing.csv", summary), ("samples.csv", samples)):
            dest = out / name
            temp = dest.with_suffix(".tmp")
            with temp.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            temp.replace(dest)

        hardware = (
            subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
                text=True,
            ).strip()
            if gpu
            else "CPU smoke"
        )
        info = dict(
            hardware=hardware,
            python=platform.python_version(),
            torch=str(torch.__version__),
            cuda=torch.version.cuda,
            cudnn=torch.backends.cudnn.version(),
            platform=platform.platform(),
            split=SPLIT,
            query_view=VIEW,
            seed=SEED,
            real_query_pool=len(queries),
            checkpoint_refs=refs,
            precision="FP32, TF32 disabled on CUDA",
            host_memory="pageable",
            cpu_threads=1,
            warmup=warmup,
            repetitions=repeats,
            interleaved=True,
            interleave_schedule="even repetitions run A2 then A5; odd repetitions run A5 then A2; both models stay resident in CUDA memory",
            prototype_counts=list(p_list),
            prototype_bank_construction=(
                "P=6 uses exact 6 residential class prototypes; P=12 and P=100 append P-6 deterministic L2-normalized "
                "real residential packet embeddings sampled via np.linspace(0, len(raw)-1, P-6, dtype=int)"
            ),
            scorer="T02 learned cosine identity plus operational cosine q05 accept/reject",
            scope="normalized host tensor through identity/reject on CPU; excludes disk, packet capture, preprocessing, checkpoint loading, prototype building and calibration",
            method="wall-clock p50, p95, p99 and mean; component measurements synchronized separately from end-to-end; no pipelining",
            formal=gpu,
        )
        ev._atomic_write_text(out / "protocol.json", json.dumps(info, indent=2, allow_nan=False))
        print("T07 v2 timing complete:", out, "summary_rows:", len(summary), "sample_rows:", len(samples), flush=True)


if __name__ == "__main__":
    main()
