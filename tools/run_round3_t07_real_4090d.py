"""T07 real frozen-checkpoint receiver timing. No synthetic signals or weights."""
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
MEASURES = ("h2d", "encoder_forward_with_head", "d2h_embedding",
            "cpu_cosine_decision", "end_to_end")
OUT = ev.PROJECT_ROOT / "artifacts/round3_r2/t07_real_4090d"


def predict(z, classes, rank, operational, tau):
    norm = ev._norm_rows(z)
    ids = classes[(norm @ rank.T).argmax(axis=1)]
    scores = (norm @ operational.T).max(axis=1)
    return ids, scores, scores >= tau


def elapsed_ms(start):
    return (time.perf_counter_ns() - start) / 1e6


@torch.inference_mode()
def benchmark(model, cpu_batches, device, classes, rank, operational, tau, warmup, repeats):
    gpu = device.type == "cuda"
    sync = torch.cuda.synchronize if gpu else lambda: None
    def normal_packet(x):
        xb = x.to(device, non_blocking=False)
        z, _ = model(xb)
        return predict(z.cpu().numpy(), classes, rank, operational, tau)
    for i in range(warmup):
        normal_packet(cpu_batches[i % len(cpu_batches)])
    sync()
    rec = {name: [] for name in MEASURES}
    for i in range(repeats):
        x = cpu_batches[i % len(cpu_batches)]
        start = time.perf_counter_ns()
        normal_packet(x)
        rec["end_to_end"].append(elapsed_ms(start))
    for i in range(repeats):
        x = cpu_batches[i % len(cpu_batches)]
        start = time.perf_counter_ns()
        xb = x.to(device, non_blocking=False)
        sync()
        rec["h2d"].append(elapsed_ms(start))
        start = time.perf_counter_ns()
        z, _ = model(xb)
        sync()
        rec["encoder_forward_with_head"].append(elapsed_ms(start))
        start = time.perf_counter_ns()
        z = z.cpu().numpy()
        rec["d2h_embedding"].append(elapsed_ms(start))
        start = time.perf_counter_ns()
        predict(z, classes, rank, operational, tau)
        rec["cpu_cosine_decision"].append(elapsed_ms(start))
    return rec


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-smoke", action="store_true")
    args = parser.parse_args()
    gpu = not args.cpu_smoke
    if gpu:
        if not torch.cuda.is_available() or "4090 D" not in torch.cuda.get_device_name(0):
            raise RuntimeError("Formal T07 requires the designated RTX 4090 D")
        smi = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid",
                                       "--format=csv,noheader,nounits"], text=True)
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
        vx = torch.cat([ev._gather_view_tensors(ram, v, known, ev.PLAN.val_offset, ev.PLAN.val_count)[0]
                        for v in train_views])
        queries = torch.stack([ram[(VIEW, d)][i] for i in range(ev.PLAN.heldout_query_count)
                               for d in known + unknown]).float().contiguous()
        del ram
        summary, samples, refs = [], [], {}
        warmup, repeats = (30, 150) if gpu else (1, 2)
        for method in METHODS:
            _, path = ev.METHOD_SPECS[method]
            p = path / "split_s0/heldout_A/seed_042/final_model.pt"
            model, _ = ev.load_model(p, device)
            model.float().eval()
            raw, _ = ev._forward_tensor(model, sx, device, 256)
            classes, rank = ev.build_prototypes(ev._norm_rows(raw), sy)
            stats = ev.fit_embedding_score_stats(raw, sy)
            vz, _ = ev._forward_tensor(model, vx, device, 256)
            tau = float(np.quantile(ev.score_embeddings(vz, stats)["prototype_cosine"].astype(np.float64), .05))
            z, _ = ev._forward_tensor(model, queries[:32], device, 32)
            ids, scores, accepted = predict(z, classes, rank, stats["protos"], tau)
            ref_ids, _ = ev.predict_with_prototypes(z, classes, rank)
            ref_scores = ev.score_embeddings(z, stats)["prototype_cosine"]
            assert len(classes) == 6 and np.array_equal(ids, ref_ids)
            assert np.allclose(scores, ref_scores, rtol=0, atol=1e-7)
            assert np.array_equal(accepted, ref_scores >= tau) and np.isfinite(scores).all()
            refs[method] = {"checkpoint": ev._rel(p), "calibration_count": len(vx),
                            "q05_threshold": tau, "prototypes": len(classes),
                            "embedding_dim": raw.shape[1], "parity_packets": len(z)}
            for batch in BATCHES if gpu else (1, 32):
                pool = list(queries.split(batch))
                pool = [x for x in pool if len(x) == batch]
                if not pool:
                    raise ValueError("Insufficient real query packets for batch {}".format(batch))
                rec = benchmark(model, pool, device, classes, rank, stats["protos"], tau, warmup, repeats)
                common = dict(method=method, batch=batch, prototypes=len(classes), dtype="FP32")
                for phase, vals in rec.items():
                    if not np.isfinite(vals).all() or min(vals) <= 0:
                        raise ValueError("Invalid timer result")
                    p50, p95 = np.percentile(vals, [50, 95])
                    summary.append(dict(common, phase=phase, batches=len(vals),
                                        p50_ms_per_batch=p50, p95_ms_per_batch=p95,
                                        mean_ms_per_batch=np.mean(vals),
                                        serial_signals_per_second=(batch * 1000 / np.mean(vals)
                                            if phase == "end_to_end" else "")))
                    for i, ms in enumerate(vals):
                        samples.append(dict(common, phase=phase, repetition=i, ms_per_batch=ms))
            del model
        out = OUT if gpu else OUT.parent / "_local_gate" / "t07_real_cpu_smoke"
        out.mkdir(parents=True, exist_ok=True)
        for name, rows in (("timing.csv", summary), ("samples.csv", samples)):
            dest = out / name
            temp = dest.with_suffix(".tmp")
            with temp.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            temp.replace(dest)
        hardware = subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                                             "--format=csv,noheader"], text=True).strip() if gpu else "CPU smoke"
        info = dict(hardware=hardware, python=platform.python_version(), torch=str(torch.__version__),
                    cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                    platform=platform.platform(), split=SPLIT, query_view=VIEW, seed=SEED,
                    real_query_pool=len(queries), checkpoint_refs=refs, precision="FP32, TF32 disabled on CUDA",
                    host_memory="pageable", cpu_threads=1, warmup=warmup, repetitions=repeats,
                    scorer="T02 learned cosine identity plus operational cosine q05 accept/reject",
                    scope="normalized host tensor through identity/reject on CPU; excludes disk, packet capture, preprocessing, checkpoint loading, prototype building and calibration",
                    method="wall-clock p50 and p95; component measurements synchronized separately from end-to-end; no pipelining",
                    formal=gpu)
        ev._atomic_write_text(out / "protocol.json", json.dumps(info, indent=2, allow_nan=False))
        print("T07 timing complete:", out, "rows:", len(summary), flush=True)


if __name__ == "__main__":
    main()

