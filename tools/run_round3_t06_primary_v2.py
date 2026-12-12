"""T06 Primary LogitNorm v2 runner: configurable temperature, probe support, CA metric, and convergence logging."""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tools import run_round3_primary_lora_train as base  # noqa: E402


def format_variant(tau: float) -> str:
    return "logitnorm_tau{:03d}".format(int(round(float(tau) * 100)))


def build_jobs(variant: str, only_cells: Optional[str]) -> List[Dict[str, Any]]:
    all_jobs: List[Dict[str, Any]] = []
    for split_id in base.SPLITS:
        for heldout in base.HELDOUT_VIEWS:
            for seed in base.SEEDS:
                all_jobs.append(
                    {
                        "task": "t06_v2",
                        "variant": variant,
                        "split_id": split_id,
                        "heldout_view": heldout,
                        "seed": int(seed),
                    }
                )
    if not only_cells:
        return all_jobs
    allowed = set()
    for token in only_cells.split(","):
        tok = token.strip()
        if not tok:
            continue
        parts = tok.split(":")
        if len(parts) != 3:
            raise ValueError("Invalid --only-cells entry (expected split:view:seed): {}".format(tok))
        allowed.add((parts[0].strip(), parts[1].strip(), int(parts[2].strip())))
    filtered = [
        j for j in all_jobs if (j["split_id"], j["heldout_view"], int(j["seed"])) in allowed
    ]
    if len(filtered) != len(allowed):
        raise ValueError(
            "Some --only-cells entries were invalid: matched {}/{}".format(len(filtered), len(allowed))
        )
    return filtered


def evaluate_model_with_ca(
    model: torch.nn.Module,
    ram_store: Mapping[Tuple[str, int], torch.Tensor],
    split_id: str,
    heldout: str,
    val_views: Sequence[str],
    val_offset: int,
    val_count: int,
    device: torch.device,
    eval_batch_size: int,
) -> Dict[str, Any]:
    model.eval()
    split_cfg = base.DEFAULT_DEVICE_SPLITS[split_id]
    known_devs = [int(d) for d in split_cfg["known"]]
    unknown_devs = [int(d) for d in split_cfg["unknown"]]
    label_map = {int(dev): idx for idx, dev in enumerate(sorted(known_devs))}

    # Prototypes from residential 160..199
    xp, yp_dev = base._gather_view_tensors(
        ram_store, "residential", known_devs, base.PLAN.proto_offset, base.PLAN.proto_count
    )
    yp_idx = np.asarray([label_map[int(d)] for d in yp_dev], dtype=np.int64)
    zp_raw, _ = base._forward_tensor(model, xp, device, eval_batch_size)
    rank_classes, rank_protos = base.build_prototypes(base._norm_rows(zp_raw), yp_idx)
    emb_stats = base.fit_embedding_score_stats(zp_raw, yp_idx)

    # Known validation scores (for q05 threshold)
    val_xs: List[torch.Tensor] = []
    for vv in val_views:
        xv, _ = base._gather_view_tensors(ram_store, vv, known_devs, val_offset, val_count)
        val_xs.append(xv)
    zv_raw, lv = base._forward_tensor(model, torch.cat(val_xs, dim=0), device, eval_batch_size)
    val_cos = base.score_embeddings(zv_raw, emb_stats)["prototype_cosine"].astype(np.float64)
    val_logits = base.score_logits(lv)
    tau_cos = float(np.quantile(val_cos, 0.05))
    tau_native = {k: float(np.quantile(v.astype(np.float64), 0.05)) for k, v in val_logits.items()}

    # Unseen 50-packet enrollment prototypes
    xe, ye_dev = base._gather_view_tensors(
        ram_store, "residential", unknown_devs, 0, base.PLAN.unseen_enroll_count
    )
    ze_raw, _ = base._forward_tensor(model, xe, device, eval_batch_size)
    enr_classes, enr_protos = base.build_prototypes(base._norm_rows(ze_raw), ye_dev)

    query_specs: List[Tuple[str, str]] = [("Main", heldout)] + [("Stress:" + sv, sv) for sv in base.STRESS_VIEWS]
    out: Dict[str, Any] = {"tau_cosine_q05": tau_cos, "views": {}}

    for tag, qv in query_specs:
        xk, yk_dev = base._gather_view_tensors(ram_store, qv, known_devs, 0, base.PLAN.heldout_query_count)
        xu, yu_dev = base._gather_view_tensors(ram_store, qv, unknown_devs, 0, base.PLAN.heldout_query_count)
        zk_raw, lk = base._forward_tensor(model, xk, device, eval_batch_size)
        zu_raw, lu = base._forward_tensor(model, xu, device, eval_batch_size)

        yk_idx = np.asarray([label_map[int(d)] for d in yk_dev], dtype=np.int64)
        closed_preds = np.argmax(lk, axis=1)
        closed_corr = closed_preds == yk_idx

        zk_norm = base._norm_rows(zk_raw)
        zu_norm = base._norm_rows(zu_raw)
        pred_idx, rank_k = base.predict_with_prototypes(zk_norm, rank_classes, rank_protos)
        _, rank_u = base.predict_with_prototypes(zu_norm, rank_classes, rank_protos)
        proto_corr = pred_idx == yk_idx

        op_k = base.score_embeddings(zk_raw, emb_stats)["prototype_cosine"].astype(np.float64)
        op_u = base.score_embeddings(zu_raw, emb_stats)["prototype_cosine"].astype(np.float64)

        pred_enr, _ = base.predict_with_prototypes(zu_norm, enr_classes, enr_protos)
        enr_acc = float(accuracy_score(yu_dev, pred_enr))

        cos_metrics = {
            "closed_set_target_acc": float(np.mean(closed_corr)),
            "prototype_known_acc": float(np.mean(proto_corr)),
            "open_set_AUROC": base._auroc(rank_k.astype(np.float64), rank_u.astype(np.float64)),
            "open_set_AUPR": base._aupr(rank_k.astype(np.float64), rank_u.astype(np.float64)),
            "open_set_FPR95": base._fpr95(rank_k.astype(np.float64), rank_u.astype(np.float64)),
            "open_set_EER": base._eer(rank_k.astype(np.float64), rank_u.astype(np.float64)),
            "OSCR": base._fast_oscr(rank_k.astype(np.float64), proto_corr, rank_u.astype(np.float64)),
            "registered_TAR_q05": float(np.mean(op_k >= tau_cos)),
            "unauthorized_FAR_q05": float(np.mean(op_u >= tau_cos)),
            "correct_accept_q05": float(np.mean(proto_corr & (op_k >= tau_cos))),
            "unseen_enrollment_acc": enr_acc,
        }

        native_scores_k = base.score_logits(lk)
        native_scores_u = base.score_logits(lu)
        native_metrics: Dict[str, Dict[str, float]] = {}
        for s_name in ("msp", "maxlogit", "energy"):
            sk = native_scores_k[s_name].astype(np.float64)
            su = native_scores_u[s_name].astype(np.float64)
            tau_s = tau_native[s_name]
            native_metrics[s_name] = {
                "known_acc": float(np.mean(closed_corr)),
                "open_set_AUROC": base._auroc(sk, su),
                "open_set_AUPR": base._aupr(sk, su),
                "open_set_FPR95": base._fpr95(sk, su),
                "open_set_EER": base._eer(sk, su),
                "OSCR": base._fast_oscr(sk, closed_corr, su),
                "registered_TAR_q05": float(np.mean(sk >= tau_s)),
                "unauthorized_FAR_q05": float(np.mean(su >= tau_s)),
                "correct_accept_q05": float(np.mean(closed_corr & (sk >= tau_s))),
            }

        out["views"][tag] = {"prototype_cosine": cos_metrics, "native": native_metrics}

    return out


def run_one_job(
    job: Mapping[str, Any],
    ram_store: Mapping[Tuple[str, int], torch.Tensor],
    out_root: Path,
    device: torch.device,
    tau: float,
    lr: float,
    epochs: int,
    amp: bool,
    eval_batch_size: int,
) -> Dict[str, Any]:
    variant = str(job["variant"])
    split_id = str(job["split_id"])
    heldout = str(job["heldout_view"])
    seed = int(job["seed"])

    run_dir = out_root / variant / ("split_" + split_id) / ("heldout_" + heldout) / ("seed_{:03d}".format(seed))
    eval_path = run_dir / "eval.json"
    summary_path = run_dir / "summary.json"
    ckpt_path = run_dir / "final_model.pt"
    if eval_path.exists() and summary_path.exists() and ckpt_path.exists() and ckpt_path.stat().st_size > 0:
        return json.loads(eval_path.read_text(encoding="utf-8"))

    base._set_seed(seed)
    split_cfg = base.DEFAULT_DEVICE_SPLITS[split_id]
    known_devs = [int(d) for d in split_cfg["known"]]
    label_map = {int(dev): idx for idx, dev in enumerate(sorted(known_devs))}

    train_views = base.train_views_for_heldout(list(base.SOURCE_VIEWS), heldout)
    val_views = list(train_views)
    val_offset, val_count = base.PLAN.val_offset, base.PLAN.val_count

    method_cfg = copy.deepcopy(base.DEFAULT_METHOD_CFG)
    method_cfg["pv_sipl"]["view_vocab"] = list(train_views)
    method_cfg["name"] = variant
    method_cfg["method_type"] = "logitnorm"
    method_cfg["pv_sipl"]["enabled"] = False
    method_cfg["loss"]["w_supcon"] = 0.0
    method_cfg["loss"]["w_proto_margin"] = 0.0
    method_cfg["loss"]["logitnorm_tau"] = float(tau)
    method_cfg["train"]["lr"] = float(lr)
    method_cfg["train"]["epochs"] = int(epochs)

    train_cfg = method_cfg["train"]
    batch_size = int(train_cfg["batch_size"])
    samples_per_epoch = int(train_cfg["samples_per_epoch"])

    model = base.build_lora_legacy_model(method_cfg, num_classes=len(label_map)).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg["lr"]),
        weight_decay=float(train_cfg["weight_decay"]),
    )
    warmup = min(int(train_cfg["warmup_epochs"]), max(0, epochs - 1))
    if warmup > 0 and epochs > warmup:
        scheduler: Any = torch.optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[
                torch.optim.lr_scheduler.LinearLR(
                    optimizer, start_factor=float(train_cfg["warmup_start_factor"]), total_iters=warmup
                ),
                torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer, T_max=max(1, epochs - warmup), eta_min=float(train_cfg["min_lr"])
                ),
            ],
            milestones=[warmup],
        )
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, epochs), eta_min=float(train_cfg["min_lr"])
        )

    use_amp = bool(amp and device.type == "cuda")
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    view_vocab = {str(v): idx for idx, v in enumerate(train_views)}
    grad_clip = float(train_cfg["grad_clip"])

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t_start = time.time()
    total_forward_samples = 0
    last_loss = 0.0
    last_acc = 0.0

    for epoch in range(1, epochs + 1):
        model.train()
        # Preserve original T06 packet sampling RNG schedule
        rng = np.random.default_rng(base._seed_for("t06", "logitnorm_tau004", split_id, heldout, seed, epoch))
        batches = base._sample_epoch_pairs(
            ram_store,
            train_views,
            known_devs,
            label_map,
            samples_per_epoch,
            batch_size,
            base.PLAN.train_count,
            rng,
        )
        ep_losses: List[float] = []
        ep_accs: List[float] = []
        any_stepped = False
        for xb_tuple in batches:
            optimizer.zero_grad(set_to_none=True)
            loss, acc, fwd_n = base._compute_batch_loss(
                model, xb_tuple, device, method_cfg, None, view_vocab, use_amp
            )
            total_forward_samples += int(fwd_n)
            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scale_before = float(scaler.get_scale())
            scaler.step(optimizer)
            scaler.update()
            if float(scaler.get_scale()) >= scale_before:
                any_stepped = True
            ep_losses.append(float(loss.detach().cpu()))
            ep_accs.append(float(acc))
        if any_stepped:
            scheduler.step()
        last_loss = float(np.mean(ep_losses))
        last_acc = float(np.mean(ep_accs))
        if epoch == 1 or epoch % 25 == 0 or epoch == epochs:
            print(
                "[t06_v2|{}|{}|{}|s{}] epoch {}/{} loss={:.4f} acc={:.4f}".format(
                    variant, split_id, heldout, seed, epoch, epochs, last_loss, last_acc
                ),
                flush=True,
            )

    elapsed_sec = time.time() - t_start
    peak_mib = float(torch.cuda.max_memory_allocated(device)) / float(2**20) if device.type == "cuda" else 0.0

    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "method_cfg": method_cfg,
            "method": variant,
            "method_type": "logitnorm",
            "num_classes": len(label_map),
            "label_map": label_map,
            "split_id": split_id,
            "heldout_view": heldout,
            "seed": seed,
            "checkpoint_kind": "final",
        },
        ckpt_path,
    )

    eval_payload = evaluate_model_with_ca(
        model,
        ram_store,
        split_id,
        heldout,
        val_views,
        val_offset,
        val_count,
        device,
        eval_batch_size=eval_batch_size,
    )
    eval_record = {
        "task": "t06_v2",
        "variant": variant,
        "tau": float(tau),
        "lr": float(lr),
        "epochs": int(epochs),
        "split_id": split_id,
        "heldout_view": heldout,
        "seed": seed,
        "train_views": train_views,
        "val_views": val_views,
        "checkpoint": base._rel(ckpt_path),
        **eval_payload,
    }
    summary_record = {
        "task": "t06_v2",
        "variant": variant,
        "tau": float(tau),
        "lr": float(lr),
        "split_id": split_id,
        "heldout_view": heldout,
        "seed": seed,
        "epochs": int(epochs),
        "elapsed_sec": elapsed_sec,
        "elapsed_min": elapsed_sec / 60.0,
        "total_forward_samples": total_forward_samples,
        "peak_gpu_allocated_mib": peak_mib,
        "amp_enabled": use_amp,
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "final_train_loss": last_loss,
        "final_train_acc": last_acc,
        "converged_ge_95": bool(last_acc >= 0.95),
        "train_views": train_views,
        "val_views": val_views,
    }
    base._atomic_write_text(summary_path, json.dumps(summary_record, indent=2))
    base._atomic_write_text(eval_path, json.dumps(eval_record, indent=2))
    return eval_record


def aggregate(out_root: Path, variant: str, only_cells: Optional[str]) -> None:
    expected = {
        (j["variant"], j["split_id"], j["heldout_view"], int(j["seed"]))
        for j in build_jobs(variant, only_cells)
    }
    eval_files = sorted(out_root.glob("{}/split_*/heldout_*/seed_*/eval.json".format(variant)))
    seen = set()
    unit_rows: List[Dict[str, Any]] = []
    for ep in eval_files:
        rec = json.loads(ep.read_text(encoding="utf-8"))
        key = (rec["variant"], rec["split_id"], rec["heldout_view"], int(rec["seed"]))
        if key not in expected or key in seen:
            raise ValueError("Unexpected or duplicate result: {}".format(ep))
        for name in ("summary.json", "final_model.pt"):
            comp = ep.with_name(name)
            if not comp.is_file() or comp.stat().st_size <= 0:
                raise ValueError("Missing companion: {}".format(comp))
        seen.add(key)
        summ = json.loads(ep.with_name("summary.json").read_text(encoding="utf-8"))
        train_acc = float(summ.get("final_train_acc", np.nan))
        train_loss = float(summ.get("final_train_loss", np.nan))
        conv_flag = int(bool(train_acc >= 0.95)) if np.isfinite(train_acc) else 0
        row_base = {
            "task": "t06_v2",
            "variant": rec["variant"],
            "tau": float(rec.get("tau", np.nan)),
            "split_id": rec["split_id"],
            "heldout_view": rec["heldout_view"],
            "seed": int(rec["seed"]),
            "elapsed_sec": float(summ.get("elapsed_sec", np.nan)),
            "total_forward_samples": int(summ.get("total_forward_samples", 0)),
            "final_train_acc": train_acc,
            "final_train_loss": train_loss,
            "converged_ge_95": conv_flag,
        }
        unit_rows.append(
            {
                **row_base,
                "setting": "Main",
                "query_view": "heldout_" + rec["heldout_view"],
                "scorer": "prototype_cosine",
                **rec["views"]["Main"]["prototype_cosine"],
            }
        )
        for s_name, s_vals in rec["views"]["Main"]["native"].items():
            unit_rows.append(
                {
                    **row_base,
                    "setting": "Main",
                    "query_view": "heldout_" + rec["heldout_view"],
                    "scorer": "native_" + s_name,
                    "closed_set_target_acc": s_vals["known_acc"],
                    "prototype_known_acc": s_vals["known_acc"],
                    "open_set_AUROC": s_vals["open_set_AUROC"],
                    "open_set_AUPR": s_vals["open_set_AUPR"],
                    "open_set_FPR95": s_vals["open_set_FPR95"],
                    "open_set_EER": s_vals["open_set_EER"],
                    "OSCR": s_vals["OSCR"],
                    "registered_TAR_q05": s_vals["registered_TAR_q05"],
                    "unauthorized_FAR_q05": s_vals["unauthorized_FAR_q05"],
                    "correct_accept_q05": s_vals["correct_accept_q05"],
                    "unseen_enrollment_acc": np.nan,
                }
            )
        for sv in base.STRESS_VIEWS:
            unit_rows.append(
                {
                    **row_base,
                    "setting": "Stress",
                    "query_view": sv,
                    "scorer": "prototype_cosine",
                    **rec["views"]["Stress:" + sv]["prototype_cosine"],
                }
            )
            for s_name, s_vals in rec["views"]["Stress:" + sv]["native"].items():
                unit_rows.append(
                    {
                        **row_base,
                        "setting": "Stress",
                        "query_view": sv,
                        "scorer": "native_" + s_name,
                        "closed_set_target_acc": s_vals["known_acc"],
                        "prototype_known_acc": s_vals["known_acc"],
                        "open_set_AUROC": s_vals["open_set_AUROC"],
                        "open_set_AUPR": s_vals["open_set_AUPR"],
                        "open_set_FPR95": s_vals["open_set_FPR95"],
                        "open_set_EER": s_vals["open_set_EER"],
                        "OSCR": s_vals["OSCR"],
                        "registered_TAR_q05": s_vals["registered_TAR_q05"],
                        "unauthorized_FAR_q05": s_vals["unauthorized_FAR_q05"],
                        "correct_accept_q05": s_vals["correct_accept_q05"],
                        "unseen_enrollment_acc": np.nan,
                    }
                )

    if expected != seen:
        missing = sorted(expected - seen)
        raise ValueError("Missing {} jobs; examples: {}".format(len(missing), missing[:5]))

    base._write_csv(out_root / "t06_unit_detail.csv", unit_rows)
    df = pd.DataFrame(unit_rows)
    metric_cols = [
        "closed_set_target_acc",
        "prototype_known_acc",
        "open_set_AUROC",
        "open_set_AUPR",
        "open_set_FPR95",
        "open_set_EER",
        "OSCR",
        "registered_TAR_q05",
        "unauthorized_FAR_q05",
        "correct_accept_q05",
    ]
    df_u = df.groupby(
        ["variant", "setting", "scorer", "split_id", "heldout_view", "seed"], as_index=False
    )[metric_cols + ["final_train_acc", "final_train_loss", "converged_ge_95"]].mean()
    df_c = df_u.groupby(
        ["variant", "setting", "scorer", "split_id", "heldout_view"], as_index=False
    )[metric_cols + ["final_train_acc", "final_train_loss", "converged_ge_95"]].mean()

    conv_units = df_u.drop_duplicates(["split_id", "heldout_view", "seed"])
    converged_run_count = int((conv_units["final_train_acc"] >= 0.95).sum())
    total_run_count = int(len(conv_units))

    sum_rows: List[Dict[str, Any]] = []
    for (var_name, setting, scorer), grp in df_c.groupby(["variant", "setting", "scorer"]):
        row_s: Dict[str, Any] = {
            "task": "t06_v2",
            "variant": var_name,
            "setting": setting,
            "scorer": scorer,
            "cluster_count": int(len(grp)),
            "total_run_count": total_run_count,
            "converged_ge_95_runs": converged_run_count,
            "final_train_acc_mean": float(conv_units["final_train_acc"].mean()),
        }
        for col in metric_cols:
            vals = grp[col].to_numpy(dtype=np.float64)
            if len(vals) >= 2 and np.all(np.isfinite(vals)):
                m, _, lo, hi = base._bootstrap_ci(
                    vals, 10000, base._seed_for("t06_v2", var_name, setting, scorer, col)
                )
            else:
                m = float(np.mean(vals))
                lo = hi = m
            row_s[col + "_mean"] = m
            row_s[col + "_ci95_low"] = lo
            row_s[col + "_ci95_high"] = hi
        sum_rows.append(row_s)

    base._write_csv(out_root / "t06_summary.csv", sum_rows)
    base._atomic_write_text(out_root / "t06_summary.json", json.dumps(sum_rows, indent=2))
    print(
        "Aggregated t06_v2 ({}) -> {} summary rows; converged {}/{} runs.".format(
            variant, len(sum_rows), converged_run_count, total_run_count
        ),
        flush=True,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tau", type=float, required=True)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--only-cells", type=str, default=None)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--aggregate-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_root = (PROJECT_ROOT / args.out_dir).resolve()
    variant = format_variant(args.tau)
    if args.aggregate_only:
        aggregate(out_root, variant, args.only_cells)
        return

    jobs = build_jobs(variant, args.only_cells)
    shard_jobs = [j for idx, j in enumerate(jobs) if (idx % int(args.num_shards)) == int(args.shard_index)]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Preloading 12 LoRa HDF5 views into RAM...", flush=True)
    ram_store = base.preload_lora_views()
    print(
        "Running {} jobs for {} (tau={}, lr={}, epochs={}) on {} (shard {}/{})".format(
            len(shard_jobs),
            variant,
            args.tau,
            args.lr,
            args.epochs,
            torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
            args.shard_index,
            args.num_shards,
        ),
        flush=True,
    )
    for j in shard_jobs:
        run_one_job(
            j,
            ram_store,
            out_root,
            device,
            tau=float(args.tau),
            lr=float(args.lr),
            epochs=int(args.epochs),
            amp=not args.no_amp,
            eval_batch_size=int(args.eval_batch_size),
        )
    if int(args.num_shards) == 1:
        aggregate(out_root, variant, args.only_cells)


if __name__ == "__main__":
    main()
