# Locked Per-Seed Model Checkpoints

To keep the Git source tree lightweight while preserving full bit-level reproducibility of frozen and diagnostic evaluations, per-seed PyTorch checkpoints (`final_model.pt`) are packaged as versioned archives under **GitHub Releases** (`v1.0.0-r1`).

## 1. Checkpoint Inventory

| Archive Name | Protocol Role | Count | Expected Extraction Path |
| --- | --- | --- | --- |
| `checkpoints_primary_ablation_A1_A2_A4_A5.tar.gz` | Primary Liverpool frozen ablation (`A1`, `A2`, `A4`, `A5`; 3 splits x 6 views x 3 seeds) | `216` (`4 x 54`) | `../DZZ/dataset/radar_rffi_sim/runs_lora_iotj/iotj_pv_sipl_causal_ablation_full/` |
| `checkpoints_primary_single_factor_A4C.tar.gz` | Primary single-factor positive-set control (`A4C_raw_target_only_uniform`; 3 splits x 6 views x 3 seeds) | `54` | `artifacts/checkpoints/A4C_raw_target_only_uniform/` (or path passed via `--a4c-root`) |
| `checkpoints_external_phase_a_b.tar.gz` | Frozen external benchmarks (`DroneRFb-DIR`, `Robyns LoRa-22`, `WiSig ManyTx`; CE, AOPL, MV-APL, ARPL-style x 3 seeds) | `36` (`27 + 9`) | `artifacts/runs/` |
| `checkpoints_r1_logitnorm_tau020.tar.gz` | Post-freeze converged primary LogitNorm diagnostic (`T06 v2`, $\tau=0.20$, 54 runs) | `54` | `artifacts/round3_r2/t06_logitnorm_primary_tau020/` |

## 2. Verifying Frozen Replay (`T02` & `T03`)

After extracting the primary checkpoints, run the frozen-checkpoint replay gate. The replay gate verifies that the maximum absolute per-unit AUROC deviation for A2 and A5 does not exceed `0.001` across matched Main and Stress evaluations (observed max Main AUROC deviation: `4.04e-4` for A5, `4.29e-4` for A2):

```bash
python tools/run_round3_t02_t03_frozen_eval.py --batch-size 256 --check-replay
```
