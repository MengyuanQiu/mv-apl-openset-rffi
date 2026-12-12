# Reproducibility Artifact Inventory (R2-12) — IoT-74169-2026 (R1 Minor Revision)

All paths below are relative to the public GitHub repository root. Per third-party dataset licensing and open-science practice, **raw public datasets are not redistributed**; our release provides official dataset download links, directory/preparation instructions, and paper citations alongside frozen manifests, configurations, SHA-256 digests, evaluation scripts, per-seed checkpoint instructions, and separately labeled post-freeze diagnostics.

## 1. Public Third-Party Datasets (Official Links, Instructions, and Citations Only)
- **Liverpool LoRa RFFI Corpus (Primary Benchmark, Devices 31--40):** G. Shen, J. Zhang, A. Marshall, and J. Cavallaro, "Towards scalable and channel-robust radio frequency fingerprint identification for LoRa," *IEEE Trans. Inf. Forensics Security*, vol. 17, pp. 774--787, 2022 (`IEEE DataPort` / author release; HDF5 packet role indices defined in Table I and Supplement Sec. S2).
- **DroneRFb-DIR (External Benchmark 1):** J. Ren, N. Yu, C. Zhou, Z. Shi, and J. Chen, "DroneRFb-DIR: A radio-frequency signal dataset for non-cooperative drone individual recognition," *J. Electron. Inf. Technol.*, vol. 47, no. 3, pp. 573--581, 2025, doi: `10.11999/JEIT240804` (file-level assignments in `drone_file_manifest_v1.csv` and `drone_manifest_v1.csv`).
- **Robyns LoRa-22 (External Benchmark 2):** P. Robyns, E. Marin, W. Lamotte, P. Quax, D. Singelée, and B. Preneel, "Physical-layer fingerprinting of LoRa devices using supervised and zero-shot learning," in *Proc. ACM WiSec*, 2017, pp. 58--63 (Zenodo public archive, `10.5281/zenodo.583965`, 1-MS/s collection; frame-level assignments and `sample_sha256` in `robyns_manifest_v1.csv`).
- **WiSig Compact / ManyTx (External Benchmark 3):** S. Hanna, S. Karunaratne, and D. Cabric, "WiSig: A large-scale WiFi signal dataset for receiver and channel agnostic RF fingerprinting," *IEEE Access*, vol. 10, pp. 22808--22818, 2022 (UCLA WiSig public release; non-equalized 256-sample ManyTx packet assignments and `sample_sha256` in `wisig_manifest_v1.csv`).

## 2. Frozen Protocol, Split/Role Manifests, and Integrity Digests
- **Split and role manifests:** `drone_file_manifest_v1.csv`, `drone_manifest_v1.csv`, `robyns_manifest_v1.csv`, `wisig_manifest_v1.csv`, `drone_identity_split_v1.csv`, `robyns_identity_split_v1.csv`, `wisig_identity_split_v1.csv`, `wisig_receiver_split_v1.csv`
- **Preprocessing and protocol definition:** `preprocessing_v1.yaml`, `revision_open_set_protocol_v1.md`, `protocol_audit_v1.json`
- **SHA-256 integrity digests:**
  - `protocol_identity_splits_v1.sha256` (identity and receiver split manifests)
  - `protocol_bundle_v1.sha256` (complete 13-file frozen protocol bundle)
  - `converted_h5_v1.sha256` (verified full-file SHA-256 digests of `drone_rfb_dir_v1.h5`, `robyns_lora22_v1.h5`, and `wisig_manytx_v1.h5`)
  - `public_release_code_v1.sha256` (verified 124-file SHA-256 manifest for the current public release code/configs)
  - `project_code_v1.sha256` (historical Phase A--C full-workspace snapshot, retained for provenance)
  - Processed per-sample `sample_sha256` fields inside `robyns_manifest_v1.csv` and `wisig_manifest_v1.csv`
  - `tools/compute_raw_dataset_sha256.py` (deterministic utility to compute and verify `raw_source_files_v1.sha256` over local raw third-party archives without redistributing raw data)

## 3. Original Locked Checkpoints and Training Wall-Time Records
- **Primary LoRa 54-unit checkpoints (`split x view x seed` across `A1, A2, A4, A4C, A5`) and External 36-unit Phase A/B checkpoints:** Distributed via GitHub Releases assets (documented in `CHECKPOINTS.md` with directory layout and verification instructions).
- **Training optimization & wall-time audit (`T01`):** `results/post_freeze_diagnostics/t01_stats/t01_training_wall_time.csv`

## 4. Frozen Replay & Full-Bank Enrollment (`T02`, `T03`)
- **Frozen operating-point replay, `FPR@95TPR`, and `A4 - A4C` single-factor positive-set control (`T02`):** `results/post_freeze_diagnostics/t02_frozen_eval/`
- **Full-bank 8-prototype & 10-prototype enrollment curves (`T03`):** `results/post_freeze_diagnostics/t03_enrollment/`

## 5. Separately Labeled Post-Freeze Revision Diagnostics (`T04`--`T07`, `P4`/`P5`)
- **Expanded augmentation sensitivity (`s1, s2`, seed 42; 36 runs, `T04`):** `results/post_freeze_diagnostics/t04_aug_sens_v2/`
- **Strict capture-file-isolated Liverpool control (`s0`, seed 42; 18 runs, `T05`):** `results/post_freeze_diagnostics/t05_file_iso/`
- **LogitNorm primary initial stability diagnostic (`tau=0.04`, 54 runs, `T06 v1`):** `results/post_freeze_diagnostics/t06_logitnorm_primary_tau004/`
- **LogitNorm primary converged comparison (`tau=0.20, lr=3e-4`, 54 runs, `T06 v2`):** `results/post_freeze_diagnostics/t06_logitnorm_primary_tau020/`
- **LogitNorm external benchmarks (`tau=0.04`, 9 runs, `T06 ext`):** `results/post_freeze_diagnostics/t06_logitnorm_external/`
- **RTX 4090 D sequential real-checkpoint timing (`P=6`, `T07 v1`):** `results/post_freeze_diagnostics/t07_real_4090d_v1/`
- **RTX 4090 D strictly interleaved real-checkpoint timing (`P={6, 12, 100}`, `B={1, 32, 256}`, `T07 v2`):** `results/post_freeze_diagnostics/t07_real_4090d_v2_interleaved/`
- **Frozen Round 1--2 & P4/P5 summaries:** `results/frozen_benchmark/`

## 6. Core Metric, Training, and Control Scripts
- **Core open-set & enrollment metrics:** `rfexp/metrics.py`
- **External data conversion & validation:** `rfbench/`
- **Round-3 training & evaluation scripts:** `tools/run_round3_primary_lora_train.py`, `tools/run_round3_t01_stats.py`, `tools/run_round3_t02_t03_frozen_eval.py`, `tools/run_round3_t06_cached_job.py`, `tools/run_round3_t06_logitnorm_external.py`, `tools/run_round3_t06_primary_v2.py`, `tools/run_round3_t07_e2e_profiling.py`, `tools/run_round3_t07_real_4090d.py`, `tools/run_round3_t07_real_4090d_v2.py`
