# Multi-View Augmented Positive Learning for Open-Set LoRa RF Fingerprinting under Measured Channel and Mobility Stress

Official reproducibility repository for the *IEEE Internet of Things Journal* paper:

> **Multi-View Augmented Positive Learning for Open-Set LoRa RF Fingerprinting under Measured Channel and Mobility Stress**  
> Bin Wu*, Mengyuan Qiu* (Corresponding Author), Peng Li, Ye Liu, and Ke Zhang  
> School of Electronic Engineering, Xidian University, Xi'an 710071, China  
> (*Equal contribution)

## 1. Scope and Reproducibility Architecture

This repository provides the complete protocol definitions, frozen identity/domain/role manifests, SHA-256 integrity digests, preprocessing and training code (`rfbench/`, `rfexp/`), configurations (`configs/`), evaluation and bootstrap scripts (`tools/`, `scripts/`), unit tests (`tests/`), and summary experimental outputs (`results/`).

To maintain strict scientific provenance, the repository explicitly separates:

1. **Frozen Benchmark Protocol Artifacts**:
   - Primary measured LoRa leave-one-view-out (LOVO) and antenna/mobility stress benchmark (Liverpool LoRa Devices 31--40, 3 splits x 6 views x 3 seeds = 54 runs per variant; matched ablation `A1`--`A7`).
   - Three frozen, leakage-controlled external benchmarks (`DroneRFb-DIR`, `Robyns LoRa-22`, and `WiSig Compact / ManyTx`; 3 fixed seeds per method across CE-cosine, CE-Mahalanobis, AOPL, ARPL-style native/cosine, and MV-APL).
2. **Separately Labeled Post-Freeze Revision Diagnostics** (reported as diagnostic controls without altering frozen A5 hyperparameters or benchmark selections):
   - `T01`: 18 split--view cluster paired bootstrap intervals, variance decomposition, per-device/per-view summaries, and historical RTX 4090 training wall-time audit.
   - `T02`: Frozen-checkpoint operating-point replay (`TAR/FAR/CA` at locked source-validation $q_{0.05}$ vs. threshold-sweeping `AUROC`, `FPR@95TPR`, `OSCR`) and single-factor positive-set membership control (`A4 - A4C`).
   - `T03`: Full-bank 10-prototype closed identification and 8-prototype open-set enrollment curves across $K \in \{1, 5, 10, 20, 50\}$ packets per new device.
   - `T04`: Expanded signal-transform removal controls (`Full A5`, `No AWGN`, `No circular shift`) across 12 additional split--view cells ($s_1, s_2$, seed 42).
   - `T05`: Strict capture-file-isolated Liverpool 6-rotation control ($s_0$, seed 42).
   - `T06`: Unaugmented LogitNorm controls on primary Liverpool ($\tau=0.04$ instability diagnostic and converged $\tau=0.20$, 53/54 converged) and external datasets ($\tau=0.04$, 9/9 converged), reporting native (`Energy`, `Max logit`, `MSP`) and common (`Prototype cosine`) scores.
   - `T07`: Real-checkpoint receiver inference latency on RTX 4090 D (`v1` sequential $P=6$ and `v2` strictly interleaved across batch sizes $B \in \{1, 32, 256\}$ and prototype counts $P \in \{6, 12, 100\}$).
   - `P4 / P5 & Round-2 P2--P4`: External causal/CE-weight diagnostics, primary local augmentation sensitivity ($s_0$, seed 42), CE/MV-APL cosine vs. Ledoit--Wolf Mahalanobis decomposition, and target-shift-only external reporting.

> **Third-Party Dataset Policy:** All four measured RF corpora are public datasets governed by their original providers' licenses. **Raw dataset archives and converted HDF5 caches are not redistributed in this repository.** Official download links, citations, directory layout, conversion commands, and SHA-256 verification procedures are documented in [`DATASETS.md`](DATASETS.md). Locked per-seed checkpoint archives are documented in [`CHECKPOINTS.md`](CHECKPOINTS.md).

## 2. Repository Layout

```text
.
├── README.md                              # Repository overview and reproduction guide
├── DATASETS.md                            # Official dataset links, citations, layout, and conversion
├── CHECKPOINTS.md                         # Locked per-seed checkpoint layout and Release download guide
├── ARTIFACT_INVENTORY.md                  # Mapping of manuscript/supplement tables to artifacts
├── CITATION.cff                           # Machine-readable citation metadata
├── LICENSE                                # MIT License (code and protocol scripts)
├── preprocessing_v1.yaml                  # Frozen external preprocessing configuration
├── revision_open_set_protocol_v1.md       # Frozen external open-set protocol specification
├── protocol_audit_v1.json                 # Protocol no-leakage audit record
├── *_identity_split_v1.csv                # Frozen known/unknown transmitter split tables
├── wisig_receiver_split_v1.csv            # Frozen WiSig source/target receiver split table
├── drone_file_manifest_v1.csv             # Frozen DroneRFb-DIR MAT-file role manifest
├── {drone,robyns,wisig}_manifest_v1.csv   # Frozen sample-level role manifests (with sample_sha256)
├── protocol_identity_splits_v1.sha256     # SHA-256 digests for split tables
├── protocol_bundle_v1.sha256              # SHA-256 digests for the 13-file protocol bundle
├── converted_h5_v1.sha256                 # SHA-256 digests for converted external HDF5 files
├── public_release_code_v1.sha256          # SHA-256 digests for current public release code/configs
├── project_code_v1.sha256                 # Historical Phase A--C full-workspace snapshot (provenance only)
├── requirements*.txt                      # Python 3.8+ and locked CUDA 11.8 environment pins
├── rfbench/                               # External dataset HDF5 conversion and integrity validator
├── rfexp/                                 # Training, prototype/Mahalanobis/native scoring, bootstrap
├── radar_rffi_sim/                        # Primary Liverpool LoRa encoder, data, and augmentation modules
├── configs/                               # Frozen benchmark and labeled diagnostic YAML configs
├── scripts/                               # Cross-platform (.sh / .ps1) execution wrappers
├── tools/                                 # Statistical, replay, enrollment, LogitNorm, and timing scripts
├── tests/                                 # Unit tests and Python 3.8 syntax/contract checks
└── results/
    ├── frozen_benchmark/                  # Frozen primary & external summary CSVs/JSONs
    └── post_freeze_diagnostics/           # Labeled T01--T07 and P4/P5 diagnostic outputs
```

## 3. Environment Setup

The codebase enforces **Python 3.8+** compatibility (verified by `tests/test_python_compat.py`). Formal GPU training and timing benchmarks use `Python 3.8.0`, `PyTorch 2.1.0+cu118`, `CUDA 11.8`, `cuDNN 8700`, and `NumPy 1.24.4` (see `configs/training_environment_lock_v1.yaml`).

```bash
# Install PyTorch 2.1.0+cu118 first (for GPU training/evaluation):
python -m pip install torch==2.1.0+cu118 --index-url https://download.pytorch.org/whl/cu118

# Install locked dependencies:
python -m pip install -r requirements-lock-py38-cu118.txt

# Run unit and Python 3.8 compatibility tests (no raw datasets required):
python -m unittest discover -s tests -v
```

## 4. Integrity Verification & Data Preparation

1. Verify the frozen protocol manifests against the published SHA-256 bundle:
   ```bash
   sha256sum -c protocol_identity_splits_v1.sha256
   sha256sum -c protocol_bundle_v1.sha256
   ```
2. Download the four public datasets from their official sources following [`DATASETS.md`](DATASETS.md) into sibling directories (`../LIvePool_LoRa_DataSet`, `../twin_droneRF`, `../lora-exported-datasets`, `../WiSig RF Fingerprinting Dataset`).
3. Convert the three external corpora into standardized `rfbench-h5-v1` HDF5 archives and verify byte-level SHA-256 equivalence:
   ```bash
   bash scripts/prepare_all.sh all
   sha256sum -c converted_h5_v1.sha256
   python tools/audit_h5_manifest_consistency.py
   ```

## 5. Reproducing Frozen Benchmarks and Post-Freeze Controls

### External Benchmarks (`DroneRFb-DIR`, `Robyns LoRa-22`, `WiSig Compact`)
```powershell
# Phase A: CE, AOPL, and MV-APL (3 datasets x 3 seeds = 27 runs)
.\scripts\run_phase_a.ps1 -Dataset all -Method all
.\scripts\evaluate_phase_a.ps1 -Dataset all -Method all

# Phase B: ARPL-style reciprocal-point control (3 datasets x 3 seeds = 9 runs)
.\scripts\run_arpl.ps1 -Dataset all

# Phase C (P1/P2) & P3: 10,000-rep group-preserving paired bootstrap, threshold sensitivity, and unified cost
.\scripts\run_phase_c_p1_p2.ps1 -Dataset all
.\scripts\run_p3_diagnostics.ps1
.\scripts\run_p3_cost.ps1 -Dataset all -Method all -OptimizerSteps 200 -Force
```

### Primary Liverpool Replay, Full-Bank Enrollment, and R1 Controls (`T01`--`T07`)
With locked checkpoints placed per [`CHECKPOINTS.md`](CHECKPOINTS.md):
```bash
# T01: 18-cluster paired bootstrap, variance decomposition, per-view (Table S27), and per-split summaries
# (default --mode public runs directly from results/frozen_benchmark/primary_ablation_*_v1.csv;
#  leave-one-split-out A5-A2 AUROC sensitivity is obtained by averaging the remaining two splits from t01_per_split_summary.csv)
python tools/run_round3_t01_stats.py

# T02 & T03: Frozen operating-point replay (A1, A2, A4, A4C, A5) & full-bank 8/10-prototype enrollment
# (pass --dzz-runs-root and --a4c-root if checkpoints are extracted to custom paths)
python tools/run_round3_t02_t03_frozen_eval.py --batch-size 256 --check-replay

# T04 & T05: Additional split-view transform-removal (s1, s2) and 6-rotation file-isolated controls
python tools/run_round3_primary_lora_train.py --task t04
python tools/run_round3_primary_lora_train.py --task t05

# T06: Converged primary LogitNorm (tau=0.20) and external LogitNorm (tau=0.04)
python tools/run_round3_t06_primary_v2.py --tau 0.20 --out-dir artifacts/round3_r2/t06_logitnorm_primary_tau020
python tools/run_round3_t06_logitnorm_external.py

# T07: Strictly interleaved real-checkpoint receiver timing across B={1,32,256} and P={6,12,100}
python tools/run_round3_t07_real_4090d_v2.py
```

## 6. Citation

If you use this protocol, manifests, or code in your research, please cite our paper and the corresponding original dataset publications listed in [`DATASETS.md`](DATASETS.md):

```bibtex
@article{wu2026mvapl,
  author  = {Wu, Bin and Qiu, Mengyuan and Li, Peng and Liu, Ye and Zhang, Ke},
  title   = {Multi-View Augmented Positive Learning for Open-Set {LoRa} {RF} Fingerprinting under Measured Channel and Mobility Stress},
  journal = {IEEE Internet of Things Journal},
  year    = {2026},
  note    = {Manuscript IoT-74169-2026}
}
```
