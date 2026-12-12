# Public RF Datasets & Preparation Guide

Per third-party dataset terms and open-science licensing, **this repository does not redistribute raw dataset files or preprocessed HDF5 caches**. Obtain each dataset directly from its official source below and cite the original authors.

## 1. Official Dataset Sources and Citations

### A. Primary Benchmark — Liverpool LoRa RFFI Dataset (Devices 31--40)
- **Reference:** G. Shen, J. Zhang, A. Marshall, and J. Cavallaro, "Towards scalable and channel-robust radio frequency fingerprint identification for LoRa," *IEEE Transactions on Information Forensics and Security*, vol. 17, pp. 774--787, 2022, doi: `10.1109/TIFS.2022.3152404`.
- **Official Source:** IEEE DataPort / University of Liverpool author release (`LoRa RFFI Dataset`, Test subset Devices 31--40).
- **Required Files:**
  - `Dataset/Test/dataset_residential.h5` (registered-device prototype bank & new-device enrollment source)
  - `Dataset/Test/channel_problem/{A,B,C,D,E,F}.h5` (six stationary multi-view LOVO files)
  - `Dataset/Test/channel_problem/{B_antenna,F_antenna,F_walk,moving_meeting_room,moving_office}.h5` (five antenna and mobility stress files)
- **Frozen Packet-Role Protocol:**
  - **Known/Unknown Splits:**
    - `s0`: Known `{31,32,33,34,35,36}`, Unknown `{37,38,39,40}`
    - `s1`: Known `{31,33,35,37,39,40}`, Unknown `{32,34,36,38}`
    - `s2`: Known `{32,34,36,37,38,40}`, Unknown `{31,33,35,39}`
  - **Per-Device Packet Indices (in original HDF5 occurrence order):**
    - Source training views (five non-heldout views among `A`--`F`): positions `0..119` (`120` packets/device/view) for training; `120..159` (`40` packets/device/view) for source-known validation threshold calibration ($q_{0.05}$).
    - Registered prototypes (`dataset_residential.h5`): positions `160..199` (`40` packets/device).
    - Heldout Main & Stress queries: `200` packets/device (`1,200` known + `800` unknown per view).
    - Unseen-device enrollment (`dataset_residential.h5`): `50` enrollment packets per unseen device (or $K \in \{1, 5, 10, 20, 50\}$ in the full-bank `T03` protocol), strictly disjoint from query packets.

### B. External Benchmark 1 — DroneRFb-DIR
- **Reference:** J. Ren, N. Yu, C. Zhou, Z. Shi, and J. Chen, "DroneRFb-DIR: A radio-frequency signal dataset for non-cooperative drone individual recognition," *Journal of Electronics & Information Technology*, vol. 47, no. 3, pp. 573--581, 2025, doi: `10.11999/JEIT240804`.
- **Frozen Manifests:** `drone_identity_split_v1.csv`, `drone_file_manifest_v1.csv` (`3,541` `.mat` files), `drone_manifest_v1.csv` (`113,312` windows of shape `[2, 8192]`).

### C. External Benchmark 2 — Robyns LoRa-22 (1-MS/s Archive)
- **Reference:** P. Robyns, E. Marin, W. Lamotte, P. Quax, D. Singelée, and B. Preneel, "Physical-layer fingerprinting of LoRa devices using supervised and zero-shot learning," in *Proc. ACM Conference on Security and Privacy in Wireless and Mobile Networks (WiSec)*, 2017, pp. 58--63, doi: `10.1145/3098243.3098267`.
- **Official Archive:** Zenodo (`https://doi.org/10.5281/zenodo.583965`).
- **Frozen Manifests:** `robyns_identity_split_v1.csv`, `robyns_manifest_v1.csv` (`95,328` preamble symbols across `11,916` indivisible 8-symbol frames of shape `[2, 1024]`, with per-sample `sample_sha256` digests; Jan. 27 source roles vs. Jan. 30 cross-day queries).

### D. External Benchmark 3 — WiSig Compact / ManyTx
- **Reference:** S. Hanna, S. Karunaratne, and D. Cabric, "WiSig: A large-scale WiFi signal dataset for receiver and channel agnostic RF fingerprinting," *IEEE Access*, vol. 10, pp. 22808--22818, 2022, doi: `10.1109/ACCESS.2022.3154790`.
- **Official Archive:** UCLA WiSig Public Release (`ManyTx` compact subset, non-equalized 256-sample I/Q packets).
- **Frozen Manifests:** `wisig_identity_split_v1.csv` (`100` known, `50` unknown transmitters), `wisig_receiver_split_v1.csv`, `wisig_manifest_v1.csv` (`22,750` packets of shape `[2, 256]`, with per-sample `sample_sha256` digests across cases `W0`--`W5`).

## 2. Expected Sibling Directory Layout

Place the downloaded raw datasets as sibling directories alongside this repository (zero machine-specific absolute paths are used in code or manifests):

```text
parent_workspace/
├── mv-apl-openset-rffi/               # This repository
├── LIvePool_LoRa_DataSet/             # Primary Liverpool LoRa HDF5 corpus
├── twin_droneRF/                      # DroneRFb-DIR raw .mat files
├── lora-exported-datasets/            # Robyns LoRa-22 1-MS/s raw archives
└── WiSig RF Fingerprinting Dataset/   # UCLA WiSig ManyTx raw pickle archive
```

## 3. HDF5 Conversion and SHA-256 Integrity Verification

```bash
# 1. Smoke-test conversion on complete group subsets:
bash scripts/smoke_prepare.sh all 1

# 2. Full conversion into artifacts/h5/{drone_rfb_dir_v1,robyns_lora22_v1,wisig_manytx_v1}.h5:
bash scripts/prepare_all.sh all

# 3. Verify converted HDF5 SHA-256 digests and row-by-row manifest parity:
sha256sum -c converted_h5_v1.sha256
python tools/audit_h5_manifest_consistency.py

# 4. (Optional) Generate or verify raw source-archive SHA-256 digests locally:
python tools/compute_raw_dataset_sha256.py --output raw_source_files_v1.sha256
```
