# 三套外部 RF 数据集本地审计报告 v1

日期：2026-08-30  
目的：为 MV-APL 论文 revision 冻结 external-validation 数据范围、身份划分、域划分与泄漏控制规则。本报告中的选择在任何新增模型结果产生前完成。

## 1. 审计结论

三套数据均可纳入补充实验，但角色不同：

| 数据集 | 是否可用 | 主要证据 | 论文中的主要作用 |
|---|---|---|---|
| DroneRFb-DIR | 可用，但必须重建划分 | 4,690 个 HDF5 `.mat`；18 个无人机个体和背景；官方 train/test 中连续 slice 明显交错 | 跨协议、跨频段、跨场景 external validation；同型号未知个体 |
| Robyns LoRa-22 | 可用，优先级最高 | 22 台设备、两个独立采集日、完整 frame id；每个 symbol 为 1024 complex samples | 独立 LoRa-to-LoRa 验证和跨日 stress |
| WiSig ManyTx | 可用 | 150 Tx、18 Rx、4 日；511,515 个 non-equalized packets；每包 256×2 | 多发射机、跨接收机、跨时间 robustness/scalability |

三套数据都进入 Phase A 核心矩阵，不得根据 MV-APL 最终排名删去某套数据。若出现失败，只能依据预先声明的数据质量、授权或不可修复泄漏标准排除，并报告原因。

## 2. DroneRFb-DIR

### 2.1 本地结构

- 实际目录：`../twin_droneRF`。
- `train/*.mat`：2,177；`test/*.mat`：2,513；合计 4,690。
- 每个抽查文件包含 `I`、`Q` 两个 `float32` 数组，形状均为 `(1, 4,000,000)`。
- 场景计数：`IN_S0=1,128`、`IN_S1=1,118`、`IN_S2=1,186`、`OUT=1,196`、`BACKGROUND=62`。
- 身份构成：12 known、6 个同型号 unknown、1 个 background 类。

### 2.2 关键风险

官方 train/test 不能作为本研究的无泄漏划分：

- 49 个 known/background 的 `device+scene` 连续采集组同时出现在官方两侧；
- 按 slice number 排序后，官方 partition 在相邻 slice 之间发生 1,311 次切换；
- 这意味着随机使用官方两侧可能让相邻连续信号分别进入训练与测试。

### 2.3 决策

- 合并官方两侧索引并恢复语义文件名；不继承其 partition。
- Known：`A1,A2,C1,C2,D1,D2,E1,E2,F1,F2,G1,G2`。
- Same-model unknown：`A3,C3,D3,E3,F3,G3`。
- Background `B` 完全 query-only，并与 unknown drone 分开报告。
- 室内 `IN_S0/S1/S2` 为 source；`OUT` 整域仅用于 target query。
- source 内按连续 slice block 划分 train/val/prototype/query，角色边界间各丢弃一个完整 slice 作为 guard。
- 先分配完整 `.mat` 的角色，再把每个文件划为 32 个时间 bin；每个 bin 以固定哈希选一个 8192-sample、不重叠窗口。文件产生的所有窗口只能属于一个角色。
- 由于 source 场景缺少独立 acquisition-run 元数据，train/val/prototype 仍可能来自同一长记录。该限制必须写入论文；主 external-validity 结论优先使用整段 `OUT` 留出结果。

## 3. Robyns LoRa-22

### 3.1 本地结构

- 使用目录：`../lora-exported-datasets/lora1msps`，不合并其他采样率数据库。
- 2017-01-27：495,216 symbols；22 台设备均约 625 frames。
- 2017-01-30：124,740 symbols；22 台设备均至少 157 frames。
- 每个 BSON document 的 chirp 为 8,192 bytes，即 1,024 个 `complex64` samples。
- 每个正常 frame 含 36 symbols；`tag + date + fn` 可恢复完整帧组。

### 3.2 决策

- Known：`lora7`–`lora18`，12 个 RN2483 breakout-board 个体。
- Fine-grained unknown：`lora19`–`lora22`，4 个同板卡/芯片型号的未见个体。
- Hardware/board unknown：`lora1`–`lora6`，单独报告，不混入主 fine-grained AUROC。
- 2017-01-27 source frames 按组划分 `60%/15%/10%/15%` 对应 train/val/prototype/query。
- 2017-01-30 全部 query-only，形成跨日 stress。
- 主实验只使用每帧 8 个 `field=preamble` symbols，每个长度 1024；不做 cyclic shift、插值或补零。
- 所有 preamble-symbol 训练样本保留 frame group；主指标先在帧内聚合，再按 device 宏平均。

该数据集具有最清晰的独立日期与 frame group，因此应作为新增数据中最重要的 external LoRa 验证。

## 4. WiSig ManyTx

### 4.1 本地结构

- 文件：`../WiSig RF Fingerprinting Dataset/ManyTx.pkl`，约 4.18 GB。
- 150 Tx、18 Rx、4 个日期：2021-03-01、03-08、03-15、03-23。
- nested shape 为 `150×18×4×2`，最后一维表示 non-equalized/equalized 两个版本。
- 所有数组为 `(N,256,2)`、`float64`。
- non-equalized 共有 511,515 packets；10,107 个 Tx-Rx-day cells 达到 50 包，432 个 cells 为空。
- 冻结接收机划分聚合后，所有 150 Tx 在所需 source/stress 域均有足够数据；最弱的 `03-23 + target Rx` 仍至少 18 packets/Tx。

### 4.2 决策

- 主结果只使用 non-equalized 数据；equalized 仅作为可选 preprocessing sensitivity。
- Tx 使用结果无关的 SHA-256 排序，冻结为 100 known / 50 unknown。
- Rx 使用独立 SHA-256 排序，冻结为 12 source / 6 target。
- Source：03-01 + source Rx；known 每台固定抽取 110 包，分为 80 train、10 val、10 prototype、10 query。
- Stress：同日 target Rx、三个后续日期 source Rx，以及 03-23 target Rx 的联合变化，共 W1–W5。
- 抽样在每台 Tx 内跨可用 Rx round-robin，并按固定哈希决定 packet；缺失 cell 不以人工补选 Tx/Rx 的方式处理。
- 读取时确定性转换为 `float32`；不改写原始 pickle。

## 5. Baseline 与计算预算

核心 Phase A：

- 三套数据 × `{CE-Cosine, AOPL, MV-APL}` × seeds `{42,2024,3407}`，共 27 个训练 run。
- `CE-Mahalanobis` 复用每个 CE encoder，仅新增 scoring，不增加训练 run。

Phase B：

- Liverpool 与 Robyns 必做 ARPL，各 3 seeds；Drone/WiSig 的 ARPL 在核心矩阵完成后扩展。
- 第三个 baseline 采用 known-only `Prototype-EVT/OpenMax-style` 时，复用 embedding，尾部分布仅由 prototype/val 拟合。
- ARPL 主实现标明为不含 confusing-sample generator；如果加入，必须另列 `ARPL+CS`。

所有方法使用相同 encoder、数据划分、训练预算和最终 checkpoint 规则。主表同时保留 cosine scorer 与方法原生 scorer，区分 representation gain 和 scoring gain。

## 6. 仍需在首个正式训练前完成

三套 manifest 已生成并通过硬性审计：

| 数据集 | manifest rows | 最小 groups | 重复 sample | group 跨 partition | unknown 进入 fit roles |
|---|---:|---:|---:|---:|---:|
| DroneRFb-DIR | 113,312 windows | 3,541 `.mat` files | 0 | 0 | 0 |
| Robyns LoRa-22 | 95,328 preamble symbols | 11,916 frames | 0 | 0 | 0 |
| WiSig ManyTx | 22,750 packets | 22,750 packets | 0 | 0 | 0 |

仍需完成：

1. 将三套 reader 接到现有共享 encoder pipeline；先做每套 1 seed 的 data/metric smoke test，再启动 27-run 核心矩阵。
2. 对 Drone 原始文件执行全内容重复哈希。当前已完成语义文件、sample ID、窗口和 group 级审计；全内容哈希需要额外顺序读取数十 GB，只影响重复文件取证，不改变冻结划分。
3. 保存代码 revision 和结果表的 SHA-256；任何协议变更都递增版本号，不覆盖 v1。

## 7. 已冻结文件

- `revision_open_set_protocol_v1.md`
- `revision_experiment_matrix_v1.csv`
- `drone_identity_split_v1.csv`
- `robyns_identity_split_v1.csv`
- `wisig_identity_split_v1.csv`
- `wisig_receiver_split_v1.csv`
- `protocol_identity_splits_v1.sha256`
- `protocol_bundle_v1.sha256`
- `preprocessing_v1.yaml`
- `drone_file_manifest_v1.csv`
- `drone_manifest_v1.csv`
- `robyns_manifest_v1.csv`
- `wisig_manifest_v1.csv`
- `protocol_audit_v1.json`
