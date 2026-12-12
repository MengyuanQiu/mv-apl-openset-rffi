# MV-APL 论文 Revision：外部数据集 Open-Set 协议 v1.0

状态：**本地数据审计后的预注册协议**  
日期：2026-08-30  
适用数据集：DroneRFb-DIR、Robyns LoRa-22、WiSig ManyTx（Compact）

## 1. 冻结原则

1. 三套数据集均先按本协议进行数据审计和核心实验。只要通过预先定义的数据质量检查，就必须报告，不按 MV-APL 的胜负筛选数据集。
2. 主文用一张紧凑表同时报告三套外部数据集的核心结果；每个域/场景的详细结果放补充材料。主文或补充材料的位置不由结果好坏决定。
3. 所有方法共享相同的 encoder、数据集内输入长度、训练预算、采样器、数据增强候选集和评估 manifest。方法特有的损失头或 scoring rule 是唯一允许的差异。不同数据集保留其原生 packet/symbol 长度（WiSig 256、Robyns 1024；Drone 固定窗口 8192），不通过插值或补零强行伪造同一物理时间尺度。
4. identity split、domain split、group split 和样本 manifest 在第一项正式训练前生成并冻结。三次训练 seed 只改变初始化、batch 顺序和训练期随机增强，不改变任何数据划分。
5. 任何由同一原始采集、同一连续记录或同一无线帧派生的样本都必须进入同一 partition。

## 2. 统一任务定义

设已知设备集合为 `K`，未知物理设备集合为 `U_device`，非目标无线背景为 `U_bg`。

- `train`：只含 `K`，用于优化 encoder 和方法特有参数。
- `val`：只含 `K`，用于训练健康检查、预先声明的超参数 sensitivity 和 operational threshold 校准；主结果不据此选择 checkpoint。
- `prototype`：只含 `K`，与 `train/val/query` 的采集组严格不交叉；用于构建 class prototype、均值/协方差或 EVT tail。
- `known_query`：`K` 的未见采集组。
- `unknown_query_device`：只含 `U_device`，任何阶段都不得用于训练、模型选择、prototype、阈值或超参数选择。
- `unknown_query_background`：只在 DroneRFb-DIR 中存在，单独评估，不与未知无人机混成唯一 AUROC。

主协议是 **unknown-free model selection**：不使用真实 unknown validation data。若某个 baseline 必须使用背景/代理 unknown，必须单独标为 `outlier-exposure` 设定，不能与主表直接混为同一训练条件。

### 2.1 评估输出

所有分数统一为“越大越像已知设备”。必须报告：

- `Closed-set ACC`：只在 `known_query` 上计算，按设备宏平均。
- `AUROC-device`、`FPR@95TPR-device`、`EER-device`：`known_query` 对 `unknown_query_device`。
- Drone 专属：`AUROC-bg`、`FPR@95TPR-bg`、`EER-bg`。
- `TAR@FAR={1%,5%,10%}`，用于呈现安全性—可用性 trade-off。
- `Val-calibrated TAR/FAR`：在 known-only `val` 上锁定保留 95% known 的阈值，再原样应用到 query；不得用 test query 重新调阈值。
- 可选但建议：OSCR，用于联合呈现正确分类与拒识性能。

`FPR@95TPR` 的定义固定为：阈值使 95% known query 被接受时，unknown query 被错误接受的比例。

## 3. 全局 No-Leakage 规则

### 3.1 划分顺序

必须先确定最粗粒度 `group_id`，再划分 group，最后在各 partition 内切窗或抽样。禁止先切窗再随机拆分。

### 3.2 禁止事项

- 同一原始文件、帧、连续采集或其重叠窗口跨 partition。
- 同一个归一化统计量使用全数据计算。全局统计只允许由 `train` 估计；逐样本归一化必须逐样本独立完成。
- 使用 unknown query 选择 epoch、margin、temperature、augmentation 强度、prototype 数量或阈值。
- 在 WiSig 中混用 compact subsets 后把它们当独立样本；官方说明这些 subsets 存在 Tx、Rx 和 signal 重叠。
- 将 Drone 背景训练样本用于主 open-set 训练，然后仍把同分布背景声称为“完全未知”。

### 3.3 自动审计

每个 frozen manifest 必须通过：

1. 最小不可拆样本组在各 partition 间交集为空；Robyns 使用 frame，WiSig 使用 packet，Drone 使用完整 `.mat` 文件。Drone source 的更粗 `device+scene` 连续采集组因缺少独立 run 元数据不可做到跨 train/val/prototype 独立，必须通过连续 block、guard slice 和目标场景整域留出降低泄漏风险，并单独披露这一限制；
2. unknown identity 与 `train/val/prototype` 交集为空；
3. 文件哈希完全重复检查；
4. 相邻/重叠窗口检查；
5. 每个 device-domain-partition 的计数表；
6. 少数类/缺失域检查；
7. manifest、预处理配置和代码版本的 SHA-256 记录。

## 4. DroneRFb-DIR 协议

### 4.1 Identity split（冻结）

- Known：`A1,A2,C1,C2,D1,D2,E1,E2,F1,F2,G1,G2`。
- Unknown device：`A3,C3,D3,E3,F3,G3`。
- Unknown background：`B`。

这一拆分保证每个 unknown drone 与两个同型号 known 个体配对，主 `device-unknown` 结果更接近个体级而不是型号级 OOD。

### 4.2 官方划分审计与数据重组

本地审计发现，49 个 known-device/scene 组同时跨越官方 train/test，且相邻 slice 在两边发生 1,311 次切换。因此官方文件级 train/test **不作为本研究的实验边界**。两侧文件先通过 `train_labels.txt` 与 `test_labels.txt` 恢复语义文件名并合并为统一索引，再按下述场景和时间块重建协议。官方训练背景 `B` 不进入训练、验证、prototype 或阈值校准。

### 4.3 Group 定义

每个文件为 4,000,000 个 I 与 Q `float32` 样本（80 MS/s 下约 50 ms）。目标域的 `group_id = physical_device + scene`，整个目标场景只进入 query。源域没有更细的独立 acquisition-run 元数据，因此源场景内只允许按排序后的连续 slice block 划分角色，并在相邻角色间留出至少一个完整 slice（50 ms）作为 guard，不采用随机 slice split。

每个 `.mat` 只在角色划分完成后切窗；同一文件的所有窗口属于同一角色。每个文件划为 32 个等长时间 bin，每个 bin 通过 `SHA256(split_version|semantic_file_name|bin_id)` 选取一个长度 8192 的完整窗口，合计最多 32 个不重叠窗口/文件；不按标签或模型分数选高能窗口。每个窗口做独立的 I/Q 通道 instance z-score。统计检验至少以 `.mat` 文件为 cluster，并同时报告文件级平均 score，避免相关窗口虚增有效样本数。源场景的 train/val/prototype 仍来自同一连续录制，这是该数据集无法消除的限制；论文必须明确说明，不能把它描述成独立 session 拆分。

### 4.4 域协议（冻结）

- Source scenes：`IN_S0, IN_S1, IN_S2`；target scene：`OUT`。
- 每个 source scene、每个 known identity 按 slice number 排序，依次划为 `train 60% / guard 1 slice / val 15% / guard 1 slice / prototype 15% / source-query remainder`。比例换算使用 floor 并保证 val/prototype/source-query 各至少 1 个文件；完整索引在 manifest 中冻结。
- `D0 indoor-block`：known 与 unknown 的 source-query blocks，用于同一组 indoor recordings 内的时间块诊断。
- `D1 indoor→OUT`：encoder、阈值、prototype 全部来自 indoor source roles；`OUT` 的 known/unknown 全部为 target query。这是 Drone 主 external/stress 结果。
- `B` 背景是独立的 query-only 结果，在每个 checkpoint 上评估但不参与任何选择。

可选的四场景 LOVO 只作为后续预算扩展，不能替代预先固定的 `indoor→OUT` 主结果。

### 4.5 独立报告

必须分别报告：

1. known vs same-model unseen drone；
2. known vs background；
3. pooled unknown（仅补充结果）。

## 5. Robyns LoRa-22 协议

### 5.1 数据版本（冻结）

只使用 `lora1msps`，不把 1/2/5/10 MS/s 四库合并。该库包含 1 MS/s 下两个采集日：2017-01-27（source）与 2017-01-30（cross-day stress）。每个 MongoDB document 是一个 LoRa symbol，并包含 `tag`、`date`、`fn`、`field`。

### 5.2 Identity split（冻结）

为避免把“不同板卡/不同芯片组”误当成细粒度个体未知：

- Known：`LoRa 7–18`，12 个 RN2483 breakout-board 物理个体。
- Fine-grained unknown：`LoRa 19–22`，4 个同板卡、同芯片型号的未见物理个体。
- Hardware/board unknown：`LoRa 1–6`，作为单独的较易 OOD 结果，不混入主 fine-grained AUROC。

### 5.3 Group 与样本单位

- 最小不可拆组：`frame_group_id = (tag, capture_date, fn)`。
- 同一帧的全部 symbols 必须进入同一 partition；主实验只读取 `field=preamble` 的 8 个已知波形 symbols，其余 header/payload/sync/down symbols 不进入主实验。
- 训练可在 preamble-symbol 级进行；主评估在 frame 级进行：先得到每个 preamble symbol embedding，再在帧内平均，最后分类/拒识。
- symbol-level 指标只能放补充材料，并使用 frame-clustered bootstrap。
- 输入使用官方 1 MS/s `complex64` preamble symbol（1024 I/Q samples），不做 cyclic shift、插值或补零；每个 symbol 独立做 I/Q 通道 instance z-score。使用相同已知 preamble 可降低 payload 内容差异被误当成设备指纹的风险。可在补充材料增加 all-field/aligned sensitivity，但不得替代预注册的 preamble-only 主结果。

### 5.4 Source-day split

完整本地扫描确认 source 日有 495,216 symbols、每台约 625 frames；target 日有 124,740 symbols、每台约 157 frames。所有 22 台均满足协议。2017-01-27 每个 known device 先按 frame time/order 排序，再使用固定哈希完成 group-level `60/15/10/15`：

- 60% `train`
- 15% `val`
- 10% `prototype`
- 15% `known_query`（same-day primary）

Fine-grained 与 hardware unknown 在同日按相同哈希只进入 unknown query，并按每设备 frame 数上限做确定性下采样，避免单一设备支配 pooled 指标。

### 5.5 Cross-day stress

- encoder、阈值和 source prototypes 全部来自 2017-01-27。
- 2017-01-30 的 known 只作为 cross-day `known_query`。
- 2017-01-30 的 LoRa 19–22 只作为 fine-grained unknown query；LoRa 1–6 单独作为 hardware unknown query。
- 不允许用 2017-01-30 样本重新估计归一化、prototype、协方差、EVT tail 或阈值。

### 5.6 数据落盘后的硬性审计

22 个 device 必须在两个日期中具有足够 frame。最低建议：source 日每个 known 至少 40 帧，target 日每个评估 identity 至少 20 帧。未满足时保留相同 identity 规则并报告不可用 identity；不得根据模型结果换 identity。

## 6. WiSig ManyTx 协议

### 6.1 Compact subset（冻结）

只使用 `ManyTx` 的 non-equalized 256-sample preamble 版本。ManyTx 包含 150 Tx、18 Rx、4 个采集日、目标为每个 Tx-Rx-day 约 50 个 signals。Equalized 版本只作为可选 preprocessing sensitivity，不与主结果混合。

### 6.2 Identity split（冻结）

使用全部 150 个 Tx：100 known、50 unknown。具体 ID 不凭结果人工挑选，而按以下算法产生：

1. 以 `SHA256("mvapl-wisig-v1|" + tx_id)` 排序；
2. 前 100 个分入 known、后 50 个分入 unknown；
3. 输出完整 `wisig_identity_split_v1.csv` 并冻结。

本地全量审计已确认 150 个 Tx 在冻结 receiver split 的所有所需聚合域中均有数据；最弱的 `2021-03-23 + target Rx` 仍至少有 18 packets/Tx，因此不排除任何 Tx。hardware metadata 只用于报告 split 构成，不再反向调整 identity split。

### 6.3 Receiver split

18 个 Rx 分成 12 source Rx 与 6 target Rx，按 `SHA256("mvapl-wisig-rx-v1|" + rx_id)` 排序，前 12 个为 source、后 6 个为 target。完整列表写入 `wisig_receiver_split_v1.csv`。hardware model 仅作构成审计，不据结果调整。

### 6.4 Source-domain split

source domain 固定为 2021-03-01 + 12 source Rx。为避免缺失单元和接收机数量影响每台 Tx 的权重，先在可用 source Rx 间 round-robin，再按固定哈希为每个 Tx 抽取 110 packets：

- 80 `train`
- 10 `val`
- 10 `prototype`
- 10 `source query`

Unknown Tx 在该域每台只抽取 10 个 source-query packets。一个 256-sample packet 是最小 group，不从同一 packet 生成跨 partition 的裁剪或增强版本。本地数据数组为 `float64`，读取时仅做确定性的 `float32` 转换，不改动源文件。

### 6.5 Domain stress（冻结）

- `W0 source`：2021-03-01，source Rx，10 held-out packets/Tx。
- `W1 receiver`：2021-03-01，target Rx，15 packets/Tx。
- `W2 time-1`：2021-03-08，source Rx，15 packets/Tx。
- `W3 time-2`：2021-03-15，source Rx，15 packets/Tx。
- `W4 time-3`：2021-03-23，source Rx，15 packets/Tx。
- `W5 joint`：2021-03-23，target Rx，15 packets/Tx。
- 所有抽样在 Tx 内跨可用 Rx round-robin，并按固定哈希确定。03-08、03-15 只形成随时间变化的 query 曲线，不参与调参。

所有 stress 结果使用 03-01 source prototypes 和 source-val 阈值。可另做 target-enrollment few-shot 实验，但必须显式标注 support 数量，并从 query 中按 packet group 严格移除 support。

## 7. Baseline 决策

### 7.1 必做 baseline

1. `CE-Cosine`：共享 encoder 的标准交叉熵训练 + cosine prototype scoring。
2. `CE-Mahalanobis`：同一 CE encoder；只用 prototype split 估计 class means 和共享 shrinkage covariance。score 为到最近 class 的负 Mahalanobis distance。该项不增加训练 run。
3. `AOPL`：现有强 RF/open-set representation baseline。
4. `ARPL`：共享 encoder + reciprocal-point head。主实现明确标记为 `ARPL (without confusing-sample generator)`；若加入 adversarial confusing samples，必须另列 `ARPL+CS`，不能悄然混用。
5. `MV-APL`：本文方法。

### 7.2 可选第三项

`Prototype-EVT/OpenMax-style`：只用 known prototype/val distance tails 拟合 Weibull，不使用真实 unknown。它是低额外训练成本的 uncertainty/tail-modeling baseline。若时间不足，优先保证 Mahalanobis 与 ARPL，而不是牺牲三套外部数据的完整报告。

### 7.3 公平性

- Mahalanobis 与 EVT 的 covariance/tail 只从 frozen prototype/val 估计。
- ARPL 与 MV-APL 使用相同 encoder depth、embedding dimension、epoch/step budget 和输入。
- 对齐原稿，主结果固定使用 final checkpoint、固定 epoch/step budget、无 early stopping。Known-only validation 只用于阈值、训练健康检查和预先声明的 sensitivity，不用于在 external query 上选择 checkpoint。
- 主表同时保留 cosine scoring 与方法原生 scoring 的结果，避免把 representation gain 与 scorer gain 混为一谈。

## 8. 分阶段实验矩阵

### Phase A：数据可行性与核心 external validation

- 3 datasets × `{CE, AOPL, MV-APL}` × 3 seeds = 27 training runs；seeds 固定为原稿使用的 `42, 2024, 3407`。
- 从每个 CE run 直接增加 Mahalanobis 评估，不增加训练 run。
- 三套数据全部报告，不按结果筛选。

### Phase B：强 OSR baseline

- Liverpool main benchmark：Mahalanobis、ARPL，时间允许再加 EVT。
- Robyns：ARPL × 3 seeds（最重要的 independent LoRa 对照）。
- Drone/WiSig：Phase A 协议通过后再跑 ARPL；这是计算预算扩展，不影响三套数据已经必须公开的 CE/AOPL/MV-APL/Mahalanobis 核心结果。

### Phase C：Trade-off

主数据 + Robyns，报告：

- intra-class compactness；
- nearest inter-class separation；
- known-to-prototype 与 unknown-to-nearest-prototype 分布；
- closed-set ACC / rejection / enrollment 的 Pareto 对照；
- embedding 图仅作解释，不作为定量结论。

### Phase D：Sensitivity（只在主数据 representative split）

- temperature：`0.03 / 0.07 / 0.10`
- prototype margin：`0 / 0.1 / 0.2`
- augmentation strength：`weak / default / strong`
- augmentation probability：`low / default / high`
- relation weights：`weaker / default / stronger`
- individual transform removal

采用 one-factor-at-a-time；不在 external datasets 上重复完整网格。

### Phase E：Computational cost

报告 Params、训练 FLOPs/MACs、每 epoch/固定 steps 时间、峰值显存、effective batch expansion、推理 FLOPs/延迟。强调训练期额外成本与推理期额外成本分开；若 MV-APL 推理图与共享 encoder+prototype 完全相同，则明确报告零额外推理模块。

## 9. 统计规则

- 每个训练配置 3 个固定 seeds；同一 seed 跨方法配对。
- 主表为 mean ± standard deviation，同时给 paired effect size。
- bootstrap 不能对相关窗口独立重采样：Drone 按 capture group、Robyns 按 frame、WiSig 按 Tx-Rx-day/packet block 分层或聚类重采样。
- 按 dataset/domain 分别报告，不把三套数据的所有 query 样本拼成一个“总体 AUROC”。
- class imbalance 下同时给 device-macro 与 pooled 指标；主结论优先 device-macro。

## 10. 数据集纳入/排除标准（与模型结果无关）

只有以下原因可使某套数据不进入正式 benchmark：

1. 无法恢复物理 device identity；
2. 无法构造无交叉的 source group；
3. 关键 domain 的 known/unknown 样本不足；
4. 发现大规模重复、重叠或明显 label leakage 且无法修复；
5. 授权条款阻止所需研究用途或结果发布。

若发生排除，仍须在论文或补充材料说明审计失败原因。`MV-APL 未获第一`、提升小或某 baseline 更强均不是排除理由。

## 11. 首个训练 run 前必须生成的文件

- `drone_manifest_v1.csv`
- `robyns_manifest_v1.csv`
- `wisig_identity_split_v1.csv`
- `wisig_receiver_split_v1.csv`
- `wisig_manifest_v1.csv`
- `protocol_audit_v1.json`
- `preprocessing_v1.yaml`

CSV 最少字段：`dataset, sample_id, group_id, device_id, device_role, domain_id, partition, source_path, start, length, hash, split_version`。

v1 已完成生成。自动审计结果为 `PASS`：Drone 113,312 个窗口、Robyns 95,328 个 preamble symbols、WiSig 22,750 个 packets；三套数据均为 0 duplicate sample ID、0 最小 group 跨 partition、0 unknown sample 进入 train/val/prototype。Drone 的完整原始文件内容哈希仍作为训练前 I/O 审计项保留，不影响已冻结角色划分。

## 12. 来源依据

- DroneRFb-DIR：ScienceDB 数据集与配套论文（DOI 10.11999/JEIT240804）。
- Robyns LoRa-22：Zenodo 10.5281/zenodo.583965；数据记录包含 symbol、device tag、date、frame number；论文报告 22 个设备、3 个芯片组、两个 1 MS/s 采集日。
- WiSig：UCLA CORES 官方页面与 IEEE Access 2022 数据集论文；ManyTx 为 150 Tx、18 Rx、4 days、50 signals 的 compact subset，原始 preamble 长度 256。

本协议的具体 ID 列表只依赖官方 metadata 和预先写明的哈希/计数规则，不依赖任何模型输出；冻结列表与 manifest 的散列值以配套审计文件为准。
