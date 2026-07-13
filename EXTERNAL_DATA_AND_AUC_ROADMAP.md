# Roadmap nâng AUC DILI một cách hợp lệ

## Mục tiêu và nguyên tắc

Mục tiêu dài hạn là cải thiện khả năng dự đoán DILI vượt baseline XGBoost PaDEL hiện tại
(`AUC = 0.7671 ± 0.0069` trong random 5-fold CV), **không** tăng AUC bằng cách chọn split
thuận lợi, tuning trên test fold, hoặc dùng feature chứa trực tiếp DILI outcome.

Điểm cần hiểu trước khi bắt đầu:

- PaDEL, Morgan, graph từ RDKit, và SMILES embedding đều bắt nguồn từ cấu trúc phân tử.
  Chúng có thể bổ sung cách biểu diễn, nhưng không tự mang thêm bằng chứng DILI.
- Chemical-pretrained model có thể biểu diễn cấu trúc tốt hơn model train từ đầu; đây là
  `representation improvement`, không phải external evidence.
- Dữ liệu assay, target, metabolism và evidence lâm sàng có thể mang tín hiệu mới. Chúng chỉ
  hợp lệ khi không chứa trực tiếp nhãn DILI cần dự đoán và có thời điểm phù hợp.
- AUC >= 0.9 trên endpoint broad DILI của merged dataset là một mục tiêu rất khó. Nếu AUC cao
  xuất hiện trên fixed split nhưng không xuất hiện trong CV, báo cáo CV mới là ước lượng chính.

## Kiến trúc thí nghiệm đề xuất

```text
canonical SMILES / InChIKey
        |
        +--> PaDEL / Morgan fingerprints -------------------+
        +--> chemical-pretrained embedding -----------------+--> model / late fusion --> DILI score
        +--> assays, targets, metabolism, pathway features -+
        +--> provenance + label confidence -----------------+--> sample weighting / gold evaluation
```

Mỗi model phải có hai đánh giá:

1. **Random stratified 5-fold CV** để so sánh công bằng với baseline hiện tại.
2. **Scaffold CV hoặc source-held-out** để kiểm tra tổng quát hoá thực tế. AUC này thường thấp hơn
   random CV và không nên bị xem là thất bại.

Với neural network hay fusion, mỗi outer CV fold phải có:

```text
outer train -> inner train + validation (fit scaler, select epoch, tune)
outer test  -> predict đúng một lần sau khi mọi lựa chọn đã chốt
```

Không được fit PCA, StandardScaler, feature selection, imputer, embedding normalizer hay ensemble
weights trên toàn bộ dataset trước outer CV.

---

## Phase 0 — Đóng băng benchmark và dựng manifest

### Mục đích

Ngăn việc thay đổi dữ liệu/split trong quá trình thử model làm kết quả không còn so sánh được.

### Việc làm

1. Dùng `features/merged_dili_padel_fingerprints_16092_ml_ready.csv` làm dataset v1.
2. Tạo `data/manifests/merged_v1_manifest.json` gồm:
   - SHA-256 của file input;
   - số mẫu, tỷ lệ label, số unique canonical SMILES/InChIKey;
   - commit Git;
   - source/label policy;
   - random seeds và danh sách index của các split.
3. Tạo một file split cố định cho random CV và một file cho scaffold CV.
4. Chốt metric chính: mean AUC theo outer folds; lưu cả fold-level AUC và OOF predictions.

### Deliverables

- `data/manifests/merged_v1_manifest.json`
- `data/splits/random_cv5_seed42.csv`
- `data/splits/scaffold_cv5_seed42.csv`
- `reports/benchmark_v1_qc.md`

### Điều kiện qua Phase 1

Chạy lại baseline XGBoost trên split đã đóng băng phải tái tạo gần `0.7671 ± 0.0069`.

---

## Phase 1 — Baseline representation công bằng

### Mục đích

Biết chính xác giới hạn của từng cách mô tả cấu trúc trước khi xây model phức tạp.

### Thí nghiệm bắt buộc

| ID | Features | Model | Câu hỏi trả lời |
|---|---|---|---|
| B1 | PaDEL 16,092 bits | XGBoost | Baseline hiện tại |
| B2 | Morgan 1024 + MACCS 166 | XGBoost | Fingerprint khác có tốt hơn PaDEL không? |
| B3 | Chemical-pretrained embedding | Logistic/XGBoost/MLP nhỏ | Pretraining có ích riêng không? |
| B4 | PaDEL + embedding | Late fusion/XGBoost | Embedding có bổ sung PaDEL không? |

### Chemical-pretrained embedding

Dùng model pretrained **cho phân tử/SMILES**, thay vì ModernBERT generic. Chiến lược đầu tiên là
freeze encoder, tạo embedding, rồi fit model nhỏ bên trên. Điều này giảm nguy cơ overfit với chỉ
2,080 mẫu.

Chỉ thử fine-tuning nhẹ nếu frozen embedding cho tín hiệu tốt. Fine-tuning phải:

- dùng validation tách từ outer training fold;
- dùng learning rate thấp;
- ghi model checkpoint và epoch được chọn cho từng fold;
- không dùng outer test fold để early stopping.

### Diễn giải

- Nếu B3/B4 không vượt B1 rõ rệt: dừng đầu tư thêm vào SMILES-only LLM fusion.
- Nếu B4 vượt B1 nhất quán qua đa số folds: giữ embedding như một modality cấu trúc bổ sung.
- Mức tăng nhỏ, ví dụ 0.01–0.03 AUC, vẫn có ích; đừng kỳ vọng riêng bước này tạo 0.9.

### Deliverables

- `manuscript/experiments/representation_benchmarks.csv`
- OOF predictions cho B1–B4
- báo cáo hyperparameter và runtime

---

## Phase 2 — Thu thập dữ liệu ngoài cấu trúc

### Mục đích

Thêm feature không phải hàm tất định của SMILES: assay, protein target, metabolism, pathway và
evidence được chuẩn hoá theo thời điểm.

### 2.1 Chuẩn hoá khoá định danh

Mỗi compound cần một mapping table:

| mol_id | canonical_smiles | InChIKey | CID | source | label | identity_status |
|---|---|---|---|---|---|---|

Quy tắc:

- Match ưu tiên InChIKey; ghi rõ nếu match chỉ theo name/CID.
- Xử lý salt, hydrate, ion pair và stereoisomer theo policy được viết ra trước.
- Không match mơ hồ; ghi `unmatched` thay vì đoán.
- Lưu raw response, query date, source version và mapping confidence.

### 2.2 Nhóm external feature nên ưu tiên

**Giới hạn phạm vi bắt buộc:** Phase 2/3 chỉ triển khai và đánh giá **một** nhóm cơ chế trong
mỗi vòng thí nghiệm. Ưu tiên bắt đầu bằng CYP, BSEP hoặc mitochondrial toxicity — chọn nhóm nào có
coverage và mapping đáng tin nhất sau Phase 2.1. Không thu thập cả sáu nhóm cùng lúc: mapping,
chuẩn hoá assay, leakage audit và missingness sẽ trở nên không kiểm soát được.

Chỉ mở rộng sang nhóm tiếp theo khi nhóm đầu tiên đã có coverage report, leakage audit và ablation
fusion hoàn chỉnh, dù kết quả của nó là dương hay âm.

| Nhóm | Ví dụ feature | Lý do sinh học | Cảnh báo |
|---|---|---|---|
| Target/off-target | protein target, affinity bin, pathway membership | Cơ chế thuốc và off-target có thể liên quan tổn thương gan | Target coverage không đồng đều |
| Metabolism | CYP substrate/inhibitor, UGT, reactive-metabolite alert | Metabolite độc là cơ chế DILI quan trọng | Không dùng feature suy ra trực tiếp từ DILI label |
| Transporter | BSEP, MRP2, OATP | Cholestasis và bile-acid accumulation | Assay khác protocol cần chuẩn hoá |
| Cell assay | mitochondrial toxicity, oxidative stress, cytotoxicity | Tín hiệu cơ chế gần DILI hơn cấu trúc | Missingness phải được giữ lại |
| Omics | gene-expression signatures, pathway score | Cho biết response của tế bào với thuốc | Chú ý cell line, dose, duration |
| Drug context | indication, drug class, route, exposure | Bối cảnh dùng thuốc có thể giúp prediction | Có thể không áp dụng cho novel compounds |

Nguồn dữ liệu tiềm năng gồm ChEMBL/BindingDB/PubChem BioAssay cho bioactivity, ToxCast/Tox21 cho
assay panels, và các nguồn drug-target/pathway có license phù hợp. Mỗi nguồn phải được ghi version,
license, ngày tải và quy tắc mapping.

### Trạng thái triển khai hiện tại (2026-07)

- **Hoàn tất, kết quả âm/không đủ bằng chứng để chọn:** ChEMBL CYP và BSEP. Fusion với PaDEL
  chỉ dao động khoảng +0.001 đến +0.004 AUC giữa các fold, không nhất quán và không có ý nghĩa
  trong paired fold check. Dừng tuning các nhánh này để tránh selection bias.
- **Hoàn tất, kết quả trung tính:** ChemBERTa-77M frozen embedding. Đây vẫn là representation
  của cấu trúc, không phải modality mới; fusion không cho gain đáng tin cậy.
- **Pending:** EPA CTX Exposure API (`ccte-api-exposure`). Chỉ tiếp tục nếu có API key và có lý
  do khoa học rõ ràng cho exposure feature; không phải thay thế cho assay mitochondrial.
- **Vòng tiếp theo:** ToxCast/invitrodb v4.3, giới hạn chỉ endpoint **mitochondrial function**.
  Dùng summary/database download công khai thay vì mở rộng nhiều nguồn cùng lúc; tạo coverage
  report trước, rồi mới quyết định có làm feature/fusion hay dừng.

### 2.3 Những feature không được dùng làm predictive input

Không dùng để train/test trên cùng endpoint:

- cờ “DILI positive”, DILIRank/DILIst verdict, hoặc DILI black-box warning;
- số case report trực tiếp về liver injury;
- FAERS liver-failure/hepatotoxicity count thu thập sau thời điểm nhãn;
- citation chứa kết luận thuốc đó gây DILI.

Đó là target leakage. Chúng có thể dùng để **xây label**, **xác minh label**, hoặc làm temporal
forecasting task khác; không được dùng như feature cho cùng label.

### 2.4 Xử lý missingness

Assay data sẽ rất thưa. Không điền `0` cho “không có dữ liệu”. Dùng:

- giá trị imputed từ train fold;
- một binary missingness indicator cho từng feature/nhóm feature;
- model chịu được missing value (ví dụ XGBoost);
- coverage report theo mỗi source và mỗi class.

### Deliverables

- `data/external/compound_mapping.csv`
- `data/external/raw/<source>/...`
- `features/external_mechanistic_features.parquet`
- `reports/external_feature_coverage.md`
- `reports/leakage_audit.md`

### Điều kiện qua Phase 3

Ít nhất một feature group có coverage đủ lớn, provenance rõ và không có leakage. Nếu coverage chỉ
10–20% hoặc match mơ hồ nhiều, không nên dùng làm headline experiment.

Không bắt đầu một nhóm external feature thứ hai trước khi hoàn thành XGBoost fusion đơn giản và
ablation cho nhóm đầu tiên.

---

## Phase 3 — Fusion đa modality

### Mục đích

Kiểm tra external evidence có bổ sung cấu trúc hay không.

### Thứ tự model nên thử

1. **XGBoost đơn giản** trên `[PaDEL + external features + missingness masks]`.
2. **Late fusion**: một model structure, một model external, rồi meta-model học trên inner-CV
   predictions.
3. Chỉ khi 1–2 có tín hiệu: neural fusion với encoder riêng cho structure/external table.

Không bắt đầu bằng MINE, attention phức tạp hoặc ensemble nhiều nhánh. Baseline đơn giản cho biết
tín hiệu mới có thật hay không nhanh và ít overfit hơn.

### Quy tắc fusion không leakage

- Mỗi base model tạo OOF prediction chỉ từ training data của fold đó.
- Meta-model/weight chỉ fit trên inner OOF predictions của outer-training set.
- Outer test chỉ dùng một lần ở cuối.
- Báo cáo AUC từng fold, mean ± std, OOF prediction, calibration và coverage.

### Tiêu chí thành công

External-only model không nhất thiết phải cao; điều quan trọng là fusion có vượt structure-only
nhất quán. Kiểm tra thêm tương quan prediction/error giữa hai model để biết chúng có bổ sung nhau
hay không.

---

## Phase 4 — Đa nhiệm (multi-task) và pretraining

### Khi nào dùng

Dùng khi Phase 2 đã có nhãn assay cơ chế đủ nhiều. Nếu không có nhãn phụ, multi-task chỉ là tên
gọi khác của một DILI model và không có lợi ích rõ ràng.

### Thiết kế

```text
shared chemical encoder
     |-- DILI head
     |-- BSEP head
     |-- mitochondrial-toxicity head
     |-- CYP-inhibition heads
     |-- oxidative-stress head
```

Một compound có thể chỉ có DILI label, chỉ có assay label, hoặc có cả hai. Loss của nhãn vắng mặt
được mask. Cần cân bằng task weights để assay dataset lớn không lấn át DILI task.

### Lộ trình an toàn

1. Pretrain encoder trên assay tasks, không dùng outer test compound labels.
2. Fine-tune DILI head bên trong outer training fold.
3. So sánh với structure-only model cùng split.
4. Chạy ablation: bỏ từng task group để xem group nào có ích.

### Cảnh báo

- Nếu pretraining data chứa DILI label của test compound, cần loại các record đó hoặc công bố rõ
  đây không phải unseen-label evaluation.
- Với 2,080 mẫu DILI, encoder lớn có nguy cơ overfit. Frozen/parameter-efficient fine-tuning là
  điểm xuất phát tốt hơn full fine-tuning.

---

## Phase 5 — Làm sạch label và định nghĩa endpoint

### Audit đã có trong repo: tái dùng trước, không làm lại từ đầu

Phần lớn label audit cho broad merged benchmark đã được thực hiện. Phase 5 phải bắt đầu bằng cách
đọc, kiểm tra tính còn hiệu lực và tái dùng các artefact hiện có thay vì tạo một conflict workflow
mới:

- `reports/label_conflict_resolution_README.md`: phương pháp canonicalization, internal conflicts,
  FDA resolution, coverage và giới hạn của label policy;
- `reports/label_conflict_resolution_evidence.csv`: bằng chứng ở cấp compound cho các conflict;
- `reports/fda_crosscheck_matched.csv`, `reports/fda_crosscheck_disagreements.csv` và
  `reports/fda_crosscheck_unmatched_no_fda_record.csv`;
- `reports/dilist_crosscheck_matched.csv`, `reports/dilist_crosscheck_disagreements.csv` và
  `reports/dilist_disagreements_with_dilirank2_thirdcheck.csv`.

Việc mới của Phase 5 chỉ là: (1) đóng gói các quyết định này thành manifest/versioned label policy,
(2) cập nhật audit khi thêm source hoặc endpoint mới, và (3) dựng benchmark high-confidence/gold
subset tách biệt. Không lặp lại các lookup hoặc auto-correction đã có nếu source data và policy
không thay đổi.

### Vấn đề hiện tại

Merged dataset gồm nguồn có định nghĩa DILI khác nhau. DILIRank và DILIst có thể bất đồng do tiêu
chuẩn evidence khác nhau, không phải chỉ vì một bên sai.

### Các benchmark nên tồn tại song song

| Benchmark | Positive | Negative | Mục đích |
|---|---|---|---|
| Broad merged DILI | Label policy merged hiện tại | Label policy merged hiện tại | Giữ tính so sánh với repo hiện tại |
| FDA high-confidence | `vMost-DILI-concern` | `vNo-DILI-concern` | Endpoint hẹp, rõ ràng hơn |
| Gold subset | Nhãn nhất quán/verified | Nhãn nhất quán/verified | Đánh giá chất lượng cao |
| Temporal/source holdout | Theo label policy đã chốt | Theo label policy đã chốt | Kiểm tra generalization |

### Quy trình label audit

1. Giữ `original_label`, `source`, `label_definition`, `fda_verified`, `evidence_date`.
2. Liệt kê exact-structure conflict và cross-source conflict riêng.
3. Phân loại mỗi conflict thành: identity issue, data-entry issue, ambiguous evidence, hoặc
   definition disagreement.
4. Chỉ auto-correct khi có policy đã viết trước và evidence authoritative phù hợp endpoint.
5. Đánh dấu sample uncertainty thay vì buộc gán 0/1 khi evidence mơ hồ.
6. Không dùng ambiguous/noisy samples làm gold test set.

### Diễn giải AUC

AUC trên `vMost vs vNo` có thể cao hơn broad DILI, nhưng đây là task mới. Báo cáo bắt buộc gồm:

- số mẫu bị loại (`vLess`, ambiguous, unmatched);
- label definition;
- class balance;
- split policy;
- không so sánh trực tiếp với broad-DILI AUC như một chiến thắng kiến trúc.

---

## Phase 6 — Mở rộng dữ liệu có nhãn chất lượng cao

### Mục đích

Tăng sample size mà không làm endpoint trở nên mâu thuẫn hơn.

### Quy trình thêm một source mới

1. Kiểm tra license và lưu URL/version/date.
2. Viết rõ label definition của source trước khi merge.
3. Map identity qua InChIKey/canonical SMILES; ghi unmatched và ambiguous matches.
4. Dùng policy conflict của Phase 5.
5. Kiểm tra overlap với train/test **trước** khi model training.
6. Lưu source provenance cho mọi sample.
7. Báo cáo performance theo source và leave-one-source-out.

### Nguyên tắc quyết định

- Nhiều nhãn cùng policy/evidence chất lượng cao: có thể tăng generalization.
- Nhiều nhãn nhưng khác endpoint: có thể làm broad-DILI AUC giảm; phù hợp hơn cho multi-task hoặc
  benchmark riêng.
- Không gộp chỉ vì cả hai cùng có cột tên `DILI`.

---

## Thứ tự thực thi được khuyến nghị

1. Hoàn thành Phase 0 và B1/B2 của Phase 1.
2. Thử chemical-pretrained frozen embeddings (B3/B4).
3. Làm identity mapping và chọn **chỉ một** external group cơ chế, ưu tiên CYP/BSEP/mitochondrial
   assays có coverage tốt; hoàn thành coverage/leakage/fusion ablation của nhóm đó trước khi xem
   xét bất kỳ nhóm thứ hai nào.
4. Chạy XGBoost fusion đơn giản trước neural fusion.
5. Nếu external fusion có tín hiệu, mới đầu tư multi-task/pretraining.
6. Song song tái dùng artefact label audit hiện có để xây gold subset và FDA high-confidence benchmark để biết kết quả phụ thuộc label
   policy đến mức nào.
7. Chỉ sau khi pipeline ổn định mới mở rộng thêm source labels.

## Cách tuyên bố kết quả

Không tuyên bố “AUC 0.9” nếu nó chỉ đến từ fixed split thuận lợi hoặc test-fold tuning. Báo cáo tối
thiểu cho mọi model:

- dataset/endpoint/version manifest;
- external feature provenance và leakage audit;
- split policy, seed và số fold;
- AUC từng fold, mean ± std, và OOF predictions;
- random CV **và** scaffold/source-held-out result;
- ablation: structure-only, external-only, fusion;
- số compound/missing coverage cho từng modality.

Một kết quả `0.80` có protocol đúng và external evidence rõ thường có giá trị khoa học hơn `0.90`
đến từ split thuận lợi hoặc leakage.
