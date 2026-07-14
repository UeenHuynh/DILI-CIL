# Báo cáo tổng hợp thí nghiệm DILI-CIL

## Phạm vi và kết luận ngắn

Báo cáo này tổng hợp các thí nghiệm đã thực hiện trên benchmark DILI-CIL tại thời điểm 2026-07-13. Kết luận chính là PaDEL fingerprint + XGBoost đạt khoảng **AUC 0.77** dưới random stratified 5-fold CV; các thay đổi representation, neural network, pretrained SMILES encoder và external assay feature đã thử chưa tạo ra mức tăng ổn định. Một fixed 80/20 split đạt **0.8128**, nhưng đó là kết quả phụ của một test split thuận lợi, không thay thế 5-fold CV.

Không có kết quả hợp lệ nào cho thấy AUC gần 0.9 trên broad merged DILI endpoint hiện tại.

## Nguyên tắc đánh giá

- Benchmark gốc: `features/merged_dili_padel_fingerprints_16092_ml_ready.csv` gồm 2,080 compound, 1,243 positive và 837 negative.
- Split chính: `data/splits/random_cv5_seed42.csv`, random stratified 5-fold, seed 42.
- Mọi thí nghiệm mới phải giữ outer test fold không tham gia fit scaler/imputer/PCA, early stopping hoặc chọn hyperparameter.
- Metric chính là mean test AUC qua 5 outer folds; OOF AUC được lưu để kiểm tra dự đoán đủ toàn bộ compound.
- Random CV là benchmark thuận lợi hơn scaffold/source-held-out. Vì vậy AUC random CV không phải ước lượng bảo thủ nhất về khả năng tổng quát hoá hoá dược.

## Tình trạng dữ liệu và nhãn

- Hai nguồn được merge: DeepGPT-DILI (1,527) và Wang/DMFPGA (1,888); sau canonicalization/dedup có 2,080 compound.
- 1,306 compound overlap giữa hai nguồn; 7 compound có conflict label nội bộ được audit với FDA DILIRank.
- 17 disagreement xác định được với FDA DILIRank đã được sửa; toàn bộ trail ở `reports/label_conflict_resolution_README.md`.
- 636/2,080 compound có match ít nhất một trong DILIRank/DILIst. Do đó phần lớn benchmark vẫn dựa vào curation của source gốc.

## Kết quả cấu trúc và neural representation

Tất cả các dòng trong bảng này dùng benchmark gốc 2,080 mẫu và frozen random 5-fold split, trừ khi ghi khác.

| Thí nghiệm | Representation / protocol | Mean AUC ± SD | OOF AUC | Kết luận |
|---|---|---:|---:|---|
| PaDEL XGBoost baseline | 16,092 raw PaDEL bits; XGB 500 trees, depth 6 | 0.7671 ± 0.0061 | 0.7665 | Baseline chính |
| Morgan + MACCS XGBoost | Morgan 1024 + MACCS 166 (1,190 bits) | 0.7669 ± 0.0201 | 0.7666 | Không hơn PaDEL |
| DMFPGA/Wang fair reimplementation | Morgan + MACCS, pseudo-graph attention; inner validation early stopping | 0.7276 ± 0.0169 | 0.7080 | Kém baseline |
| 1D-CNN fingerprint | Morgan + MACCS; inner validation early stopping; GPU | 0.6524 ± 0.0279 | 0.6230 | Loại: convolution trên thứ tự bit fingerprint không có locality hoá học |
| ChemBERTa frozen | ChemBERTa-77M mean-pool embedding + XGB | 0.7605 ± 0.0153 | 0.7603 | Encoder-only kém PaDEL |
| PaDEL + ChemBERTa frozen | 16,092 PaDEL + 384 embedding features | 0.7709 ± 0.0205 | 0.7701 | Gain nhỏ, không ổn định |
| ChemBERTa light fine-tune | Classifier + 2 encoder layers cuối; checkpoint pinned; GPU | 0.6756 ± 0.0184 | 0.6754 | Kém baseline |
| Nested XGBoost PaDEL | 6 candidate cố định, inner 3-fold chọn per outer fold; GPU | 0.7687 ± 0.0081 | 0.7615 | +0.0016 mean, không có gain ổn định |

### Diễn giải neural/LLM

- 1D-CNN, DMFPGA pseudo-graph attention, GCN/AttRNN cũ, ChemBERTa frozen và ChemBERTa fine-tune đều không vượt PaDEL-XGBoost.
- SMILES, fingerprint, graph từ SMILES và ChemBERTa đều chủ yếu là những cách mã hoá khác nhau của cấu trúc 2D; chúng không tự thêm bằng chứng DILI ngoài cấu trúc.
- Fine-tune ChemBERTa dùng commit `ed8a5374f2024ec8da53760af91a33fb8f6a15ff`, 15 epochs tối đa và chỉ checkpoint theo inner validation. OOF đủ 2,080 dự đoán, nên kết quả thấp không phải lỗi thiếu prediction.
- Không nên tiếp tục tăng epoch/tune ChemBERTa dựa trên outer-test đã quan sát. Nếu làm model selection mới, phải thực hiện bằng inner-CV riêng hoặc một dataset độc lập.

## Thí nghiệm external modality

Các feature external được map qua exact InChIKey, giữ missingness và impute quantitative feature chỉ trong outer train fold. Không feature nào dùng trực tiếp DILI outcome.

| Nhóm feature | Coverage / feature count | PaDEL + nhóm feature: Mean AUC ± SD | OOF AUC | Nhận định |
|---|---|---:|---:|---|
| ChEMBL CYP1A2/2C9/2D6/3A4 | 1,685 ChEMBL molecule match; 913/2,080 có activity; 35 feature | 0.7683 ± 0.0096 | 0.7673 | Trung tính |
| ChEMBL BSEP/ABCB11 | 759/2,080 activity; 9 feature | 0.7707 ± 0.0134 | 0.7702 | Gain rất nhỏ, không ổn định |
| CYP + BSEP | 44 external feature | 0.7693 ± 0.0121 | 0.7690 | Không hơn BSEP riêng một cách rõ ràng |
| ToxCast mitochondrial panel | 698/2,080 any endpoint tested; 59 feature | 0.7704 ± 0.0146 | 0.7694 | +0.0033, 3/5 fold; paired p=0.550 |
| ToxCast APR HepG2 stress panel | 91/2,080 any endpoint tested; 127 feature | 0.7705 ± 0.0109 | 0.7701 | +0.0034, 3/5 fold; paired p=0.393 |

Chi tiết coverage:

- CYP: 10,652 raw ChEMBL activity rows; ChEMBL match 1,685, không match 369, ambiguous InChIKey 24, no InChIKey 2.
- BSEP: 1,436 raw activity rows; coverage molecule giống CYP vì dùng chung mapping.
- ToxCast mito: 1,352 DSSTox match, 698 có assay endpoint được test, 541 có hit; 13 endpoint được chọn từ annotation trước khi đọc DILI label.
- APR HepG2: 1,352 DSSTox match nhưng chỉ 91/2,080 có endpoint được test. Artifact collector dùng prefix cũ `mito`, nhưng panel thực tế là APR HepG2 high-content stress 30 endpoint.

### Target/off-target panel đã dừng

Probe ChEMBL cho PXR, CAR, FXR, AHR và PPAR-alpha: 78/100 molecule sample match ChEMBL; 35/100 có activity panel, trong đó PXR chiếm 33. CAR=1, FXR=6, AHR=2, PPAR-alpha=3. Coverage không hơn đáng kể ToxCast-mito và quá tập trung vào PXR; full collector không được thực hiện để tránh thêm modality thưa và selection bias.

### Kết luận external data

Không modality nào hiện đủ coverage/chất lượng để tuyên bố cải thiện. Gain 0.001--0.004 AUC là nhỏ so với fold variability và không có paired-fold evidence thuyết phục. Dừng tuning CYP, BSEP và hai panel ToxCast hiện tại.

## Biến thể lọc nhãn FDA

### Thử nghiệm strict ban đầu (không phải biến thể người dùng chọn)

Đã tạo một file strict `vMost` vs `vNo` gồm 154 compound (104 positive, 50 negative), chỉ từ FDA exact matches. Biến thể này **không chạy model** và không phải benchmark được dùng sau đó, vì yêu cầu sau cùng là chỉ loại `vLess` và `Ambiguous`, vẫn giữ compound unmatched.

### Biến thể đã chọn: bỏ `vLess` + `Ambiguous` thôi

- Script: `scripts/37_make_merged_without_fda_vless_ambiguous.py`.
- Giữ vMost, vNo và toàn bộ compound không match FDA.
- Loại 84 `vLess-DILI-concern` và 43 `Ambiguous-DILI-concern` exact matches.
- Dataset mới: 1,953 compound; 1,138 positive và 815 negative.
- File: `features/merged_dili_without_fda_vless_ambiguous_padel_16092.csv`.

| Protocol trên biến thể 1,953 mẫu | Kết quả | Diễn giải |
|---|---:|---|
| Nested random 5-fold CV | 0.7719 ± 0.0195; OOF 0.7633 | Tăng nhỏ, độ biến thiên lớn; không gần 0.9 |
| Fixed stratified 80/20, seed 42 | test AUC 0.8128 | Secondary result; 1,562 train / 391 test; test có 163 negative và 228 positive |

Single split dùng inner 3-fold trên 80% train để chọn `medium_baseline`; test 20% không tham gia selection. Nó là kết quả hợp lệ cho split này, nhưng không supersede CV: inner-CV mean chỉ 0.7402 và single test split có thể thuận lợi hơn average.

### Representation learning và fair ensemble trên biến thể 1,953 mẫu

Hai thí nghiệm sau dùng cùng frozen random 5-fold split
`data/splits/merged_without_fda_vless_ambiguous_cv5_seed42.csv`. Trong mỗi outer fold,
checkpoint neural chỉ được chọn trên một validation split stratified lấy từ outer-train;
outer-test được dự đoán đúng một lần.

| Thí nghiệm | Mean outer-fold AUC ± SD | OOF AUC | Kết luận |
|---|---:|---:|---|
| MFE-CNN Morgan fingerprint embedding | 0.6882 ± 0.0235 | 0.6655 | 23.98M parameter; best checkpoint là epoch 1 ở cả 5 fold, cho thấy overfit rất sớm |
| PaDEL-XGBoost trong ensemble run | 0.7614 ± 0.0186 | 0.7614 | Strongest base model của run này |
| Morgan+MACCS-XGBoost | 0.7573 ± 0.0163 | 0.7564 | Không hơn PaDEL |
| AttRNN SMILES | 0.6575 ± 0.0164 | 0.6524 | Tín hiệu yếu sau khi bỏ test-fold early stopping |
| PaDEL-MLP bottleneck 128-d | 0.7369 ± 0.0110 | 0.7330 | Kém XGBoost; chưa có lý do để tăng lên autoencoder lớn |
| Equal-probability ensemble | 0.7648 ± 0.0155 | 0.7631 | Gain nhỏ |
| Logistic stacked ensemble | **0.7671 ± 0.0152** | **0.7665** | Tăng OOF 0.0050 so với PaDEL branch, chưa ổn định |

- `scripts/39_mfe_cnn_fair_cv.py`: chuyển Morgan-2048 active-bit index thành sequence 220 token,
  embedding 220-d và Conv2D theo Nguyen-Vo et al.; khác paper ở chỗ không dùng test fold để chọn epoch.
- `scripts/40_fair_multiview_ensemble_cv.py`: stack PaDEL-XGBoost, Morgan+MACCS-XGBoost,
  AttRNN và PaDEL-MLP bằng logistic model fit duy nhất trên inner-validation prediction.
- Paired bootstrap 95% CI của chênh lệch OOF `logistic stack - PaDEL-XGBoost` là
  `[-0.0022, 0.0128]`; vì chứa 0, không tuyên bố ensemble cải thiện thật.
- Artefact kết quả nhỏ được lưu cùng source: `manuscript/experiments/mfe_cnn_fair_cv/` và
  `manuscript/experiments/fair_multiview_ensemble_cv/` (mỗi thư mục gồm `summary.json` và
  `fold_results.csv`). OOF predictions lớn hơn vẫn được giữ local và không version-control.

## So sánh với DeepGPT và Wang/DMFPGA

Kết quả AUC cao trong paper/source benchmark không thể so trực tiếp với broad merged 5-fold benchmark.

- Manuscript ghi nhận DeepGPT original fingerprint/label và original fixed split cho AUC xấp xỉ 0.90, trong khi cùng data khi dùng 5-fold CV chỉ 0.7925 ± 0.0096.
- DMFPGA paper báo 0.935 trên single-source benchmark. Third-party repository từng báo 0.977 nhưng scorer lại đánh giá trên chính training DataLoader; đó là in-sample fit, không phải held-out generalization.
- Vì vậy có thể báo published-protocol reproduction riêng, nhưng không dùng nó để thay thế benchmark random-CV 2,080 compound.

## Lỗi protocol đã phát hiện trong code cũ

Các script cũ dưới đây không dùng làm kết quả chính nếu chưa refactor:

- `scripts/09_gcn_baseline.py` và `scripts/11_attrnn_baseline.py`: chọn epoch tốt nhất trực tiếp trên outer test fold.
- `scripts/10_transformer_embeddings.py`: fit `StandardScaler` trên toàn bộ data trước CV.
- `scripts/14_mi_fusion_3way.py`: fit PCA trên toàn bộ data trước CV.
- `scripts/12_ensemble.py`: fit ensemble weights trên toàn bộ OOF rồi report AUC trên chính OOF đó.

Các thí nghiệm mới 15, 17, 20--38 tránh các lỗi này bằng frozen split, train-fold preprocessing hoặc inner validation/CV.

## Hạ tầng và artefact mới

- Conda environment `dili-cil` đã dùng được CUDA: PyTorch 2.13.0+cu130, 2 x RTX 4090, NVIDIA driver 580.159.03.
- GPU được dùng thành công cho 1D-CNN, ChemBERTa fine-tune và XGBoost runs trong terminal người dùng.
- Benchmark manifest: `data/manifests/merged_v1_manifest.json`.
- Compound mapping: `data/external/compound_mapping.csv`.
- Các raw response/cache external được giữ lại để provenance và resume.

## Khuyến nghị cuối cùng

1. Giữ **PaDEL-XGBoost random 5-fold ~0.77** làm kết quả chính cho broad merged DILI.
2. Báo fixed split **0.8128** như secondary result, kèm seed, split file và cảnh báo variance; không tìm seed tốt hơn.
3. Báo biến thể loại FDA vLess/Ambiguous là task phụ 1,953 mẫu, không thay thế benchmark gốc.
4. Nếu mục tiêu là AUC cao hơn hợp lệ, ưu tiên tạo endpoint hẹp/nhãn chất lượng cao, thêm assay/target/exposure với coverage cao, hoặc pretrain đa nhiệm trên toxicity assay ngoài 2,080 DILI label.
5. Trước khi phát hành manuscript, đồng bộ phần Results/Discussion với report này và xoá/giải quyết các `TODO` còn lại.
