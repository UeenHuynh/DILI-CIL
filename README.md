# DILI-CIL

Drug-Induced Liver Injury (DILI) prediction pipeline: PaDEL fingerprint extraction, merging of two published benchmarks, FDA-verified label correction, and baseline modeling.

## Pipeline
1. `scripts/01_prepare_dilirank_labels.py` — clean FDA DILIRank 2.0 labels
2. `scripts/02_fetch_pubchem_smiles.py` — fetch SMILES via PubChem
3. `scripts/03_make_padel_input.py` — build PaDEL `.smi` input
4. `scripts/04_extract_padel_fingerprints.py` — extract 16,092-bit PaDEL fingerprints (12 fingerprint families; see `scripts/config/all_fingerprints.xml`)
5. `scripts/05_merge_and_qc_features.py` — merge fingerprints with labels, variance-threshold QC
6. `scripts/06_rank_features.py` — mutual-information feature ranking
7. `scripts/07_fetch_dilist_smiles.py` — fetch SMILES for FDA DILIst compounds (second verification source)

## Merged dataset
Combines two independent published DILI benchmarks — **DeepGPT-DILI** (MICCAI ELAMI 2025, 1,527 compounds) and **Wang/DMFPGA** (*Methods* 2024, 1,888 compounds) — deduplicated by canonical SMILES, with internal label conflicts resolved against FDA DILIRank 2.0 / DILIst ground truth. Full methodology and evidence trail: `reports/label_conflict_resolution_README.md`.

Final dataset: **2,080 unique compounds**, all with complete 16,092-bit PaDEL fingerprints (12 fingerprint families).

- `features/merged_dili_padel_fingerprints_16092_ml_ready.csv` — full feature set
- `features/merged_dili_padel_fingerprints_filtered_ml_ready.csv` — variance-filtered (7,747 bits)
- `features/merged_dili_padel_train.parquet` / `merged_dili_padel_test.parquet` — stratified 80/20 split

## Baseline results
XGBoost (raw 16,092 features, no PCA), 5-fold stratified CV: **AUC = 0.767 ± 0.007**

See `reports/xgb_5fold_cv_results.csv` and `reports/label_conflict_resolution_README.md` for full evidence and discussion.

## Setup
```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
PaDEL-Descriptor (bundled with `padelpy`) requires a Java JRE.
