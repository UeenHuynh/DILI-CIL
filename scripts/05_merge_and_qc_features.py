import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.feature_selection import VarianceThreshold

DATA_DIR = Path("data")
FEATURE_DIR = Path("features")
REPORT_DIR = Path("reports")
REPORT_DIR.mkdir(exist_ok=True)

labels = pd.read_csv(DATA_DIR / "dilirank2_with_pubchem_and_mol_id.csv")
fp = pd.read_csv(FEATURE_DIR / "dilirank2_padel_fingerprints_16092.csv")

if "Name" not in fp.columns:
    raise ValueError("Không thấy cột Name trong PaDEL output.")

fp = fp.rename(columns={"Name": "mol_id"})

# Feature columns come strictly from the PaDEL fingerprint output (16,092 bits),
# not "everything not in meta_cols" -- the label file carries extra PubChem
# property columns (MolecularWeight, XLogP, etc.) that are not fingerprint bits.
feature_cols = [c for c in fp.columns if c != "mol_id"]

ml = labels.merge(fp, on="mol_id", how="inner")

ml_practical = ml[ml["y_dili_practical"].notna()].copy()

meta_cols = [
    "ltkb_id",
    "compound_name",
    "dili_concern",
    "y_dili_practical",
    "y_dili_conservative",
    "CID",
    "CanonicalSMILES",
    "IsomericSMILES",
    "InChI",
    "InChIKey",
    "IUPACName",
    "mol_id",
    "pubchem_status",
    "pubchem_error"
]
meta_cols = [c for c in meta_cols if c in ml_practical.columns]

X = ml_practical[feature_cols].apply(pd.to_numeric, errors="coerce")

missing_per_col = X.isna().mean()
missing_report = pd.DataFrame({
    "feature": missing_per_col.index,
    "missing_rate": missing_per_col.values
}).sort_values("missing_rate", ascending=False)

missing_report.to_csv(REPORT_DIR / "fingerprint_missing_report.csv", index=False)

X = X.fillna(0)

n_unique = X.nunique()
constant_features = n_unique[n_unique <= 1].index.tolist()

vt = VarianceThreshold(threshold=0.001)
vt.fit(X)
kept_after_vt = X.columns[vt.get_support()].tolist()
removed_by_vt = [c for c in X.columns if c not in kept_after_vt]

qc_report = pd.DataFrame({
    "metric": [
        "n_rows_after_merge",
        "n_rows_with_practical_label",
        "n_raw_fingerprint_features",
        "n_constant_features",
        "n_removed_by_variance_threshold_0.001",
        "n_kept_after_variance_threshold_0.001",
        "positive_practical",
        "negative_practical"
    ],
    "value": [
        len(ml),
        len(ml_practical),
        len(feature_cols),
        len(constant_features),
        len(removed_by_vt),
        len(kept_after_vt),
        int((ml_practical["y_dili_practical"] == 1).sum()),
        int((ml_practical["y_dili_practical"] == 0).sum())
    ]
})

qc_report.to_csv(REPORT_DIR / "feature_qc_report.csv", index=False)

ml_ready_raw = pd.concat(
    [
        ml_practical[meta_cols].reset_index(drop=True),
        X.reset_index(drop=True)
    ],
    axis=1
)

ml_ready_raw.to_csv(
    FEATURE_DIR / "dilirank2_padel_fingerprints_16092_ml_ready.csv",
    index=False
)

ml_ready_filtered = pd.concat(
    [
        ml_practical[meta_cols].reset_index(drop=True),
        X[kept_after_vt].reset_index(drop=True)
    ],
    axis=1
)

ml_ready_filtered.to_csv(
    FEATURE_DIR / "dilirank2_padel_fingerprints_filtered_ml_ready.csv",
    index=False
)

print("Merged rows:", len(ml))
print("Rows with practical binary label:", len(ml_practical))
print("Raw fingerprint features:", len(feature_cols))
print("Constant features:", len(constant_features))
print("Kept after variance filter:", len(kept_after_vt))

print("\nSaved:")
print("features/dilirank2_padel_fingerprints_16092_ml_ready.csv")
print("features/dilirank2_padel_fingerprints_filtered_ml_ready.csv")
print("reports/feature_qc_report.csv")
