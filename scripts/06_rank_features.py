import pandas as pd
from pathlib import Path
from sklearn.feature_selection import mutual_info_classif

FEATURE_DIR = Path("features")
REPORT_DIR = Path("reports")
REPORT_DIR.mkdir(exist_ok=True)

df = pd.read_csv(FEATURE_DIR / "dilirank2_padel_fingerprints_filtered_ml_ready.csv")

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
meta_cols = [c for c in meta_cols if c in df.columns]

feature_cols = [c for c in df.columns if c not in meta_cols]

X = df[feature_cols].apply(pd.to_numeric, errors="coerce").fillna(0)
y = df["y_dili_practical"].astype(int)

mi = mutual_info_classif(
    X,
    y,
    discrete_features=True,
    random_state=42
)

rank = pd.DataFrame({
    "feature": feature_cols,
    "mutual_information": mi
}).sort_values("mutual_information", ascending=False)

rank.to_csv(FEATURE_DIR / "selected_features_ranked.csv", index=False)

for k in [500, 1000, 2000, 5000]:
    top_features = rank.head(k)["feature"].tolist()
    out = pd.concat([df[meta_cols], X[top_features]], axis=1)
    out.to_csv(FEATURE_DIR / f"dilirank2_top{k}_features.csv", index=False)

print("Saved feature ranking:")
print("features/selected_features_ranked.csv")
