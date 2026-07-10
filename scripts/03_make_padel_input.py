import pandas as pd
import re
from pathlib import Path

DATA_DIR = Path("data")
REPORT_DIR = Path("reports")
REPORT_DIR.mkdir(exist_ok=True)

df = pd.read_csv(DATA_DIR / "dilirank2_with_pubchem.csv")

df = df[df["CanonicalSMILES"].notna()].copy()

def clean_text(x):
    x = str(x)
    x = re.sub(r"\s+", "_", x)
    x = re.sub(r"[^A-Za-z0-9_.|:-]", "", x)
    return x

df["mol_id"] = (
    df["ltkb_id"].astype(str).map(clean_text)
    + "|"
    + df["compound_name"].astype(str).map(clean_text)
)

if df["mol_id"].duplicated().any():
    df["mol_id"] = df["mol_id"] + "|" + df.groupby("mol_id").cumcount().astype(str)

smi = df[["CanonicalSMILES", "mol_id"]].copy()

smi.to_csv(
    DATA_DIR / "dilirank2_padel_input.smi",
    sep="\t",
    header=False,
    index=False
)

df.to_csv(DATA_DIR / "dilirank2_with_pubchem_and_mol_id.csv", index=False)

print("Molecules for PaDEL:", len(smi))
print("Saved: data/dilirank2_padel_input.smi")
print("Saved: data/dilirank2_with_pubchem_and_mol_id.csv")
