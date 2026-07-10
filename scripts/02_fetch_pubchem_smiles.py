import pandas as pd
import requests
import time
from urllib.parse import quote
from pathlib import Path
from tqdm import tqdm

DATA_DIR = Path("data")
REPORT_DIR = Path("reports")
REPORT_DIR.mkdir(exist_ok=True)

df = pd.read_csv(DATA_DIR / "dilirank2_clean_labels.csv")

PROPS = ",".join([
    "MolecularFormula",
    "MolecularWeight",
    "CanonicalSMILES",
    "IsomericSMILES",
    "InChI",
    "InChIKey",
    "IUPACName",
    "XLogP",
    "TPSA",
    "HBondDonorCount",
    "HBondAcceptorCount",
    "RotatableBondCount"
])

SESSION = requests.Session()

def query_pubchem_name(name: str, retries: int = 3):
    name_q = quote(str(name))
    url = (
        "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/"
        f"{name_q}/property/{PROPS}/JSON"
    )

    for attempt in range(retries):
        try:
            r = SESSION.get(url, timeout=30)

            if r.status_code == 200:
                data = r.json()
                props = data["PropertyTable"]["Properties"][0]
                props["pubchem_status"] = 200
                props["pubchem_error"] = None
                return props

            if r.status_code == 503:
                time.sleep(2 * (attempt + 1))
                continue

            return {
                "pubchem_status": r.status_code,
                "pubchem_error": r.text[:200],
                "CID": None,
                "CanonicalSMILES": None,
                "IsomericSMILES": None,
                "InChIKey": None,
            }

        except Exception as e:
            last_err = str(e)
            time.sleep(1)

    return {
        "pubchem_status": "error",
        "pubchem_error": last_err if 'last_err' in dir() else "unknown",
        "CID": None,
        "CanonicalSMILES": None,
        "IsomericSMILES": None,
        "InChIKey": None,
    }

records = []

for _, row in tqdm(df.iterrows(), total=len(df)):
    name = row["compound_name"]
    props = query_pubchem_name(name)

    out = row.to_dict()
    out.update(props)
    records.append(out)

    time.sleep(0.25)

out_df = pd.DataFrame(records)

# PubChem PUG-REST renamed properties: SMILES = isomeric, ConnectivitySMILES = canonical/connectivity-only
if "ConnectivitySMILES" in out_df.columns:
    out_df["CanonicalSMILES"] = out_df["ConnectivitySMILES"]
if "SMILES" in out_df.columns:
    out_df["IsomericSMILES"] = out_df["SMILES"]

out_df.to_csv(DATA_DIR / "dilirank2_with_pubchem.csv", index=False)

failed = out_df[out_df["CanonicalSMILES"].isna()].copy()
failed.to_csv(REPORT_DIR / "pubchem_mapping_failed.csv", index=False)

dups = out_df[out_df["InChIKey"].notna()].copy()
dups = dups[dups.duplicated("InChIKey", keep=False)]
dups.to_csv(REPORT_DIR / "duplicate_inchikey.csv", index=False)

print("Total compounds:", len(out_df))
print("Mapped SMILES:", out_df["CanonicalSMILES"].notna().sum())
print("Missing SMILES:", out_df["CanonicalSMILES"].isna().sum())
print("Duplicate InChIKey rows:", len(dups))

print("\nSaved:")
print("data/dilirank2_with_pubchem.csv")
print("reports/pubchem_mapping_failed.csv")
print("reports/duplicate_inchikey.csv")
