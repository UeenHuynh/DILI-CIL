import pandas as pd
import requests
import time
from urllib.parse import quote
from pathlib import Path
from tqdm import tqdm

DATA_DIR = Path("data")

df = pd.read_excel(DATA_DIR / "dilist_raw.xlsx", sheet_name="DILIst")
df.columns = [c.strip() for c in df.columns]

PROPS = "CanonicalSMILES,ConnectivitySMILES,SMILES,InChIKey"

SESSION = requests.Session()

def query_pubchem_name(name, retries=3):
    name_q = quote(str(name))
    url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{name_q}/property/{PROPS}/JSON"
    for attempt in range(retries):
        try:
            r = SESSION.get(url, timeout=30)
            if r.status_code == 200:
                props = r.json()["PropertyTable"]["Properties"][0]
                props["pubchem_status"] = 200
                return props
            if r.status_code == 503:
                time.sleep(2 * (attempt + 1))
                continue
            return {"pubchem_status": r.status_code, "CanonicalSMILES": None, "ConnectivitySMILES": None, "SMILES": None, "InChIKey": None}
        except Exception:
            time.sleep(1)
    return {"pubchem_status": "error", "CanonicalSMILES": None, "ConnectivitySMILES": None, "SMILES": None, "InChIKey": None}

records = []
for _, row in tqdm(df.iterrows(), total=len(df)):
    props = query_pubchem_name(row["CompoundName"])
    out = row.to_dict()
    out.update(props)
    records.append(out)
    time.sleep(0.25)

out_df = pd.DataFrame(records)
# PubChem renamed CanonicalSMILES->SMILES, IsomericSMILES->ConnectivitySMILES in new API
out_df["final_canonical_smiles"] = out_df["ConnectivitySMILES"].fillna(out_df["CanonicalSMILES"])
out_df.to_csv(DATA_DIR / "dilist_with_pubchem.csv", index=False)

print("Total:", len(out_df))
print("Mapped SMILES:", out_df["final_canonical_smiles"].notna().sum())
