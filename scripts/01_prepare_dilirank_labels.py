import pandas as pd
from pathlib import Path

DATA_DIR = Path("data")
REPORT_DIR = Path("reports")
REPORT_DIR.mkdir(exist_ok=True)

xlsx_path = DATA_DIR / "dilirank2.xlsx"
csv_path = DATA_DIR / "dilirank2.csv"

if xlsx_path.exists():
    # FDA DILIrank 2.0 file: sheet "version 2" has a title row, real header on row 2
    xls = pd.ExcelFile(xlsx_path)
    sheet = "version 2" if "version 2" in xls.sheet_names else xls.sheet_names[0]
    df = pd.read_excel(xls, sheet_name=sheet, header=1)
elif csv_path.exists():
    df = pd.read_csv(csv_path)
else:
    raise FileNotFoundError("Không thấy data/dilirank2.csv hoặc data/dilirank2.xlsx")

df.columns = [str(c).strip() for c in df.columns]
print("Columns found:", df.columns.tolist())

possible_name_cols = ["CompoundName", "Compound Name", "compound_name", "DrugName", "Drug Name", "Name"]
possible_id_cols = ["LTKBID", "LTKB ID", "ltkb_id"]
possible_label_cols = ["vDILI-Concern", "DILI Concern", "dili_concern", "vDILI Concern"]

def find_col(possible_cols):
    for c in possible_cols:
        if c in df.columns:
            return c
    return None

name_col = find_col(possible_name_cols)
id_col = find_col(possible_id_cols)
label_col = find_col(possible_label_cols)

if name_col is None:
    raise ValueError("Không tìm thấy cột tên thuốc. Kiểm tra lại tên cột CompoundName.")
if label_col is None:
    raise ValueError("Không tìm thấy cột nhãn DILI. Kiểm tra lại cột vDILI-Concern.")

df["ltkb_id"] = df[id_col].astype(str).str.strip() if id_col else [f"LTKB_AUTO_{i:04d}" for i in range(len(df))]
df["compound_name"] = df[name_col].astype(str).str.strip()

# Normalize label casing: FDA file mixes "vMOST-DILI-concern" / "vMost-DILI-concern" / "vNo-DILI-Concern"
raw_label = df[label_col].astype(str).str.strip()
norm_map = {
    "vmost-dili-concern": "vMost-DILI-concern",
    "vless-dili-concern": "vLess-DILI-concern",
    "vno-dili-concern": "vNo-DILI-concern",
    "ambiguous-dili-concern": "Ambiguous-DILI-concern",
}
df["dili_concern"] = raw_label.str.lower().map(norm_map).fillna(raw_label)

label_map_practical = {
    "vMost-DILI-concern": 1,
    "vLess-DILI-concern": 1,
    "vNo-DILI-concern": 0,
}
label_map_conservative = {
    "vMost-DILI-concern": 1,
    "vNo-DILI-concern": 0,
}

df["y_dili_practical"] = df["dili_concern"].map(label_map_practical)
df["y_dili_conservative"] = df["dili_concern"].map(label_map_conservative)

keep_cols = ["ltkb_id", "compound_name", "dili_concern", "y_dili_practical", "y_dili_conservative"]
other_cols = [c for c in df.columns if c not in keep_cols]

out = df[keep_cols + other_cols].copy()
out.to_csv(DATA_DIR / "dilirank2_clean_labels.csv", index=False)

print("\nDILI label distribution:")
print(out["dili_concern"].value_counts(dropna=False))
print("\nPractical binary label:")
print(out["y_dili_practical"].value_counts(dropna=False))
print("\nConservative binary label:")
print(out["y_dili_conservative"].value_counts(dropna=False))
print("\nSaved: data/dilirank2_clean_labels.csv")
