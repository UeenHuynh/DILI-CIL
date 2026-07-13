"""Create a provenance-preserving identity table for external-data matching.

The script only derives identifiers locally from the frozen merged benchmark; it
does not query any external database.  Use its InChIKey/CID-ready output before
collecting exactly one external feature group.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from rdkit import Chem, rdBase
from rdkit.Chem import Descriptors


PROJECT_ROOT = Path(__file__).resolve().parents[1]
WANTED_COLUMNS = [
    "mol_id",
    "canon",
    "label",
    "sources",
    "fda_verified",
    "label_before_fda_fix",
    "fda_corrected",
    "smiles_corrected",
]


def project_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="features/merged_dili_padel_fingerprints_16092_ml_ready.csv")
    parser.add_argument("--output", default="data/external/compound_mapping.csv")
    parser.add_argument("--report", default="reports/identity_mapping_qc.json")
    return parser.parse_args()


def derive_identifiers(smiles: str) -> dict[str, object]:
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return {
            "identity_status": "invalid_smiles",
            "rdkit_canonical_smiles": None,
            "inchi": None,
            "inchikey": None,
            "molecular_weight": None,
            "heavy_atom_count": None,
        }

    canonical = Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)
    try:
        # InChI emits many molecule-specific standardisation warnings (undefined
        # stereo, proton rearrangement). Their outcome is recorded below through
        # identity_status; do not flood the terminal during a 2,080-row run.
        with rdBase.BlockLogs():
            inchi = Chem.MolToInchi(molecule)
            inchikey = Chem.InchiToInchiKey(inchi) if inchi else None
    except Exception:
        inchi, inchikey = None, None
    return {
        "identity_status": "matched_inchikey" if inchikey else "valid_no_inchikey",
        "rdkit_canonical_smiles": canonical,
        "inchi": inchi,
        "inchikey": inchikey,
        "molecular_weight": round(float(Descriptors.MolWt(molecule)), 6),
        "heavy_atom_count": int(molecule.GetNumHeavyAtoms()),
    }


def main() -> None:
    args = parse_args()
    data_path = project_path(args.data)
    available = pd.read_csv(data_path, nrows=0).columns.tolist()
    usecols = [column for column in WANTED_COLUMNS if column in available]
    required = {"mol_id", "canon", "label"}
    if not required.issubset(usecols):
        raise ValueError(f"Input must contain {sorted(required)}")
    dataframe = pd.read_csv(data_path, usecols=usecols)
    if dataframe["mol_id"].duplicated().any():
        raise ValueError("mol_id must be unique for external matching")

    derived = pd.DataFrame([derive_identifiers(value) for value in dataframe["canon"].astype(str)])
    mapping = pd.concat([dataframe.reset_index(drop=True), derived], axis=1)
    mapping["canonical_matches_input"] = mapping["canon"] == mapping["rdkit_canonical_smiles"]
    inchikey_counts = mapping["inchikey"].value_counts(dropna=True)
    mapping["inchikey_match_count"] = mapping["inchikey"].map(inchikey_counts).fillna(0).astype(int)
    mapping["external_match_status"] = "unique_inchikey"
    mapping.loc[mapping["inchikey"].isna(), "external_match_status"] = "no_inchikey"
    mapping.loc[mapping["inchikey_match_count"] > 1, "external_match_status"] = "ambiguous_inchikey"

    output_path = project_path(args.output)
    report_path = project_path(args.report)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    mapping.to_csv(output_path, index=False)

    with_key = mapping[mapping["inchikey"].notna()].copy()
    report = {
        "input": str(data_path.relative_to(PROJECT_ROOT)),
        "output": str(output_path.relative_to(PROJECT_ROOT)),
        "rows": int(len(mapping)),
        "identity_status_counts": {str(key): int(value) for key, value in mapping["identity_status"].value_counts().items()},
        "canonical_matches_input": int(mapping["canonical_matches_input"].sum()),
        "canonical_differs_from_input": int((~mapping["canonical_matches_input"]).sum()),
        "unique_inchikey": int(with_key["inchikey"].nunique()),
        "duplicated_inchikey_rows": int(with_key["inchikey"].duplicated(keep=False).sum()),
        "missing_inchikey": int(mapping["inchikey"].isna().sum()),
        "external_match_status_counts": {
            str(key): int(value) for key, value in mapping["external_match_status"].value_counts().items()
        },
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote mapping: {output_path.relative_to(PROJECT_ROOT)}")
    print(f"Wrote QC report: {report_path.relative_to(PROJECT_ROOT)}")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
