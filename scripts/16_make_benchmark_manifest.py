"""Freeze the v1 merged benchmark identity, labels, and CV assignments.

Run this before model selection.  Later benchmark scripts consume the generated
split files so experiments remain directly comparable.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def scaffold(smiles: str) -> str:
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError(f"Invalid SMILES in benchmark: {smiles!r}")
    value = MurckoScaffold.MurckoScaffoldSmiles(mol=molecule)
    # Acyclic molecules have an empty Murcko scaffold. Keep them separate by
    # canonical structure rather than putting all of them into one huge group.
    return value or Chem.MolToSmiles(molecule, canonical=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", default="features/merged_dili_padel_fingerprints_16092_ml_ready.csv",
        help="Merged benchmark CSV, relative to the project root by default.",
    )
    parser.add_argument("--manifest", default="data/manifests/merged_v1_manifest.json")
    parser.add_argument("--split-dir", default="data/splits")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smiles-col", default="canon")
    parser.add_argument("--label-col", default="label")
    parser.add_argument("--id-col", default="mol_id")
    return parser.parse_args()


def project_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def assignments(
    dataframe: pd.DataFrame, splitter, groups=None
) -> pd.DataFrame:
    result = dataframe[["row_index", "mol_id", "label"]].copy()
    result["fold"] = -1
    split_args = (dataframe, dataframe["label"], groups) if groups is not None else (dataframe, dataframe["label"])
    for fold, (_, test_index) in enumerate(splitter.split(*split_args), start=1):
        result.loc[test_index, "fold"] = fold
    if (result["fold"] < 1).any():
        raise RuntimeError("Some rows did not receive a fold assignment")
    return result


def main() -> None:
    args = parse_args()
    data_path = project_path(args.data)
    manifest_path = project_path(args.manifest)
    split_dir = project_path(args.split_dir)
    required = [args.smiles_col, args.label_col, args.id_col]
    try:
        dataframe = pd.read_csv(data_path, usecols=required)
    except ValueError as error:
        raise ValueError(f"Input must contain required columns: {required}") from error

    dataframe = dataframe.rename(columns={args.smiles_col: "canon", args.label_col: "label", args.id_col: "mol_id"})
    dataframe["label"] = dataframe["label"].astype(int)
    if set(dataframe["label"].unique()) != {0, 1}:
        raise ValueError("Benchmark label must contain exactly binary values 0 and 1")
    if dataframe["canon"].isna().any() or dataframe["mol_id"].isna().any():
        raise ValueError("SMILES and mol_id must be non-null")
    if dataframe["mol_id"].duplicated().any():
        raise ValueError("mol_id must be unique before freezing splits")

    dataframe = dataframe.reset_index(names="row_index")
    split_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    random = assignments(
        dataframe,
        StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed),
    )
    random.to_csv(split_dir / f"random_cv{args.folds}_seed{args.seed}.csv", index=False)

    scaffolds = dataframe["canon"].map(scaffold)
    scaffold_split = assignments(
        dataframe,
        StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=args.seed),
        groups=scaffolds,
    )
    scaffold_split.to_csv(split_dir / f"scaffold_cv{args.folds}_seed{args.seed}.csv", index=False)

    manifest = {
        "benchmark": "merged_v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit(),
        "input": {
            "path": str(data_path.relative_to(PROJECT_ROOT)),
            "sha256": file_sha256(data_path),
            "rows": int(len(dataframe)),
            "unique_mol_id": int(dataframe["mol_id"].nunique()),
            "unique_canonical_smiles": int(dataframe["canon"].nunique()),
            "label_counts": {str(key): int(value) for key, value in dataframe["label"].value_counts().sort_index().items()},
        },
        "split_policy": {
            "folds": args.folds,
            "seed": args.seed,
            "random": str((split_dir / f"random_cv{args.folds}_seed{args.seed}.csv").relative_to(PROJECT_ROOT)),
            "scaffold": str((split_dir / f"scaffold_cv{args.folds}_seed{args.seed}.csv").relative_to(PROJECT_ROOT)),
            "scaffold_definition": "RDKit Bemis-Murcko; acyclic compounds grouped by canonical SMILES",
        },
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote manifest: {manifest_path.relative_to(PROJECT_ROOT)}")
    print(f"Wrote splits: {split_dir.relative_to(PROJECT_ROOT)}")
    print(json.dumps(manifest["input"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
