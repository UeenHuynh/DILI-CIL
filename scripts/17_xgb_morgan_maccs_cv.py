"""Run the Morgan-1024 + MACCS-166 XGBoost baseline on frozen CV assignments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def project_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def to_array(fingerprint, n_bits: int) -> np.ndarray:
    array = np.zeros(n_bits, dtype=np.float32)
    DataStructs.ConvertToNumpyArray(fingerprint, array)
    return array


def make_features(smiles: list[str]) -> np.ndarray:
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
    rows: list[np.ndarray] = []
    for row_index, value in enumerate(smiles):
        molecule = Chem.MolFromSmiles(value)
        if molecule is None:
            raise ValueError(f"Invalid SMILES at row {row_index}: {value!r}")
        morgan = to_array(generator.GetFingerprint(molecule), 1024)
        # RDKit returns 167 MACCS bits; bit 0 is unused, leaving Wang's 166 columns.
        maccs = to_array(MACCSkeys.GenMACCSKeys(molecule), 167)[1:]
        rows.append(np.concatenate([morgan, maccs]))
    return np.asarray(rows, dtype=np.float32)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="features/merged_dili_padel_fingerprints_16092_ml_ready.csv")
    parser.add_argument("--splits", default="data/splits/random_cv5_seed42.csv")
    parser.add_argument("--output-dir", default="manuscript/experiments/xgb_morgan_maccs_cv")
    parser.add_argument("--smiles-col", default="canon")
    parser.add_argument("--label-col", default="label")
    parser.add_argument("--id-col", default="mol_id")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-estimators", type=int, default=500)
    parser.add_argument("--max-depth", type=int, default=6)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--subsample", type=float, default=0.8)
    parser.add_argument("--colsample-bytree", type=float, default=0.5)
    parser.add_argument("--n-jobs", type=int, default=4)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    required_data = [args.smiles_col, args.label_col, args.id_col]
    try:
        dataframe = pd.read_csv(project_path(args.data), usecols=required_data).reset_index(names="row_index")
    except ValueError as error:
        raise ValueError(f"Input must contain required columns: {required_data}") from error
    splits = pd.read_csv(project_path(args.splits))
    if set(splits.columns) != {"row_index", "mol_id", "label", "fold"}:
        raise ValueError("Split file must have row_index,mol_id,label,fold columns from script 16")

    data_identity = dataframe[["row_index", args.id_col, args.label_col]].rename(
        columns={args.id_col: "mol_id_data", args.label_col: "label_data"}
    )
    split_identity = splits.rename(columns={"mol_id": "mol_id_split", "label": "label_split"})
    check = data_identity.merge(
        split_identity, on="row_index", how="outer", indicator=True
    )
    if len(check) != len(dataframe) or not (check["_merge"] == "both").all():
        raise ValueError("Split rows do not match input data")
    if not (check["mol_id_data"] == check["mol_id_split"]).all() or not (check["label_data"] == check["label_split"]).all():
        raise ValueError("Input identity or labels differ from the frozen split file")

    features = make_features(dataframe[args.smiles_col].astype(str).tolist())
    labels = dataframe[args.label_col].astype(int).to_numpy()
    folds = splits.sort_values("row_index")["fold"].to_numpy()
    output_dir = project_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    oof = np.full(len(dataframe), np.nan, dtype=float)
    results: list[dict[str, float | int]] = []

    for fold in sorted(np.unique(folds)):
        train_index = np.flatnonzero(folds != fold)
        test_index = np.flatnonzero(folds == fold)
        model = XGBClassifier(
            objective="binary:logistic",
            eval_metric="auc",
            n_estimators=args.n_estimators,
            max_depth=args.max_depth,
            learning_rate=args.learning_rate,
            subsample=args.subsample,
            colsample_bytree=args.colsample_bytree,
            random_state=args.seed,
            n_jobs=args.n_jobs,
        )
        model.fit(features[train_index], labels[train_index])
        oof[test_index] = model.predict_proba(features[test_index])[:, 1]
        auc = roc_auc_score(labels[test_index], oof[test_index])
        results.append({"fold": int(fold), "n_train": len(train_index), "n_test": len(test_index), "test_auc": auc})
        print(f"fold={fold} test_auc={auc:.4f}", flush=True)

    fold_results = pd.DataFrame(results)
    fold_results.to_csv(output_dir / "fold_results.csv", index=False)
    pd.DataFrame({"mol_id": dataframe[args.id_col], "label": labels, "fold": folds, "oof_xgb_morgan_maccs": oof}).to_csv(
        output_dir / "oof_predictions.csv", index=False
    )
    summary = {
        "model": "XGBoost Morgan1024+MACCS166",
        "split_file": str(project_path(args.splits).relative_to(PROJECT_ROOT)),
        "n_compounds": int(len(labels)),
        "n_features": int(features.shape[1]),
        "auc_mean": float(fold_results["test_auc"].mean()),
        "auc_std": float(fold_results["test_auc"].std(ddof=0)),
        "oof_auc": float(roc_auc_score(labels, oof)),
        "parameters": vars(args),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
