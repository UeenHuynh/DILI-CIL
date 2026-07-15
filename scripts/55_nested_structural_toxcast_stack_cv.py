"""Leakage-safe Morgan + PaDEL + ToxCast late fusion under frozen outer CV.

Each outer fold makes inner-OOF predictions for PaDEL-XGB, Morgan-XGB, and
Morgan/PaDEL models augmented with mitochondrial or APR-HepG2 ToxCast data.
A logistic stacker is fit solely on those inner-OOF predictions and predicts the
outer test fold once.  All ToxCast imputation is fit within the relevant train
partition and assay missingness indicators remain available as features.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier


PROJECT_ROOT = Path(__file__).resolve().parents[1]
META = {"canon", "label", "sources", "fda_verified", "label_before_fda_fix", "fda_corrected", "smiles_corrected", "mol_id", "row_index"}
EXTERNAL_META = {"mol_id", "dtxsid", "toxcast_identity_status", "toxcast_mito_identity_matched"}


def project_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="features/merged_dili_without_fda_vless_ambiguous_padel_16092.csv")
    parser.add_argument("--mito", default="features/external_toxcast_mito_features.csv")
    parser.add_argument("--apr", default="features/external_toxcast_apr_hepg2_stress_features.csv")
    parser.add_argument("--splits", default="data/splits/merged_without_fda_vless_ambiguous_cv5_seed42.csv")
    parser.add_argument("--output-dir", default="manuscript/experiments/nested_structural_toxcast_stack_cv")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--inner-folds", type=int, default=3)
    parser.add_argument("--n-estimators", type=int, default=500)
    parser.add_argument("--max-depth", type=int, default=6)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--subsample", type=float, default=0.8)
    parser.add_argument("--colsample-bytree", type=float, default=0.5)
    parser.add_argument("--n-jobs", type=int, default=8)
    return parser.parse_args()


def validate(dataframe: pd.DataFrame, split: pd.DataFrame) -> np.ndarray:
    expected = {"row_index", "mol_id", "label", "fold"}
    if set(split.columns) != expected: raise ValueError("Split must contain row_index,mol_id,label,fold")
    check = dataframe[["row_index", "mol_id", "label"]].merge(split, on="row_index", how="outer", suffixes=("_data", "_split"), indicator=True)
    if len(check) != len(dataframe) or not (check["_merge"] == "both").all() or not (check.mol_id_data == check.mol_id_split).all() or not (check.label_data == check.label_split).all(): raise ValueError("Split identity/labels do not match benchmark")
    return split.sort_values("row_index").fold.to_numpy(dtype=int)


def align(base: pd.DataFrame, table: pd.DataFrame, name: str) -> np.ndarray:
    if "mol_id" not in table or table.mol_id.duplicated().any(): raise ValueError(f"{name} requires unique mol_id")
    indexed = table.set_index("mol_id")
    if (~base.mol_id.isin(indexed.index)).any(): raise ValueError(f"{name} does not cover all benchmark rows")
    ordered = indexed.loc[base.mol_id].reset_index(drop=True)
    columns = [column for column in ordered if column not in EXTERNAL_META and pd.api.types.is_numeric_dtype(ordered[column])]
    if not columns: raise ValueError(f"{name} has no numeric features")
    return ordered[columns].to_numpy(dtype=np.float32)


def morgan(smiles: list[str]) -> np.ndarray:
    RDLogger.DisableLog("rdApp.warning")
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
    values = np.zeros((len(smiles), 1190), dtype=np.float32)
    for row, text in enumerate(smiles):
        molecule = Chem.MolFromSmiles(text)
        if molecule is None: raise ValueError(f"Invalid SMILES at row {row}")
        fp, keys = np.zeros(1024, dtype=np.int8), np.zeros(166, dtype=np.int8)
        DataStructs.ConvertToNumpyArray(generator.GetFingerprint(molecule), fp); DataStructs.ConvertToNumpyArray(MACCSkeys.GenMACCSKeys(molecule), keys)
        values[row] = np.concatenate((fp, keys[1:]))
    return values


def model(seed: int, args: argparse.Namespace) -> XGBClassifier:
    return XGBClassifier(objective="binary:logistic", eval_metric="logloss", n_estimators=args.n_estimators, max_depth=args.max_depth, learning_rate=args.learning_rate, subsample=args.subsample, colsample_bytree=args.colsample_bytree, random_state=seed, n_jobs=args.n_jobs, tree_method="hist", verbosity=0)


def fit_predict(parts: list[np.ndarray], labels: np.ndarray, fit: np.ndarray, target: np.ndarray, args: argparse.Namespace, seed: int) -> np.ndarray:
    train_parts, target_parts = [], []
    for position, values in enumerate(parts):
        if position == 0:
            train_parts.append(values[fit]); target_parts.append(values[target])
        else:
            transformer = SimpleImputer(strategy="median", keep_empty_features=True)
            train_parts.append(transformer.fit_transform(values[fit])); target_parts.append(transformer.transform(values[target]))
    return model(seed, args).fit(np.hstack(train_parts), labels[fit]).predict_proba(np.hstack(target_parts))[:, 1]


def main() -> None:
    args = parse_args()
    if args.inner_folds < 2: raise ValueError("--inner-folds must be >=2")
    dataframe = pd.read_csv(project_path(args.data)).reset_index(names="row_index")
    labels, folds = dataframe.label.to_numpy(dtype=int), validate(dataframe, pd.read_csv(project_path(args.splits)))
    padel_columns = [column for column in dataframe if column not in META and pd.api.types.is_numeric_dtype(dataframe[column])]
    padel = dataframe[padel_columns].to_numpy(dtype=np.float32)
    print("Building Morgan1024+MACCS166...", flush=True)
    morgan_x = morgan(dataframe.canon.astype(str).tolist())
    mito, apr = align(dataframe, pd.read_csv(project_path(args.mito)), "mitochondrial ToxCast"), align(dataframe, pd.read_csv(project_path(args.apr)), "APR-HepG2 ToxCast")
    base_parts = {"padel_xgb": [padel], "morgan_xgb": [morgan_x], "padel_mito_xgb": [padel, mito], "morgan_mito_xgb": [morgan_x, mito], "padel_apr_xgb": [padel, apr], "morgan_apr_xgb": [morgan_x, apr]}
    names = list(base_parts)
    print(f"Nested structural+ToxCast stack | n={len(labels)} PaDEL={padel.shape[1]} Morgan={morgan_x.shape[1]} mito={mito.shape[1]} apr={apr.shape[1]}", flush=True)
    outputs = {"structural_mean": np.full(len(labels), np.nan), "all_mean": np.full(len(labels), np.nan), "logistic_stack": np.full(len(labels), np.nan)}
    base_oof = {name: np.full(len(labels), np.nan) for name in names}
    rows = []
    for outer_fold in sorted(np.unique(folds)):
        outer_train, outer_test = np.flatnonzero(folds != outer_fold), np.flatnonzero(folds == outer_fold)
        inner = StratifiedKFold(n_splits=args.inner_folds, shuffle=True, random_state=args.seed + int(outer_fold))
        inner_oof = {name: np.full(len(outer_train), np.nan) for name in names}
        for inner_fold, (fit_relative, validation_relative) in enumerate(inner.split(outer_train, labels[outer_train]), start=1):
            fit, validation = outer_train[fit_relative], outer_train[validation_relative]
            for position, name in enumerate(names): inner_oof[name][validation_relative] = fit_predict(base_parts[name], labels, fit, validation, args, args.seed + int(outer_fold) * 10000 + inner_fold * 100 + position)
        matrix = np.column_stack([inner_oof[name] for name in names])
        if np.isnan(matrix).any(): raise RuntimeError("Incomplete inner OOF matrix")
        stacker = LogisticRegression(C=0.1, solver="lbfgs", max_iter=3000, random_state=args.seed + int(outer_fold)).fit(matrix, labels[outer_train])
        test_matrix = np.column_stack([fit_predict(base_parts[name], labels, outer_train, outer_test, args, args.seed + int(outer_fold) * 100000 + position) for position, name in enumerate(names)])
        for position, name in enumerate(names): base_oof[name][outer_test] = test_matrix[:, position]
        outputs["structural_mean"][outer_test] = test_matrix[:, :2].mean(axis=1)
        outputs["all_mean"][outer_test] = test_matrix.mean(axis=1)
        outputs["logistic_stack"][outer_test] = stacker.predict_proba(test_matrix)[:, 1]
        rows.append({"fold": int(outer_fold), **{f"test_auc_{name}": float(roc_auc_score(labels[outer_test], test_matrix[:, position])) for position, name in enumerate(names)}, **{f"test_auc_{name}": float(roc_auc_score(labels[outer_test], values[outer_test])) for name, values in outputs.items()}})
        print(f"fold={outer_fold} structural={roc_auc_score(labels[outer_test], outputs['structural_mean'][outer_test]):.4f} stack={roc_auc_score(labels[outer_test], outputs['logistic_stack'][outer_test]):.4f}", flush=True)
    output = project_path(args.output_dir); output.mkdir(parents=True, exist_ok=True)
    fold_results = pd.DataFrame(rows); fold_results.to_csv(output / "fold_results.csv", index=False)
    pd.DataFrame({"mol_id": dataframe.mol_id, "label": labels, "fold": folds, **{f"oof_{key}": value for key, value in {**base_oof, **outputs}.items()}}).to_csv(output / "oof_predictions.csv", index=False)
    summary = {"model": "Nested inner-OOF Morgan + PaDEL + ToxCast late fusion", "data": str(project_path(args.data).relative_to(PROJECT_ROOT)), "mito": str(project_path(args.mito).relative_to(PROJECT_ROOT)), "apr": str(project_path(args.apr).relative_to(PROJECT_ROOT)), "split_file": str(project_path(args.splits).relative_to(PROJECT_ROOT)), "feature_counts": {"padel": len(padel_columns), "morgan": int(morgan_x.shape[1]), "mito": int(mito.shape[1]), "apr": int(apr.shape[1])}, "oof_auc": {name: float(roc_auc_score(labels, values)) for name, values in {**base_oof, **outputs}.items()}, "fold_auc_mean": {column: float(fold_results[column].mean()) for column in fold_results.columns if column.startswith("test_auc_")}, "parameters": vars(args), "protocol": "Each outer-fold stacker is fit only on base inner-OOF predictions from outer training. ToxCast numeric values are imputed only from each base learner training partition."}
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__": main()
