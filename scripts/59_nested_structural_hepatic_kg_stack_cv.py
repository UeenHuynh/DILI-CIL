"""Evaluate label-free hepatic pathway-graph features with nested late fusion.

This is deliberately a *graph-feature* evaluation, not a claim that a sparse
compound--target graph can yet support a heterogeneous GNN.  The graph is
created by script 57 from ChEMBL/ToxCast evidence and a fixed pathway schema.
Within each frozen outer fold, all four XGBoost learners create inner-OOF
predictions; the logistic stacker only sees those inner-OOF predictions.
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


ROOT = Path(__file__).resolve().parents[1]
META = {"canon", "label", "sources", "fda_verified", "label_before_fda_fix", "fda_corrected", "smiles_corrected", "mol_id", "row_index"}


def path(value: str) -> Path:
    value_path = Path(value)
    return value_path if value_path.is_absolute() else ROOT / value_path


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="features/merged_dili_without_fda_vless_ambiguous_padel_16092.csv")
    parser.add_argument("--kg", default="features/external_hepatic_knowledge_graph_features.csv")
    parser.add_argument("--splits", default="data/splits/merged_without_fda_vless_ambiguous_cv5_seed42.csv")
    parser.add_argument("--output-dir", default="manuscript/experiments/nested_structural_hepatic_kg_stack_cv")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--inner-folds", type=int, default=3)
    parser.add_argument("--n-estimators", type=int, default=500)
    parser.add_argument("--max-depth", type=int, default=6)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--subsample", type=float, default=0.8)
    parser.add_argument("--colsample-bytree", type=float, default=0.5)
    parser.add_argument("--n-jobs", type=int, default=8)
    return parser.parse_args()


def validate(data: pd.DataFrame, split: pd.DataFrame) -> np.ndarray:
    expected = {"row_index", "mol_id", "label", "fold"}
    if set(split.columns) != expected:
        raise ValueError("Split must contain exactly row_index,mol_id,label,fold")
    joined = data[["row_index", "mol_id", "label"]].merge(split, on="row_index", how="outer", suffixes=("_data", "_split"), indicator=True)
    if len(joined) != len(data) or not (joined["_merge"] == "both").all() or not (joined.mol_id_data == joined.mol_id_split).all() or not (joined.label_data == joined.label_split).all():
        raise ValueError("Split identity or label does not match the benchmark data")
    return split.sort_values("row_index").fold.to_numpy(dtype=int)


def morgan(smiles: list[str]) -> np.ndarray:
    RDLogger.DisableLog("rdApp.warning")
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
    matrix = np.zeros((len(smiles), 1190), dtype=np.float32)
    for index, text in enumerate(smiles):
        molecule = Chem.MolFromSmiles(text)
        if molecule is None:
            raise ValueError(f"Invalid SMILES at row {index}")
        circular, keys = np.zeros(1024, dtype=np.int8), np.zeros(166, dtype=np.int8)
        DataStructs.ConvertToNumpyArray(generator.GetFingerprint(molecule), circular)
        DataStructs.ConvertToNumpyArray(MACCSkeys.GenMACCSKeys(molecule), keys)
        matrix[index] = np.concatenate((circular, keys[1:]))
    return matrix


def xgb(seed: int, args: argparse.Namespace) -> XGBClassifier:
    return XGBClassifier(objective="binary:logistic", eval_metric="logloss", n_estimators=args.n_estimators, max_depth=args.max_depth, learning_rate=args.learning_rate, subsample=args.subsample, colsample_bytree=args.colsample_bytree, random_state=seed, n_jobs=args.n_jobs, tree_method="hist", verbosity=0)


def predict(parts: list[np.ndarray], labels: np.ndarray, fit: np.ndarray, target: np.ndarray, args: argparse.Namespace, seed: int) -> np.ndarray:
    train_parts, target_parts = [], []
    for position, values in enumerate(parts):
        if position == 0:
            train_parts.append(values[fit]); target_parts.append(values[target])
        else:
            imputer = SimpleImputer(strategy="median", keep_empty_features=True)
            train_parts.append(imputer.fit_transform(values[fit])); target_parts.append(imputer.transform(values[target]))
    return xgb(seed, args).fit(np.hstack(train_parts), labels[fit]).predict_proba(np.hstack(target_parts))[:, 1]


def main() -> None:
    args = arguments()
    if args.inner_folds < 2:
        raise ValueError("--inner-folds must be at least 2")
    data = pd.read_csv(path(args.data)).reset_index(names="row_index")
    labels, folds = data.label.to_numpy(dtype=int), validate(data, pd.read_csv(path(args.splits)))
    kg = pd.read_csv(path(args.kg))
    if "mol_id" not in kg or kg.mol_id.duplicated().any() or (~data.mol_id.isin(kg.mol_id)).any():
        raise ValueError("KG table must contain every benchmark mol_id exactly once")
    kg = kg.set_index("mol_id").loc[data.mol_id].reset_index(drop=True)
    kg_columns = [column for column in kg if column != "mol_id" and pd.api.types.is_numeric_dtype(kg[column])]
    if not kg_columns:
        raise ValueError("KG table has no numeric features")
    padel_columns = [column for column in data if column not in META and pd.api.types.is_numeric_dtype(data[column])]
    padel = data[padel_columns].to_numpy(dtype=np.float32)
    print("Building Morgan1024+MACCS166...", flush=True)
    morgan_x = morgan(data.canon.astype(str).tolist())
    kg_x = kg[kg_columns].to_numpy(dtype=np.float32)
    learners = {"padel_xgb": [padel], "morgan_xgb": [morgan_x], "padel_kg_xgb": [padel, kg_x], "morgan_kg_xgb": [morgan_x, kg_x]}
    names = list(learners)
    predicted = {name: np.full(len(data), np.nan) for name in names}
    predicted["structural_mean"] = np.full(len(data), np.nan)
    predicted["kg_mean"] = np.full(len(data), np.nan)
    predicted["logistic_stack"] = np.full(len(data), np.nan)
    results = []
    print(f"Nested structural+hepatic-KG stack | n={len(data)} PaDEL={len(padel_columns)} Morgan={morgan_x.shape[1]} KG={len(kg_columns)}", flush=True)
    for outer_fold in sorted(np.unique(folds)):
        train, test = np.flatnonzero(folds != outer_fold), np.flatnonzero(folds == outer_fold)
        inner = StratifiedKFold(n_splits=args.inner_folds, shuffle=True, random_state=args.seed + int(outer_fold))
        inner_oof = {name: np.full(len(train), np.nan) for name in names}
        for inner_fold, (fit_relative, validation_relative) in enumerate(inner.split(train, labels[train]), start=1):
            fit, validation = train[fit_relative], train[validation_relative]
            for number, name in enumerate(names):
                inner_oof[name][validation_relative] = predict(learners[name], labels, fit, validation, args, args.seed + int(outer_fold) * 10000 + inner_fold * 100 + number)
        train_matrix = np.column_stack([inner_oof[name] for name in names])
        if np.isnan(train_matrix).any():
            raise RuntimeError("Inner OOF stack matrix is incomplete")
        stacker = LogisticRegression(C=0.1, solver="lbfgs", max_iter=3000, random_state=args.seed + int(outer_fold)).fit(train_matrix, labels[train])
        test_matrix = np.column_stack([predict(learners[name], labels, train, test, args, args.seed + int(outer_fold) * 100000 + number) for number, name in enumerate(names)])
        for number, name in enumerate(names):
            predicted[name][test] = test_matrix[:, number]
        predicted["structural_mean"][test] = test_matrix[:, :2].mean(axis=1)
        predicted["kg_mean"][test] = test_matrix[:, 2:].mean(axis=1)
        predicted["logistic_stack"][test] = stacker.predict_proba(test_matrix)[:, 1]
        report = {"fold": int(outer_fold)}
        for name, values in predicted.items():
            report[f"test_auc_{name}"] = float(roc_auc_score(labels[test], values[test]))
        results.append(report)
        print(f"fold={outer_fold} structural={report['test_auc_structural_mean']:.4f} kg-stack={report['test_auc_logistic_stack']:.4f}", flush=True)
    output = path(args.output_dir); output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(output / "fold_results.csv", index=False)
    pd.DataFrame({"mol_id": data.mol_id, "label": labels, "fold": folds, **{f"oof_{name}": values for name, values in predicted.items()}}).to_csv(output / "oof_predictions.csv", index=False)
    summary = {"model": "Nested inner-OOF Morgan + PaDEL + hepatic pathway graph late fusion", "split_file": str(path(args.splits).relative_to(ROOT)), "kg_file": str(path(args.kg).relative_to(ROOT)), "feature_counts": {"padel": len(padel_columns), "morgan": int(morgan_x.shape[1]), "hepatic_pathway_graph": len(kg_columns)}, "oof_auc": {name: float(roc_auc_score(labels, values)) for name, values in predicted.items()}, "fold_auc_mean": {column: float(pd.DataFrame(results)[column].mean()) for column in pd.DataFrame(results).columns if column.startswith("test_auc_")}, "parameters": vars(args), "protocol": "The pathway graph contains no DILI labels. The logistic stacker is fit only on inner-OOF base predictions of each outer-training partition; KG imputation is fit only on each learner training partition."}
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
