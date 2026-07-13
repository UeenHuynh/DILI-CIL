"""Pre-specified ablation: PaDEL, CYP, BSEP, and their XGBoost fusions.

All six configurations use the same frozen outer folds. Quantitative external
values are median-imputed inside each outer training fold, with source-specific
missingness indicators preserved as numeric features.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BASE_META = {"canon", "label", "sources", "fda_verified", "label_before_fda_fix", "fda_corrected", "smiles_corrected", "mol_id", "row_index"}
EXTERNAL_NON_FEATURE = {"mol_id", "inchikey", "external_match_status", "chembl_cyp_match_status", "chembl_bsep_match_status"}


def project_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="features/merged_dili_padel_fingerprints_16092_ml_ready.csv")
    parser.add_argument("--cyp", default="features/external_chembl_cyp_features.csv")
    parser.add_argument("--bsep", default="features/external_chembl_bsep_features.csv")
    parser.add_argument("--splits", default="data/splits/random_cv5_seed42.csv")
    parser.add_argument("--output-dir", default="manuscript/experiments/xgb_padel_cyp_bsep_fusion_cv")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-estimators", type=int, default=500)
    parser.add_argument("--max-depth", type=int, default=6)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--subsample", type=float, default=0.8)
    parser.add_argument("--colsample-bytree", type=float, default=0.5)
    parser.add_argument("--n-jobs", type=int, default=4)
    return parser.parse_args()


def new_model(args: argparse.Namespace) -> XGBClassifier:
    return XGBClassifier(
        objective="binary:logistic", eval_metric="auc", n_estimators=args.n_estimators,
        max_depth=args.max_depth, learning_rate=args.learning_rate, subsample=args.subsample,
        colsample_bytree=args.colsample_bytree, random_state=args.seed, n_jobs=args.n_jobs,
    )


def align_external(base: pd.DataFrame, external: pd.DataFrame, name: str) -> pd.DataFrame:
    if "mol_id" not in external or external["mol_id"].duplicated().any():
        raise ValueError(f"{name} table must contain unique mol_id")
    indexed = external.set_index("mol_id")
    if (~base["mol_id"].isin(indexed.index)).any():
        raise ValueError(f"{name} table does not cover every benchmark row")
    return indexed.loc[base["mol_id"]].reset_index(drop=True)


def validate_folds(base: pd.DataFrame, splits: pd.DataFrame) -> np.ndarray:
    expected = {"row_index", "mol_id", "label", "fold"}
    if set(splits.columns) != expected:
        raise ValueError("Use frozen split file from script 16")
    identity = base[["row_index", "mol_id", "label"]].merge(
        splits.rename(columns={"mol_id": "split_mol_id", "label": "split_label"}), on="row_index", how="outer", indicator=True
    )
    if len(identity) != len(base) or not (identity["_merge"] == "both").all():
        raise ValueError("Split rows do not match benchmark")
    if not (identity["mol_id"] == identity["split_mol_id"]).all() or not (identity["label"] == identity["split_label"]).all():
        raise ValueError("Frozen split identity/labels do not match input")
    return splits.sort_values("row_index")["fold"].to_numpy()


def evaluate(name: str, matrices: list[np.ndarray], labels: np.ndarray, folds: np.ndarray, args: argparse.Namespace) -> tuple[np.ndarray, list[dict]]:
    oof = np.full(len(labels), np.nan)
    rows = []
    for fold in sorted(np.unique(folds)):
        train = np.flatnonzero(folds != fold)
        test = np.flatnonzero(folds == fold)
        train_parts, test_parts = [], []
        for position, matrix in enumerate(matrices):
            if position == 0 and name != "cyp_only" and name != "bsep_only":
                train_parts.append(matrix[train])
                test_parts.append(matrix[test])
            else:
                imputer = SimpleImputer(strategy="median", keep_empty_features=True)
                train_parts.append(imputer.fit_transform(matrix[train]))
                test_parts.append(imputer.transform(matrix[test]))
        x_train = train_parts[0] if len(train_parts) == 1 else np.hstack(train_parts)
        x_test = test_parts[0] if len(test_parts) == 1 else np.hstack(test_parts)
        fitted = new_model(args)
        fitted.fit(x_train, labels[train])
        oof[test] = fitted.predict_proba(x_test)[:, 1]
        auc = roc_auc_score(labels[test], oof[test])
        rows.append({"model": name, "fold": int(fold), "n_train": len(train), "n_test": len(test), "test_auc": auc})
        print(f"model={name} fold={fold} test_auc={auc:.4f}", flush=True)
    return oof, rows


def main() -> None:
    args = parse_args()
    raw_base = pd.read_csv(project_path(args.data)).copy()
    base = pd.concat([pd.Series(np.arange(len(raw_base), dtype=int), name="row_index"), raw_base], axis=1)
    cyp = align_external(base, pd.read_csv(project_path(args.cyp)), "CYP")
    bsep = align_external(base, pd.read_csv(project_path(args.bsep)), "BSEP")
    splits = pd.read_csv(project_path(args.splits))
    if not {"mol_id", "label"}.issubset(base.columns) or base["mol_id"].duplicated().any():
        raise ValueError("Base dataset must contain unique mol_id and label")
    folds = validate_folds(base, splits)
    labels = base["label"].astype(int).to_numpy()
    padel_cols = [column for column in base if column not in BASE_META and pd.api.types.is_numeric_dtype(base[column])]
    cyp_cols = [column for column in cyp if column not in EXTERNAL_NON_FEATURE and pd.api.types.is_numeric_dtype(cyp[column])]
    bsep_cols = [column for column in bsep if column not in EXTERNAL_NON_FEATURE and pd.api.types.is_numeric_dtype(bsep[column])]
    if not padel_cols or not cyp_cols or not bsep_cols:
        raise ValueError("Missing numeric PaDEL, CYP, or BSEP features")
    padel = base[padel_cols].to_numpy(dtype=np.float32)
    cyp_x = cyp[cyp_cols].to_numpy(dtype=np.float32)
    bsep_x = bsep[bsep_cols].to_numpy(dtype=np.float32)
    # In evaluate(), first matrix is treated as PaDEL unless this is a pure
    # external model. Keep ordering explicit to make the protocol auditable.
    experiments = {
        "padel_only": [padel],
        "cyp_only": [cyp_x],
        "bsep_only": [bsep_x],
        "padel_plus_cyp": [padel, cyp_x],
        "padel_plus_bsep": [padel, bsep_x],
        "padel_plus_cyp_bsep": [padel, cyp_x, bsep_x],
    }
    output = project_path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    all_rows, predictions = [], {}
    for name, matrices in experiments.items():
        oof, rows = evaluate(name, matrices, labels, folds, args)
        predictions[name] = oof
        all_rows.extend(rows)
    fold_results = pd.DataFrame(all_rows)
    fold_results.to_csv(output / "fold_results.csv", index=False)
    pd.DataFrame({"mol_id": base["mol_id"], "label": labels, "fold": folds, **{f"oof_{name}": value for name, value in predictions.items()}}).to_csv(output / "oof_predictions.csv", index=False)
    summary_rows = []
    for name in experiments:
        current = fold_results[fold_results.model == name]
        summary_rows.append({
            "model": name,
            "n_padel_features": len(padel_cols) if "padel" in name else 0,
            "n_cyp_features": len(cyp_cols) if "cyp" in name else 0,
            "n_bsep_features": len(bsep_cols) if "bsep" in name else 0,
            "auc_mean": current.test_auc.mean(), "auc_std": current.test_auc.std(ddof=0),
            "oof_auc": roc_auc_score(labels, predictions[name]),
        })
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(output / "summary.csv", index=False)
    manifest = {
        "padel_feature_count": len(padel_cols), "cyp_feature_count": len(cyp_cols), "bsep_feature_count": len(bsep_cols),
        "cyp_columns": cyp_cols, "bsep_columns": bsep_cols,
        "imputation": "External quantitative values: train-fold median imputation. Missingness indicators from collectors remain features.",
        "parameters": vars(args),
    }
    (output / "feature_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
