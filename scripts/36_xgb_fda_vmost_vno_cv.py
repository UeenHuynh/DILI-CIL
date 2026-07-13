"""Evaluate a fixed low-capacity PaDEL-XGBoost baseline on FDA vMost-vs-vNo.

This reports a new, narrow endpoint created by script 35. Its AUC must be
reported separately from broad merged-DILI AUC because only FDA-matched vMost
and vNo compounds are present (and each test fold has few negative examples).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier


PROJECT_ROOT = Path(__file__).resolve().parents[1]
META = {
    "canon", "label", "sources", "fda_verified", "label_before_fda_fix", "fda_corrected", "smiles_corrected",
    "mol_id", "row_index", "merged_label_before_fda_endpoint", "fda_dili_concern",
}


def project_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="features/fda_vmost_vs_vno_padel_16092.csv")
    parser.add_argument("--splits", default="data/splits/fda_vmost_vno_random_cv5_seed42.csv")
    parser.add_argument("--output-dir", default="manuscript/experiments/xgb_fda_vmost_vno_cv")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--n-jobs", type=int, default=4)
    return parser.parse_args()


def validate_splits(dataframe: pd.DataFrame, splits: pd.DataFrame) -> np.ndarray:
    expected = {"row_index", "mol_id", "label", "fold"}
    if set(splits.columns) != expected:
        raise ValueError("Split file must contain row_index,mol_id,label,fold from script 35")
    identity = dataframe[["row_index", "mol_id", "label"]].merge(
        splits.rename(columns={"mol_id": "mol_id_split", "label": "label_split"}),
        on="row_index", how="outer", indicator=True,
    )
    if len(identity) != len(dataframe) or not (identity["_merge"] == "both").all():
        raise ValueError("Split rows do not match the subset")
    if not (identity["mol_id"] == identity["mol_id_split"]).all() or not (identity["label"] == identity["label_split"]).all():
        raise ValueError("Subset identity or labels differ from frozen splits")
    return splits.sort_values("row_index")["fold"].to_numpy()


def make_model(args: argparse.Namespace, seed: int) -> XGBClassifier:
    return XGBClassifier(
        objective="binary:logistic", eval_metric="auc", tree_method="hist", device=args.device,
        n_estimators=300, max_depth=3, learning_rate=0.05, min_child_weight=2,
        subsample=0.8, colsample_bytree=0.5, reg_lambda=5.0, random_state=seed, n_jobs=args.n_jobs,
    )


def main() -> None:
    args = parse_args()
    raw = pd.read_csv(project_path(args.data))
    dataframe = pd.concat([pd.Series(np.arange(len(raw)), name="row_index"), raw], axis=1)
    required = {"mol_id", "label", "fda_dili_concern", "merged_label_before_fda_endpoint"}
    if not required.issubset(dataframe.columns):
        raise ValueError("Input must be the high-confidence endpoint made by script 35")
    if set(dataframe["fda_dili_concern"].unique()) != {"vMost-DILI-concern", "vNo-DILI-concern"}:
        raise ValueError("Found a non-vMost/vNo FDA label in high-confidence input")
    folds = validate_splits(dataframe, pd.read_csv(project_path(args.splits)))
    feature_columns = [column for column in dataframe.columns if column not in META and pd.api.types.is_numeric_dtype(dataframe[column])]
    features, labels = dataframe[feature_columns].to_numpy(dtype=np.float32), dataframe["label"].astype(int).to_numpy()
    output_dir = project_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"FDA vMost-vNo XGBoost | n={len(labels)} features={len(feature_columns)} device={args.device}", flush=True)
    oof, rows = np.full(len(labels), np.nan, dtype=float), []
    for fold in sorted(np.unique(folds)):
        train_index, test_index = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
        fitted = make_model(args, args.seed + int(fold))
        fitted.fit(features[train_index], labels[train_index])
        oof[test_index] = fitted.predict_proba(features[test_index])[:, 1]
        auc = float(roc_auc_score(labels[test_index], oof[test_index]))
        rows.append({"fold": int(fold), "n_train": len(train_index), "n_test": len(test_index), "n_test_positive": int(labels[test_index].sum()), "n_test_negative": int((labels[test_index] == 0).sum()), "test_auc": auc})
        print(f"fold={fold} test_auc={auc:.4f}", flush=True)
    results = pd.DataFrame(rows)
    results.to_csv(output_dir / "fold_results.csv", index=False)
    pd.DataFrame({"mol_id": dataframe["mol_id"], "label": labels, "fold": folds, "oof_xgb_fda_vmost_vno": oof}).to_csv(output_dir / "oof_predictions.csv", index=False)
    summary = {
        "model": "Fixed low-capacity XGBoost PaDEL", "endpoint": "FDA DILIRank vMost-DILI-concern vs vNo-DILI-concern only",
        "n_compounds": int(len(labels)), "n_features": len(feature_columns),
        "label_counts": {str(key): int(value) for key, value in pd.Series(labels).value_counts().sort_index().items()},
        "auc_mean": float(results.test_auc.mean()), "auc_std": float(results.test_auc.std(ddof=0)), "oof_auc": float(roc_auc_score(labels, oof)),
        "parameters": vars(args),
        "warning": "Small benchmark (50 negatives); report fold-level spread and do not compare this AUC directly with broad merged DILI.",
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
