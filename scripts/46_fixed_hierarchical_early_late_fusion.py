"""Late-fuse predeclared early-fusion XGBoost blocks using inner-OOF only.

Script 45 creates several early-fusion XGBoost predictions.  This script treats
those predictions, plus selected independent late-view predictions from script
42, as a small second-level feature table.  Fuser type is chosen by stratified
meta-OOF within fixed train; the selected fuser alone is scored on fixed test.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def project_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--late-dir", default="manuscript/experiments/fixed80_dae_molformer_fusion")
    parser.add_argument("--early-dir", default="manuscript/experiments/fixed80_early_fusion_xgb")
    parser.add_argument("--output-dir", default="manuscript/experiments/fixed80_hierarchical_early_late_fusion")
    parser.add_argument("--meta-folds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20260715)
    return parser.parse_args()


def convex_weights(features: np.ndarray, labels: np.ndarray) -> np.ndarray:
    def loss(weights: np.ndarray) -> float:
        score = np.clip(features @ weights, 1e-6, 1 - 1e-6)
        return float(-(labels * np.log(score) + (1 - labels) * np.log1p(-score)).mean())
    count = features.shape[1]
    result = minimize(loss, np.full(count, 1 / count), method="SLSQP", bounds=[(0.0, 1.0)] * count, constraints={"type": "eq", "fun": lambda x: x.sum() - 1.0})
    if not result.success:
        raise RuntimeError(f"Convex fuser failed: {result.message}")
    return np.asarray(result.x, dtype=float)


def rank_mean(features: np.ndarray) -> np.ndarray:
    return np.column_stack([rankdata(features[:, item], method="average") for item in range(features.shape[1])]).mean(axis=1)


def fit_predict(kind: str, fit_x: np.ndarray, fit_y: np.ndarray, target_x: np.ndarray, seed: int) -> np.ndarray:
    if kind == "mean":
        return target_x.mean(axis=1)
    if kind == "rank_mean":
        return rank_mean(target_x)
    if kind == "convex":
        return target_x @ convex_weights(fit_x, fit_y)
    if kind == "logistic_l2":
        model = LogisticRegression(C=0.1, solver="lbfgs", max_iter=3000, random_state=seed).fit(fit_x, fit_y)
        return model.predict_proba(target_x)[:, 1]
    if kind == "logistic_l1":
        model = LogisticRegression(C=0.1, penalty="l1", solver="saga", max_iter=5000, random_state=seed).fit(fit_x, fit_y)
        return model.predict_proba(target_x)[:, 1]
    raise ValueError(kind)


def aligned_join(left: pd.DataFrame, right: pd.DataFrame) -> pd.DataFrame:
    merged = left.merge(right, on=["mol_id", "label"], how="inner", validate="one_to_one")
    if len(merged) != len(left) or len(merged) != len(right):
        raise ValueError("Early and late prediction rows do not align")
    return merged


def main() -> None:
    args = parse_args()
    if args.meta_folds < 2:
        raise ValueError("--meta-folds must be at least 2")
    late_dir, early_dir = project_path(args.late_dir), project_path(args.early_dir)
    late_oof = pd.read_csv(late_dir / "inner_oof_predictions.csv")
    early_oof = pd.read_csv(early_dir / "inner_oof_predictions.csv")
    late_test = pd.read_csv(late_dir / "test_predictions.csv")
    early_test = pd.read_csv(early_dir / "test_predictions_all.csv")
    late_names = ["padel_xgb", "morgan_xgb", "padel_dae128_svc", "molformer_pca128_svc", "mol2vec_mean_svc"]
    early_names = ["padel_morgan", "padel_morgan_mol2vec", "padel_morgan_molformer", "padel_morgan_mol2vec_molformer"]
    names = [f"late_{item}" for item in late_names] + [f"early_{item}" for item in early_names]
    late_required = [f"oof_{item}" for item in late_names] + [f"test_{item}" for item in late_names]
    early_required = [f"oof_{item}" for item in early_names] + [f"test_{item}" for item in early_names]
    missing = [item for item in late_required if item not in late_oof and item not in late_test] + [item for item in early_required if item not in early_oof and item not in early_test]
    if missing:
        raise ValueError(f"Required prediction columns are missing: {missing}")
    train = aligned_join(late_oof[["mol_id", "label"] + [f"oof_{item}" for item in late_names]], early_oof[["mol_id", "label"] + [f"oof_{item}" for item in early_names]])
    test = aligned_join(late_test[["mol_id", "label"] + [f"test_{item}" for item in late_names]], early_test[["mol_id", "label"] + [f"test_{item}" for item in early_names]])
    train_x = train.drop(columns=["mol_id", "label"]).to_numpy(dtype=float)
    test_x = test.drop(columns=["mol_id", "label"]).to_numpy(dtype=float)
    labels = train["label"].to_numpy(dtype=int)
    methods = ["mean", "rank_mean", "convex", "logistic_l2", "logistic_l1"]
    meta = StratifiedKFold(n_splits=args.meta_folds, shuffle=True, random_state=args.seed)
    meta_predictions = {method: np.full(len(labels), np.nan) for method in methods}
    for fold, (fit, validation) in enumerate(meta.split(train_x, labels), start=1):
        for method in methods:
            meta_predictions[method][validation] = fit_predict(method, train_x[fit], labels[fit], train_x[validation], args.seed + fold)
    meta_auc = {method: float(roc_auc_score(labels, scores)) for method, scores in meta_predictions.items()}
    selected = max(methods, key=lambda method: meta_auc[method])
    selected_test = fit_predict(selected, train_x, labels, test_x, args.seed)
    test_auc = float(roc_auc_score(test["label"], selected_test))
    output_dir = project_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"mol_id": train["mol_id"], "label": labels, **{f"meta_oof_{key}": value for key, value in meta_predictions.items()}}).to_csv(output_dir / "meta_oof_predictions.csv", index=False)
    pd.DataFrame({"mol_id": test["mol_id"], "label": test["label"], f"test_{selected}": selected_test}).to_csv(output_dir / "test_selected_predictions.csv", index=False)
    summary = {
        "model": "Hierarchical early-XGB then late fusion", "input_views": names,
        "n_train": int(len(train)), "n_test": int(len(test)), "meta_oof_auc": meta_auc,
        "selected_fuser": selected, "selected_fixed_test_auc": test_auc, "parameters": vars(args),
        "protocol": "Early XGB blocks and late views produce fixed-train inner-OOF predictions. Late fuser is chosen by a second stratified meta-OOF layer; only the selected fuser is scored on fixed test.",
        "warning": "The fixed test was previously used in exploratory work and is not an independent final benchmark.",
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
