"""Secondary fixed 80/20 split evaluation for filtered merged DILI.

The stratified split is fixed at seed 42 before fitting. Six XGBoost candidates
are selected only by an inner three-fold CV of the 80% training partition; the
20% test partition is scored once. This is not a replacement for outer CV.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from xgboost import XGBClassifier


PROJECT_ROOT = Path(__file__).resolve().parents[1]
META = {"canon", "label", "sources", "fda_verified", "label_before_fda_fix", "fda_corrected", "smiles_corrected", "mol_id", "row_index"}
CANDIDATES = [
    {"name": "shallow", "n_estimators": 700, "max_depth": 3, "learning_rate": 0.03, "min_child_weight": 1, "subsample": 0.80, "colsample_bytree": 0.70, "reg_lambda": 1.0, "gamma": 0.0},
    {"name": "medium_baseline", "n_estimators": 500, "max_depth": 6, "learning_rate": 0.05, "min_child_weight": 1, "subsample": 0.80, "colsample_bytree": 0.50, "reg_lambda": 1.0, "gamma": 0.0},
    {"name": "medium_regularized", "n_estimators": 700, "max_depth": 5, "learning_rate": 0.03, "min_child_weight": 3, "subsample": 0.80, "colsample_bytree": 0.60, "reg_lambda": 5.0, "gamma": 0.0},
    {"name": "deep_regularized", "n_estimators": 600, "max_depth": 7, "learning_rate": 0.03, "min_child_weight": 5, "subsample": 0.75, "colsample_bytree": 0.50, "reg_lambda": 5.0, "gamma": 0.0},
    {"name": "sparse_columns", "n_estimators": 900, "max_depth": 4, "learning_rate": 0.02, "min_child_weight": 1, "subsample": 0.90, "colsample_bytree": 0.30, "reg_lambda": 1.0, "gamma": 0.0},
    {"name": "gamma_regularized", "n_estimators": 700, "max_depth": 5, "learning_rate": 0.03, "min_child_weight": 3, "subsample": 0.80, "colsample_bytree": 0.50, "reg_lambda": 10.0, "gamma": 0.1},
]


def project_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="features/merged_dili_without_fda_vless_ambiguous_padel_16092.csv")
    parser.add_argument("--output-dir", default="manuscript/experiments/single_split_xgb_padel_without_fda_vless_ambiguous")
    parser.add_argument("--split-output", default="data/splits/merged_without_fda_vless_ambiguous_single80_20_seed42.csv")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-fraction", type=float, default=0.20)
    parser.add_argument("--inner-folds", type=int, default=3)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--n-jobs", type=int, default=4)
    return parser.parse_args()


def make_model(candidate: dict, args: argparse.Namespace, seed: int) -> XGBClassifier:
    params = {key: value for key, value in candidate.items() if key != "name"}
    return XGBClassifier(objective="binary:logistic", eval_metric="auc", tree_method="hist", device=args.device, random_state=seed, n_jobs=args.n_jobs, **params)


def main() -> None:
    args = parse_args()
    if not 0 < args.test_fraction < 1 or args.inner_folds < 2:
        raise ValueError("Require 0 < --test-fraction < 1 and --inner-folds >= 2")
    raw = pd.read_csv(project_path(args.data))
    dataframe = pd.concat([pd.Series(np.arange(len(raw)), name="row_index"), raw], axis=1)
    features_columns = [column for column in dataframe.columns if column not in META and pd.api.types.is_numeric_dtype(dataframe[column])]
    if not features_columns:
        raise ValueError("No numeric PaDEL feature columns found")
    features, labels = dataframe[features_columns].to_numpy(dtype=np.float32), dataframe["label"].astype(int).to_numpy()
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=args.test_fraction, random_state=args.seed)
    train_index, test_index = next(splitter.split(features, labels))
    output_dir, split_path = project_path(args.output_dir), project_path(args.split_output)
    output_dir.mkdir(parents=True, exist_ok=True)
    split_path.parent.mkdir(parents=True, exist_ok=True)
    role = np.full(len(labels), "train", dtype=object)
    role[test_index] = "test"
    pd.DataFrame({"row_index": dataframe["row_index"], "mol_id": dataframe["mol_id"], "label": labels, "role": role}).to_csv(split_path, index=False)
    print(f"Single split | n={len(labels)} train={len(train_index)} test={len(test_index)} candidates={len(CANDIDATES)}", flush=True)
    inner = StratifiedKFold(n_splits=args.inner_folds, shuffle=True, random_state=args.seed)
    inner_rows: list[dict] = []
    candidate_means: list[tuple[float, int]] = []
    for candidate_number, candidate in enumerate(CANDIDATES):
        scores: list[float] = []
        for fold, (relative_train, relative_validation) in enumerate(inner.split(features[train_index], labels[train_index]), start=1):
            fit_index, validation_index = train_index[relative_train], train_index[relative_validation]
            fitted = make_model(candidate, args, args.seed + candidate_number * 10 + fold)
            fitted.fit(features[fit_index], labels[fit_index])
            auc = float(roc_auc_score(labels[validation_index], fitted.predict_proba(features[validation_index])[:, 1]))
            scores.append(auc)
            inner_rows.append({"candidate": candidate["name"], "inner_fold": fold, "validation_auc": auc})
        mean_auc = float(np.mean(scores))
        candidate_means.append((mean_auc, candidate_number))
        inner_rows.append({"candidate": candidate["name"], "inner_fold": "mean", "validation_auc": mean_auc, "validation_auc_std": float(np.std(scores, ddof=0))})
        print(f"candidate={candidate['name']} inner_auc={mean_auc:.4f}", flush=True)
    # Deterministic first-in-grid tie-breaker, based only on train rows.
    _, selected_number = max(candidate_means, key=lambda pair: pair[0])
    selected = CANDIDATES[selected_number]
    fitted = make_model(selected, args, args.seed)
    fitted.fit(features[train_index], labels[train_index])
    test_probability = fitted.predict_proba(features[test_index])[:, 1]
    test_auc = float(roc_auc_score(labels[test_index], test_probability))
    pd.DataFrame(inner_rows).to_csv(output_dir / "inner_cv_results.csv", index=False)
    pd.DataFrame({"mol_id": dataframe.iloc[test_index]["mol_id"], "label": labels[test_index], "oof_probability": test_probability}).to_csv(output_dir / "test_predictions.csv", index=False)
    summary = {
        "model": "Inner-CV selected XGBoost PaDEL", "protocol": "One fixed stratified 80/20 split, seed 42; candidate selection by inner 3-fold CV on train partition only.",
        "data": str(project_path(args.data).relative_to(PROJECT_ROOT)), "split_file": str(split_path.relative_to(PROJECT_ROOT)),
        "n_compounds": int(len(labels)), "n_train": int(len(train_index)), "n_test": int(len(test_index)),
        "test_label_counts": {str(key): int(value) for key, value in pd.Series(labels[test_index]).value_counts().sort_index().items()},
        "n_features": len(features_columns), "candidate_grid": CANDIDATES, "selected_candidate": selected,
        "test_auc": test_auc, "parameters": vars(args),
        "warning": "A single split has substantial split-to-split variance and is a secondary result only; it does not supersede outer-CV AUC.",
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
