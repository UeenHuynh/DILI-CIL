"""One locked nested-CV hyperparameter selection run for PaDEL XGBoost.

The six candidates below are fixed before this run. For each frozen outer fold,
their AUC is compared only by a three-fold CV inside the outer training rows.
The selected candidate is then refit on all outer-train rows and predicts the
outer test rows once. Do not add candidates after inspecting this output.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BASE_META_COLUMNS = {
    "canon", "label", "sources", "fda_verified", "label_before_fda_fix",
    "fda_corrected", "smiles_corrected", "mol_id", "row_index",
}
# Fixed, deliberately small search space: shallow/deep, regularisation and
# column sampling. It is not expanded after outer-fold AUCs are observed.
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
    parser.add_argument("--data", default="features/merged_dili_padel_fingerprints_16092_ml_ready.csv")
    parser.add_argument("--splits", default="data/splits/random_cv5_seed42.csv")
    parser.add_argument("--output-dir", default="manuscript/experiments/nested_xgb_padel_gpu_cv")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--inner-folds", type=int, default=3)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--n-jobs", type=int, default=4)
    return parser.parse_args()


def validate_folds(base: pd.DataFrame, splits: pd.DataFrame) -> np.ndarray:
    expected = {"row_index", "mol_id", "label", "fold"}
    if set(splits.columns) != expected:
        raise ValueError("Split file must have row_index,mol_id,label,fold from script 16")
    identity = base[["row_index", "mol_id", "label"]].merge(
        splits.rename(columns={"mol_id": "mol_id_split", "label": "label_split"}),
        on="row_index", how="outer", indicator=True,
    )
    if len(identity) != len(base) or not (identity["_merge"] == "both").all():
        raise ValueError("Split rows do not match base data")
    if not (identity["mol_id"] == identity["mol_id_split"]).all() or not (
        identity["label"] == identity["label_split"]
    ).all():
        raise ValueError("Input identity or labels differ from the frozen split file")
    return splits.sort_values("row_index")["fold"].to_numpy()


def model(candidate: dict, args: argparse.Namespace, seed: int) -> XGBClassifier:
    parameters = {key: value for key, value in candidate.items() if key != "name"}
    return XGBClassifier(
        objective="binary:logistic", eval_metric="auc", tree_method="hist", device=args.device,
        random_state=seed, n_jobs=args.n_jobs, **parameters,
    )


def select_candidate(
    features: np.ndarray, labels: np.ndarray, outer_train: np.ndarray, outer_fold: int, args: argparse.Namespace
) -> tuple[dict, list[dict]]:
    splitter = StratifiedKFold(n_splits=args.inner_folds, shuffle=True, random_state=args.seed + outer_fold)
    rows: list[dict] = []
    for candidate_index, candidate in enumerate(CANDIDATES):
        scores: list[float] = []
        for inner_fold, (train_relative, validation_relative) in enumerate(
            splitter.split(features[outer_train], labels[outer_train]), start=1
        ):
            train_index, validation_index = outer_train[train_relative], outer_train[validation_relative]
            fitted = model(candidate, args, args.seed + 100 * outer_fold + 10 * candidate_index + inner_fold)
            fitted.fit(features[train_index], labels[train_index])
            score = float(roc_auc_score(labels[validation_index], fitted.predict_proba(features[validation_index])[:, 1]))
            scores.append(score)
            rows.append({"outer_fold": outer_fold, "candidate": candidate["name"], "inner_fold": inner_fold, "inner_auc": score})
        rows.append({
            "outer_fold": outer_fold, "candidate": candidate["name"], "inner_fold": "mean",
            "inner_auc": float(np.mean(scores)), "inner_auc_std": float(np.std(scores, ddof=0)),
        })
    means = [row for row in rows if row["inner_fold"] == "mean"]
    # Candidate order is the deterministic tie-breaker; only inner AUC is used.
    winner_name = max(means, key=lambda row: row["inner_auc"])["candidate"]
    return next(candidate for candidate in CANDIDATES if candidate["name"] == winner_name), rows


def main() -> None:
    args = parse_args()
    if args.inner_folds < 2:
        raise ValueError("--inner-folds must be at least 2")
    base_raw = pd.read_csv(project_path(args.data))
    base = pd.concat([pd.Series(np.arange(len(base_raw)), name="row_index"), base_raw], axis=1)
    if args.device == "cuda":
        try:
            import torch
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA requested but PyTorch cannot see a GPU")
        except ImportError as error:
            raise RuntimeError("Cannot verify CUDA because PyTorch is not installed") from error
    folds = validate_folds(base, pd.read_csv(project_path(args.splits)))
    feature_columns = [
        column for column in base.columns
        if column not in BASE_META_COLUMNS and pd.api.types.is_numeric_dtype(base[column])
    ]
    if not feature_columns:
        raise ValueError("No numeric PaDEL features found")
    features = base[feature_columns].to_numpy(dtype=np.float32)
    labels = base["label"].astype(int).to_numpy()
    output_dir = project_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"Nested XGBoost PaDEL | n={len(labels)} features={features.shape[1]} candidates={len(CANDIDATES)} device={args.device}",
        flush=True,
    )
    oof = np.full(len(labels), np.nan, dtype=float)
    inner_rows: list[dict] = []
    outer_rows: list[dict] = []
    selected: dict[str, dict] = {}
    for outer_fold in sorted(np.unique(folds)):
        outer_train, outer_test = np.flatnonzero(folds != outer_fold), np.flatnonzero(folds == outer_fold)
        candidate, rows = select_candidate(features, labels, outer_train, int(outer_fold), args)
        inner_rows.extend(rows)
        selected[str(int(outer_fold))] = candidate
        fitted = model(candidate, args, args.seed + int(outer_fold))
        fitted.fit(features[outer_train], labels[outer_train])
        oof[outer_test] = fitted.predict_proba(features[outer_test])[:, 1]
        test_auc = float(roc_auc_score(labels[outer_test], oof[outer_test]))
        mean_row = next(row for row in rows if row["inner_fold"] == "mean" and row["candidate"] == candidate["name"])
        outer_rows.append({
            "fold": int(outer_fold), "n_train": len(outer_train), "n_test": len(outer_test),
            "selected_candidate": candidate["name"], "selected_inner_auc": mean_row["inner_auc"], "test_auc": test_auc,
        })
        print(
            f"fold={outer_fold} selected={candidate['name']} inner_auc={mean_row['inner_auc']:.4f} test_auc={test_auc:.4f}",
            flush=True,
        )
    inner_results, outer_results = pd.DataFrame(inner_rows), pd.DataFrame(outer_rows)
    inner_results.to_csv(output_dir / "inner_cv_results.csv", index=False)
    outer_results.to_csv(output_dir / "fold_results.csv", index=False)
    pd.DataFrame({"mol_id": base["mol_id"], "label": labels, "fold": folds, "oof_nested_xgb_padel": oof}).to_csv(
        output_dir / "oof_predictions.csv", index=False
    )
    summary = {
        "model": "Nested-CV selected XGBoost PaDEL", "split_file": str(project_path(args.splits).relative_to(PROJECT_ROOT)),
        "n_compounds": int(len(labels)), "n_features": len(feature_columns), "outer_folds": int(len(np.unique(folds))),
        "inner_folds": args.inner_folds, "candidate_grid": CANDIDATES, "selected_by_outer_fold": selected,
        "auc_mean": float(outer_results.test_auc.mean()), "auc_std": float(outer_results.test_auc.std(ddof=0)),
        "oof_auc": float(roc_auc_score(labels, oof)), "parameters": vars(args),
        "evaluation_protocol": "Candidate selection uses only inner CV inside each frozen outer training fold; outer tests are predicted once.",
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
