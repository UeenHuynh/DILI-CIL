"""Compare frozen ChemBERTa embedding against PaDEL and their XGBoost fusion."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier


PROJECT_ROOT = Path(__file__).resolve().parents[1]
META_COLUMNS = {"canon", "label", "sources", "fda_verified", "label_before_fda_fix", "fda_corrected", "smiles_corrected", "mol_id", "row_index"}


def project_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="features/merged_dili_padel_fingerprints_16092_ml_ready.csv")
    parser.add_argument("--embeddings", default="features/chemberta_77m_embeddings.npz")
    parser.add_argument("--splits", default="data/splits/random_cv5_seed42.csv")
    parser.add_argument("--output-dir", default="manuscript/experiments/xgb_padel_chemberta_cv")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-estimators", type=int, default=500)
    parser.add_argument("--max-depth", type=int, default=6)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--subsample", type=float, default=0.8)
    parser.add_argument("--colsample-bytree", type=float, default=0.5)
    parser.add_argument("--n-jobs", type=int, default=4)
    return parser.parse_args()


def model(args: argparse.Namespace) -> XGBClassifier:
    return XGBClassifier(
        objective="binary:logistic", eval_metric="auc", n_estimators=args.n_estimators,
        max_depth=args.max_depth, learning_rate=args.learning_rate, subsample=args.subsample,
        colsample_bytree=args.colsample_bytree, random_state=args.seed, n_jobs=args.n_jobs,
    )


def run(name: str, x: np.ndarray, y: np.ndarray, folds: np.ndarray, args: argparse.Namespace) -> tuple[np.ndarray, list[dict]]:
    oof = np.full(len(y), np.nan)
    rows = []
    for fold in sorted(np.unique(folds)):
        train, test = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
        fitted = model(args)
        fitted.fit(x[train], y[train])
        oof[test] = fitted.predict_proba(x[test])[:, 1]
        auc = roc_auc_score(y[test], oof[test])
        rows.append({"model": name, "fold": int(fold), "n_train": len(train), "n_test": len(test), "test_auc": auc})
        print(f"model={name} fold={fold} test_auc={auc:.4f}", flush=True)
    return oof, rows


def main() -> None:
    args = parse_args()
    raw = pd.read_csv(project_path(args.data)).copy()
    base = pd.concat([pd.Series(np.arange(len(raw), dtype=int), name="row_index"), raw], axis=1)
    splits = pd.read_csv(project_path(args.splits))
    expected = {"row_index", "mol_id", "label", "fold"}
    if set(splits.columns) != expected:
        raise ValueError("Use the frozen split file created by script 16")
    check = base[["row_index", "mol_id", "label"]].merge(
        splits.rename(columns={"mol_id": "split_mol_id", "label": "split_label"}), on="row_index", how="outer", indicator=True
    )
    if len(check) != len(base) or not (check["_merge"] == "both").all() or not (check["mol_id"] == check["split_mol_id"]).all() or not (check["label"] == check["split_label"]).all():
        raise ValueError("Frozen split rows, identities, or labels do not match input")
    bundle = np.load(project_path(args.embeddings), allow_pickle=False)
    embedded_ids = bundle["mol_id"].astype(str)
    embeddings = bundle["embeddings"].astype(np.float32)
    if len(embedded_ids) != len(embeddings) or len(set(embedded_ids)) != len(embedded_ids):
        raise ValueError("Embedding bundle has invalid mol_id alignment")
    position = {identifier: index for index, identifier in enumerate(embedded_ids)}
    if any(identifier not in position for identifier in base["mol_id"]):
        raise ValueError("Embedding bundle does not cover every benchmark mol_id")
    embedding_x = embeddings[[position[identifier] for identifier in base["mol_id"]]]
    padel_cols = [column for column in base if column not in META_COLUMNS and pd.api.types.is_numeric_dtype(base[column])]
    padel_x = base[padel_cols].to_numpy(dtype=np.float32)
    y = base["label"].astype(int).to_numpy()
    folds = splits.sort_values("row_index")["fold"].to_numpy()
    experiments = {"padel_only": padel_x, "chemberta_only": embedding_x, "padel_plus_chemberta": np.hstack([padel_x, embedding_x])}
    output = project_path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    all_rows, predictions = [], {}
    for name, matrix in experiments.items():
        prediction, rows = run(name, matrix, y, folds, args)
        predictions[name] = prediction
        all_rows.extend(rows)
    fold_results = pd.DataFrame(all_rows)
    fold_results.to_csv(output / "fold_results.csv", index=False)
    pd.DataFrame({"mol_id": base["mol_id"], "label": y, "fold": folds, **{f"oof_{name}": value for name, value in predictions.items()}}).to_csv(output / "oof_predictions.csv", index=False)
    summary = pd.DataFrame([{
        "model": name, "n_padel_features": len(padel_cols) if "padel" in name else 0,
        "n_chemberta_features": embedding_x.shape[1] if "chemberta" in name else 0,
        "auc_mean": fold_results[fold_results.model == name].test_auc.mean(),
        "auc_std": fold_results[fold_results.model == name].test_auc.std(ddof=0),
        "oof_auc": roc_auc_score(y, predictions[name]),
    } for name in experiments])
    summary.to_csv(output / "summary.csv", index=False)
    (output / "experiment_metadata.json").write_text(json.dumps({"embedding_file": str(project_path(args.embeddings).relative_to(PROJECT_ROOT)), "parameters": vars(args)}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
