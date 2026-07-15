"""Evaluate frozen Uni-Mol 3D embeddings and train-only late fusion.

This is an exploratory fixed 80/20 representation study: every base learner,
PCA transform, and fusion weight is fit only on the 80% train partition.  The
20% partition has been used by earlier experiments, so its AUC is diagnostic
only and must not become a final performance claim.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator
from scipy.optimize import minimize
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier


PROJECT_ROOT = Path(__file__).resolve().parents[1]
META = {"canon", "label", "sources", "fda_verified", "label_before_fda_fix", "fda_corrected", "smiles_corrected", "mol_id", "row_index"}


def project_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="features/merged_dili_without_fda_vless_ambiguous_padel_16092.csv")
    parser.add_argument("--unimol", default="features/unimol_v1_allh_3d_embeddings.npz")
    parser.add_argument("--splits", default="data/splits/merged_without_fda_vless_ambiguous_single80_20_seed42.csv")
    parser.add_argument("--output-dir", default="manuscript/experiments/fixed80_unimol_3d_fusion")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--inner-folds", type=int, default=3)
    parser.add_argument("--pca-components", nargs="+", type=int, default=[128, 256])
    parser.add_argument("--xgb-estimators", type=int, default=500)
    parser.add_argument("--xgb-n-jobs", type=int, default=8)
    return parser.parse_args()


def read_split(dataframe: pd.DataFrame, path: Path) -> tuple[np.ndarray, np.ndarray]:
    split = pd.read_csv(path)
    expected = {"row_index", "mol_id", "label", "role"}
    if set(split.columns) != expected:
        raise ValueError("Fixed split must contain row_index,mol_id,label,role")
    check = dataframe[["row_index", "mol_id", "label"]].merge(split, on="row_index", how="outer", suffixes=("_data", "_split"), indicator=True)
    if len(check) != len(dataframe) or not (check["_merge"] == "both").all():
        raise ValueError("Fixed split rows do not match input data")
    if not (check["mol_id_data"] == check["mol_id_split"]).all() or not (check["label_data"] == check["label_split"]).all():
        raise ValueError("Fixed split identity or labels differ from input data")
    role = split.sort_values("row_index")["role"].to_numpy()
    return np.flatnonzero(role == "train"), np.flatnonzero(role == "test")


def load_embeddings(path: Path, mol_ids: pd.Series) -> np.ndarray:
    archive = np.load(path, allow_pickle=False)
    if not {"mol_id", "embeddings"}.issubset(archive.files):
        raise ValueError("Uni-Mol NPZ must contain mol_id and embeddings")
    positions = pd.DataFrame({"mol_id": archive["mol_id"].astype(str), "_row": np.arange(len(archive["mol_id"]))})
    aligned = pd.DataFrame({"mol_id": mol_ids.astype(str)}).merge(positions, on="mol_id", how="left", validate="one_to_one")
    if aligned["_row"].isna().any() or aligned["_row"].duplicated().any():
        raise ValueError("Uni-Mol embedding mol_id values do not align one-to-one with input")
    return archive["embeddings"][aligned["_row"].to_numpy(dtype=int)].astype(np.float32, copy=False)


def morgan_maccs(smiles: list[str]) -> np.ndarray:
    RDLogger.DisableLog("rdApp.warning")
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
    values = np.zeros((len(smiles), 1190), dtype=np.float32)
    for row, text in enumerate(smiles):
        molecule = Chem.MolFromSmiles(text)
        if molecule is None:
            raise ValueError(f"Invalid SMILES at row {row}: {text!r}")
        morgan, maccs = np.zeros(1024, dtype=np.int8), np.zeros(166, dtype=np.int8)
        DataStructs.ConvertToNumpyArray(generator.GetFingerprint(molecule), morgan)
        DataStructs.ConvertToNumpyArray(MACCSkeys.GenMACCSKeys(molecule), maccs)
        values[row] = np.concatenate((morgan, maccs[1:]))
    return values


def xgb(seed: int, args: argparse.Namespace) -> XGBClassifier:
    return XGBClassifier(objective="binary:logistic", eval_metric="logloss", n_estimators=args.xgb_estimators,
                         max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.5,
                         random_state=seed, n_jobs=args.xgb_n_jobs, tree_method="hist", verbosity=0)


def enet(train_x: np.ndarray, train_y: np.ndarray, target_x: np.ndarray, seed: int) -> np.ndarray:
    model = make_pipeline(StandardScaler(), LogisticRegression(penalty="elasticnet", l1_ratio=0.2, C=0.2, solver="saga", max_iter=4000, random_state=seed, n_jobs=1))
    return model.fit(train_x, train_y).predict_proba(target_x)[:, 1]


def pca_svc(train_x: np.ndarray, train_y: np.ndarray, target_x: np.ndarray, components: int, seed: int) -> np.ndarray:
    count = min(components, train_x.shape[0] - 1, train_x.shape[1])
    pipeline = make_pipeline(StandardScaler(), PCA(n_components=count, svd_solver="randomized", random_state=seed), SVC(C=1.0, gamma="scale", probability=True, random_state=seed))
    return pipeline.fit(train_x, train_y).predict_proba(target_x)[:, 1]


def predict_models(fit: np.ndarray, target: np.ndarray, padel: np.ndarray, morgan: np.ndarray, unimol: np.ndarray, labels: np.ndarray, args: argparse.Namespace, seed: int) -> dict[str, np.ndarray]:
    result = {
        "padel_xgb": xgb(seed, args).fit(np.where(np.isfinite(padel[fit]), padel[fit], np.nan), labels[fit]).predict_proba(np.where(np.isfinite(padel[target]), padel[target], np.nan))[:, 1],
        "morgan_xgb": xgb(seed + 1, args).fit(morgan[fit], labels[fit]).predict_proba(morgan[target])[:, 1],
        "unimol_enet": enet(unimol[fit], labels[fit], unimol[target], seed + 2),
    }
    for components in args.pca_components:
        result[f"unimol_pca{components}_svc"] = pca_svc(unimol[fit], labels[fit], unimol[target], components, seed + 100 + components)
    return result


def rank_mean(values: np.ndarray) -> np.ndarray:
    return pd.DataFrame(values).rank(pct=True).to_numpy().mean(axis=1)


def convex_weights(predictions: np.ndarray, labels: np.ndarray) -> np.ndarray:
    def loss(weights: np.ndarray) -> float:
        probability = np.clip(predictions @ weights, 1e-6, 1 - 1e-6)
        return float(-(labels * np.log(probability) + (1 - labels) * np.log1p(-probability)).mean())
    count = predictions.shape[1]
    solution = minimize(loss, np.full(count, 1 / count), method="SLSQP", bounds=[(0.0, 1.0)] * count,
                        constraints={"type": "eq", "fun": lambda item: item.sum() - 1.0}, options={"maxiter": 1000, "ftol": 1e-10})
    if not solution.success:
        raise RuntimeError(f"Convex fusion optimization failed: {solution.message}")
    return np.asarray(solution.x, dtype=float)


def main() -> None:
    args = parse_args()
    if args.inner_folds < 2:
        raise ValueError("--inner-folds must be at least 2")
    dataframe = pd.read_csv(project_path(args.data)).reset_index(names="row_index")
    train, test = read_split(dataframe, project_path(args.splits))
    labels = dataframe["label"].to_numpy(dtype=int)
    columns = [column for column in dataframe if column not in META and pd.api.types.is_numeric_dtype(dataframe[column])]
    padel = dataframe[columns].to_numpy(dtype=np.float32, copy=True)
    unimol = load_embeddings(project_path(args.unimol), dataframe["mol_id"])
    print("Building Morgan1024+MACCS166...", flush=True)
    morgan = morgan_maccs(dataframe["canon"].astype(str).tolist())
    names = ["padel_xgb", "morgan_xgb", "unimol_enet"] + [f"unimol_pca{item}_svc" for item in args.pca_components]
    print(f"Fixed 80/20 Uni-Mol 3D study | n={len(labels)} train={len(train)} test={len(test)} Uni-Mol={unimol.shape[1]}", flush=True)

    splitter = StratifiedKFold(n_splits=args.inner_folds, shuffle=True, random_state=args.seed)
    inner_oof = {name: np.full(len(train), np.nan) for name in names}
    rows: list[dict[str, float | int | str]] = []
    for fold, (fit_relative, validation_relative) in enumerate(splitter.split(train, labels[train]), start=1):
        fit, validation = train[fit_relative], train[validation_relative]
        predictions = predict_models(fit, validation, padel, morgan, unimol, labels, args, args.seed + fold * 1000)
        for name, values in predictions.items():
            inner_oof[name][validation_relative] = values
            rows.append({"fold": fold, "model": name, "validation_auc": float(roc_auc_score(labels[validation], values))})
        print(f"inner_fold={fold} " + " ".join(f"{name}={roc_auc_score(labels[validation], value):.4f}" for name, value in predictions.items()), flush=True)
    if any(np.isnan(item).any() for item in inner_oof.values()):
        raise RuntimeError("Inner OOF predictions are incomplete")
    oof_matrix = np.column_stack([inner_oof[name] for name in names])
    weights = convex_weights(oof_matrix, labels[train])
    stacker = LogisticRegression(C=0.1, solver="lbfgs", max_iter=2000, random_state=args.seed).fit(oof_matrix, labels[train])
    oof_fusions = {"structural_mean": oof_matrix[:, :2].mean(axis=1), "mean_all": oof_matrix.mean(axis=1), "rank_mean_all": rank_mean(oof_matrix), "convex_all": oof_matrix @ weights, "logistic_stack": stacker.predict_proba(oof_matrix)[:, 1]}
    print("Inner OOF AUC: " + "; ".join(f"{name}={roc_auc_score(labels[train], value):.4f}" for name, value in oof_fusions.items()), flush=True)

    final = predict_models(train, test, padel, morgan, unimol, labels, args, args.seed + 9999)
    test_matrix = np.column_stack([final[name] for name in names])
    test_predictions = {**final, "structural_mean": test_matrix[:, :2].mean(axis=1), "mean_all": test_matrix.mean(axis=1), "rank_mean_all": rank_mean(test_matrix), "convex_all": test_matrix @ weights, "logistic_stack": stacker.predict_proba(test_matrix)[:, 1]}
    test_auc = {name: float(roc_auc_score(labels[test], value)) for name, value in test_predictions.items()}
    for name, value in test_auc.items():
        print(f"test {name}: AUC={value:.4f}", flush=True)

    output = project_path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output / "inner_fold_results.csv", index=False)
    pd.DataFrame({"mol_id": dataframe.iloc[train]["mol_id"].to_numpy(), "label": labels[train], **{f"oof_{key}": value for key, value in {**inner_oof, **oof_fusions}.items()}}).to_csv(output / "inner_oof_predictions.csv", index=False)
    pd.DataFrame({"mol_id": dataframe.iloc[test]["mol_id"].to_numpy(), "label": labels[test], **{f"test_{key}": value for key, value in test_predictions.items()}}).to_csv(output / "test_predictions.csv", index=False)
    summary = {"model": "Fixed 80/20 Uni-Mol 3D embedding + train-only late fusion", "data": str(project_path(args.data).relative_to(PROJECT_ROOT)), "unimol": str(project_path(args.unimol).relative_to(PROJECT_ROOT)), "split_file": str(project_path(args.splits).relative_to(PROJECT_ROOT)), "n_compounds": len(labels), "n_train": len(train), "n_test": len(test), "n_unimol_features": int(unimol.shape[1]), "base_models": names, "convex_all_weights": dict(zip(names, map(float, weights), strict=True)), "inner_oof_auc": {name: float(roc_auc_score(labels[train], value)) for name, value in {**inner_oof, **oof_fusions}.items()}, "test_auc": test_auc, "parameters": vars(args), "protocol": "All preprocessing, classifiers, and fusion weights use only the fixed 80% train partition. Frozen Uni-Mol is never fit to DILI labels.", "warning": "The fixed test split was previously used for earlier experiments; outputs are exploratory, not independent final benchmark results."}
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
