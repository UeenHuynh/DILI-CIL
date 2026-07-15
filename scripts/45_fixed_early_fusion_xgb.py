"""Inner-CV selected early-fusion XGBoost benchmark on the fixed 80/20 split.

Unlike late fusion, this script concatenates feature blocks and allows one XGB
model to learn interactions between PaDEL, RDKit Morgan+MACCS, Mol2vec, and
MoLFormer.  Candidate blocks are selected only by three-fold CV on fixed-train;
only the selected configuration is fitted on all fixed-train rows and scored on
fixed test once.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier


PROJECT_ROOT = Path(__file__).resolve().parents[1]
META = {"canon", "label", "sources", "fda_verified", "label_before_fda_fix", "fda_corrected", "smiles_corrected", "mol_id", "row_index"}


def project_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="features/merged_dili_without_fda_vless_ambiguous_padel_16092.csv")
    parser.add_argument("--splits", default="data/splits/merged_without_fda_vless_ambiguous_single80_20_seed42.csv")
    parser.add_argument("--molformer", default="features/molformer_xl_random5_embeddings.npz")
    parser.add_argument("--mol2vec", default="features/mol2vec_radius1_embeddings.npz")
    parser.add_argument("--output-dir", default="manuscript/experiments/fixed80_early_fusion_xgb")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--inner-folds", type=int, default=3)
    parser.add_argument("--n-estimators", type=int, default=600)
    parser.add_argument("--max-depth", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=0.03)
    parser.add_argument("--n-jobs", type=int, default=8)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    return parser.parse_args()


def read_split(dataframe: pd.DataFrame, path: Path) -> tuple[np.ndarray, np.ndarray]:
    split = pd.read_csv(path)
    expected = {"row_index", "mol_id", "label", "role"}
    if set(split.columns) != expected:
        raise ValueError("Split must contain row_index,mol_id,label,role")
    joined = dataframe[["row_index", "mol_id", "label"]].merge(split, on="row_index", how="outer", suffixes=("_data", "_split"), indicator=True)
    if len(joined) != len(dataframe) or not (joined["_merge"] == "both").all():
        raise ValueError("Split rows do not match input data")
    if not (joined["mol_id_data"] == joined["mol_id_split"]).all() or not (joined["label_data"] == joined["label_split"]).all():
        raise ValueError("Split identity or labels differ from input")
    roles = split.sort_values("row_index")["role"].to_numpy()
    return np.flatnonzero(roles == "train"), np.flatnonzero(roles == "test")


def load_embedding(path: Path, mol_ids: pd.Series, key: str) -> np.ndarray:
    archive = np.load(path, allow_pickle=False)
    if "mol_id" not in archive.files or key not in archive.files:
        raise ValueError(f"{path} requires mol_id and {key}")
    rows = pd.DataFrame({"mol_id": archive["mol_id"].astype(str), "_row": np.arange(len(archive["mol_id"]))})
    aligned = pd.DataFrame({"mol_id": mol_ids.astype(str)}).merge(rows, on="mol_id", how="left", validate="one_to_one")
    if aligned["_row"].isna().any() or aligned["_row"].duplicated().any():
        raise ValueError(f"{path} does not align one-to-one by mol_id")
    return archive[key][aligned["_row"].to_numpy(dtype=int)].astype(np.float32, copy=False)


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


def make_model(args: argparse.Namespace, seed: int) -> XGBClassifier:
    return XGBClassifier(
        objective="binary:logistic", eval_metric="auc", n_estimators=args.n_estimators,
        max_depth=args.max_depth, learning_rate=args.learning_rate, subsample=0.8,
        colsample_bytree=0.5, min_child_weight=1, reg_lambda=1.0,
        random_state=seed, n_jobs=args.n_jobs, tree_method="hist", device=args.device, verbosity=0,
    )


def main() -> None:
    args = parse_args()
    if args.inner_folds < 2:
        raise ValueError("--inner-folds must be at least 2")
    dataframe = pd.read_csv(project_path(args.data)).reset_index(names="row_index")
    train_index, test_index = read_split(dataframe, project_path(args.splits))
    feature_columns = [item for item in dataframe.columns if item not in META and pd.api.types.is_numeric_dtype(dataframe[item])]
    labels = dataframe["label"].to_numpy(dtype=int)
    padel = np.where(np.isfinite(dataframe[feature_columns].to_numpy(dtype=np.float32)), dataframe[feature_columns].to_numpy(dtype=np.float32), np.nan)
    print("Building Morgan1024+MACCS166...", flush=True)
    morgan = morgan_maccs(dataframe["canon"].astype(str).tolist())
    molformer = load_embedding(project_path(args.molformer), dataframe["mol_id"], "embeddings")
    mol2vec = load_embedding(project_path(args.mol2vec), dataframe["mol_id"], "mean_embeddings")
    blocks = {"padel": padel, "morgan": morgan, "mol2vec300": mol2vec, "molformer768": molformer}
    configurations = [
        ("padel", ["padel"]),
        ("morgan", ["morgan"]),
        ("padel_morgan", ["padel", "morgan"]),
        ("padel_morgan_mol2vec", ["padel", "morgan", "mol2vec300"]),
        ("padel_morgan_molformer", ["padel", "morgan", "molformer768"]),
        ("padel_morgan_mol2vec_molformer", ["padel", "morgan", "mol2vec300", "molformer768"]),
    ]
    features = {name: np.concatenate([blocks[block] for block in names], axis=1) for name, names in configurations}
    print("Early fusion candidates: " + ", ".join(f"{name}={features[name].shape[1]}" for name, _ in configurations), flush=True)
    inner = StratifiedKFold(n_splits=args.inner_folds, shuffle=True, random_state=args.seed)
    rows: list[dict[str, object]] = []
    means: list[tuple[float, str]] = []
    inner_oof = {name: np.full(len(train_index), np.nan, dtype=float) for name, _ in configurations}
    for candidate_number, (name, block_names) in enumerate(configurations):
        scores = []
        for fold, (relative_fit, relative_validation) in enumerate(inner.split(train_index, labels[train_index]), start=1):
            fit_index, validation_index = train_index[relative_fit], train_index[relative_validation]
            model = make_model(args, args.seed + candidate_number * 100 + fold)
            model.fit(features[name][fit_index], labels[fit_index])
            probability = model.predict_proba(features[name][validation_index])[:, 1]
            inner_oof[name][relative_validation] = probability
            score = float(roc_auc_score(labels[validation_index], probability))
            scores.append(score)
            rows.append({"candidate": name, "blocks": "+".join(block_names), "inner_fold": fold, "validation_auc": score, "n_features": features[name].shape[1]})
        mean = float(np.mean(scores))
        means.append((mean, name))
        rows.append({"candidate": name, "blocks": "+".join(block_names), "inner_fold": "mean", "validation_auc": mean, "validation_auc_std": float(np.std(scores, ddof=0)), "n_features": features[name].shape[1]})
        print(f"candidate={name} inner_auc={mean:.4f}", flush=True)
    # Deterministic tie-breaker follows candidate order; test is not used here.
    selected_mean, selected_name = max(means, key=lambda item: item[0])
    if any(np.isnan(values).any() for values in inner_oof.values()):
        raise RuntimeError("Incomplete inner-OOF predictions")
    # Refit every predeclared early-fusion block on fixed train.  Their test
    # probabilities are inputs to script 46; no test label chooses a block.
    test_predictions: dict[str, np.ndarray] = {}
    for candidate_number, (name, _) in enumerate(configurations):
        final = make_model(args, args.seed + 10_000 + candidate_number).fit(features[name][train_index], labels[train_index])
        test_predictions[name] = final.predict_proba(features[name][test_index])[:, 1]
    test_auc = float(roc_auc_score(labels[test_index], test_predictions[selected_name]))
    output_dir = project_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_dir / "inner_cv_results.csv", index=False)
    inner_frame = pd.DataFrame({"mol_id": dataframe.iloc[train_index]["mol_id"].to_numpy(), "label": labels[train_index]})
    for name, values in inner_oof.items():
        inner_frame[f"oof_{name}"] = values
    inner_frame.to_csv(output_dir / "inner_oof_predictions.csv", index=False)
    test_frame = pd.DataFrame({"mol_id": dataframe.iloc[test_index]["mol_id"].to_numpy(), "label": labels[test_index]})
    for name, values in test_predictions.items():
        test_frame[f"test_{name}"] = values
    test_frame.to_csv(output_dir / "test_predictions_all.csv", index=False)
    summary = {
        "model": "Inner-CV selected early-fusion XGBoost", "n_compounds": int(len(labels)),
        "n_train": int(len(train_index)), "n_test": int(len(test_index)), "candidate_blocks": {name: blocks for name, blocks in configurations},
        "candidate_feature_counts": {name: int(features[name].shape[1]) for name, _ in configurations},
        "selected_candidate": selected_name, "selected_inner_auc": selected_mean, "test_auc": test_auc,
        "all_candidates_refit_for_late_fusion": True,
        "parameters": vars(args),
        "protocol": "Candidate early-fusion block selection by fixed-train inner 3-fold CV only; selected configuration fit on all fixed train and scored once on fixed test.",
        "warning": "Fixed test was previously used by other exploratory experiments and is not an independent final benchmark.",
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
