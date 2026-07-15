"""Fixed stratified 80/20 study: PaDEL DAE, MoLFormer, and late fusion.

The test partition is fixed by seed 42.  All preprocessing, PCA, DAE training,
classifier fitting, and fusion fitting are performed from the 80% train
partition only.  Base-model inner-OOF probabilities train the logistic stacker;
each selected base learner is then refit on the fixed training partition and
predicted once on the 20% test partition.

This is exploratory because this repository has already reported a result on
the same fixed split.  It is useful for representation comparison, not a new
independent performance claim.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator
from sklearn.decomposition import PCA
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
from xgboost import XGBClassifier
from scipy.optimize import minimize


PROJECT_ROOT = Path(__file__).resolve().parents[1]
META = {"canon", "label", "sources", "fda_verified", "label_before_fda_fix", "fda_corrected", "smiles_corrected", "mol_id", "row_index"}


def project_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="features/merged_dili_without_fda_vless_ambiguous_padel_16092.csv")
    parser.add_argument("--embedding", default="features/molformer_xl_random5_embeddings.npz")
    parser.add_argument("--mol2vec", default="features/mol2vec_radius1_embeddings.npz")
    parser.add_argument("--splits", default="data/splits/merged_without_fda_vless_ambiguous_single80_20_seed42.csv")
    parser.add_argument("--output-dir", default="manuscript/experiments/fixed80_dae_molformer_fusion")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--inner-folds", type=int, default=3)
    parser.add_argument("--pca-components", nargs="+", type=int, default=[128, 256])
    parser.add_argument("--dae-hidden", type=int, default=256)
    parser.add_argument("--dae-latent", type=int, default=128)
    parser.add_argument("--dae-mask-rate", type=float, default=0.10)
    parser.add_argument("--dae-epochs", type=int, default=80)
    parser.add_argument("--dae-patience", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--xgb-estimators", type=int, default=500)
    parser.add_argument("--xgb-n-jobs", type=int, default=8)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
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
    if set(role) != {"train", "test"}:
        raise ValueError("Fixed split roles must be train and test")
    return np.flatnonzero(role == "train"), np.flatnonzero(role == "test")


def make_morgan_maccs(smiles: list[str]) -> np.ndarray:
    RDLogger.DisableLog("rdApp.warning")
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
    output = np.zeros((len(smiles), 1190), dtype=np.float32)
    for row, value in enumerate(smiles):
        molecule = Chem.MolFromSmiles(value)
        if molecule is None:
            raise ValueError(f"Invalid SMILES at row {row}: {value!r}")
        morgan, maccs = np.zeros(1024, dtype=np.int8), np.zeros(166, dtype=np.int8)
        DataStructs.ConvertToNumpyArray(generator.GetFingerprint(molecule), morgan)
        DataStructs.ConvertToNumpyArray(MACCSkeys.GenMACCSKeys(molecule), maccs)
        output[row] = np.concatenate((morgan, maccs[1:]))
    return output


def load_embeddings(path: Path, mol_ids: pd.Series, field: str = "embeddings") -> np.ndarray:
    archive = np.load(path, allow_pickle=False)
    if "mol_id" not in archive.files or field not in archive.files:
        raise ValueError(f"Embedding NPZ must contain mol_id and {field}")
    embedding_frame = pd.DataFrame({"mol_id": archive["mol_id"].astype(str), "_row": np.arange(len(archive["mol_id"]))})
    aligned = pd.DataFrame({"mol_id": mol_ids.astype(str)}).merge(embedding_frame, on="mol_id", how="left", validate="one_to_one")
    if aligned["_row"].isna().any() or aligned["_row"].duplicated().any():
        raise ValueError("Embedding mol_id values do not align one-to-one with input data")
    return archive[field][aligned["_row"].to_numpy(dtype=int)].astype(np.float32, copy=False)


class PaDELTransform:
    """Train-only imputation/QC/scaling; binary columns stay in 0/1 form."""
    def __init__(self) -> None:
        self.imputer = SimpleImputer(strategy="median")
        self.variance = VarianceThreshold(threshold=0.0)
        self.continuous: np.ndarray | None = None
        self.scaler = StandardScaler()

    def fit_transform(self, values: np.ndarray) -> np.ndarray:
        values = np.where(np.isfinite(values), values, np.nan)
        filtered = self.variance.fit_transform(self.imputer.fit_transform(values)).astype(np.float32)
        # A column is binary iff every train value is 0 or 1.
        self.continuous = ~((np.isclose(filtered, 0.0) | np.isclose(filtered, 1.0)).all(axis=0))
        if self.continuous.any():
            filtered[:, self.continuous] = self.scaler.fit_transform(filtered[:, self.continuous])
        return filtered

    def transform(self, values: np.ndarray) -> np.ndarray:
        if self.continuous is None:
            raise RuntimeError("Transform must be fit first")
        values = np.where(np.isfinite(values), values, np.nan)
        filtered = self.variance.transform(self.imputer.transform(values)).astype(np.float32)
        if self.continuous.any():
            filtered[:, self.continuous] = self.scaler.transform(filtered[:, self.continuous])
        return filtered


class DenoisingAutoencoder(nn.Module):
    def __init__(self, dimensions: int, hidden: int, latent: int) -> None:
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(dimensions, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Linear(hidden, latent))
        self.decoder = nn.Sequential(nn.Linear(latent, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Linear(hidden, dimensions))

    def encode(self, values: torch.Tensor) -> torch.Tensor:
        return self.encoder(values)

    def forward(self, values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        latent = self.encode(values)
        return latent, self.decoder(latent)


def dae_loader(values: np.ndarray, batch_size: int, shuffle: bool) -> DataLoader:
    return DataLoader(TensorDataset(torch.from_numpy(values.astype(np.float32, copy=False))), batch_size=batch_size, shuffle=shuffle, pin_memory=torch.cuda.is_available())


@torch.no_grad()
def reconstruction_loss(model: DenoisingAutoencoder, values: np.ndarray, binary: torch.Tensor, batch_size: int, device: torch.device) -> float:
    model.eval()
    total = 0.0
    for (batch,) in dae_loader(values, batch_size, False):
        target = batch.to(device, non_blocking=True)
        _, reconstruction = model(target)
        total += float(mixed_reconstruction_loss(reconstruction, target, binary).item()) * len(batch)
    return total / len(values)


def mixed_reconstruction_loss(reconstruction: torch.Tensor, target: torch.Tensor, binary: torch.Tensor) -> torch.Tensor:
    continuous = ~binary
    losses: list[torch.Tensor] = []
    if continuous.any():
        losses.append(F.smooth_l1_loss(reconstruction[:, continuous], target[:, continuous]))
    if binary.any():
        losses.append(F.binary_cross_entropy_with_logits(reconstruction[:, binary], target[:, binary]))
    return torch.stack(losses).mean()


def fit_dae(train: np.ndarray, validation: np.ndarray, binary_columns: np.ndarray, args: argparse.Namespace, seed: int, device: torch.device) -> tuple[DenoisingAutoencoder, int]:
    set_seed(seed)
    model = DenoisingAutoencoder(train.shape[1], args.dae_hidden, args.dae_latent).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    binary = torch.from_numpy(binary_columns).to(device)
    best_state: dict[str, torch.Tensor] | None = None
    best_loss, best_epoch, patience = np.inf, 0, args.dae_patience
    for epoch in range(1, args.dae_epochs + 1):
        model.train()
        for (clean_cpu,) in dae_loader(train, args.batch_size, True):
            clean = clean_cpu.to(device, non_blocking=True)
            corruption = (torch.rand_like(clean) > args.dae_mask_rate).to(clean.dtype)
            _, reconstruction = model(clean * corruption)
            loss = mixed_reconstruction_loss(reconstruction, clean, binary)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        value = reconstruction_loss(model, validation, binary, args.batch_size, device)
        if value < best_loss - 1e-7:
            best_loss, best_epoch, patience = value, epoch, args.dae_patience
            best_state = copy.deepcopy(model.state_dict())
        else:
            patience -= 1
            if patience == 0:
                break
    assert best_state is not None
    model.load_state_dict(best_state)
    return model, best_epoch


@torch.no_grad()
def dae_embeddings(model: DenoisingAutoencoder, values: np.ndarray, batch_size: int, device: torch.device) -> np.ndarray:
    model.eval()
    chunks = []
    for (batch,) in dae_loader(values, batch_size, False):
        chunks.append(model.encode(batch.to(device, non_blocking=True)).cpu().numpy())
    return np.concatenate(chunks).astype(np.float32)


def xgb(seed: int, args: argparse.Namespace) -> XGBClassifier:
    return XGBClassifier(
        objective="binary:logistic", eval_metric="logloss", n_estimators=args.xgb_estimators,
        max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.5,
        random_state=seed, n_jobs=args.xgb_n_jobs, tree_method="hist", verbosity=0,
    )


def probability_svc(train_x: np.ndarray, train_y: np.ndarray, target_x: np.ndarray, seed: int) -> np.ndarray:
    model = make_pipeline(StandardScaler(), SVC(C=1.0, gamma="scale", probability=True, random_state=seed))
    model.fit(train_x, train_y)
    return model.predict_proba(target_x)[:, 1]


def probability_enet(train_x: np.ndarray, train_y: np.ndarray, target_x: np.ndarray, seed: int) -> np.ndarray:
    model = make_pipeline(StandardScaler(), LogisticRegression(penalty="elasticnet", l1_ratio=0.2, C=0.2, solver="saga", max_iter=4000, random_state=seed, n_jobs=1))
    model.fit(train_x, train_y)
    return model.predict_proba(target_x)[:, 1]


def pca_svc(train_x: np.ndarray, train_y: np.ndarray, target_x: np.ndarray, components: int, seed: int) -> np.ndarray:
    effective = min(components, train_x.shape[0] - 1, train_x.shape[1])
    reducer = PCA(n_components=effective, svd_solver="randomized", random_state=seed)
    normalizer = StandardScaler()
    return probability_svc(
        reducer.fit_transform(normalizer.fit_transform(train_x)), train_y,
        reducer.transform(normalizer.transform(target_x)), seed,
    )


def fold_predictions(
    fit_index: np.ndarray, target_index: np.ndarray, padel: np.ndarray, morgan: np.ndarray, molformer: np.ndarray, mol2vec: dict[str, np.ndarray],
    labels: np.ndarray, args: argparse.Namespace, seed: int, device: torch.device, dae_validation_index: np.ndarray,
) -> tuple[dict[str, np.ndarray], int]:
    result: dict[str, np.ndarray] = {}
    padel_raw_fit = np.where(np.isfinite(padel[fit_index]), padel[fit_index], np.nan)
    padel_raw_target = np.where(np.isfinite(padel[target_index]), padel[target_index], np.nan)
    model = xgb(seed, args).fit(padel_raw_fit, labels[fit_index])
    result["padel_xgb"] = model.predict_proba(padel_raw_target)[:, 1]
    model = xgb(seed + 1, args).fit(morgan[fit_index], labels[fit_index])
    result["morgan_xgb"] = model.predict_proba(morgan[target_index])[:, 1]

    transform = PaDELTransform()
    padel_fit = transform.fit_transform(padel[fit_index])
    padel_target = transform.transform(padel[target_index])
    for components in args.pca_components:
        result[f"padel_pca{components}_svc"] = pca_svc(padel_fit, labels[fit_index], padel_target, components, seed + components)

    binary = ~transform.continuous  # type: ignore[union-attr]
    dae_validation = transform.transform(padel[dae_validation_index])
    # In inner CV this is the held-out inner validation fold.  During final
    # refit it is a dedicated 10% subset of fixed train, excluded from DAE
    # reconstruction training while the downstream SVC can still use all
    # fixed-train latent vectors.
    dae_fit = padel_fit[~np.isin(fit_index, dae_validation_index)]
    dae, epoch = fit_dae(dae_fit, dae_validation, binary, args, seed + 200, device)
    latent_fit = dae_embeddings(dae, padel_fit, args.batch_size, device)
    latent_target = dae_embeddings(dae, padel_target, args.batch_size, device)
    result[f"padel_dae{args.dae_latent}_svc"] = probability_svc(latent_fit, labels[fit_index], latent_target, seed + 201)
    del dae
    if device.type == "cuda":
        torch.cuda.empty_cache()

    result["molformer_enet"] = probability_enet(molformer[fit_index], labels[fit_index], molformer[target_index], seed + 300)
    for components in args.pca_components:
        result[f"molformer_pca{components}_svc"] = pca_svc(molformer[fit_index], labels[fit_index], molformer[target_index], components, seed + 400 + components)
    for pooling, values in mol2vec.items():
        result[f"mol2vec_{pooling}_enet"] = probability_enet(values[fit_index], labels[fit_index], values[target_index], seed + 500)
        result[f"mol2vec_{pooling}_svc"] = probability_svc(values[fit_index], labels[fit_index], values[target_index], seed + 600)
    return result, epoch


def rank_mean(predictions: np.ndarray) -> np.ndarray:
    return pd.DataFrame(predictions).rank(pct=True).to_numpy().mean(axis=1)


def convex_fusion_weights(predictions: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Fit non-negative probability weights summing to one from inner OOF only."""
    def objective(weights: np.ndarray) -> float:
        probability = np.clip(predictions @ weights, 1e-6, 1 - 1e-6)
        return float(-(labels * np.log(probability) + (1 - labels) * np.log1p(-probability)).mean())

    dimensions = predictions.shape[1]
    result = minimize(
        objective, x0=np.full(dimensions, 1 / dimensions), method="SLSQP",
        bounds=[(0.0, 1.0)] * dimensions,
        constraints={"type": "eq", "fun": lambda weights: weights.sum() - 1.0},
        options={"maxiter": 1000, "ftol": 1e-10},
    )
    if not result.success:
        raise RuntimeError(f"Convex fusion optimization failed: {result.message}")
    return np.asarray(result.x, dtype=float)


def main() -> None:
    args = parse_args()
    if args.inner_folds < 2 or not 0 <= args.dae_mask_rate < 1:
        raise ValueError("Require --inner-folds >= 2 and 0 <= --dae-mask-rate < 1")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device))
    dataframe = pd.read_csv(project_path(args.data)).reset_index(names="row_index")
    train_index, test_index = read_split(dataframe, project_path(args.splits))
    feature_columns = [column for column in dataframe.columns if column not in META and pd.api.types.is_numeric_dtype(dataframe[column])]
    labels = dataframe["label"].to_numpy(dtype=int)
    padel = dataframe[feature_columns].to_numpy(dtype=np.float32, copy=True)
    molformer = load_embeddings(project_path(args.embedding), dataframe["mol_id"])
    mol2vec = {
        "mean": load_embeddings(project_path(args.mol2vec), dataframe["mol_id"], "mean_embeddings"),
        "sum": load_embeddings(project_path(args.mol2vec), dataframe["mol_id"], "sum_embeddings"),
    }
    print("Building Morgan1024+MACCS166...", flush=True)
    morgan = make_morgan_maccs(dataframe["canon"].astype(str).tolist())
    print(f"Fixed 80/20 representation study | n={len(labels)} train={len(train_index)} test={len(test_index)} PaDEL={padel.shape[1]} MoLFormer={molformer.shape[1]} Mol2vec={mol2vec['mean'].shape[1]} device={device}", flush=True)

    inner = StratifiedKFold(n_splits=args.inner_folds, shuffle=True, random_state=args.seed)
    base_names = ["padel_xgb", "morgan_xgb"] + [f"padel_pca{item}_svc" for item in args.pca_components] + [f"padel_dae{args.dae_latent}_svc", "molformer_enet"] + [f"molformer_pca{item}_svc" for item in args.pca_components] + ["mol2vec_mean_enet", "mol2vec_mean_svc", "mol2vec_sum_enet", "mol2vec_sum_svc"]
    inner_oof = {name: np.full(len(train_index), np.nan) for name in base_names}
    inner_rows: list[dict[str, float | int | str]] = []
    for fold, (relative_fit, relative_validation) in enumerate(inner.split(train_index, labels[train_index]), start=1):
        fit_index, validation_index = train_index[relative_fit], train_index[relative_validation]
        predictions, dae_epoch = fold_predictions(fit_index, validation_index, padel, morgan, molformer, mol2vec, labels, args, args.seed + fold * 1000, device, validation_index)
        for name, values in predictions.items():
            inner_oof[name][relative_validation] = values
            inner_rows.append({"fold": fold, "model": name, "validation_auc": float(roc_auc_score(labels[validation_index], values)), "dae_best_epoch": dae_epoch if name.startswith("padel_dae") else np.nan})
        print(f"inner_fold={fold} " + " ".join(f"{name}={roc_auc_score(labels[validation_index], values):.4f}" for name, values in predictions.items()), flush=True)
    if any(np.isnan(values).any() for values in inner_oof.values()):
        raise RuntimeError("Inner OOF predictions are incomplete")
    oof_matrix = np.column_stack([inner_oof[name] for name in base_names])
    stacker = LogisticRegression(C=0.1, solver="lbfgs", max_iter=2000, random_state=args.seed).fit(oof_matrix, labels[train_index])
    elastic_stacker = LogisticRegression(penalty="elasticnet", l1_ratio=0.2, C=0.1, solver="saga", max_iter=5000, random_state=args.seed).fit(oof_matrix, labels[train_index])
    oof_auc = np.asarray([roc_auc_score(labels[train_index], inner_oof[name]) for name in base_names])
    auc_weights = np.maximum(oof_auc - 0.5, 0.0)
    auc_weights /= auc_weights.sum()
    convex_all_weights = convex_fusion_weights(oof_matrix, labels[train_index])
    sparse_top_index = np.argsort(-oof_auc)[:4]
    convex_top4_weights = convex_fusion_weights(oof_matrix[:, sparse_top_index], labels[train_index])
    oof_fusions = {
        "mean_structural": oof_matrix[:, :2].mean(axis=1), "mean_all": oof_matrix.mean(axis=1),
        "rank_mean_all": rank_mean(oof_matrix), "inner_auc_weighted": oof_matrix @ auc_weights,
        "convex_all": oof_matrix @ convex_all_weights,
        "convex_top4": oof_matrix[:, sparse_top_index] @ convex_top4_weights,
        "logistic_stack": stacker.predict_proba(oof_matrix)[:, 1],
        "elasticnet_stack": elastic_stacker.predict_proba(oof_matrix)[:, 1],
    }
    print("Inner OOF AUC: " + "; ".join(f"{name}={roc_auc_score(labels[train_index], values):.4f}" for name, values in oof_fusions.items()), flush=True)

    # Final refit uses all fixed-train labels.  The DAE gets a train-only 10% split solely for reconstruction early stopping.
    dae_split = StratifiedShuffleSplit(n_splits=1, test_size=0.10, random_state=args.seed + 999)
    final_fit_relative, dae_validation_relative = next(dae_split.split(train_index, labels[train_index]))
    final_fit, dae_validation = train_index[final_fit_relative], train_index[dae_validation_relative]
    final_predictions, final_dae_epoch = fold_predictions(train_index, test_index, padel, morgan, molformer, mol2vec, labels, args, args.seed + 9999, device, dae_validation)
    test_matrix = np.column_stack([final_predictions[name] for name in base_names])
    test_predictions = {
        **final_predictions, "mean_structural": test_matrix[:, :2].mean(axis=1), "mean_all": test_matrix.mean(axis=1),
        "rank_mean_all": rank_mean(test_matrix), "inner_auc_weighted": test_matrix @ auc_weights,
        "convex_all": test_matrix @ convex_all_weights,
        "convex_top4": test_matrix[:, sparse_top_index] @ convex_top4_weights,
        "logistic_stack": stacker.predict_proba(test_matrix)[:, 1], "elasticnet_stack": elastic_stacker.predict_proba(test_matrix)[:, 1],
    }
    metrics = {name: float(roc_auc_score(labels[test_index], values)) for name, values in test_predictions.items()}
    for name, value in metrics.items():
        print(f"test {name}: AUC={value:.4f}", flush=True)

    output_dir = project_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(inner_rows).to_csv(output_dir / "inner_fold_results.csv", index=False)
    oof_frame = pd.DataFrame({"mol_id": dataframe.iloc[train_index]["mol_id"].to_numpy(), "label": labels[train_index]})
    for name, values in inner_oof.items(): oof_frame[f"oof_{name}"] = values
    for name, values in oof_fusions.items(): oof_frame[f"oof_{name}"] = values
    oof_frame.to_csv(output_dir / "inner_oof_predictions.csv", index=False)
    test_frame = pd.DataFrame({"mol_id": dataframe.iloc[test_index]["mol_id"].to_numpy(), "label": labels[test_index]})
    for name, values in test_predictions.items(): test_frame[f"test_{name}"] = values
    test_frame.to_csv(output_dir / "test_predictions.csv", index=False)
    summary = {
        "model": "Fixed 80/20 PaDEL DAE + MoLFormer random-SMILES + late fusion",
        "data": str(project_path(args.data).relative_to(PROJECT_ROOT)), "embedding": str(project_path(args.embedding).relative_to(PROJECT_ROOT)),
        "mol2vec": str(project_path(args.mol2vec).relative_to(PROJECT_ROOT)),
        "split_file": str(project_path(args.splits).relative_to(PROJECT_ROOT)), "n_compounds": int(len(labels)),
        "n_train": int(len(train_index)), "n_test": int(len(test_index)), "n_padel_features": int(len(feature_columns)),
        "n_molformer_features": int(molformer.shape[1]), "n_mol2vec_features": int(mol2vec["mean"].shape[1]), "base_models": base_names,
        "inner_auc_weights": {name: float(weight) for name, weight in zip(base_names, auc_weights, strict=True)},
        "convex_all_weights": {name: float(weight) for name, weight in zip(base_names, convex_all_weights, strict=True)},
        "convex_top4_models": [base_names[item] for item in sparse_top_index],
        "convex_top4_weights": {base_names[item]: float(weight) for item, weight in zip(sparse_top_index, convex_top4_weights, strict=True)},
        "inner_oof_auc": {name: float(roc_auc_score(labels[train_index], values)) for name, values in {**inner_oof, **oof_fusions}.items()},
        "test_auc": metrics, "final_dae_best_epoch": final_dae_epoch, "parameters": vars(args),
        "protocol": "Fixed stratified 80/20. Base model OOF predictions and logistic stacker fit only on the 80% train partition; final models predict the 20% test once.",
        "warning": "The fixed test split was previously used for another experiment, so these test AUC values are exploratory and must not be presented as an independent final benchmark.",
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
