"""Fair multi-view ensemble on the merged DILI set after vLess/Ambiguous removal.

The four base learners are PaDEL-XGBoost, RDKit Morgan(1024)+MACCS(166)
XGBoost, an attention GRU over SMILES, and a PaDEL MLP with a 128-dimensional
bottleneck.  For every frozen outer fold, a stratified validation split from
the outer training data is used for neural early stopping and for the logistic
stacker.  The outer test fold is scored exactly once and never selects an
epoch, a hyperparameter, or an ensemble weight.

This is deliberately a compact first ensemble experiment.  It keeps every
compound in the filtered 1,953-row dataset; feature transformations are fit
only on the fitting part of each outer fold.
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
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
from xgboost import XGBClassifier


PROJECT_ROOT = Path(__file__).resolve().parents[1]
METADATA_COLUMNS = {
    "canon", "label", "sources", "fda_verified", "label_before_fda_fix",
    "fda_corrected", "smiles_corrected", "mol_id",
}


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
    parser.add_argument("--splits", default="data/splits/merged_without_fda_vless_ambiguous_cv5_seed42.csv")
    parser.add_argument("--output-dir", default="manuscript/experiments/fair_multiview_ensemble_cv")
    parser.add_argument("--smiles-col", default="canon")
    parser.add_argument("--label-col", default="label")
    parser.add_argument("--id-col", default="mol_id")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-fraction", type=float, default=0.15)
    parser.add_argument("--xgb-estimators", type=int, default=500)
    parser.add_argument("--xgb-depth", type=int, default=6)
    parser.add_argument("--xgb-learning-rate", type=float, default=0.05)
    parser.add_argument("--xgb-n-jobs", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--mlp-hidden", type=int, default=512)
    parser.add_argument("--mlp-latent", type=int, default=128)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    return parser.parse_args()


def validate_folds(dataframe: pd.DataFrame, splits: pd.DataFrame, args: argparse.Namespace) -> np.ndarray:
    required = {"row_index", "mol_id", "label", "fold"}
    if set(splits.columns) != required:
        raise ValueError("Split file must have exactly row_index,mol_id,label,fold")
    joined = dataframe[["row_index", args.id_col, args.label_col]].rename(
        columns={args.id_col: "mol_id_data", args.label_col: "label_data"}
    ).merge(
        splits.rename(columns={"mol_id": "mol_id_split", "label": "label_split"}),
        on="row_index", how="outer", indicator=True,
    )
    if len(joined) != len(dataframe) or not (joined["_merge"] == "both").all():
        raise ValueError("Input data and split file have different rows")
    if not (joined["mol_id_data"] == joined["mol_id_split"]).all() or not (
        joined["label_data"] == joined["label_split"]
    ).all():
        raise ValueError("Input identity or labels differ from frozen split file")
    return splits.sort_values("row_index")["fold"].to_numpy(dtype=int)


def make_morgan_maccs(smiles: list[str]) -> np.ndarray:
    """Compute a 1,190-bit RDKit representation once; it contains no labels."""
    RDLogger.DisableLog("rdApp.warning")
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
    matrix = np.zeros((len(smiles), 1190), dtype=np.float32)
    for index, value in enumerate(smiles):
        molecule = Chem.MolFromSmiles(value)
        if molecule is None:
            raise ValueError(f"Invalid SMILES at row {index}: {value!r}")
        morgan = np.zeros(1024, dtype=np.int8)
        maccs = np.zeros(166, dtype=np.int8)
        DataStructs.ConvertToNumpyArray(generator.GetFingerprint(molecule), morgan)
        DataStructs.ConvertToNumpyArray(MACCSkeys.GenMACCSKeys(molecule), maccs)
        matrix[index] = np.concatenate((morgan, maccs[1:]))
    return matrix


def build_vocab(smiles: list[str]) -> dict[str, int]:
    characters = sorted({character for value in smiles for character in value})
    return {character: index for index, character in enumerate(["<pad>", "<unk>"] + characters)}


def encode_smiles(smiles: list[str], vocabulary: dict[str, int], max_length: int = 150) -> np.ndarray:
    output = np.zeros((len(smiles), max_length), dtype=np.int64)
    unknown = vocabulary["<unk>"]
    for row, value in enumerate(smiles):
        tokens = [vocabulary.get(character, unknown) for character in value[:max_length]]
        output[row, :len(tokens)] = tokens
    return output


class BahdanauAttention(nn.Module):
    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.projection = nn.Linear(hidden_dim, hidden_dim)
        self.score = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        scores = self.score(torch.tanh(self.projection(values))).squeeze(-1)
        # -1e9 overflows under CUDA float16 autocast.  Use the lowest finite
        # value of the active dtype instead, which has the same softmax effect.
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
        weights = torch.softmax(scores, dim=1).unsqueeze(-1)
        return (values * weights).sum(dim=1)


class AttRNN(nn.Module):
    def __init__(self, vocabulary_size: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocabulary_size, 64, padding_idx=0)
        self.gru = nn.GRU(64, 128, batch_first=True, bidirectional=True)
        self.attention = BahdanauAttention(256)
        self.dropout = nn.Dropout(0.3)
        self.output = nn.Linear(256, 1)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        mask = tokens != 0
        states, _ = self.gru(self.embedding(tokens))
        return self.output(self.dropout(self.attention(states, mask))).squeeze(1)


class PaDELMLP(nn.Module):
    """Classifier with a compact learned PaDEL representation (not an AE)."""
    def __init__(self, dimensions: int, hidden: int, latent: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(dimensions, hidden), nn.BatchNorm1d(hidden), nn.ReLU(), nn.Dropout(0.35),
            nn.Linear(hidden, latent), nn.BatchNorm1d(latent), nn.ReLU(), nn.Dropout(0.20),
            nn.Linear(latent, 1),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.network(values).squeeze(1)


def loader(features: np.ndarray, labels: np.ndarray | None, batch_size: int, shuffle: bool) -> DataLoader:
    tensors: tuple[torch.Tensor, ...] = (torch.from_numpy(features),)
    if labels is not None:
        tensors += (torch.from_numpy(labels.astype(np.float32, copy=False)),)
    return DataLoader(
        TensorDataset(*tensors), batch_size=batch_size, shuffle=shuffle,
        pin_memory=torch.cuda.is_available(), num_workers=0,
    )


@torch.no_grad()
def predict_neural(model: nn.Module, features: np.ndarray, labels: np.ndarray, batch_size: int, device: torch.device) -> tuple[float, np.ndarray]:
    model.eval()
    criterion = nn.BCEWithLogitsLoss(reduction="sum")
    total_loss, outputs = 0.0, []
    for batch_features, batch_labels in loader(features, labels, batch_size, shuffle=False):
        logits = model(batch_features.to(device, non_blocking=True))
        total_loss += float(criterion(logits, batch_labels.to(device, non_blocking=True)).item())
        outputs.append(torch.sigmoid(logits).cpu().numpy())
    return total_loss / len(labels), np.concatenate(outputs)


def fit_neural(
    model: nn.Module,
    train_features: np.ndarray,
    train_labels: np.ndarray,
    validation_features: np.ndarray,
    validation_labels: np.ndarray,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[nn.Module, int, float]:
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    best_state: dict[str, torch.Tensor] | None = None
    best_loss, best_epoch, patience_left = np.inf, 0, args.patience
    for epoch in range(1, args.epochs + 1):
        model.train()
        for batch_features, batch_labels in loader(train_features, train_labels, args.batch_size, shuffle=True):
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                loss = criterion(model(batch_features.to(device, non_blocking=True)), batch_labels.to(device, non_blocking=True))
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        validation_loss, _ = predict_neural(model, validation_features, validation_labels, args.batch_size, device)
        if validation_loss < best_loss - 1e-8:
            best_loss, best_epoch = validation_loss, epoch
            best_state = copy.deepcopy(model.state_dict())
            patience_left = args.patience
        else:
            patience_left -= 1
            if patience_left == 0:
                break
    assert best_state is not None
    model.load_state_dict(best_state)
    return model, best_epoch, float(best_loss)


def fit_xgb(train_x: np.ndarray, train_y: np.ndarray, args: argparse.Namespace, seed: int) -> XGBClassifier:
    model = XGBClassifier(
        objective="binary:logistic", eval_metric="logloss", n_estimators=args.xgb_estimators,
        max_depth=args.xgb_depth, learning_rate=args.xgb_learning_rate, subsample=0.8,
        colsample_bytree=0.5, min_child_weight=1, reg_lambda=1.0, random_state=seed,
        n_jobs=args.xgb_n_jobs, tree_method="hist", verbosity=0,
    )
    model.fit(train_x, train_y)
    return model


def safe_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    return float(roc_auc_score(labels, scores))


def main() -> None:
    args = parse_args()
    if not 0 < args.validation_fraction < 0.5:
        raise ValueError("--validation-fraction must be in (0, 0.5)")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device))
    required = [args.id_col, args.smiles_col, args.label_col]
    dataframe = pd.read_csv(project_path(args.data), usecols=lambda name: name in required or name not in METADATA_COLUMNS)
    dataframe = dataframe.reset_index(names="row_index")
    folds = validate_folds(dataframe, pd.read_csv(project_path(args.splits)), args)
    padel_columns = [column for column in dataframe.columns if column not in METADATA_COLUMNS | {"row_index"} and pd.api.types.is_numeric_dtype(dataframe[column])]
    if not padel_columns:
        raise ValueError("No numeric PaDEL columns found")
    padel = dataframe[padel_columns].to_numpy(dtype=np.float32, copy=True)
    labels = dataframe[args.label_col].to_numpy(dtype=np.int64)
    smiles = dataframe[args.smiles_col].astype(str).tolist()
    print(f"Building Morgan1024+MACCS166 for {len(smiles)} compounds...", flush=True)
    morgan_maccs = make_morgan_maccs(smiles)
    print(f"Fair multi-view ensemble | n={len(labels)} PaDEL={padel.shape[1]} Morgan+MACCS={morgan_maccs.shape[1]} device={device}", flush=True)

    model_names = ["padel_xgb", "morgan_maccs_xgb", "attrnn", "padel_mlp", "equal_mean", "logistic_stack"]
    oof = {name: np.full(len(labels), np.nan, dtype=float) for name in model_names}
    rows: list[dict[str, float | int]] = []
    for fold in sorted(np.unique(folds)):
        outer_train = np.flatnonzero(folds != fold)
        outer_test = np.flatnonzero(folds == fold)
        split = StratifiedShuffleSplit(n_splits=1, test_size=args.validation_fraction, random_state=args.seed + int(fold))
        train_relative, validation_relative = next(split.split(np.zeros(len(outer_train)), labels[outer_train]))
        fit_index, validation_index = outer_train[train_relative], outer_train[validation_relative]
        set_seed(args.seed + int(fold))

        # Train-only median imputation and scaling for the PaDEL neural view.
        imputer = SimpleImputer(strategy="median")
        scaler = StandardScaler()
        padel_fit = scaler.fit_transform(imputer.fit_transform(padel[fit_index])).astype(np.float32)
        padel_validation = scaler.transform(imputer.transform(padel[validation_index])).astype(np.float32)
        padel_test = scaler.transform(imputer.transform(padel[outer_test])).astype(np.float32)

        padel_xgb = fit_xgb(padel[fit_index], labels[fit_index], args, args.seed + int(fold))
        morgan_xgb = fit_xgb(morgan_maccs[fit_index], labels[fit_index], args, args.seed + 100 + int(fold))
        val_padel_xgb = padel_xgb.predict_proba(padel[validation_index])[:, 1]
        test_padel_xgb = padel_xgb.predict_proba(padel[outer_test])[:, 1]
        val_morgan_xgb = morgan_xgb.predict_proba(morgan_maccs[validation_index])[:, 1]
        test_morgan_xgb = morgan_xgb.predict_proba(morgan_maccs[outer_test])[:, 1]

        vocabulary = build_vocab([smiles[index] for index in fit_index])
        token_fit = encode_smiles([smiles[index] for index in fit_index], vocabulary)
        token_validation = encode_smiles([smiles[index] for index in validation_index], vocabulary)
        token_test = encode_smiles([smiles[index] for index in outer_test], vocabulary)
        attrnn, attrnn_epoch, attrnn_loss = fit_neural(
            AttRNN(len(vocabulary)), token_fit, labels[fit_index], token_validation, labels[validation_index], args, device
        )
        _, val_attrnn = predict_neural(attrnn, token_validation, labels[validation_index], args.batch_size, device)
        _, test_attrnn = predict_neural(attrnn, token_test, labels[outer_test], args.batch_size, device)
        del attrnn
        if device.type == "cuda":
            torch.cuda.empty_cache()

        mlp, mlp_epoch, mlp_loss = fit_neural(
            PaDELMLP(len(padel_columns), args.mlp_hidden, args.mlp_latent), padel_fit, labels[fit_index],
            padel_validation, labels[validation_index], args, device,
        )
        _, val_mlp = predict_neural(mlp, padel_validation, labels[validation_index], args.batch_size, device)
        _, test_mlp = predict_neural(mlp, padel_test, labels[outer_test], args.batch_size, device)
        del mlp
        if device.type == "cuda":
            torch.cuda.empty_cache()

        validation_predictions = np.column_stack([val_padel_xgb, val_morgan_xgb, val_attrnn, val_mlp])
        test_predictions = np.column_stack([test_padel_xgb, test_morgan_xgb, test_attrnn, test_mlp])
        # This meta-model only sees the held-out validation portion of this outer train fold.
        stacker = LogisticRegression(C=0.1, solver="lbfgs", max_iter=1000, random_state=args.seed + int(fold))
        stacker.fit(validation_predictions, labels[validation_index])
        predictions = {
            "padel_xgb": test_padel_xgb,
            "morgan_maccs_xgb": test_morgan_xgb,
            "attrnn": test_attrnn,
            "padel_mlp": test_mlp,
            "equal_mean": test_predictions.mean(axis=1),
            "logistic_stack": stacker.predict_proba(test_predictions)[:, 1],
        }
        for name, values in predictions.items():
            oof[name][outer_test] = values
        row: dict[str, float | int] = {
            "fold": int(fold), "n_fit": len(fit_index), "n_validation": len(validation_index), "n_test": len(outer_test),
            "attrnn_best_epoch": attrnn_epoch, "attrnn_validation_loss": attrnn_loss,
            "padel_mlp_best_epoch": mlp_epoch, "padel_mlp_validation_loss": mlp_loss,
        }
        row.update({f"{name}_test_auc": safe_auc(labels[outer_test], values) for name, values in predictions.items()})
        rows.append(row)
        print(
            f"fold={fold} PaDEL={row['padel_xgb_test_auc']:.4f} Morgan={row['morgan_maccs_xgb_test_auc']:.4f} "
            f"AttRNN={row['attrnn_test_auc']:.4f} MLP={row['padel_mlp_test_auc']:.4f} stack={row['logistic_stack_test_auc']:.4f} "
            f"(epochs: RNN={attrnn_epoch}, MLP={mlp_epoch})", flush=True,
        )

    output_dir = project_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results = pd.DataFrame(rows)
    results.to_csv(output_dir / "fold_results.csv", index=False)
    prediction_frame = dataframe[[args.id_col, args.label_col]].copy()
    prediction_frame["fold"] = folds
    for name, values in oof.items():
        prediction_frame[f"oof_{name}"] = values
    prediction_frame.to_csv(output_dir / "oof_predictions.csv", index=False)
    summary = {
        "model": "Fair PaDEL-XGB + Morgan/MACCS-XGB + AttRNN + PaDEL-MLP ensemble",
        "split_file": str(project_path(args.splits).relative_to(PROJECT_ROOT)),
        "n_compounds": int(len(labels)), "n_padel_features": int(len(padel_columns)),
        "metrics": {
            name: {"auc_mean": float(results[f"{name}_test_auc"].mean()), "auc_std": float(results[f"{name}_test_auc"].std(ddof=0)), "oof_auc": safe_auc(labels, values)}
            for name, values in oof.items()
        },
        "parameters": vars(args),
        "evaluation_protocol": "Frozen outer CV. Imputer/scaler/vocabulary fit on outer-fit subset only; neural checkpoints and logistic stacker fit from the validation subset of outer train only; outer test is predicted once.",
        "note": "PaDEL-MLP is a supervised bottleneck classifier. A denoising autoencoder is intentionally deferred until this simpler neural view demonstrates signal.",
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
