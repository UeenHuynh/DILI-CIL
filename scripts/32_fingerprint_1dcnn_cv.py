"""Evaluate a 1D-CNN on Morgan-1024 + MACCS-166 fingerprints without leakage.

This is a controlled reproduction of the *fingerprint convolution* idea in
Wang et al., not a molecular graph model: adjacent fingerprint bits have no
chemical neighbourhood meaning.  It is included as a representation baseline,
with the same frozen outer folds as the XGBoost experiments.  For every outer
fold, the inner validation split alone selects the checkpoint; the outer test
fold is used exactly once for final probabilities.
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
from rdkit import Chem, DataStructs
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]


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


def bit_array(fingerprint, n_bits: int) -> np.ndarray:
    result = np.zeros(n_bits, dtype=np.float32)
    DataStructs.ConvertToNumpyArray(fingerprint, result)
    return result


def make_fingerprints(smiles: list[str]) -> np.ndarray:
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
    rows: list[np.ndarray] = []
    for row_index, value in enumerate(smiles):
        molecule = Chem.MolFromSmiles(value)
        if molecule is None:
            raise ValueError(f"Invalid SMILES at row {row_index}: {value!r}")
        morgan = bit_array(generator.GetFingerprint(molecule), 1024)
        # RDKit MACCS bit zero is unused, so use the 166 informative bits.
        maccs = bit_array(MACCSkeys.GenMACCSKeys(molecule), 167)[1:]
        rows.append(np.concatenate([morgan, maccs]))
    return np.asarray(rows, dtype=np.float32)


class FingerprintCNN(nn.Module):
    """Small CNN used only on binary fingerprint positions."""

    def __init__(self, channels: int, dropout: float) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(1, channels, kernel_size=7, padding=3),
            nn.BatchNorm1d(channels),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            nn.Conv1d(channels, channels, kernel_size=5, padding=2),
            nn.BatchNorm1d(channels),
            nn.ReLU(),
            nn.AdaptiveMaxPool1d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(channels, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(features.unsqueeze(1))).squeeze(1)


def loader(features: np.ndarray, labels: np.ndarray | None, batch_size: int, shuffle: bool = False) -> DataLoader:
    tensors: tuple[torch.Tensor, ...] = (torch.from_numpy(features.astype(np.float32, copy=False)),)
    if labels is not None:
        tensors += (torch.from_numpy(labels.astype(np.float32, copy=False)),)
    return DataLoader(TensorDataset(*tensors), batch_size=batch_size, shuffle=shuffle)


@torch.no_grad()
def predict(model: nn.Module, features: np.ndarray, batch_size: int, device: torch.device) -> np.ndarray:
    model.eval()
    chunks: list[np.ndarray] = []
    for (batch,) in loader(features, None, batch_size):
        chunks.append(torch.sigmoid(model(batch.to(device))).cpu().numpy())
    return np.concatenate(chunks)


def fit_fold(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_validation: np.ndarray,
    y_validation: np.ndarray,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[nn.Module, int, float]:
    model = FingerprintCNN(args.channels, args.dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    loss_function = nn.BCEWithLogitsLoss()
    best_state: dict[str, torch.Tensor] | None = None
    best_auc, best_epoch, patience_left = -np.inf, 0, args.patience
    for epoch in range(1, args.epochs + 1):
        model.train()
        for batch_features, batch_labels in loader(x_train, y_train, args.batch_size, shuffle=True):
            optimizer.zero_grad()
            loss = loss_function(model(batch_features.to(device)), batch_labels.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        validation_auc = roc_auc_score(y_validation, predict(model, x_validation, args.batch_size, device))
        if validation_auc > best_auc + 1e-8:
            best_auc, best_epoch = validation_auc, epoch
            best_state = copy.deepcopy(model.state_dict())
            patience_left = args.patience
        else:
            patience_left -= 1
            if patience_left == 0:
                break
    assert best_state is not None
    model.load_state_dict(best_state)
    return model, best_epoch, float(best_auc)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="features/merged_dili_padel_fingerprints_16092_ml_ready.csv")
    parser.add_argument("--splits", default="data/splits/random_cv5_seed42.csv")
    parser.add_argument("--output-dir", default="manuscript/experiments/fingerprint_1dcnn_cv")
    parser.add_argument("--smiles-col", default="canon")
    parser.add_argument("--label-col", default="label")
    parser.add_argument("--id-col", default="mol_id")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-fraction", type=float, default=0.15)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--channels", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.30)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    return parser.parse_args()


def validate_folds(dataframe: pd.DataFrame, splits: pd.DataFrame, args: argparse.Namespace) -> np.ndarray:
    expected = {"row_index", "mol_id", "label", "fold"}
    if set(splits.columns) != expected:
        raise ValueError("Split file must contain row_index,mol_id,label,fold from script 16")
    identity = dataframe[["row_index", args.id_col, args.label_col]].rename(
        columns={args.id_col: "mol_id_data", args.label_col: "label_data"}
    ).merge(
        splits.rename(columns={"mol_id": "mol_id_split", "label": "label_split"}),
        on="row_index", how="outer", indicator=True,
    )
    if len(identity) != len(dataframe) or not (identity["_merge"] == "both").all():
        raise ValueError("Split rows do not match the input data")
    if not (identity["mol_id_data"] == identity["mol_id_split"]).all() or not (
        identity["label_data"] == identity["label_split"]
    ).all():
        raise ValueError("Input identity or labels differ from the frozen split file")
    return splits.sort_values("row_index")["fold"].to_numpy()


def main() -> None:
    args = parse_args()
    if not 0 < args.validation_fraction < 1:
        raise ValueError("--validation-fraction must be between 0 and 1")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda was requested but CUDA is unavailable")
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device)
    )
    required = [args.id_col, args.smiles_col, args.label_col]
    try:
        dataframe = pd.read_csv(project_path(args.data), usecols=required).reset_index(names="row_index")
    except ValueError as error:
        raise ValueError(f"Input must contain required columns: {required}") from error
    splits = pd.read_csv(project_path(args.splits))
    folds = validate_folds(dataframe, splits, args)
    fingerprints = make_fingerprints(dataframe[args.smiles_col].astype(str).tolist())
    labels = dataframe[args.label_col].astype(int).to_numpy()
    output_dir = project_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Fingerprint 1D-CNN | n={len(labels)} bits={fingerprints.shape[1]} device={device}", flush=True)

    oof = np.full(len(labels), np.nan, dtype=float)
    rows: list[dict[str, float | int]] = []
    for fold in sorted(np.unique(folds)):
        outer_train, outer_test = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
        inner = StratifiedShuffleSplit(
            n_splits=1, test_size=args.validation_fraction, random_state=args.seed + int(fold)
        )
        train_relative, validation_relative = next(inner.split(fingerprints[outer_train], labels[outer_train]))
        train_index, validation_index = outer_train[train_relative], outer_train[validation_relative]
        set_seed(args.seed + int(fold))
        model, epoch, validation_auc = fit_fold(
            fingerprints[train_index], labels[train_index], fingerprints[validation_index], labels[validation_index], args, device
        )
        oof[outer_test] = predict(model, fingerprints[outer_test], args.batch_size, device)
        test_auc = float(roc_auc_score(labels[outer_test], oof[outer_test]))
        rows.append({
            "fold": int(fold), "n_train": len(train_index), "n_validation": len(validation_index), "n_test": len(outer_test),
            "best_epoch": epoch, "validation_auc": validation_auc, "test_auc": test_auc,
        })
        print(f"fold={fold} epoch={epoch} validation_auc={validation_auc:.4f} test_auc={test_auc:.4f}", flush=True)

    fold_results = pd.DataFrame(rows)
    fold_results.to_csv(output_dir / "fold_results.csv", index=False)
    pd.DataFrame({"mol_id": dataframe[args.id_col], "label": labels, "fold": folds, "oof_fingerprint_1dcnn": oof}).to_csv(
        output_dir / "oof_predictions.csv", index=False
    )
    summary = {
        "model": "1D-CNN Morgan1024+MACCS166",
        "split_file": str(project_path(args.splits).relative_to(PROJECT_ROOT)),
        "n_compounds": int(len(labels)), "n_features": int(fingerprints.shape[1]),
        "auc_mean": float(fold_results.test_auc.mean()), "auc_std": float(fold_results.test_auc.std(ddof=0)),
        "oof_auc": float(roc_auc_score(labels, oof)), "parameters": vars(args),
        "evaluation_protocol": "Frozen outer CV; checkpoint selected only by a stratified inner validation split from outer training data.",
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
