"""Fair CV implementation of Nguyen-Vo et al. (ACS Omega 2020) MFE-CNN.

Faithful representation: a Morgan-2048/radius-2 fingerprint is converted to
the sorted sequence of *present* bit indexes, padded to 220 positions; indexes
are learned as 220-dimensional embeddings; Conv2D uses 4,096 filters of size
5 x 220 followed by global max pooling and 4096/512/256 dense layers.

Unlike the paper's repeated independent-test comparisons, checkpoint selection
uses validation loss inside each frozen outer training fold only. The outer
test fold is predicted once and is never used to select an epoch.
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
from rdkit.Chem import rdFingerprintGenerator
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="features/merged_dili_without_fda_vless_ambiguous_padel_16092.csv")
    parser.add_argument("--splits", default="data/splits/merged_without_fda_vless_ambiguous_cv5_seed42.csv")
    parser.add_argument("--output-dir", default="manuscript/experiments/mfe_cnn_fair_cv")
    parser.add_argument("--smiles-col", default="canon")
    parser.add_argument("--label-col", default="label")
    parser.add_argument("--id-col", default="mol_id")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--validation-fraction", type=float, default=0.15)
    parser.add_argument("--epochs", type=int, default=20, help="Paper default maximum.")
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=0.0025)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--fingerprint-bits", type=int, default=2048)
    parser.add_argument("--max-tokens", type=int, default=220)
    parser.add_argument("--embedding-dim", type=int, default=220)
    parser.add_argument("--conv-filters", type=int, default=4096)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    return parser.parse_args()


def validate_folds(dataframe: pd.DataFrame, splits: pd.DataFrame, args: argparse.Namespace) -> np.ndarray:
    expected = {"row_index", "mol_id", "label", "fold"}
    if set(splits.columns) != expected:
        raise ValueError("Split file must contain row_index,mol_id,label,fold")
    identity = dataframe[["row_index", args.id_col, args.label_col]].rename(
        columns={args.id_col: "mol_id_data", args.label_col: "label_data"}
    ).merge(
        splits.rename(columns={"mol_id": "mol_id_split", "label": "label_split"}),
        on="row_index", how="outer", indicator=True,
    )
    if len(identity) != len(dataframe) or not (identity["_merge"] == "both").all():
        raise ValueError("Split rows do not match input data")
    if not (identity["mol_id_data"] == identity["mol_id_split"]).all() or not (
        identity["label_data"] == identity["label_split"]
    ).all():
        raise ValueError("Input identity or labels differ from frozen splits")
    return splits.sort_values("row_index")["fold"].to_numpy()


def load_or_create_folds(dataframe: pd.DataFrame, args: argparse.Namespace) -> tuple[np.ndarray, bool]:
    """Load frozen folds, or deterministically reconstruct a missing fold file.

    The reconstruction is only a convenience for missing derived artefacts: it
    uses the declared seed and stratified K-fold, writes the exact row identity
    beside the dataset, and remains subject to the same validation checks on
    later runs.
    """
    split_path = project_path(args.splits)
    if split_path.exists():
        return validate_folds(dataframe, pd.read_csv(split_path), args), False

    labels = dataframe[args.label_col].astype(int).to_numpy()
    if args.folds < 2 or np.bincount(labels).min() < args.folds:
        raise ValueError("--folds must be at least 2 and no greater than the smallest class count")
    generated = np.empty(len(dataframe), dtype=int)
    splitter = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    for fold, (_, test_index) in enumerate(splitter.split(np.zeros(len(labels)), labels), start=1):
        generated[test_index] = fold
    split_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "row_index": dataframe["row_index"],
        "mol_id": dataframe[args.id_col],
        "label": labels,
        "fold": generated,
    }).to_csv(split_path, index=False)
    print(f"Created missing frozen split: {split_path.relative_to(PROJECT_ROOT)}", flush=True)
    return validate_folds(dataframe, pd.read_csv(split_path), args), True


def active_bit_sequences(smiles: list[str], bits: int, max_tokens: int) -> tuple[np.ndarray, int]:
    """Return 1-based present-bit indexes; zero is reserved for padding."""
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=bits)
    rows: list[np.ndarray] = []
    longest = 0
    for row_index, value in enumerate(smiles):
        molecule = Chem.MolFromSmiles(value)
        if molecule is None:
            raise ValueError(f"Invalid SMILES at row {row_index}: {value!r}")
        array = np.zeros(bits, dtype=np.int8)
        DataStructs.ConvertToNumpyArray(generator.GetFingerprint(molecule), array)
        present = np.flatnonzero(array).astype(np.int64) + 1
        longest = max(longest, len(present))
        if len(present) > max_tokens:
            raise ValueError(
                f"Morgan active-bit count {len(present)} exceeds --max-tokens={max_tokens}; "
                "increase max-tokens before training rather than silently truncating."
            )
        row = np.zeros(max_tokens, dtype=np.int64)
        row[:len(present)] = present
        rows.append(row)
    return np.vstack(rows), longest


class MFECNN(nn.Module):
    """Embedding + Conv2D architecture specified in Nguyen-Vo et al."""

    def __init__(self, vocabulary_size: int, max_tokens: int, embedding_dim: int, filters: int) -> None:
        super().__init__()
        if max_tokens < 5:
            raise ValueError("max_tokens must be at least the convolution height (5)")
        self.embedding = nn.Embedding(vocabulary_size, embedding_dim, padding_idx=0)
        self.embedding_norm = nn.BatchNorm2d(1)
        self.convolution = nn.Conv2d(1, filters, kernel_size=(5, embedding_dim))
        self.activation = nn.LeakyReLU(negative_slope=0.01)
        self.pool = nn.MaxPool2d(kernel_size=(max_tokens - 5 + 1, 1))
        self.fc1 = nn.Linear(filters, filters)
        self.bn1 = nn.BatchNorm1d(filters)
        self.fc2 = nn.Linear(filters, 512)
        self.bn2 = nn.BatchNorm1d(512)
        self.fc3 = nn.Linear(512, 256)
        self.bn3 = nn.BatchNorm1d(256)
        self.dropout = nn.Dropout(0.5)
        self.output = nn.Linear(256, 1)

    def forward(self, indexes: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding(indexes).unsqueeze(1)
        convolved = self.activation(self.convolution(self.embedding_norm(embedded)))
        values = self.pool(convolved).flatten(1)
        values = self.dropout(self.activation(self.bn1(self.fc1(values))))
        values = self.dropout(self.activation(self.bn2(self.fc2(values))))
        values = self.activation(self.bn3(self.fc3(values)))
        return self.output(values).squeeze(1)


def make_loader(indexes: np.ndarray, labels: np.ndarray | None, batch_size: int, shuffle: bool) -> DataLoader:
    tensors: tuple[torch.Tensor, ...] = (torch.from_numpy(indexes.astype(np.int64, copy=False)),)
    if labels is not None:
        tensors += (torch.from_numpy(labels.astype(np.float32, copy=False)),)
    return DataLoader(TensorDataset(*tensors), batch_size=batch_size, shuffle=shuffle, pin_memory=True)


@torch.no_grad()
def evaluate(model: nn.Module, indexes: np.ndarray, labels: np.ndarray, batch_size: int, device: torch.device) -> tuple[float, float, np.ndarray]:
    model.eval()
    losses: list[float] = []
    probabilities: list[np.ndarray] = []
    loss_function = nn.BCEWithLogitsLoss(reduction="sum")
    for batch_indexes, batch_labels in make_loader(indexes, labels, batch_size, shuffle=False):
        logits = model(batch_indexes.to(device))
        losses.append(float(loss_function(logits, batch_labels.to(device)).item()))
        probabilities.append(torch.sigmoid(logits).cpu().numpy())
    output = np.concatenate(probabilities)
    return float(sum(losses) / len(labels)), float(roc_auc_score(labels, output)), output


def fit_fold(
    train_indexes: np.ndarray,
    train_labels: np.ndarray,
    validation_indexes: np.ndarray,
    validation_labels: np.ndarray,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[nn.Module, int, float, float, int]:
    model = MFECNN(args.fingerprint_bits + 1, args.max_tokens, args.embedding_dim, args.conv_filters).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    loss_function = nn.BCEWithLogitsLoss()
    best_state: dict[str, torch.Tensor] | None = None
    best_loss, best_auc, best_epoch, patience_left = np.inf, np.nan, 0, args.patience
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    for epoch in range(1, args.epochs + 1):
        model.train()
        for batch_indexes, batch_labels in make_loader(train_indexes, train_labels, args.batch_size, shuffle=True):
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                loss = loss_function(model(batch_indexes.to(device)), batch_labels.to(device))
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        validation_loss, validation_auc, _ = evaluate(model, validation_indexes, validation_labels, args.batch_size, device)
        if validation_loss < best_loss - 1e-8:
            best_loss, best_auc, best_epoch = validation_loss, validation_auc, epoch
            best_state = copy.deepcopy(model.state_dict())
            patience_left = args.patience
        else:
            patience_left -= 1
            if patience_left == 0:
                break
    assert best_state is not None
    model.load_state_dict(best_state)
    trainable_parameters = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return model, best_epoch, float(best_loss), float(best_auc), trainable_parameters


def main() -> None:
    args = parse_args()
    if not 0 < args.validation_fraction < 1:
        raise ValueError("--validation-fraction must be between 0 and 1")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device))
    required = [args.id_col, args.smiles_col, args.label_col]
    dataframe = pd.read_csv(project_path(args.data), usecols=required).reset_index(names="row_index")
    folds, split_was_recreated = load_or_create_folds(dataframe, args)
    indexes, longest = active_bit_sequences(dataframe[args.smiles_col].astype(str).tolist(), args.fingerprint_bits, args.max_tokens)
    labels = dataframe[args.label_col].astype(int).to_numpy()
    output_dir = project_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"MFE-CNN fair CV | n={len(labels)} morgan_bits={args.fingerprint_bits} max_active_bits={longest} "
        f"tokens={args.max_tokens} embedding={args.embedding_dim} filters={args.conv_filters} device={device}",
        flush=True,
    )
    oof = np.full(len(labels), np.nan, dtype=float)
    rows: list[dict[str, float | int]] = []
    for fold in sorted(np.unique(folds)):
        outer_train, outer_test = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
        inner = StratifiedShuffleSplit(n_splits=1, test_size=args.validation_fraction, random_state=args.seed + int(fold))
        train_relative, validation_relative = next(inner.split(indexes[outer_train], labels[outer_train]))
        train_index, validation_index = outer_train[train_relative], outer_train[validation_relative]
        set_seed(args.seed + int(fold))
        model, epoch, validation_loss, validation_auc, parameters = fit_fold(
            indexes[train_index], labels[train_index], indexes[validation_index], labels[validation_index], args, device
        )
        _, _, oof[outer_test] = evaluate(model, indexes[outer_test], labels[outer_test], args.batch_size, device)
        test_auc = float(roc_auc_score(labels[outer_test], oof[outer_test]))
        rows.append({
            "fold": int(fold), "n_train": len(train_index), "n_validation": len(validation_index), "n_test": len(outer_test),
            "best_epoch": epoch, "validation_loss": validation_loss, "validation_auc": validation_auc,
            "test_auc": test_auc, "trainable_parameters": parameters,
        })
        print(f"fold={fold} epoch={epoch} validation_loss={validation_loss:.4f} validation_auc={validation_auc:.4f} test_auc={test_auc:.4f}", flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    results = pd.DataFrame(rows)
    results.to_csv(output_dir / "fold_results.csv", index=False)
    pd.DataFrame({"mol_id": dataframe[args.id_col], "label": labels, "fold": folds, "oof_mfe_cnn": oof}).to_csv(
        output_dir / "oof_predictions.csv", index=False
    )
    summary = {
        "model": "Morgan fingerprint-embedded CNN (Nguyen-Vo et al. architecture)",
        "paper": "ACS Omega 2020, DOI 10.1021/acsomega.0c03866",
        "split_file": str(project_path(args.splits).relative_to(PROJECT_ROOT)),
        "split_was_recreated": split_was_recreated,
        "n_compounds": int(len(labels)),
        "max_observed_active_bits": int(longest), "auc_mean": float(results.test_auc.mean()),
        "auc_std": float(results.test_auc.std(ddof=0)), "oof_auc": float(roc_auc_score(labels, oof)),
        "parameters": vars(args),
        "evaluation_protocol": "Frozen outer CV; checkpoint selected by minimum BCE validation loss in a stratified validation subset of outer train only.",
        "departure_from_paper": "No repeated comparisons on outer test and no post-validation extra epochs selected by outer-test performance.",
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
