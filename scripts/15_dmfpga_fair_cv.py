"""Fair outer-CV evaluation of the DMFPGA-style Wang reimplementation.

This recreates the published reimplementation's fingerprint/attention/fusion
architecture, but deliberately does *not* reuse its evaluation loop: that loop
scores the training DataLoader.  Here, every outer test fold remains unseen
until the final prediction.  Early stopping and the StandardScaler use only an
inner validation split of the outer-training data.

Features are RDKit Morgan (1024 bits, radius 2) + MACCS (166 bits).  The Wang
reference repository ships these as ``ExtFP*`` and ``MACCSFP*`` columns but not
the code that generated ExtFP, so Morgan radius 2 is the explicit, reproducible
approximation used for this comparison.
"""

from __future__ import annotations

import argparse
import copy
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, MACCSkeys
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def bit_vector_to_array(bit_vector, n_bits: int) -> np.ndarray:
    values = np.zeros(n_bits, dtype=np.float32)
    DataStructs.ConvertToNumpyArray(bit_vector, values)
    return values


def wang_style_features(smiles: list[str]) -> tuple[np.ndarray, list[int]]:
    """Build the 1,190-bit ExtFP + MACCS feature layout used by Wang's model."""
    rows: list[np.ndarray] = []
    invalid: list[int] = []
    for index, value in enumerate(smiles):
        molecule = Chem.MolFromSmiles(value)
        if molecule is None:
            invalid.append(index)
            continue
        morgan = AllChem.GetMorganFingerprintAsBitVect(molecule, radius=2, nBits=1024)
        # RDKit MACCS contains a non-informative bit 0; Wang's CSV has 166 MACCS columns.
        maccs = bit_vector_to_array(MACCSkeys.GenMACCSKeys(molecule), 167)[1:]
        rows.append(np.concatenate([bit_vector_to_array(morgan, 1024), maccs]))
    return np.asarray(rows, dtype=np.float32), invalid


class MolecularGraphAttention(nn.Module):
    """The pseudo-graph attention block from the Wang reimplementation."""

    def __init__(self, input_dim: int, hidden_dim: int, num_heads: int) -> None:
        super().__init__()
        if hidden_dim % num_heads:
            raise ValueError("hidden_dim must be divisible by num_heads")
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.w_q = nn.Linear(input_dim, hidden_dim)
        self.w_k = nn.Linear(input_dim, hidden_dim)
        self.w_v = nn.Linear(input_dim, hidden_dim)
        self.w_o = nn.Linear(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, sequence, _ = x.shape
        q = self.w_q(x).view(batch, sequence, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.w_k(x).view(batch, sequence, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.w_v(x).view(batch, sequence, self.num_heads, self.head_dim).transpose(1, 2)
        scores = q @ k.transpose(-2, -1) / np.sqrt(self.head_dim)
        attended = self.dropout(F.softmax(scores, dim=-1)) @ v
        attended = attended.transpose(1, 2).contiguous().view(batch, sequence, -1)
        return self.norm(self.w_o(attended))


class DMFPGAModel(nn.Module):
    """Fingerprint + pseudo-graph-attention + fusion classifier."""

    def __init__(self, input_dim: int, hidden_dim: int, graph_dim: int, heads: int) -> None:
        super().__init__()
        self.fp_processor = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU(), nn.LayerNorm(hidden_dim))
        self.fp_to_graph = nn.Linear(input_dim, graph_dim)
        self.graph_attention = MolecularGraphAttention(graph_dim, hidden_dim, heads)
        self.fuse = nn.Linear(hidden_dim * 2, hidden_dim)
        self.fuse_dropout = nn.Dropout(0.2)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(hidden_dim // 2, hidden_dim // 4), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(hidden_dim // 4, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        fp_features = self.fp_processor(x)
        # This intentionally mirrors the reference: eight repeated pseudo-nodes,
        # not an RDKit molecular graph.
        pseudo_graph = self.fp_to_graph(x).unsqueeze(1).repeat(1, 8, 1)
        graph_features = self.graph_attention(pseudo_graph).mean(dim=1)
        fused = self.fuse_dropout(self.fuse(torch.cat([fp_features, graph_features], dim=1)))
        return self.classifier(fused).squeeze(1)


@torch.no_grad()
def probabilities(model: nn.Module, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    prediction: list[np.ndarray] = []
    for (features,) in loader:
        logits = model(features.to(device))
        prediction.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(prediction)


def make_loader(features: np.ndarray, batch_size: int, shuffle: bool = False) -> DataLoader:
    dataset = TensorDataset(torch.from_numpy(features.astype(np.float32, copy=False)))
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def train_fold(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_validation: np.ndarray,
    y_validation: np.ndarray,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[nn.Module, int, float]:
    model = DMFPGAModel(x_train.shape[1], args.hidden_dim, args.graph_dim, args.heads).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    loss_fn = nn.BCEWithLogitsLoss()
    validation_loader = make_loader(x_validation, args.batch_size)
    y_train_tensor = torch.from_numpy(y_train.astype(np.float32, copy=False))

    best_state = None
    best_auc = -np.inf
    best_epoch = 0
    remaining_patience = args.patience
    for epoch in range(1, args.epochs + 1):
        model.train()
        paired = DataLoader(
            TensorDataset(torch.from_numpy(x_train), y_train_tensor),
            batch_size=args.batch_size,
            shuffle=True,
        )
        for features, labels in paired:
            optimizer.zero_grad()
            loss = loss_fn(model(features.to(device)), labels.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        validation_auc = roc_auc_score(y_validation, probabilities(model, validation_loader, device))
        if validation_auc > best_auc + 1e-8:
            best_auc = validation_auc
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            remaining_patience = args.patience
        else:
            remaining_patience -= 1
            if remaining_patience == 0:
                break

    assert best_state is not None
    model.load_state_dict(best_state)
    return model, best_epoch, best_auc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="features/merged_dili_padel_fingerprints_16092_ml_ready.csv")
    parser.add_argument("--output-dir", default="manuscript/experiments/dmfpga_fair_cv")
    parser.add_argument("--smiles-col", default="canon")
    parser.add_argument("--label-col", default="label")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-fraction", type=float, default=0.15)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--graph-dim", type=int, default=64)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 0 < args.validation_fraction < 1:
        raise ValueError("--validation-fraction must be between 0 and 1")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda was requested, but CUDA is unavailable")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else args.device)

    dataframe = pd.read_csv(args.data)
    if args.smiles_col not in dataframe or args.label_col not in dataframe:
        raise ValueError(f"Expected columns {args.smiles_col!r} and {args.label_col!r} in {args.data}")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    x, invalid = wang_style_features(dataframe[args.smiles_col].astype(str).tolist())
    if invalid:
        dataframe.iloc[invalid].to_csv(output_dir / "invalid_smiles.csv", index=False)
        dataframe = dataframe.drop(dataframe.index[invalid]).reset_index(drop=True)
    y = dataframe[args.label_col].astype(int).to_numpy()
    if x.shape[0] != len(dataframe):
        raise RuntimeError("Feature/label row mismatch after SMILES validation")

    print(f"DMFPGA-style fair CV | n={len(y)}, features={x.shape[1]}, device={device}", flush=True)

    oof = np.full(len(y), np.nan, dtype=float)
    details: list[dict[str, float | int]] = []
    outer = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    for fold, (outer_train, outer_test) in enumerate(outer.split(x, y), start=1):
        set_seed(args.seed + fold)
        inner = StratifiedShuffleSplit(
            n_splits=1, test_size=args.validation_fraction, random_state=args.seed + fold
        )
        train_relative, validation_relative = next(inner.split(x[outer_train], y[outer_train]))
        train_index = outer_train[train_relative]
        validation_index = outer_train[validation_relative]

        scaler = StandardScaler().fit(x[train_index])
        x_train = scaler.transform(x[train_index]).astype(np.float32)
        x_validation = scaler.transform(x[validation_index]).astype(np.float32)
        x_test = scaler.transform(x[outer_test]).astype(np.float32)
        model, best_epoch, validation_auc = train_fold(
            x_train, y[train_index], x_validation, y[validation_index], args, device
        )
        oof[outer_test] = probabilities(model, make_loader(x_test, args.batch_size), device)
        test_auc = roc_auc_score(y[outer_test], oof[outer_test])
        details.append({"fold": fold, "best_epoch": best_epoch, "validation_auc": validation_auc, "test_auc": test_auc})
        print(f"fold={fold} epoch={best_epoch} validation_auc={validation_auc:.4f} test_auc={test_auc:.4f}", flush=True)

    folds = pd.DataFrame(details)
    folds.to_csv(output_dir / "fold_results.csv", index=False)
    molecule_ids = dataframe["mol_id"] if "mol_id" in dataframe else np.arange(len(dataframe))
    pd.DataFrame({"mol_id": molecule_ids, "label": y, "oof_dmfpga": oof}).to_csv(
        output_dir / "oof_predictions.csv", index=False
    )
    summary = pd.DataFrame([{
        "model": "DMFPGA-style Morgan1024+MACCS166",
        "n_compounds": len(y),
        "folds": args.folds,
        "auc_mean": folds.test_auc.mean(),
        "auc_std": folds.test_auc.std(ddof=0),
        "oof_auc": roc_auc_score(y, oof),
    }])
    summary.to_csv(output_dir / "summary.csv", index=False)
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
