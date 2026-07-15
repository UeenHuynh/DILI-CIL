"""Fine-tune an inductively pretrained GraphCL GIN under frozen DILI CV.

Every outer fold starts from the same ChEMBL-only SSL checkpoint.  A stratified
validation partition from outer training selects the checkpoint; no outer-test
labels select epochs or hyperparameters.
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
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit
from torch import nn
from torch_geometric.loader import DataLoader

from graph_ssl_common import GINEncoder, smiles_to_graph


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def project_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="features/merged_dili_without_fda_vless_ambiguous_padel_16092.csv")
    parser.add_argument("--splits", default="data/splits/merged_without_fda_vless_ambiguous_cv5_seed42.csv")
    parser.add_argument("--checkpoint", default="features/model_results/graphcl_chembl37_200k_gin.pt")
    parser.add_argument("--output-dir", default="manuscript/experiments/graphcl_gin_dili_cv")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-fraction", type=float, default=0.15)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--head-dropout", type=float, default=0.30)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    seed = int(seed)  # Python 3.12 random.seed rejects NumPy integer scalars.
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False


def validate(dataframe: pd.DataFrame, split: pd.DataFrame) -> np.ndarray:
    expected = {"row_index", "mol_id", "label", "fold"}
    if set(split.columns) != expected:
        raise ValueError("Split file must contain row_index,mol_id,label,fold")
    check = dataframe[["row_index", "mol_id", "label"]].merge(split, on="row_index", how="outer", suffixes=("_data", "_split"), indicator=True)
    if len(check) != len(dataframe) or not (check["_merge"] == "both").all() or not (check.mol_id_data == check.mol_id_split).all() or not (check.label_data == check.label_split).all():
        raise ValueError("Frozen split identity or labels do not match input")
    return split.sort_values("row_index").fold.to_numpy(dtype=int)


def read_fixed_split(dataframe: pd.DataFrame, split: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    expected = {"row_index", "mol_id", "label", "role"}
    if set(split.columns) != expected:
        raise ValueError("Fixed split file must contain row_index,mol_id,label,role")
    check = dataframe[["row_index", "mol_id", "label"]].merge(split, on="row_index", how="outer", suffixes=("_data", "_split"), indicator=True)
    if len(check) != len(dataframe) or not (check["_merge"] == "both").all() or not (check.mol_id_data == check.mol_id_split).all() or not (check.label_data == check.label_split).all():
        raise ValueError("Fixed split identity or labels do not match input")
    roles = split.sort_values("row_index").role.to_numpy()
    if set(roles) != {"train", "test"}:
        raise ValueError("Fixed split must contain both train and test roles")
    return np.flatnonzero(roles == "train"), np.flatnonzero(roles == "test")


class GraphClassifier(nn.Module):
    def __init__(self, encoder: GINEncoder, hidden: int, dropout: float) -> None:
        super().__init__()
        self.encoder = encoder
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, hidden // 2), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden // 2, 1))

    def forward(self, batch) -> torch.Tensor:
        values = self.encoder(batch.x.squeeze(-1), batch.edge_index, batch.batch)
        return self.head(values).squeeze(1)


def make_loader(graphs: list, indices: np.ndarray, batch_size: int, workers: int, shuffle: bool, pin: bool) -> DataLoader:
    return DataLoader([graphs[item] for item in indices], batch_size=batch_size, shuffle=shuffle, num_workers=workers, pin_memory=pin, persistent_workers=workers > 0)


@torch.no_grad()
def probabilities(model: GraphClassifier, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval(); result = []
    for batch in loader:
        batch = batch.to(device, non_blocking=True)
        result.append(torch.sigmoid(model(batch)).cpu().numpy())
    return np.concatenate(result)


def train_fold(graphs: list, labels: np.ndarray, train: np.ndarray, validation: np.ndarray, checkpoint: dict, args: argparse.Namespace, seed: int, device: torch.device) -> tuple[GraphClassifier, int, float]:
    set_seed(seed)
    config = checkpoint["encoder_config"]
    encoder = GINEncoder(**config)
    encoder.load_state_dict(checkpoint["encoder_state_dict"], strict=True)
    model = GraphClassifier(encoder, config["hidden"], args.head_dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    train_loader = make_loader(graphs, train, args.batch_size, args.workers, True, device.type == "cuda")
    validation_loader = make_loader(graphs, validation, args.batch_size, args.workers, False, device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    best_state, best_auc, best_epoch, patience = None, -np.inf, 0, args.patience
    for epoch in range(1, args.epochs + 1):
        model.train()
        for batch in train_loader:
            batch = batch.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                loss = nn.functional.binary_cross_entropy_with_logits(model(batch), batch.y.view(-1))
            scaler.scale(loss).backward(); scaler.unscale_(optimizer); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); scaler.step(optimizer); scaler.update()
        auc = float(roc_auc_score(labels[validation], probabilities(model, validation_loader, device)))
        if auc > best_auc + 1e-8:
            best_state, best_auc, best_epoch, patience = copy.deepcopy(model.state_dict()), auc, epoch, args.patience
        else:
            patience -= 1
            if patience == 0: break
    assert best_state is not None
    model.load_state_dict(best_state)
    return model, best_epoch, best_auc


def main() -> None:
    args = parse_args()
    if not 0 < args.validation_fraction < 1: raise ValueError("--validation-fraction must be in (0,1)")
    if args.device == "cuda" and not torch.cuda.is_available(): raise RuntimeError("CUDA requested but unavailable")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device))
    dataframe = pd.read_csv(project_path(args.data), usecols=["mol_id", "canon", "label"]).reset_index(names="row_index")
    labels, split_table = dataframe.label.to_numpy(dtype=int), pd.read_csv(project_path(args.splits))
    checkpoint = torch.load(project_path(args.checkpoint), map_location="cpu", weights_only=False)
    if "encoder_state_dict" not in checkpoint or "encoder_config" not in checkpoint: raise ValueError("Invalid GraphCL checkpoint")
    print("Converting DILI SMILES to graphs...", flush=True)
    graphs = [smiles_to_graph(smiles, float(label)) for smiles, label in zip(dataframe.canon.astype(str), labels, strict=True)]
    print(f"GraphCL GIN fine-tune | n={len(labels)} device={device} checkpoint_corpus_rows={checkpoint.get('corpus_rows')}", flush=True)
    output = project_path(args.output_dir); output.mkdir(parents=True, exist_ok=True)
    if "role" in split_table.columns:
        fixed_train, fixed_test = read_fixed_split(dataframe, split_table)
        splitter = StratifiedShuffleSplit(n_splits=1, test_size=args.validation_fraction, random_state=args.seed)
        train_relative, validation_relative = next(splitter.split(fixed_train, labels[fixed_train]))
        train, validation = fixed_train[train_relative], fixed_train[validation_relative]
        model, epoch, validation_auc = train_fold(graphs, labels, train, validation, checkpoint, args, args.seed, device)
        probability = probabilities(model, make_loader(graphs, fixed_test, args.batch_size, args.workers, False, device.type == "cuda"), device)
        test_auc = float(roc_auc_score(labels[fixed_test], probability))
        pd.DataFrame([{"n_train": len(train), "n_validation": len(validation), "n_test": len(fixed_test), "best_epoch": epoch, "validation_auc": validation_auc, "test_auc": test_auc}]).to_csv(output / "fold_results.csv", index=False)
        pd.DataFrame({"mol_id": dataframe.iloc[fixed_test].mol_id.to_numpy(), "label": labels[fixed_test], "test_graphcl_gin": probability}).to_csv(output / "test_predictions.csv", index=False)
        summary = {"model": "Inductive ChEMBL GraphCL-pretrained GIN fine-tuned for DILI", "checkpoint": str(project_path(args.checkpoint).relative_to(PROJECT_ROOT)), "checkpoint_corpus_rows": checkpoint.get("corpus_rows"), "data": str(project_path(args.data).relative_to(PROJECT_ROOT)), "split_file": str(project_path(args.splits).relative_to(PROJECT_ROOT)), "n_compounds": len(labels), "n_train": len(fixed_train), "n_test": len(fixed_test), "best_epoch": epoch, "validation_auc": validation_auc, "test_auc": test_auc, "parameters": vars(args), "evaluation_protocol": "Fixed 80/20 split. Checkpoint epoch selected only from a stratified validation subset of the 80% train partition; 20% test is predicted once.", "warning": "This fixed test split has already been used for multiple exploratory experiments in this repository. This AUC is representation-comparison evidence, not an independent final benchmark."}
        (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
        return
    folds = validate(dataframe, split_table)
    oof = np.full(len(labels), np.nan); rows = []
    for fold in sorted(np.unique(folds)):
        outer_train, outer_test = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
        splitter = StratifiedShuffleSplit(n_splits=1, test_size=args.validation_fraction, random_state=args.seed + int(fold))
        train_relative, validation_relative = next(splitter.split(outer_train, labels[outer_train]))
        train, validation = outer_train[train_relative], outer_train[validation_relative]
        model, epoch, validation_auc = train_fold(graphs, labels, train, validation, checkpoint, args, int(args.seed + int(fold) * 1000), device)
        oof[outer_test] = probabilities(model, make_loader(graphs, outer_test, args.batch_size, args.workers, False, device.type == "cuda"), device)
        test_auc = float(roc_auc_score(labels[outer_test], oof[outer_test]))
        rows.append({"fold": int(fold), "n_train": len(train), "n_validation": len(validation), "n_test": len(outer_test), "best_epoch": epoch, "validation_auc": validation_auc, "test_auc": test_auc})
        print(f"fold={fold} epoch={epoch} validation_auc={validation_auc:.4f} test_auc={test_auc:.4f}", flush=True)
        del model
        if device.type == "cuda": torch.cuda.empty_cache()
    results = pd.DataFrame(rows); results.to_csv(output / "fold_results.csv", index=False)
    pd.DataFrame({"mol_id": dataframe.mol_id, "label": labels, "fold": folds, "oof_graphcl_gin": oof}).to_csv(output / "oof_predictions.csv", index=False)
    summary = {"model": "Inductive ChEMBL GraphCL-pretrained GIN fine-tuned for DILI", "checkpoint": str(project_path(args.checkpoint).relative_to(PROJECT_ROOT)), "checkpoint_corpus_rows": checkpoint.get("corpus_rows"), "data": str(project_path(args.data).relative_to(PROJECT_ROOT)), "split_file": str(project_path(args.splits).relative_to(PROJECT_ROOT)), "n_compounds": len(labels), "auc_mean": float(results.test_auc.mean()), "auc_std": float(results.test_auc.std(ddof=0)), "oof_auc": float(roc_auc_score(labels, oof)), "parameters": vars(args), "evaluation_protocol": "Every outer fold begins from the identical ChEMBL-only SSL checkpoint. A stratified validation subset of outer train selects the checkpoint; outer test never selects epochs."}
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
