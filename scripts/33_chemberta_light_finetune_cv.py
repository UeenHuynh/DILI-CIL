"""Leakage-safe light fine-tuning of ChemBERTa for the frozen DILI CV folds.

Each outer fold starts from the same chemical-pretrained checkpoint. Only the
classification head and a fixed number of final encoder layers are trainable;
the outer test fold is never used for checkpoint selection. This is deliberately
more conservative than full 77M-parameter fine-tuning on 2,080 labelled rows.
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
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer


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
    parser.add_argument("--data", default="features/merged_dili_padel_fingerprints_16092_ml_ready.csv")
    parser.add_argument("--splits", default="data/splits/random_cv5_seed42.csv")
    parser.add_argument("--output-dir", default="manuscript/experiments/chemberta_light_finetune_cv")
    parser.add_argument("--model", default="DeepChem/ChemBERTa-77M-MLM")
    parser.add_argument("--revision", default="ed8a5374f2024ec8da53760af91a33fb8f6a15ff")
    parser.add_argument("--smiles-col", default="canon")
    parser.add_argument("--label-col", default="label")
    parser.add_argument("--id-col", default="mol_id")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-fraction", type=float, default=0.15)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--trainable-layers", type=int, default=2)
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
        raise ValueError("Split rows do not match input data")
    if not (identity["mol_id_data"] == identity["mol_id_split"]).all() or not (
        identity["label_data"] == identity["label_split"]
    ).all():
        raise ValueError("Input identity or labels differ from frozen split assignments")
    return splits.sort_values("row_index")["fold"].to_numpy()


def make_loader(tokens: dict[str, torch.Tensor], indices: np.ndarray, labels: np.ndarray | None, batch_size: int, shuffle: bool) -> DataLoader:
    selected = torch.as_tensor(indices, dtype=torch.long)
    tensors: tuple[torch.Tensor, ...] = (tokens["input_ids"][selected], tokens["attention_mask"][selected])
    if labels is not None:
        tensors += (torch.from_numpy(labels[indices].astype(np.float32, copy=False)),)
    return DataLoader(TensorDataset(*tensors), batch_size=batch_size, shuffle=shuffle, pin_memory=True)


def configure_trainable_layers(model: nn.Module, count: int) -> int:
    """Freeze ChemBERTa except the classifier and final ``count`` encoder blocks."""
    for parameter in model.parameters():
        parameter.requires_grad = False
    classifier = getattr(model, "classifier", None)
    if classifier is None:
        raise RuntimeError("Expected a sequence-classification checkpoint with a classifier head")
    for parameter in classifier.parameters():
        parameter.requires_grad = True
    encoder_layers = getattr(getattr(model.base_model, "encoder", None), "layer", None)
    if encoder_layers is None:
        raise RuntimeError("Could not find Transformer encoder layers for controlled fine-tuning")
    if count > len(encoder_layers):
        raise ValueError(f"--trainable-layers={count} exceeds model depth {len(encoder_layers)}")
    if count:
        for layer in encoder_layers[-count:]:
            for parameter in layer.parameters():
                parameter.requires_grad = True
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


@torch.no_grad()
def probabilities(model: nn.Module, data_loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    values: list[np.ndarray] = []
    for input_ids, attention_mask in data_loader:
        logits = model(input_ids=input_ids.to(device), attention_mask=attention_mask.to(device)).logits.squeeze(-1)
        values.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(values)


def fit_fold(
    tokens: dict[str, torch.Tensor],
    labels: np.ndarray,
    train_index: np.ndarray,
    validation_index: np.ndarray,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[nn.Module, int, float, int, str | None]:
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, revision=args.revision, num_labels=1, ignore_mismatched_sizes=True, local_files_only=True
    ).to(device)
    trainable_parameters = configure_trainable_layers(model, args.trainable_layers)
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=args.learning_rate, weight_decay=args.weight_decay,
    )
    loss_function = nn.BCEWithLogitsLoss()
    train_loader = make_loader(tokens, train_index, labels, args.batch_size, shuffle=True)
    validation_loader = make_loader(tokens, validation_index, None, args.batch_size, shuffle=False)
    best_auc, best_epoch, patience_left, best_state = -np.inf, 0, args.patience, None
    amp_enabled = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    for epoch in range(1, args.epochs + 1):
        model.train()
        for input_ids, attention_mask, batch_labels in train_loader:
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                logits = model(input_ids=input_ids.to(device), attention_mask=attention_mask.to(device)).logits.squeeze(-1)
                loss = loss_function(logits, batch_labels.to(device))
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        validation_auc = roc_auc_score(labels[validation_index], probabilities(model, validation_loader, device))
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
    return model, best_epoch, float(best_auc), trainable_parameters, getattr(model.config, "_commit_hash", None)


def main() -> None:
    args = parse_args()
    if not 0 < args.validation_fraction < 1:
        raise ValueError("--validation-fraction must be between 0 and 1")
    if args.trainable_layers < 0:
        raise ValueError("--trainable-layers must be non-negative")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device))
    required = [args.id_col, args.smiles_col, args.label_col]
    dataframe = pd.read_csv(project_path(args.data), usecols=required).reset_index(names="row_index")
    splits = pd.read_csv(project_path(args.splits))
    folds = validate_folds(dataframe, splits, args)
    labels = dataframe[args.label_col].astype(int).to_numpy()
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision, local_files_only=True)
    tokens = tokenizer(
        dataframe[args.smiles_col].astype(str).tolist(), padding="max_length", truncation=True,
        max_length=args.max_length, return_tensors="pt",
    )
    output_dir = project_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"ChemBERTa light fine-tune | n={len(labels)} device={device} trainable_layers={args.trainable_layers}", flush=True)
    oof = np.full(len(labels), np.nan, dtype=float)
    rows: list[dict[str, float | int]] = []
    commit_hash: str | None = None
    for fold in sorted(np.unique(folds)):
        outer_train, outer_test = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
        inner = StratifiedShuffleSplit(n_splits=1, test_size=args.validation_fraction, random_state=args.seed + int(fold))
        train_relative, validation_relative = next(inner.split(outer_train, labels[outer_train]))
        train_index, validation_index = outer_train[train_relative], outer_train[validation_relative]
        set_seed(args.seed + int(fold))
        model, epoch, validation_auc, trainable_parameters, commit_hash = fit_fold(
            tokens, labels, train_index, validation_index, args, device
        )
        oof[outer_test] = probabilities(model, make_loader(tokens, outer_test, None, args.batch_size, False), device)
        test_auc = float(roc_auc_score(labels[outer_test], oof[outer_test]))
        rows.append({
            "fold": int(fold), "n_train": len(train_index), "n_validation": len(validation_index), "n_test": len(outer_test),
            "best_epoch": epoch, "validation_auc": validation_auc, "test_auc": test_auc, "trainable_parameters": trainable_parameters,
        })
        print(f"fold={fold} epoch={epoch} validation_auc={validation_auc:.4f} test_auc={test_auc:.4f}", flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    fold_results = pd.DataFrame(rows)
    fold_results.to_csv(output_dir / "fold_results.csv", index=False)
    pd.DataFrame({"mol_id": dataframe[args.id_col], "label": labels, "fold": folds, "oof_chemberta_light_finetune": oof}).to_csv(
        output_dir / "oof_predictions.csv", index=False
    )
    summary = {
        "model": "ChemBERTa-77M light fine-tune", "model_revision_requested": args.revision,
        "model_resolved_commit": commit_hash, "split_file": str(project_path(args.splits).relative_to(PROJECT_ROOT)),
        "n_compounds": int(len(labels)), "auc_mean": float(fold_results.test_auc.mean()),
        "auc_std": float(fold_results.test_auc.std(ddof=0)), "oof_auc": float(roc_auc_score(labels, oof)),
        "parameters": vars(args),
        "evaluation_protocol": "Frozen outer CV; each outer fold reinitialises from chemical pretraining; validation alone selects the checkpoint.",
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
