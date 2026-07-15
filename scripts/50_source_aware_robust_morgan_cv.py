"""Frozen-CV source-aware, confidence-weighted, robust-loss DILI experiment.

One Morgan/MACCS encoder is shared by all compounds.  It has a deployable
global DILI head and two auxiliary DILI heads, one for each benchmark source.
For a compound present in both sources, both auxiliary heads receive the final
resolved label.  Source membership is used only to decide which auxiliary loss
is observed; no FDA/DILIst verdict is fed to the model.

The script compares ordinary BCE, bootstrapping, generalized cross entropy
(GCE), and symmetric cross entropy (SCE), always with checkpoint selection from
an inner validation subset of each frozen outer-CV training fold.  It reports
global-head AUC (the deployable primary result), source-head ensemble AUC
(secondary, provenance-dependent), and AUC by pre-defined confidence tier.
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="features/merged_dili_without_fda_vless_ambiguous_padel_16092.csv")
    parser.add_argument("--metadata", default="data/manifests/merged_without_fda_vless_ambiguous_source_confidence.csv")
    parser.add_argument("--splits", default="data/splits/merged_without_fda_vless_ambiguous_cv5_seed42.csv")
    parser.add_argument("--output-dir", default="manuscript/experiments/source_aware_robust_morgan_cv")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-fraction", type=float, default=0.15)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--hidden", type=int, default=384)
    parser.add_argument("--latent", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--auxiliary-weight", type=float, default=0.35)
    parser.add_argument("--bootstrap-beta", type=float, default=0.8)
    parser.add_argument("--gce-q", type=float, default=0.7)
    parser.add_argument("--sce-reverse-weight", type=float, default=0.2)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    return parser.parse_args()


def validate_inputs(dataframe: pd.DataFrame, metadata: pd.DataFrame, splits: pd.DataFrame) -> np.ndarray:
    required_metadata = {"mol_id", "label", "source_deepgpt", "source_wang", "confidence_tier", "confidence_weight"}
    if not required_metadata.issubset(metadata.columns):
        raise ValueError(f"Metadata missing: {sorted(required_metadata - set(metadata.columns))}")
    expected_split = {"row_index", "mol_id", "label", "fold"}
    if set(splits.columns) != expected_split:
        raise ValueError("Split file must contain row_index,mol_id,label,fold")
    base = dataframe[["row_index", "mol_id", "label"]]
    joined = base.merge(metadata, on="mol_id", how="left", suffixes=("_data", "_metadata"), validate="one_to_one", indicator=True)
    if len(joined) != len(base) or not (joined["_merge"] == "both").all() or not (joined.label_data == joined.label_metadata).all():
        raise ValueError("Metadata mol_id or labels do not match benchmark")
    split_check = base.merge(splits, on="row_index", how="outer", suffixes=("_data", "_split"), indicator=True)
    if len(split_check) != len(base) or not (split_check["_merge"] == "both").all() or not (split_check.mol_id_data == split_check.mol_id_split).all() or not (split_check.label_data == split_check.label_split).all():
        raise ValueError("Frozen split identity or labels do not match benchmark")
    return splits.sort_values("row_index").fold.to_numpy(dtype=int)


def morgan_maccs(smiles: list[str]) -> np.ndarray:
    RDLogger.DisableLog("rdApp.warning")
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
    output = np.zeros((len(smiles), 1190), dtype=np.float32)
    for row, text in enumerate(smiles):
        molecule = Chem.MolFromSmiles(text)
        if molecule is None:
            raise ValueError(f"Invalid SMILES at row {row}: {text!r}")
        morgan, maccs = np.zeros(1024, dtype=np.int8), np.zeros(166, dtype=np.int8)
        DataStructs.ConvertToNumpyArray(generator.GetFingerprint(molecule), morgan)
        DataStructs.ConvertToNumpyArray(MACCSkeys.GenMACCSKeys(molecule), maccs)
        output[row] = np.concatenate((morgan, maccs[1:]))
    return output


class SourceAwareNet(nn.Module):
    def __init__(self, dimensions: int, hidden: int, latent: int, dropout: float) -> None:
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(dimensions, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, latent), nn.GELU())
        self.global_head = nn.Linear(latent, 1)
        self.deepgpt_head = nn.Linear(latent, 1)
        self.wang_head = nn.Linear(latent, 1)

    def forward(self, values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        latent = self.encoder(values)
        return self.global_head(latent).squeeze(1), self.deepgpt_head(latent).squeeze(1), self.wang_head(latent).squeeze(1)


def robust_loss(logits: torch.Tensor, labels: torch.Tensor, method: str, args: argparse.Namespace) -> torch.Tensor:
    """Per-sample binary loss; weights are applied by the caller."""
    probability = torch.sigmoid(logits)
    if method == "bce":
        return nn.functional.binary_cross_entropy_with_logits(logits, labels, reduction="none")
    if method == "bootstrap":
        pseudo = (probability.detach() >= 0.5).to(labels.dtype)
        target = args.bootstrap_beta * labels + (1 - args.bootstrap_beta) * pseudo
        return nn.functional.binary_cross_entropy_with_logits(logits, target, reduction="none")
    if method == "gce":
        true_probability = torch.where(labels > 0.5, probability, 1 - probability).clamp(1e-6, 1 - 1e-6)
        return (1 - true_probability.pow(args.gce_q)) / args.gce_q
    if method == "sce":
        ce = nn.functional.binary_cross_entropy_with_logits(logits, labels, reduction="none")
        epsilon = 1e-4
        smooth_label = labels * (1 - epsilon) + (1 - labels) * epsilon
        reverse = -(probability * torch.log(smooth_label) + (1 - probability) * torch.log1p(-smooth_label))
        return ce + args.sce_reverse_weight * reverse
    raise ValueError(f"Unknown robust-loss method: {method}")


def weighted_mean(loss: torch.Tensor, weight: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    if mask is not None:
        loss, weight = loss[mask], weight[mask]
    if not len(loss):
        return torch.zeros((), device=loss.device)
    return (loss * weight).sum() / weight.sum().clamp_min(1e-8)


def loader(features: np.ndarray, labels: np.ndarray, deep: np.ndarray, wang: np.ndarray, weight: np.ndarray, indices: np.ndarray, batch_size: int, shuffle: bool) -> DataLoader:
    return DataLoader(TensorDataset(torch.from_numpy(features[indices]), torch.from_numpy(labels[indices].astype(np.float32)), torch.from_numpy(deep[indices].astype(bool)), torch.from_numpy(wang[indices].astype(bool)), torch.from_numpy(weight[indices].astype(np.float32))), batch_size=batch_size, shuffle=shuffle, pin_memory=torch.cuda.is_available())


@torch.no_grad()
def predict(model: SourceAwareNet, features: np.ndarray, indices: np.ndarray, deep: np.ndarray, wang: np.ndarray, batch_size: int, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    global_parts, ensemble_parts = [], []
    for start in range(0, len(indices), batch_size):
        part = indices[start:start + batch_size]
        global_logit, deep_logit, wang_logit = model(torch.from_numpy(features[part]).to(device, non_blocking=True))
        global_probability = torch.sigmoid(global_logit)
        sources = torch.from_numpy(deep[part].astype(np.float32)).to(device) + torch.from_numpy(wang[part].astype(np.float32)).to(device)
        auxiliary = (torch.sigmoid(deep_logit) * torch.from_numpy(deep[part].astype(np.float32)).to(device) + torch.sigmoid(wang_logit) * torch.from_numpy(wang[part].astype(np.float32)).to(device)) / sources.clamp_min(1.0)
        # The ensemble is useful for reclassifying this merged benchmark, but
        # uses known source provenance and is not a deployable novel-drug model.
        ensemble = 0.70 * global_probability + 0.30 * auxiliary
        global_parts.append(global_probability.cpu().numpy())
        ensemble_parts.append(ensemble.cpu().numpy())
    return np.concatenate(global_parts), np.concatenate(ensemble_parts)


def fit_model(features: np.ndarray, labels: np.ndarray, deep: np.ndarray, wang: np.ndarray, weight: np.ndarray, train: np.ndarray, validation: np.ndarray, method: str, use_confidence: bool, use_auxiliary: bool, args: argparse.Namespace, seed: int, device: torch.device) -> tuple[SourceAwareNet, int, float]:
    set_seed(seed)
    model = SourceAwareNet(features.shape[1], args.hidden, args.latent, args.dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    loss_weight = weight if use_confidence else np.ones_like(weight)
    best_state, best_auc, best_epoch, patience = None, -np.inf, 0, args.patience
    for epoch in range(1, args.epochs + 1):
        model.train()
        for batch_x, batch_y, batch_deep, batch_wang, batch_weight in loader(features, labels, deep, wang, loss_weight, train, args.batch_size, True):
            values, targets = batch_x.to(device, non_blocking=True), batch_y.to(device, non_blocking=True)
            sample_weight = batch_weight.to(device, non_blocking=True)
            global_logit, deep_logit, wang_logit = model(values)
            loss = weighted_mean(robust_loss(global_logit, targets, method, args), sample_weight)
            if use_auxiliary:
                deep_mask, wang_mask = batch_deep.to(device), batch_wang.to(device)
                loss = loss + args.auxiliary_weight * (weighted_mean(robust_loss(deep_logit, targets, method, args), sample_weight, deep_mask) + weighted_mean(robust_loss(wang_logit, targets, method, args), sample_weight, wang_mask) ) / 2
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
        validation_probability, _ = predict(model, features, validation, deep, wang, args.batch_size, device)
        auc = float(roc_auc_score(labels[validation], validation_probability))
        if auc > best_auc + 1e-8:
            best_state, best_auc, best_epoch, patience = copy.deepcopy(model.state_dict()), auc, epoch, args.patience
        else:
            patience -= 1
            if patience == 0:
                break
    assert best_state is not None
    model.load_state_dict(best_state)
    return model, best_epoch, best_auc


def main() -> None:
    args = parse_args()
    if not 0 < args.validation_fraction < 1 or args.epochs < 1 or args.patience < 1:
        raise ValueError("Invalid validation/training settings")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device))
    dataframe = pd.read_csv(project_path(args.data), usecols=["mol_id", "canon", "label"]).reset_index(names="row_index")
    metadata = pd.read_csv(project_path(args.metadata))
    splits = pd.read_csv(project_path(args.splits))
    folds = validate_inputs(dataframe, metadata, splits)
    metadata = dataframe[["mol_id", "label"]].merge(metadata, on=["mol_id", "label"], validate="one_to_one")
    labels = dataframe.label.to_numpy(dtype=int)
    deep, wang = metadata.source_deepgpt.to_numpy(dtype=int), metadata.source_wang.to_numpy(dtype=int)
    confidence = metadata.confidence_weight.to_numpy(dtype=np.float32)
    tiers = metadata.confidence_tier.to_numpy(dtype=str)
    print("Building Morgan1024+MACCS166...", flush=True)
    features = morgan_maccs(dataframe.canon.astype(str).tolist())
    variants = [("global_bce", "bce", False, False), ("source_bce", "bce", False, True), ("source_confidence_bce", "bce", True, True), ("source_confidence_bootstrap", "bootstrap", True, True), ("source_confidence_gce", "gce", True, True), ("source_confidence_sce", "sce", True, True)]
    print(f"Source-aware robust Morgan CV | n={len(labels)} bits={features.shape[1]} device={device}; variants={[item[0] for item in variants]}", flush=True)
    oof = {f"{name}_global": np.full(len(labels), np.nan) for name, *_ in variants}
    oof.update({f"{name}_ensemble": np.full(len(labels), np.nan) for name, *_ in variants if name != "global_bce"})
    rows: list[dict[str, float | int | str | bool]] = []
    for fold in sorted(np.unique(folds)):
        outer_train, outer_test = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
        inner = StratifiedShuffleSplit(n_splits=1, test_size=args.validation_fraction, random_state=args.seed + int(fold))
        train_relative, validation_relative = next(inner.split(outer_train, labels[outer_train]))
        train, validation = outer_train[train_relative], outer_train[validation_relative]
        for position, (name, method, use_confidence, use_auxiliary) in enumerate(variants):
            model, epoch, validation_auc = fit_model(features, labels, deep, wang, confidence, train, validation, method, use_confidence, use_auxiliary, args, args.seed + int(fold) * 1000 + position, device)
            global_probability, ensemble_probability = predict(model, features, outer_test, deep, wang, args.batch_size, device)
            oof[f"{name}_global"][outer_test] = global_probability
            if use_auxiliary:
                oof[f"{name}_ensemble"][outer_test] = ensemble_probability
            rows.append({"fold": int(fold), "variant": name, "loss": method, "confidence_weighted": use_confidence, "source_auxiliary": use_auxiliary, "best_epoch": epoch, "validation_auc": validation_auc, "test_auc_global": float(roc_auc_score(labels[outer_test], global_probability)), "test_auc_ensemble": float(roc_auc_score(labels[outer_test], ensemble_probability)) if use_auxiliary else np.nan})
            print(f"fold={fold} variant={name} epoch={epoch} validation_auc={validation_auc:.4f} test_global_auc={roc_auc_score(labels[outer_test], global_probability):.4f}" + (f" test_ensemble_auc={roc_auc_score(labels[outer_test], ensemble_probability):.4f}" if use_auxiliary else ""), flush=True)
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
    if any(np.isnan(value).any() for value in oof.values()):
        raise RuntimeError("Outer OOF predictions are incomplete")
    fold_results = pd.DataFrame(rows)
    output = project_path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    fold_results.to_csv(output / "fold_results.csv", index=False)
    pd.DataFrame({"mol_id": dataframe.mol_id, "label": labels, "fold": folds, "confidence_tier": tiers, "source_deepgpt": deep, "source_wang": wang, **{f"oof_{name}": values for name, values in oof.items()}}).to_csv(output / "oof_predictions.csv", index=False)
    tier_metrics: dict[str, dict[str, float | int]] = {}
    for tier in sorted(set(tiers)):
        index = np.flatnonzero(tiers == tier)
        tier_metrics[tier] = {"n": int(len(index)), "positives": int(labels[index].sum())}
        if len(np.unique(labels[index])) == 2:
            tier_metrics[tier].update({name: float(roc_auc_score(labels[index], values[index])) for name, values in oof.items()})
    summary = {"model": "Shared Morgan encoder + source auxiliary heads + robust loss", "data": str(project_path(args.data).relative_to(PROJECT_ROOT)), "metadata": str(project_path(args.metadata).relative_to(PROJECT_ROOT)), "split_file": str(project_path(args.splits).relative_to(PROJECT_ROOT)), "n_compounds": len(labels), "n_features": int(features.shape[1]), "source_group_counts": metadata.source_group.value_counts().to_dict(), "variants": [name for name, *_ in variants], "oof_auc": {name: float(roc_auc_score(labels, values)) for name, values in oof.items()}, "fold_auc_mean": {name: {column: float(fold_results.loc[fold_results.variant == name, column].mean()) for column in ["test_auc_global", "test_auc_ensemble"]} for name, *_ in variants}, "tier_oof_auc": tier_metrics, "parameters": vars(args), "protocol": "Frozen outer CV; early stopping uses only a stratified validation subset of outer training. FDA/DILIst information is used exclusively as pre-specified train loss weights and for post-hoc tier reporting, never as a classifier input.", "primary_output": "*_global (global head, usable for a novel compound without source provenance)", "secondary_output": "*_ensemble (uses known source membership; report only as a merged-benchmark diagnostic)", "warning": "Comparing several robust-loss variants is exploratory model selection. Confirm any selected variant on an untouched external or newly frozen evaluation set."}
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
