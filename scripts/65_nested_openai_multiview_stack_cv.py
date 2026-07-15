"""Leakage-safe nested fusion: six structural/ToxCast XGB models plus OpenAI MLP.

OpenAI canonical-SMILES embeddings are precomputed without labels. In each outer
fold, the OpenAI MLP and each XGB learner produce inner-OOF predictions from
outer training only. A regularized logistic stacker sees only that inner-OOF
matrix before predicting the untouched outer test fold.
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("nested_toxcast_shared", ROOT / "scripts" / "62_nested_toxcast_pretrained_multiview_stack_cv.py")
if spec is None or spec.loader is None:
    raise RuntimeError("Could not load shared structural/ToxCast helper")
shared = importlib.util.module_from_spec(spec)
spec.loader.exec_module(shared)


def path(value: str) -> Path:
    value_path = Path(value)
    return value_path if value_path.is_absolute() else ROOT / value_path


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="features/merged_dili_without_fda_vless_ambiguous_padel_16092.csv")
    parser.add_argument("--mito", default="features/external_toxcast_mito_features.csv")
    parser.add_argument("--apr", default="features/external_toxcast_apr_hepg2_stress_features.csv")
    parser.add_argument("--openai-embeddings", default="features/openai_text_embedding_3_large_smiles_embeddings.npz")
    parser.add_argument("--splits", default="data/splits/merged_without_fda_vless_ambiguous_cv5_seed42.csv")
    parser.add_argument("--output-dir", default="manuscript/experiments/nested_openai_multiview_stack_cv")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--inner-folds", type=int, default=3)
    parser.add_argument("--n-estimators", type=int, default=500)
    parser.add_argument("--max-depth", type=int, default=6)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--subsample", type=float, default=0.8)
    parser.add_argument("--colsample-bytree", type=float, default=0.5)
    parser.add_argument("--n-jobs", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--validation-fraction", type=float, default=0.15)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--neural-learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--hidden", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.30)
    parser.add_argument("--vote-l2", type=float, default=0.02, help="L2 shrinkage of train-only soft-vote weights toward equal weights.")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    return parser.parse_args()


def seed(value: int) -> None:
    value = int(value); random.seed(value); np.random.seed(value); torch.manual_seed(value)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(value)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False


class OpenAIEmbeddingMLP(nn.Module):
    def __init__(self, features: int, hidden: int, dropout: float) -> None:
        super().__init__(); self.layers = nn.Sequential(nn.Linear(features, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, 1))
    def forward(self, values: torch.Tensor) -> torch.Tensor: return self.layers(values).squeeze(1)


def aligned_openai_embeddings(data: pd.DataFrame, archive_path: Path) -> np.ndarray:
    archive = np.load(archive_path, allow_pickle=False); ids, values = archive["mol_id"].astype(str), archive["embeddings"].astype(np.float32)
    if len(ids) != len(data) or len(set(ids)) != len(ids): raise ValueError("OpenAI embedding IDs must be unique and have the same row count as the benchmark")
    positions = {identifier: number for number, identifier in enumerate(ids)}
    if any(str(identifier) not in positions for identifier in data.mol_id): raise ValueError("OpenAI embeddings do not cover every benchmark mol_id")
    return values[[positions[str(identifier)] for identifier in data.mol_id]]


def openai_mlp_predict(values: np.ndarray, labels: np.ndarray, fit: np.ndarray, target: np.ndarray, args: argparse.Namespace, value_seed: int, device: torch.device) -> tuple[np.ndarray, int, float]:
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=args.validation_fraction, random_state=value_seed)
    train_relative, validation_relative = next(splitter.split(fit, labels[fit])); train, validation = fit[train_relative], fit[validation_relative]
    scaler = StandardScaler(); train_x = scaler.fit_transform(values[train]).astype(np.float32); validation_x = scaler.transform(values[validation]).astype(np.float32); target_x = scaler.transform(values[target]).astype(np.float32)
    seed(value_seed); model = OpenAIEmbeddingMLP(train_x.shape[1], args.hidden, args.dropout).to(device); optimizer = torch.optim.AdamW(model.parameters(), lr=args.neural_learning_rate, weight_decay=args.weight_decay); best, best_auc, best_epoch, remaining = None, -np.inf, 0, args.patience
    loader = DataLoader(TensorDataset(torch.from_numpy(train_x), torch.from_numpy(labels[train].astype(np.float32))), batch_size=args.batch_size, shuffle=True, pin_memory=torch.cuda.is_available())
    for epoch in range(1, args.epochs + 1):
        model.train()
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True); loss = nn.functional.binary_cross_entropy_with_logits(model(x), y); optimizer.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); optimizer.step()
        model.eval()
        with torch.no_grad(): validation_probability = torch.sigmoid(model(torch.from_numpy(validation_x).to(device))).cpu().numpy()
        auc = float(roc_auc_score(labels[validation], validation_probability))
        if auc > best_auc + 1e-8: best, best_auc, best_epoch, remaining = copy.deepcopy(model.state_dict()), auc, epoch, args.patience
        else:
            remaining -= 1
            if remaining == 0: break
    model.load_state_dict(best); model.eval()
    with torch.no_grad(): probability = torch.sigmoid(model(torch.from_numpy(target_x).to(device))).cpu().numpy()
    del model
    if device.type == "cuda": torch.cuda.empty_cache()
    return probability, best_epoch, best_auc


def fit_soft_vote_weights(predictions: np.ndarray, labels: np.ndarray, l2: float) -> np.ndarray:
    """Fit convex probability-average weights only on an inner-OOF matrix."""
    count = predictions.shape[1]
    equal = np.full(count, 1.0 / count)
    def objective(weights: np.ndarray) -> float:
        probability = np.clip(predictions @ weights, 1e-6, 1.0 - 1e-6)
        return float(log_loss(labels, probability) + l2 * np.square(weights - equal).sum())
    result = minimize(objective, equal, method="SLSQP", bounds=[(0.0, 1.0)] * count, constraints={"type": "eq", "fun": lambda weights: weights.sum() - 1.0}, options={"maxiter": 1000, "ftol": 1e-10})
    if not result.success:
        raise RuntimeError(f"Soft-vote weight optimization failed: {result.message}")
    return np.maximum(result.x, 0.0) / np.maximum(result.x.sum(), 1e-12)


def main() -> None:
    args = arguments()
    if args.inner_folds < 2: raise ValueError("--inner-folds must be at least 2")
    if args.device == "cuda" and not torch.cuda.is_available(): raise RuntimeError("CUDA requested but unavailable")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device))
    data = pd.read_csv(path(args.data)).reset_index(names="row_index"); labels, folds = data.label.to_numpy(dtype=int), shared.validate(data, pd.read_csv(path(args.splits)))
    padel_columns = [column for column in data if column not in shared.META and pd.api.types.is_numeric_dtype(data[column])]; padel = data[padel_columns].to_numpy(dtype=np.float32)
    print("Building Morgan1024+MACCS166...", flush=True); morgan = shared.morgan(data.canon.astype(str).tolist())
    mito = shared.numeric_table(data, pd.read_csv(path(args.mito)), "mitochondrial ToxCast"); apr = shared.numeric_table(data, pd.read_csv(path(args.apr)), "APR-HepG2 ToxCast"); openai = aligned_openai_embeddings(data, path(args.openai_embeddings))
    learners = {"padel_xgb": [padel], "morgan_xgb": [morgan], "padel_mito_xgb": [padel, mito], "morgan_mito_xgb": [morgan, mito], "padel_apr_xgb": [padel, apr], "morgan_apr_xgb": [morgan, apr]}
    names = list(learners) + ["openai_full_mlp"]
    predicted = {name: np.full(len(data), np.nan) for name in names}; predicted["structural_toxcast_mean"] = np.full(len(data), np.nan); predicted["soft_vote_7_equal"] = np.full(len(data), np.nan); predicted["soft_vote_7_weighted"] = np.full(len(data), np.nan); predicted["nested_logistic_stack"] = np.full(len(data), np.nan); reports, vote_weights = [], []
    print(f"Nested OpenAI 7-view stack | n={len(data)} PaDEL={padel.shape[1]} Morgan={morgan.shape[1]} OpenAI={openai.shape[1]} device={device}", flush=True)
    for outer_fold in sorted(np.unique(folds)):
        outer_train, outer_test = np.flatnonzero(folds != outer_fold), np.flatnonzero(folds == outer_fold); inner = StratifiedKFold(n_splits=args.inner_folds, shuffle=True, random_state=args.seed + int(outer_fold)); inner_oof = {name: np.full(len(outer_train), np.nan) for name in names}; inner_epochs = []
        for inner_fold, (fit_relative, validation_relative) in enumerate(inner.split(outer_train, labels[outer_train]), start=1):
            fit, validation = outer_train[fit_relative], outer_train[validation_relative]
            for number, name in enumerate(learners): inner_oof[name][validation_relative] = shared.xgb_predict(learners[name], labels, fit, validation, args, args.seed + int(outer_fold) * 10000 + inner_fold * 100 + number)
            probability, epoch, _ = openai_mlp_predict(openai, labels, fit, validation, args, args.seed + int(outer_fold) * 10000 + inner_fold * 100 + 99, device); inner_oof["openai_full_mlp"][validation_relative] = probability; inner_epochs.append(epoch)
        train_matrix = np.column_stack([inner_oof[name] for name in names])
        if np.isnan(train_matrix).any(): raise RuntimeError("Incomplete inner-OOF matrix")
        stacker = LogisticRegression(C=0.1, solver="lbfgs", max_iter=3000, random_state=args.seed + int(outer_fold)).fit(train_matrix, labels[outer_train]); weights = fit_soft_vote_weights(train_matrix, labels[outer_train], args.vote_l2)
        test_matrix = [shared.xgb_predict(learners[name], labels, outer_train, outer_test, args, args.seed + int(outer_fold) * 100000 + number) for number, name in enumerate(learners)]
        probability, epoch, validation_auc = openai_mlp_predict(openai, labels, outer_train, outer_test, args, args.seed + int(outer_fold) * 100000 + 99, device); test_matrix.append(probability); test_matrix = np.column_stack(test_matrix)
        for number, name in enumerate(names): predicted[name][outer_test] = test_matrix[:, number]
        predicted["structural_toxcast_mean"][outer_test] = test_matrix[:, :6].mean(axis=1); predicted["soft_vote_7_equal"][outer_test] = test_matrix.mean(axis=1); predicted["soft_vote_7_weighted"][outer_test] = test_matrix @ weights; predicted["nested_logistic_stack"][outer_test] = stacker.predict_proba(test_matrix)[:, 1]
        row = {"fold": int(outer_fold), "openai_outer_epoch": epoch, "openai_outer_validation_auc": validation_auc, "openai_inner_epoch_mean": float(np.mean(inner_epochs))}
        for name, values in predicted.items(): row[f"test_auc_{name}"] = float(roc_auc_score(labels[outer_test], values[outer_test]))
        reports.append(row); vote_weights.append({"fold": int(outer_fold), **{name: float(weight) for name, weight in zip(names, weights)}}); print(f"fold={outer_fold} mean={row['test_auc_structural_toxcast_mean']:.4f} equal7={row['test_auc_soft_vote_7_equal']:.4f} weighted7={row['test_auc_soft_vote_7_weighted']:.4f} stack={row['test_auc_nested_logistic_stack']:.4f}", flush=True)
    output = path(args.output_dir); output.mkdir(parents=True, exist_ok=True); frame = pd.DataFrame(reports); frame.to_csv(output / "fold_results.csv", index=False); pd.DataFrame(vote_weights).to_csv(output / "soft_vote_weights.csv", index=False); pd.DataFrame({"mol_id": data.mol_id, "label": labels, "fold": folds, **{f"oof_{name}": values for name, values in predicted.items()}}).to_csv(output / "oof_predictions.csv", index=False)
    summary = {"model": "Nested inner-OOF structural/ToxCast XGBoost + OpenAI text-embedding-3-large MLP late fusion", "split_file": str(path(args.splits).relative_to(ROOT)), "openai_embedding_file": str(path(args.openai_embeddings).relative_to(ROOT)), "n_compounds": len(data), "feature_counts": {"padel": len(padel_columns), "morgan": int(morgan.shape[1]), "mito": int(mito.shape[1]), "apr": int(apr.shape[1]), "openai": int(openai.shape[1])}, "oof_auc": {name: float(roc_auc_score(labels, values)) for name, values in predicted.items()}, "fold_auc_mean": {column: float(frame[column].mean()) for column in frame.columns if column.startswith("test_auc_")}, "weighted_soft_vote_selection": {"objective": "inner-OOF log loss + L2 shrinkage toward equal weights", "l2": args.vote_l2, "weights_file": str((output / 'soft_vote_weights.csv').relative_to(ROOT))}, "parameters": vars(args), "protocol": "OpenAI embeddings are label-free canonical-SMILES representations. Each outer-fold stacker and weighted soft vote is fit only on base inner-OOF predictions from outer training. The OpenAI scaler and MLP checkpoint are fit only from the corresponding fit partition and validation subset."}
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"); print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__": main()
