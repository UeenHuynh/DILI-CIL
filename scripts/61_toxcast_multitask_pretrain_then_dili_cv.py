"""Pretrain a Morgan encoder on non-DILI ToxCast tasks, then fine-tune DILI.

For transparency each frozen DILI outer fold compares the same architecture
from scratch with the external-ToxCast-pretrained encoder.  The pretraining
corpus made by script 60 excludes all 2,080 merged DILI structures, so no outer
test compound or DILI label reaches the pretraining stage.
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


ROOT = Path(__file__).resolve().parents[1]


def path(value: str) -> Path:
    value_path = Path(value)
    return value_path if value_path.is_absolute() else ROOT / value_path


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default="features/toxcast_hepatic_multitask_pretrain.npz")
    parser.add_argument("--data", default="features/merged_dili_without_fda_vless_ambiguous_padel_16092.csv")
    parser.add_argument("--splits", default="data/splits/merged_without_fda_vless_ambiguous_cv5_seed42.csv")
    parser.add_argument("--output-dir", default="manuscript/experiments/toxcast_multitask_pretrain_dili_cv")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pretrain-epochs", type=int, default=80)
    parser.add_argument("--dili-epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--validation-fraction", type=float, default=0.15)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--pretrain-batch-size", type=int, default=None, help="Overrides --batch-size only for the 7k-compound external ToxCast pretraining corpus.")
    parser.add_argument("--dili-batch-size", type=int, default=None, help="Overrides --batch-size only for small DILI fine-tuning folds.")
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--hidden", type=int, default=512)
    parser.add_argument("--latent", type=int, default=192)
    parser.add_argument("--dropout", type=float, default=0.20)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    return parser.parse_args()


def seed(value: int) -> None:
    value = int(value); random.seed(value); np.random.seed(value); torch.manual_seed(value)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(value)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False


def validate(data: pd.DataFrame, split: pd.DataFrame) -> np.ndarray:
    expected = {"row_index", "mol_id", "label", "fold"}
    if set(split.columns) != expected: raise ValueError("Split must contain row_index,mol_id,label,fold")
    joined = data[["row_index", "mol_id", "label"]].merge(split, on="row_index", how="outer", suffixes=("_data", "_split"), indicator=True)
    if len(joined) != len(data) or not (joined["_merge"] == "both").all() or not (joined.mol_id_data == joined.mol_id_split).all() or not (joined.label_data == joined.label_split).all(): raise ValueError("Split identity/labels do not match benchmark")
    return split.sort_values("row_index").fold.to_numpy(dtype=int)


def morgan(smiles: list[str]) -> np.ndarray:
    RDLogger.DisableLog("rdApp.warning"); generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024); matrix = np.zeros((len(smiles), 1190), dtype=np.float32)
    for index, text in enumerate(smiles):
        molecule = Chem.MolFromSmiles(text)
        if molecule is None: raise ValueError(f"Invalid SMILES at row {index}")
        circular, keys = np.zeros(1024, dtype=np.int8), np.zeros(166, dtype=np.int8); DataStructs.ConvertToNumpyArray(generator.GetFingerprint(molecule), circular); DataStructs.ConvertToNumpyArray(MACCSkeys.GenMACCSKeys(molecule), keys); matrix[index] = np.concatenate((circular, keys[1:]))
    return matrix


class Encoder(nn.Module):
    def __init__(self, features: int, hidden: int, latent: int, dropout: float) -> None:
        super().__init__(); self.layers = nn.Sequential(nn.Linear(features, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, latent), nn.GELU())
    def forward(self, values: torch.Tensor) -> torch.Tensor: return self.layers(values)


def loader(*arrays: np.ndarray, batch_size: int, shuffle: bool) -> DataLoader:
    return DataLoader(TensorDataset(*[torch.from_numpy(item) for item in arrays]), batch_size=batch_size, shuffle=shuffle, pin_memory=torch.cuda.is_available())


def pretrain_batch_size(args: argparse.Namespace) -> int:
    return args.pretrain_batch_size or args.batch_size


def dili_batch_size(args: argparse.Namespace) -> int:
    return args.dili_batch_size or args.batch_size


def pretrain(features: np.ndarray, targets: np.ndarray, observed: np.ndarray, tasks: int, args: argparse.Namespace, device: torch.device) -> dict[str, torch.Tensor]:
    seed(args.seed); encoder = Encoder(features.shape[1], args.hidden, args.latent, args.dropout).to(device); head = nn.Linear(args.latent, tasks).to(device); optimizer = torch.optim.AdamW(list(encoder.parameters()) + list(head.parameters()), lr=args.learning_rate, weight_decay=args.weight_decay)
    for epoch in range(1, args.pretrain_epochs + 1):
        encoder.train(); head.train(); losses=[]
        for x, y, mask in loader(features, targets, observed, batch_size=pretrain_batch_size(args), shuffle=True):
            x, y, mask = x.to(device, non_blocking=True), y.to(device, non_blocking=True), mask.to(device, non_blocking=True)
            raw = nn.functional.binary_cross_entropy_with_logits(head(encoder(x)), y, reduction="none"); loss = (raw * mask).sum() / mask.sum().clamp_min(1.0); optimizer.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(list(encoder.parameters()) + list(head.parameters()), 5.0); optimizer.step(); losses.append(float(loss.detach().cpu()))
        if epoch == 1 or epoch % 10 == 0 or epoch == args.pretrain_epochs: print(f"pretrain_epoch={epoch} masked_bce={np.mean(losses):.6f}", flush=True)
    return copy.deepcopy(encoder.state_dict())


def train_dili(features: np.ndarray, labels: np.ndarray, train: np.ndarray, validation: np.ndarray, initial: dict[str, torch.Tensor] | None, args: argparse.Namespace, fold_seed: int, device: torch.device) -> tuple[nn.Module, int, float]:
    seed(fold_seed); encoder = Encoder(features.shape[1], args.hidden, args.latent, args.dropout)
    if initial is not None: encoder.load_state_dict(initial)
    model = nn.Sequential(encoder, nn.Linear(args.latent, 1)).to(device); optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay); best, best_auc, best_epoch, remaining = None, -np.inf, 0, args.patience
    for epoch in range(1, args.dili_epochs + 1):
        model.train()
        for x, y in loader(features[train], labels[train].astype(np.float32), batch_size=dili_batch_size(args), shuffle=True):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True); loss = nn.functional.binary_cross_entropy_with_logits(model(x).squeeze(1), y); optimizer.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); optimizer.step()
        model.eval()
        with torch.no_grad(): score = torch.sigmoid(model(torch.from_numpy(features[validation]).to(device)).squeeze(1)).cpu().numpy()
        auc = float(roc_auc_score(labels[validation], score))
        if auc > best_auc + 1e-8: best, best_auc, best_epoch, remaining = copy.deepcopy(model.state_dict()), auc, epoch, args.patience
        else:
            remaining -= 1
            if remaining == 0: break
    model.load_state_dict(best); return model, best_epoch, best_auc


def predict(model: nn.Module, features: np.ndarray, indices: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    with torch.no_grad(): return torch.sigmoid(model(torch.from_numpy(features[indices]).to(device)).squeeze(1)).cpu().numpy()


def main() -> None:
    args = arguments()
    if args.device == "cuda" and not torch.cuda.is_available(): raise RuntimeError("CUDA requested but unavailable")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device))
    archive = np.load(path(args.corpus), allow_pickle=False); corpus_smiles, corpus_y, corpus_mask = archive["canon"].astype(str), archive["labels"].astype(np.float32), archive["observed"].astype(np.float32)
    base = pd.read_csv(path(args.data), usecols=["mol_id", "canon", "label"]).reset_index(names="row_index"); labels, folds = base.label.to_numpy(dtype=int), validate(base, pd.read_csv(path(args.splits)))
    if set(corpus_smiles).intersection(set(base.canon.astype(str))): raise ValueError("Pretraining corpus overlaps DILI structures; rerun script 60")
    print(f"Building external Morgan fingerprints for {len(corpus_smiles):,} non-DILI ToxCast compounds...", flush=True); external_x = morgan(corpus_smiles.tolist()); print("Building DILI Morgan fingerprints...", flush=True); dili_x = morgan(base.canon.astype(str).tolist())
    print(f"External ToxCast multitask pretrain | corpus={len(external_x):,} tasks={corpus_y.shape[1]} DILI={len(base)} device={device}", flush=True); initial = pretrain(external_x, corpus_y, corpus_mask, corpus_y.shape[1], args, device)
    output = {"scratch": np.full(len(base), np.nan), "toxcast_pretrained": np.full(len(base), np.nan)}; reports=[]
    for fold in sorted(np.unique(folds)):
        outer_train, test = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold); splitter = StratifiedShuffleSplit(n_splits=1, test_size=args.validation_fraction, random_state=args.seed + int(fold)); train_relative, val_relative = next(splitter.split(outer_train, labels[outer_train])); train, validation = outer_train[train_relative], outer_train[val_relative]
        row={"fold": int(fold)}
        for number, (name, state) in enumerate((("scratch", None), ("toxcast_pretrained", initial))):
            model, epoch, val_auc = train_dili(dili_x, labels, train, validation, state, args, args.seed + int(fold) * 1000 + number * 100, device); output[name][test] = predict(model, dili_x, test, device); row.update({f"{name}_epoch": epoch, f"{name}_validation_auc": val_auc, f"{name}_test_auc": float(roc_auc_score(labels[test], output[name][test]))}); del model
        reports.append(row); print(f"fold={fold} scratch={row['scratch_test_auc']:.4f} pretrained={row['toxcast_pretrained_test_auc']:.4f}", flush=True)
        if device.type == "cuda": torch.cuda.empty_cache()
    folder=path(args.output_dir); folder.mkdir(parents=True, exist_ok=True); pd.DataFrame(reports).to_csv(folder / "fold_results.csv", index=False); pd.DataFrame({"mol_id":base.mol_id,"label":labels,"fold":folds,**{f"oof_{key}":value for key,value in output.items()}}).to_csv(folder / "oof_predictions.csv",index=False)
    summary={"model":"External non-DILI ToxCast hepatic/mitochondrial multitask pretraining then DILI fine-tuning", "corpus":str(path(args.corpus).relative_to(ROOT)), "split_file":str(path(args.splits).relative_to(ROOT)), "n_external_non_dili":len(external_x), "n_tasks":int(corpus_y.shape[1]), "effective_batch_sizes":{"pretrain":pretrain_batch_size(args),"dili_finetune":dili_batch_size(args)}, "oof_auc":{name:float(roc_auc_score(labels,value)) for name,value in output.items()}, "fold_auc_mean":{name:float(pd.DataFrame(reports)[f'{name}_test_auc'].mean()) for name in output}, "parameters":vars(args), "protocol":"All 2,080 merged DILI structures were excluded from external pretraining. Each outer DILI test fold is evaluated once; model selection uses a validation subset of outer training only."}; (folder / "summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n",encoding="utf-8"); print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)


if __name__ == "__main__": main()
