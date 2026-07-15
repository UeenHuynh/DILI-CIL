"""Masked multi-task learning: DILI plus ToxCast phenotypic toxicity tasks.

The shared encoder sees Morgan/MACCS fingerprints.  The primary head predicts
DILI for every compound.  Auxiliary heads predict ToxCast APR-HepG2 endpoint
hits only when the compound was actually tested in that endpoint; untested
assays are masked, never converted into negative labels.  Outer-test DILI
labels and outer-test assay labels are never used to fit a fold model.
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="features/merged_dili_without_fda_vless_ambiguous_padel_16092.csv")
    parser.add_argument("--toxcast", default="features/external_toxcast_apr_hepg2_stress_features.csv")
    parser.add_argument("--splits", default="data/splits/merged_without_fda_vless_ambiguous_cv5_seed42.csv")
    parser.add_argument("--output-dir", default="manuscript/experiments/multitask_morgan_toxcast_cv")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-fraction", type=float, default=0.15)
    parser.add_argument("--min-observed", type=int, default=80)
    parser.add_argument("--min-per-class", type=int, default=10)
    parser.add_argument("--auxiliary-weight", type=float, default=0.30)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--hidden", type=int, default=384)
    parser.add_argument("--latent", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    seed = int(seed); random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False


def validate(dataframe: pd.DataFrame, split: pd.DataFrame) -> np.ndarray:
    expected = {"row_index", "mol_id", "label", "fold"}
    if set(split.columns) != expected: raise ValueError("Split must contain row_index,mol_id,label,fold")
    check = dataframe[["row_index", "mol_id", "label"]].merge(split, on="row_index", how="outer", suffixes=("_data", "_split"), indicator=True)
    if len(check) != len(dataframe) or not (check["_merge"] == "both").all() or not (check.mol_id_data == check.mol_id_split).all() or not (check.label_data == check.label_split).all(): raise ValueError("Split identity/labels do not match benchmark")
    return split.sort_values("row_index").fold.to_numpy(dtype=int)


def morgan(smiles: list[str]) -> np.ndarray:
    RDLogger.DisableLog("rdApp.warning"); generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
    values = np.zeros((len(smiles), 1190), dtype=np.float32)
    for row, text in enumerate(smiles):
        molecule = Chem.MolFromSmiles(text)
        if molecule is None: raise ValueError(f"Invalid SMILES at row {row}")
        fp, keys = np.zeros(1024, dtype=np.int8), np.zeros(166, dtype=np.int8)
        DataStructs.ConvertToNumpyArray(generator.GetFingerprint(molecule), fp); DataStructs.ConvertToNumpyArray(MACCSkeys.GenMACCSKeys(molecule), keys)
        values[row] = np.concatenate((fp, keys[1:]))
    return values


def make_auxiliary(base: pd.DataFrame, toxcast: pd.DataFrame, args: argparse.Namespace) -> tuple[np.ndarray, np.ndarray, list[str]]:
    if toxcast.mol_id.duplicated().any(): raise ValueError("ToxCast mol_id must be unique")
    table = toxcast.set_index("mol_id").loc[base.mol_id].reset_index(drop=True)
    tasks, labels, masks = [], [], []
    for tested_column in [name for name in table.columns if name.startswith("toxcast_apr_hepg2_") and name.endswith("_tested")]:
        hit_column = tested_column.removesuffix("_tested") + "_hit"
        if hit_column not in table: continue
        observed = table[tested_column].fillna(0).to_numpy(dtype=int) == 1
        values = table[hit_column].fillna(0).to_numpy(dtype=int)
        if observed.sum() < args.min_observed: continue
        counts = np.bincount(values[observed], minlength=2)
        if counts.min() < args.min_per_class: continue
        tasks.append(tested_column.removesuffix("_tested")); labels.append(values.astype(np.float32)); masks.append(observed.astype(np.float32))
    if not tasks: raise ValueError("No APR-HepG2 tasks met min-observed/min-per-class thresholds")
    return np.column_stack(labels), np.column_stack(masks), tasks


class MultiTaskNet(nn.Module):
    def __init__(self, features: int, tasks: int, hidden: int, latent: int, dropout: float) -> None:
        super().__init__(); self.encoder = nn.Sequential(nn.Linear(features, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, latent), nn.GELU()); self.dili = nn.Linear(latent, 1); self.assays = nn.Linear(latent, tasks)
    def forward(self, values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        latent = self.encoder(values); return self.dili(latent).squeeze(1), self.assays(latent)


def make_loader(features: np.ndarray, dili: np.ndarray, auxiliary: np.ndarray, mask: np.ndarray, indices: np.ndarray, batch_size: int, shuffle: bool) -> DataLoader:
    return DataLoader(TensorDataset(torch.from_numpy(features[indices]), torch.from_numpy(dili[indices].astype(np.float32)), torch.from_numpy(auxiliary[indices]), torch.from_numpy(mask[indices])), batch_size=batch_size, shuffle=shuffle, pin_memory=torch.cuda.is_available())


@torch.no_grad()
def probabilities(model: MultiTaskNet, features: np.ndarray, dili: np.ndarray, auxiliary: np.ndarray, mask: np.ndarray, indices: np.ndarray, args: argparse.Namespace, device: torch.device) -> np.ndarray:
    model.eval(); values=[]
    for x, _, _, _ in make_loader(features, dili, auxiliary, mask, indices, args.batch_size, False): values.append(torch.sigmoid(model(x.to(device, non_blocking=True))[0]).cpu().numpy())
    return np.concatenate(values)


def fit(features: np.ndarray, dili: np.ndarray, auxiliary: np.ndarray, mask: np.ndarray, train: np.ndarray, validation: np.ndarray, args: argparse.Namespace, seed: int, device: torch.device) -> tuple[MultiTaskNet, int, float]:
    set_seed(seed); model = MultiTaskNet(features.shape[1], auxiliary.shape[1], args.hidden, args.latent, args.dropout).to(device); optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    best_state, best_auc, best_epoch, patience = None, -np.inf, 0, args.patience
    for epoch in range(1, args.epochs + 1):
        model.train()
        for x, y, aux, observed in make_loader(features, dili, auxiliary, mask, train, args.batch_size, True):
            x, y, aux, observed = x.to(device, non_blocking=True), y.to(device, non_blocking=True), aux.to(device, non_blocking=True), observed.to(device, non_blocking=True)
            dili_logit, aux_logit = model(x)
            dili_loss = nn.functional.binary_cross_entropy_with_logits(dili_logit, y)
            aux_loss = nn.functional.binary_cross_entropy_with_logits(aux_logit, aux, reduction="none")
            aux_loss = (aux_loss * observed).sum() / observed.sum().clamp_min(1.0)
            loss = dili_loss + args.auxiliary_weight * aux_loss
            optimizer.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); optimizer.step()
        auc = float(roc_auc_score(dili[validation], probabilities(model, features, dili, auxiliary, mask, validation, args, device)))
        if auc > best_auc + 1e-8: best_state, best_auc, best_epoch, patience = copy.deepcopy(model.state_dict()), auc, epoch, args.patience
        else:
            patience -= 1
            if patience == 0: break
    assert best_state is not None; model.load_state_dict(best_state); return model, best_epoch, best_auc


def main() -> None:
    args = parse_args()
    if args.device == "cuda" and not torch.cuda.is_available(): raise RuntimeError("CUDA requested but unavailable")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device))
    base = pd.read_csv(project_path(args.data), usecols=["mol_id", "canon", "label"]).reset_index(names="row_index")
    labels, folds = base.label.to_numpy(dtype=int), validate(base, pd.read_csv(project_path(args.splits)))
    auxiliary, mask, tasks = make_auxiliary(base, pd.read_csv(project_path(args.toxcast)), args)
    print("Building Morgan1024+MACCS166...", flush=True); features = morgan(base.canon.astype(str).tolist())
    print(f"Masked multi-task Morgan | n={len(labels)} tasks={len(tasks)} device={device}", flush=True)
    oof=np.full(len(labels),np.nan); rows=[]
    for fold in sorted(np.unique(folds)):
        outer_train, outer_test=np.flatnonzero(folds!=fold),np.flatnonzero(folds==fold)
        splitter=StratifiedShuffleSplit(n_splits=1,test_size=args.validation_fraction,random_state=args.seed+int(fold)); train_rel,val_rel=next(splitter.split(outer_train,labels[outer_train])); train,validation=outer_train[train_rel],outer_train[val_rel]
        model,epoch,val_auc=fit(features,labels,auxiliary,mask,train,validation,args,args.seed+int(fold)*1000,device); oof[outer_test]=probabilities(model,features,labels,auxiliary,mask,outer_test,args,device); test_auc=float(roc_auc_score(labels[outer_test],oof[outer_test])); rows.append({"fold":int(fold),"best_epoch":epoch,"validation_auc":val_auc,"test_auc":test_auc}); print(f"fold={fold} epoch={epoch} validation_auc={val_auc:.4f} test_auc={test_auc:.4f}",flush=True)
        del model
        if device.type=="cuda": torch.cuda.empty_cache()
    output=project_path(args.output_dir); output.mkdir(parents=True,exist_ok=True); result=pd.DataFrame(rows); result.to_csv(output/'fold_results.csv',index=False); pd.DataFrame({"mol_id":base.mol_id,"label":labels,"fold":folds,"oof_multitask_morgan":oof}).to_csv(output/'oof_predictions.csv',index=False)
    task_info=[{"task":task,"observed":int(mask[:,position].sum()),"positives":int((auxiliary[:,position]*mask[:,position]).sum())} for position,task in enumerate(tasks)]
    summary={"model":"Masked multi-task Morgan encoder: DILI + APR-HepG2 ToxCast hit heads","data":str(project_path(args.data).relative_to(PROJECT_ROOT)),"toxcast":str(project_path(args.toxcast).relative_to(PROJECT_ROOT)),"split_file":str(project_path(args.splits).relative_to(PROJECT_ROOT)),"n_compounds":len(labels),"auxiliary_tasks":task_info,"auc_mean":float(result.test_auc.mean()),"auc_std":float(result.test_auc.std(ddof=0)),"oof_auc":float(roc_auc_score(labels,oof)),"parameters":vars(args),"protocol":"Frozen outer CV. Each auxiliary BCE is masked to experimentally tested compounds; untested assays create zero loss and are never treated as negatives."}; (output/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8'); print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)


if __name__ == "__main__": main()
