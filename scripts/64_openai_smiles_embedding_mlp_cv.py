"""Frozen-CV evaluation of OpenAI SMILES embeddings: full MLP and PCA(10)+MLP.

PCA/scaling are fit separately inside each outer-training partition. Checkpoints
are selected by an inner validation split, never by the outer test fold.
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
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


ROOT = Path(__file__).resolve().parents[1]


def path(value: str) -> Path:
    value_path = Path(value)
    return value_path if value_path.is_absolute() else ROOT / value_path


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="features/merged_dili_without_fda_vless_ambiguous_padel_16092.csv")
    parser.add_argument("--embeddings", default="features/openai_text_embedding_3_large_smiles_embeddings.npz")
    parser.add_argument("--splits", default="data/splits/merged_without_fda_vless_ambiguous_cv5_seed42.csv")
    parser.add_argument("--output-dir", default="manuscript/experiments/openai_smiles_embedding_mlp_cv")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-fraction", type=float, default=0.15)
    parser.add_argument("--pca-components", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--hidden", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.30)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    return parser.parse_args()


def set_seed(value: int) -> None:
    value = int(value); random.seed(value); np.random.seed(value); torch.manual_seed(value)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(value)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False


def validate(data: pd.DataFrame, split: pd.DataFrame) -> np.ndarray:
    expected = {"row_index", "mol_id", "label", "fold"}
    if set(split.columns) != expected: raise ValueError("Split must contain row_index,mol_id,label,fold")
    joined = data[["row_index", "mol_id", "label"]].merge(split, on="row_index", how="outer", suffixes=("_data", "_split"), indicator=True)
    if len(joined) != len(data) or not (joined["_merge"] == "both").all() or not (joined.mol_id_data == joined.mol_id_split).all() or not (joined.label_data == joined.label_split).all(): raise ValueError("Split identity or labels do not match benchmark")
    return split.sort_values("row_index").fold.to_numpy(dtype=int)


class MLP(nn.Module):
    def __init__(self, features: int, hidden: int, dropout: float) -> None:
        super().__init__(); self.layers=nn.Sequential(nn.Linear(features,hidden),nn.LayerNorm(hidden),nn.GELU(),nn.Dropout(dropout),nn.Linear(hidden,1))
    def forward(self, values: torch.Tensor) -> torch.Tensor: return self.layers(values).squeeze(1)


def fit_predict(train_x: np.ndarray, train_y: np.ndarray, validation_x: np.ndarray, validation_y: np.ndarray, test_x: np.ndarray, args: argparse.Namespace, seed: int, device: torch.device) -> tuple[np.ndarray, int, float]:
    set_seed(seed); model=MLP(train_x.shape[1],args.hidden,args.dropout).to(device); optimizer=torch.optim.AdamW(model.parameters(),lr=args.learning_rate,weight_decay=args.weight_decay); best,best_auc,best_epoch,remaining=None,-np.inf,0,args.patience
    loader=DataLoader(TensorDataset(torch.from_numpy(train_x),torch.from_numpy(train_y.astype(np.float32))),batch_size=args.batch_size,shuffle=True,pin_memory=torch.cuda.is_available())
    for epoch in range(1,args.epochs+1):
        model.train()
        for x,y in loader:
            x,y=x.to(device,non_blocking=True),y.to(device,non_blocking=True); loss=nn.functional.binary_cross_entropy_with_logits(model(x),y); optimizer.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),5.0); optimizer.step()
        model.eval()
        with torch.no_grad(): validation_probability=torch.sigmoid(model(torch.from_numpy(validation_x).to(device))).cpu().numpy()
        auc=float(roc_auc_score(validation_y,validation_probability))
        if auc>best_auc+1e-8: best,best_auc,best_epoch,remaining=copy.deepcopy(model.state_dict()),auc,epoch,args.patience
        else:
            remaining-=1
            if remaining==0: break
    model.load_state_dict(best); model.eval()
    with torch.no_grad(): probability=torch.sigmoid(model(torch.from_numpy(test_x).to(device))).cpu().numpy()
    return probability,best_epoch,best_auc


def fold_features(values: np.ndarray, train: np.ndarray, validation: np.ndarray, test: np.ndarray, components: int | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    scaler=StandardScaler(); train_x=scaler.fit_transform(values[train]); validation_x=scaler.transform(values[validation]); test_x=scaler.transform(values[test])
    if components is not None:
        pca=PCA(n_components=components,random_state=0); train_x=pca.fit_transform(train_x); validation_x=pca.transform(validation_x); test_x=pca.transform(test_x)
    return train_x.astype(np.float32),validation_x.astype(np.float32),test_x.astype(np.float32)


def main() -> None:
    args=arguments()
    if args.device=="cuda" and not torch.cuda.is_available(): raise RuntimeError("CUDA requested but unavailable")
    device=torch.device("cuda" if args.device=="auto" and torch.cuda.is_available() else ("cpu" if args.device=="auto" else args.device))
    data=pd.read_csv(path(args.data),usecols=["mol_id","label"]).reset_index(names="row_index"); labels,folds=data.label.to_numpy(dtype=int),validate(data,pd.read_csv(path(args.splits)))
    archive=np.load(path(args.embeddings),allow_pickle=False); ids=archive["mol_id"].astype(str); values=archive["embeddings"].astype(np.float32)
    if len(ids)!=len(data) or len(set(ids))!=len(ids): raise ValueError("Embedding IDs must be unique and have the same row count as benchmark")
    index={identifier:number for number,identifier in enumerate(ids)}
    if any(str(identifier) not in index for identifier in data.mol_id): raise ValueError("Embedding file does not cover every benchmark mol_id")
    values=values[[index[str(identifier)] for identifier in data.mol_id]]
    variants={"openai_full_mlp":None,"openai_pca10_mlp":args.pca_components}; output={name:np.full(len(data),np.nan) for name in variants}; reports=[]
    print(f"OpenAI SMILES embedding MLP CV | n={len(data)} dimensions={values.shape[1]} device={device}",flush=True)
    for fold in sorted(np.unique(folds)):
        outer_train,test=np.flatnonzero(folds!=fold),np.flatnonzero(folds==fold); splitter=StratifiedShuffleSplit(n_splits=1,test_size=args.validation_fraction,random_state=args.seed+int(fold)); train_relative,validation_relative=next(splitter.split(outer_train,labels[outer_train])); train,validation=outer_train[train_relative],outer_train[validation_relative]; row={"fold":int(fold)}
        for number,(name,components) in enumerate(variants.items()):
            train_x,validation_x,test_x=fold_features(values,train,validation,test,components); probability,epoch,validation_auc=fit_predict(train_x,labels[train],validation_x,labels[validation],test_x,args,args.seed+int(fold)*100+number,device); output[name][test]=probability; row.update({f"{name}_epoch":epoch,f"{name}_validation_auc":validation_auc,f"{name}_test_auc":float(roc_auc_score(labels[test],probability))})
        reports.append(row); print(f"fold={fold} full={row['openai_full_mlp_test_auc']:.4f} pca={row['openai_pca10_mlp_test_auc']:.4f}",flush=True)
        if device.type=="cuda": torch.cuda.empty_cache()
    folder=path(args.output_dir); folder.mkdir(parents=True,exist_ok=True); frame=pd.DataFrame(reports); frame.to_csv(folder/"fold_results.csv",index=False); pd.DataFrame({"mol_id":data.mol_id,"label":labels,"fold":folds,**{f"oof_{name}":scores for name,scores in output.items()}}).to_csv(folder/"oof_predictions.csv",index=False)
    summary={"model":"OpenAI text-embedding-3-large canonical-SMILES MLP baselines","embedding_file":str(path(args.embeddings).relative_to(ROOT)),"split_file":str(path(args.splits).relative_to(ROOT)),"n_compounds":len(data),"embedding_dimensions":int(values.shape[1]),"oof_auc":{name:float(roc_auc_score(labels,scores)) for name,scores in output.items()},"fold_auc_mean":{name:float(frame[f'{name}_test_auc'].mean()) for name in variants},"parameters":vars(args),"protocol":"Frozen outer CV. StandardScaler and PCA are fit only on each outer-training partition; MLP checkpoint selection uses a stratified validation subset of outer training."}; (folder/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n",encoding="utf-8"); print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)


if __name__=="__main__": main()
