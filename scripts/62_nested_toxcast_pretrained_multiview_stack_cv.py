"""Nested late fusion of structural/ToxCast XGBoost models and ToxCast-pretrained MLP.

For each frozen outer DILI fold, every base learner obtains an inner-OOF
prediction on outer training only.  The logistic meta-model is trained solely
on that matrix and predicts the untouched outer test fold once.  The auxiliary
ToxCast pretraining corpus contains no structures from the complete 2,080-row
DILI collection (enforced again at runtime).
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
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from xgboost import XGBClassifier


ROOT = Path(__file__).resolve().parents[1]
META = {"canon", "label", "sources", "fda_verified", "label_before_fda_fix", "fda_corrected", "smiles_corrected", "mol_id", "row_index"}
EXTERNAL_META = {"mol_id", "dtxsid", "toxcast_identity_status", "toxcast_mito_identity_matched"}


def path(value: str) -> Path:
    value_path = Path(value)
    return value_path if value_path.is_absolute() else ROOT / value_path


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="features/merged_dili_without_fda_vless_ambiguous_padel_16092.csv")
    parser.add_argument("--mito", default="features/external_toxcast_mito_features.csv")
    parser.add_argument("--apr", default="features/external_toxcast_apr_hepg2_stress_features.csv")
    parser.add_argument("--corpus", default="features/toxcast_hepatic_multitask_pretrain.npz")
    parser.add_argument("--splits", default="data/splits/merged_without_fda_vless_ambiguous_cv5_seed42.csv")
    parser.add_argument("--output-dir", default="manuscript/experiments/nested_toxcast_pretrained_multiview_stack_cv")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--inner-folds", type=int, default=3)
    parser.add_argument("--n-estimators", type=int, default=500)
    parser.add_argument("--max-depth", type=int, default=6)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--subsample", type=float, default=0.8)
    parser.add_argument("--colsample-bytree", type=float, default=0.5)
    parser.add_argument("--n-jobs", type=int, default=16)
    parser.add_argument("--pretrain-epochs", type=int, default=100)
    parser.add_argument("--dili-epochs", type=int, default=150)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--validation-fraction", type=float, default=0.15)
    parser.add_argument("--pretrain-batch-size", type=int, default=256)
    parser.add_argument("--dili-batch-size", type=int, default=256)
    parser.add_argument("--neural-learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--hidden", type=int, default=512)
    parser.add_argument("--latent", type=int, default=192)
    parser.add_argument("--dropout", type=float, default=0.20)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    return parser.parse_args()


def set_seed(value: int) -> None:
    value = int(value); random.seed(value); np.random.seed(value); torch.manual_seed(value)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(value)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False


def validate(data: pd.DataFrame, split: pd.DataFrame) -> np.ndarray:
    expected = {"row_index", "mol_id", "label", "fold"}
    if set(split.columns) != expected: raise ValueError("Split must contain exactly row_index,mol_id,label,fold")
    joined = data[["row_index", "mol_id", "label"]].merge(split, on="row_index", how="outer", suffixes=("_data", "_split"), indicator=True)
    if len(joined) != len(data) or not (joined["_merge"] == "both").all() or not (joined.mol_id_data == joined.mol_id_split).all() or not (joined.label_data == joined.label_split).all(): raise ValueError("Split identity or labels do not match benchmark")
    return split.sort_values("row_index").fold.to_numpy(dtype=int)


def numeric_table(base: pd.DataFrame, table: pd.DataFrame, name: str) -> np.ndarray:
    if "mol_id" not in table or table.mol_id.duplicated().any() or (~base.mol_id.isin(table.mol_id)).any(): raise ValueError(f"{name} must cover each benchmark mol_id exactly once")
    ordered = table.set_index("mol_id").loc[base.mol_id].reset_index(drop=True)
    columns = [column for column in ordered if column not in EXTERNAL_META and pd.api.types.is_numeric_dtype(ordered[column])]
    if not columns: raise ValueError(f"{name} has no numeric features")
    return ordered[columns].to_numpy(dtype=np.float32)


def morgan(smiles: list[str]) -> np.ndarray:
    RDLogger.DisableLog("rdApp.warning"); generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024); values = np.zeros((len(smiles), 1190), dtype=np.float32)
    for row, text in enumerate(smiles):
        molecule = Chem.MolFromSmiles(text)
        if molecule is None: raise ValueError(f"Invalid SMILES at row {row}")
        fp, keys = np.zeros(1024, dtype=np.int8), np.zeros(166, dtype=np.int8); DataStructs.ConvertToNumpyArray(generator.GetFingerprint(molecule), fp); DataStructs.ConvertToNumpyArray(MACCSkeys.GenMACCSKeys(molecule), keys); values[row] = np.concatenate((fp, keys[1:]))
    return values


def xgb(seed: int, args: argparse.Namespace) -> XGBClassifier:
    return XGBClassifier(objective="binary:logistic", eval_metric="logloss", n_estimators=args.n_estimators, max_depth=args.max_depth, learning_rate=args.learning_rate, subsample=args.subsample, colsample_bytree=args.colsample_bytree, random_state=seed, n_jobs=args.n_jobs, tree_method="hist", verbosity=0)


def xgb_predict(parts: list[np.ndarray], labels: np.ndarray, fit: np.ndarray, target: np.ndarray, args: argparse.Namespace, seed: int) -> np.ndarray:
    training, prediction = [], []
    for number, values in enumerate(parts):
        if number == 0: training.append(values[fit]); prediction.append(values[target])
        else:
            imputer = SimpleImputer(strategy="median", keep_empty_features=True); training.append(imputer.fit_transform(values[fit])); prediction.append(imputer.transform(values[target]))
    return xgb(seed, args).fit(np.hstack(training), labels[fit]).predict_proba(np.hstack(prediction))[:, 1]


class Encoder(nn.Module):
    def __init__(self, features: int, hidden: int, latent: int, dropout: float) -> None:
        super().__init__(); self.layers = nn.Sequential(nn.Linear(features, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, latent), nn.GELU())
    def forward(self, values: torch.Tensor) -> torch.Tensor: return self.layers(values)


def batches(features: np.ndarray, labels: np.ndarray, batch_size: int, shuffle: bool) -> DataLoader:
    return DataLoader(TensorDataset(torch.from_numpy(features), torch.from_numpy(labels)), batch_size=batch_size, shuffle=shuffle, pin_memory=torch.cuda.is_available())


def pretrain(features: np.ndarray, labels: np.ndarray, observed: np.ndarray, args: argparse.Namespace, device: torch.device) -> dict[str, torch.Tensor]:
    set_seed(args.seed); encoder=Encoder(features.shape[1],args.hidden,args.latent,args.dropout).to(device); head=nn.Linear(args.latent,labels.shape[1]).to(device); optimizer=torch.optim.AdamW(list(encoder.parameters())+list(head.parameters()),lr=args.neural_learning_rate,weight_decay=args.weight_decay)
    for epoch in range(1,args.pretrain_epochs+1):
        losses=[]; encoder.train(); head.train()
        for x,y,mask in DataLoader(TensorDataset(torch.from_numpy(features),torch.from_numpy(labels),torch.from_numpy(observed)),batch_size=args.pretrain_batch_size,shuffle=True,pin_memory=torch.cuda.is_available()):
            x,y,mask=x.to(device,non_blocking=True),y.to(device,non_blocking=True),mask.to(device,non_blocking=True); raw=nn.functional.binary_cross_entropy_with_logits(head(encoder(x)),y,reduction="none"); loss=(raw*mask).sum()/mask.sum().clamp_min(1.0); optimizer.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(list(encoder.parameters())+list(head.parameters()),5.0); optimizer.step(); losses.append(float(loss.detach().cpu()))
        if epoch == 1 or epoch % 20 == 0 or epoch == args.pretrain_epochs: print(f"pretrain_epoch={epoch} masked_bce={np.mean(losses):.6f}",flush=True)
    return copy.deepcopy(encoder.state_dict())


def neural_fit_predict(features: np.ndarray, labels: np.ndarray, fit: np.ndarray, target: np.ndarray, initial: dict[str, torch.Tensor], args: argparse.Namespace, seed: int, device: torch.device) -> tuple[np.ndarray, int, float]:
    splitter=StratifiedShuffleSplit(n_splits=1,test_size=args.validation_fraction,random_state=seed); train_relative,val_relative=next(splitter.split(fit,labels[fit])); train,validation=fit[train_relative],fit[val_relative]
    set_seed(seed); encoder=Encoder(features.shape[1],args.hidden,args.latent,args.dropout); encoder.load_state_dict(initial); model=nn.Sequential(encoder,nn.Linear(args.latent,1)).to(device); optimizer=torch.optim.AdamW(model.parameters(),lr=args.neural_learning_rate,weight_decay=args.weight_decay); best,best_auc,best_epoch,remaining=None,-np.inf,0,args.patience
    for epoch in range(1,args.dili_epochs+1):
        model.train()
        for x,y in batches(features[train],labels[train].astype(np.float32),args.dili_batch_size,True):
            x,y=x.to(device,non_blocking=True),y.to(device,non_blocking=True); loss=nn.functional.binary_cross_entropy_with_logits(model(x).squeeze(1),y); optimizer.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),5.0); optimizer.step()
        model.eval()
        with torch.no_grad(): validation_probability=torch.sigmoid(model(torch.from_numpy(features[validation]).to(device)).squeeze(1)).cpu().numpy()
        auc=float(roc_auc_score(labels[validation],validation_probability))
        if auc>best_auc+1e-8: best,best_auc,best_epoch,remaining=copy.deepcopy(model.state_dict()),auc,epoch,args.patience
        else:
            remaining-=1
            if remaining==0: break
    model.load_state_dict(best); model.eval()
    with torch.no_grad(): probability=torch.sigmoid(model(torch.from_numpy(features[target]).to(device)).squeeze(1)).cpu().numpy()
    del model
    if device.type=="cuda": torch.cuda.empty_cache()
    return probability,best_epoch,best_auc


def main() -> None:
    args=arguments()
    if args.inner_folds<2: raise ValueError("--inner-folds must be at least 2")
    if args.device=="cuda" and not torch.cuda.is_available(): raise RuntimeError("CUDA requested but unavailable")
    device=torch.device("cuda" if args.device=="auto" and torch.cuda.is_available() else ("cpu" if args.device=="auto" else args.device))
    data=pd.read_csv(path(args.data)).reset_index(names="row_index"); labels,folds=data.label.to_numpy(dtype=int),validate(data,pd.read_csv(path(args.splits)))
    padel_columns=[column for column in data if column not in META and pd.api.types.is_numeric_dtype(data[column])]; padel=data[padel_columns].to_numpy(dtype=np.float32); print("Building Morgan1024+MACCS166 for DILI...",flush=True); morgan_x=morgan(data.canon.astype(str).tolist())
    mito=numeric_table(data,pd.read_csv(path(args.mito)),"mitochondrial ToxCast"); apr=numeric_table(data,pd.read_csv(path(args.apr)),"APR-HepG2 ToxCast")
    archive=np.load(path(args.corpus),allow_pickle=False); corpus_smiles=archive["canon"].astype(str); corpus_y=archive["labels"].astype(np.float32); corpus_mask=archive["observed"].astype(np.float32)
    if set(corpus_smiles).intersection(set(data.canon.astype(str))): raise ValueError("External pretraining corpus overlaps DILI structures")
    print(f"Building Morgan1024+MACCS166 for {len(corpus_smiles):,} external ToxCast compounds...",flush=True); corpus_x=morgan(corpus_smiles.tolist()); initial=pretrain(corpus_x,corpus_y,corpus_mask,args,device)
    learners={"padel_xgb":[padel],"morgan_xgb":[morgan_x],"padel_mito_xgb":[padel,mito],"morgan_mito_xgb":[morgan_x,mito],"padel_apr_xgb":[padel,apr],"morgan_apr_xgb":[morgan_x,apr]}; names=list(learners)+["toxcast_pretrained_mlp"]
    predicted={name:np.full(len(data),np.nan) for name in names}; predicted["structural_toxcast_mean"]=np.full(len(data),np.nan); predicted["nested_logistic_stack"]=np.full(len(data),np.nan); reports=[]
    print(f"Nested 7-view stack | n={len(data)} external={len(corpus_x)} tasks={corpus_y.shape[1]} device={device}",flush=True)
    for outer_fold in sorted(np.unique(folds)):
        outer_train,outer_test=np.flatnonzero(folds!=outer_fold),np.flatnonzero(folds==outer_fold); inner=StratifiedKFold(n_splits=args.inner_folds,shuffle=True,random_state=args.seed+int(outer_fold)); inner_oof={name:np.full(len(outer_train),np.nan) for name in names}; neural_epochs=[]
        for inner_fold,(fit_relative,validation_relative) in enumerate(inner.split(outer_train,labels[outer_train]),start=1):
            fit,validation=outer_train[fit_relative],outer_train[validation_relative]
            for number,name in enumerate(learners): inner_oof[name][validation_relative]=xgb_predict(learners[name],labels,fit,validation,args,args.seed+int(outer_fold)*10000+inner_fold*100+number)
            probability,epoch,_=neural_fit_predict(morgan_x,labels,fit,validation,initial,args,args.seed+int(outer_fold)*10000+inner_fold*100+99,device); inner_oof["toxcast_pretrained_mlp"][validation_relative]=probability; neural_epochs.append(epoch)
        train_matrix=np.column_stack([inner_oof[name] for name in names])
        if np.isnan(train_matrix).any(): raise RuntimeError("Incomplete inner-OOF matrix")
        stacker=LogisticRegression(C=.1,solver="lbfgs",max_iter=3000,random_state=args.seed+int(outer_fold)).fit(train_matrix,labels[outer_train]); test_matrix=[]
        for number,name in enumerate(learners): test_matrix.append(xgb_predict(learners[name],labels,outer_train,outer_test,args,args.seed+int(outer_fold)*100000+number))
        probability,epoch,val_auc=neural_fit_predict(morgan_x,labels,outer_train,outer_test,initial,args,args.seed+int(outer_fold)*100000+99,device); test_matrix.append(probability); test_matrix=np.column_stack(test_matrix)
        for number,name in enumerate(names): predicted[name][outer_test]=test_matrix[:,number]
        predicted["structural_toxcast_mean"][outer_test]=test_matrix[:,:6].mean(axis=1); predicted["nested_logistic_stack"][outer_test]=stacker.predict_proba(test_matrix)[:,1]
        row={"fold":int(outer_fold),"mlp_outer_epoch":epoch,"mlp_outer_validation_auc":val_auc,"mlp_inner_epoch_mean":float(np.mean(neural_epochs))}
        for name,values in predicted.items(): row[f"test_auc_{name}"]=float(roc_auc_score(labels[outer_test],values[outer_test]))
        reports.append(row); print(f"fold={outer_fold} toxcast-mean={row['test_auc_structural_toxcast_mean']:.4f} mlp={row['test_auc_toxcast_pretrained_mlp']:.4f} stack={row['test_auc_nested_logistic_stack']:.4f}",flush=True)
    output=path(args.output_dir); output.mkdir(parents=True,exist_ok=True); frame=pd.DataFrame(reports); frame.to_csv(output/"fold_results.csv",index=False); pd.DataFrame({"mol_id":data.mol_id,"label":labels,"fold":folds,**{f"oof_{name}":values for name,values in predicted.items()}}).to_csv(output/"oof_predictions.csv",index=False)
    summary={"model":"Nested inner-OOF structural/ToxCast XGBoost + external-ToxCast-pretrained MLP late fusion","split_file":str(path(args.splits).relative_to(ROOT)),"corpus":str(path(args.corpus).relative_to(ROOT)),"n_compounds":len(data),"n_external_non_dili":len(corpus_x),"external_tasks":int(corpus_y.shape[1]),"oof_auc":{name:float(roc_auc_score(labels,values)) for name,values in predicted.items()},"fold_auc_mean":{column:float(frame[column].mean()) for column in frame.columns if column.startswith("test_auc_")},"parameters":vars(args),"protocol":"No DILI structure overlaps the external pretraining corpus. In every outer fold, the stacker is fitted only to base inner-OOF predictions from outer training. Each MLP checkpoint is selected by a stratified validation subset of its own fit partition."}; (output/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n",encoding="utf-8"); print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)


if __name__ == "__main__": main()
