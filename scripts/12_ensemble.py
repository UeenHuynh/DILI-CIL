import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader as GeoDataLoader
from torch_geometric.nn import GCNConv, global_mean_pool, global_add_pool
from rdkit import Chem
from rdkit import RDLogger
import xgboost as xgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from scipy.optimize import minimize
import time

RDLogger.DisableLog('rdApp.*')
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

# ---------- GCN components ----------
ATOM_LIST = ['C', 'N', 'O', 'S', 'F', 'Cl', 'Br', 'I', 'P', 'B', 'Si', 'Se']
HYBRIDIZATIONS = [Chem.HybridizationType.SP, Chem.HybridizationType.SP2,
                  Chem.HybridizationType.SP3, Chem.HybridizationType.SP3D,
                  Chem.HybridizationType.SP3D2]


def one_hot(val, choices):
    vec = [0] * (len(choices) + 1)
    idx = choices.index(val) if val in choices else len(choices)
    vec[idx] = 1
    return vec


def atom_features(atom):
    feats = []
    feats += one_hot(atom.GetSymbol(), ATOM_LIST)
    feats += one_hot(atom.GetDegree(), [0, 1, 2, 3, 4, 5])
    feats += one_hot(atom.GetTotalNumHs(), [0, 1, 2, 3, 4])
    feats += one_hot(atom.GetFormalCharge(), [-2, -1, 0, 1, 2])
    feats += one_hot(atom.GetHybridization(), HYBRIDIZATIONS)
    feats.append(1 if atom.GetIsAromatic() else 0)
    feats.append(1 if atom.IsInRing() else 0)
    return feats


def mol_to_graph(smiles, label, idx):
    mol = Chem.MolFromSmiles(smiles)
    x = torch.tensor([atom_features(a) for a in mol.GetAtoms()], dtype=torch.float)
    edges = []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        edges.append((i, j)); edges.append((j, i))
    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous() if edges else torch.zeros((2, 0), dtype=torch.long)
    y = torch.tensor([label], dtype=torch.long)
    d = Data(x=x, edge_index=edge_index, y=y)
    d.idx = idx
    return d


class GCN(torch.nn.Module):
    def __init__(self, num_node_features, num_classes=2, num_layers=3, hidden_dim=64, dropout_prob=0.3):
        super().__init__()
        self.dropout_prob = dropout_prob
        self.convs = torch.nn.ModuleList()
        self.convs.append(GCNConv(num_node_features, hidden_dim))
        for _ in range(num_layers - 1):
            self.convs.append(GCNConv(hidden_dim, hidden_dim))
        self.fc = torch.nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch
        for conv in self.convs:
            x = F.relu(conv(x, edge_index))
        x = torch.cat([global_mean_pool(x, batch), global_add_pool(x, batch)], dim=1)
        x = F.dropout(x, p=self.dropout_prob, training=self.training)
        return F.log_softmax(self.fc(x), dim=1)


# ---------- AttRNN components ----------
MAX_LEN = 150


def build_vocab(smiles_list):
    chars = set()
    for s in smiles_list:
        chars.update(list(s))
    vocab = ['<pad>', '<unk>'] + sorted(chars)
    return {c: i for i, c in enumerate(vocab)}


def encode(smiles, vocab, max_len=MAX_LEN):
    ids = [vocab.get(c, vocab['<unk>']) for c in smiles[:max_len]]
    ids += [vocab['<pad>']] * (max_len - len(ids))
    return ids


class SmilesDataset(Dataset):
    def __init__(self, smiles_list, labels, idxs, vocab):
        self.data = [encode(s, vocab) for s in smiles_list]
        self.labels = labels
        self.idxs = idxs

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        return torch.tensor(self.data[i], dtype=torch.long), torch.tensor(self.labels[i], dtype=torch.long), self.idxs[i]


class BahdanauAttention(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.W = nn.Linear(hidden_dim, hidden_dim)
        self.v = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, hidden_states, mask):
        scores = self.v(torch.tanh(self.W(hidden_states))).squeeze(-1)
        scores = scores.masked_fill(mask == 0, -1e9)
        weights = F.softmax(scores, dim=1).unsqueeze(-1)
        return (hidden_states * weights).sum(1)


class AttRNN(nn.Module):
    def __init__(self, vocab_size, embed_dim=64, hidden_dim=128, num_classes=2, pad_idx=0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.gru = nn.GRU(embed_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.attention = BahdanauAttention(hidden_dim * 2)
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(hidden_dim * 2, num_classes)
        self.pad_idx = pad_idx

    def forward(self, x):
        mask = (x != self.pad_idx).float()
        emb = self.embedding(x)
        out, _ = self.gru(emb)
        context = self.attention(out, mask)
        context = self.dropout(context)
        return F.log_softmax(self.fc(context), dim=1)


def optimize_weights(oof_preds, y):
    """Non-negative weights minimizing squared error, subject to sum(w)=1."""
    n_models = oof_preds.shape[1]

    def loss(w):
        w = np.abs(w)
        w = w / w.sum()
        ensemble = oof_preds @ w
        return np.mean((ensemble - y) ** 2)

    x0 = np.ones(n_models) / n_models
    res = minimize(loss, x0, method='Nelder-Mead')
    w = np.abs(res.x)
    w = w / w.sum()
    return w


def main():
    df = pd.read_csv('features/merged_dili_padel_fingerprints_16092_ml_ready.csv')
    meta_cols = ['canon', 'label', 'sources', 'fda_verified', 'label_before_fda_fix', 'fda_corrected', 'smiles_corrected', 'mol_id']
    meta_cols = [c for c in meta_cols if c in df.columns]
    feature_cols = [c for c in df.columns if c not in meta_cols]

    X_fp = df[feature_cols].values
    smiles_list = df['canon'].tolist()
    y = df['label'].values
    n = len(df)

    print('Building molecular graphs...', flush=True)
    graphs = [mol_to_graph(s, int(l), i) for i, (s, l) in enumerate(zip(smiles_list, y))]

    vocab = build_vocab(smiles_list)

    oof_xgb = np.zeros(n)
    oof_gcn = np.zeros(n)
    oof_attrnn = np.zeros(n)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    for fold, (train_idx, test_idx) in enumerate(skf.split(X_fp, y), 1):
        t0 = time.time()

        # --- XGBoost on raw fingerprint ---
        model = xgb.XGBClassifier(objective='binary:logistic', n_estimators=500, max_depth=6,
                                   learning_rate=0.05, subsample=0.8, colsample_bytree=0.5,
                                   eval_metric='auc', random_state=SEED, n_jobs=2)
        model.fit(X_fp[train_idx], y[train_idx])
        oof_xgb[test_idx] = model.predict_proba(X_fp[test_idx])[:, 1]

        # --- GCN ---
        train_graphs = [graphs[i] for i in train_idx]
        test_graphs = [graphs[i] for i in test_idx]
        train_loader = GeoDataLoader(train_graphs, batch_size=32, shuffle=True)
        test_loader = GeoDataLoader(test_graphs, batch_size=32, shuffle=False)

        gcn = GCN(num_node_features=40)
        opt = torch.optim.Adam(gcn.parameters(), lr=1e-3, weight_decay=1e-5)
        best_auc, no_improve, best_state = 0, 0, None
        for epoch in range(60):
            gcn.train()
            for data in train_loader:
                opt.zero_grad()
                out = gcn(data)
                loss = F.nll_loss(out, data.y)
                loss.backward()
                opt.step()
            gcn.eval()
            preds, trues = [], []
            with torch.no_grad():
                for data in test_loader:
                    out = gcn(data)
                    preds.extend(out[:, 1].exp().tolist())
                    trues.extend(data.y.tolist())
            auc = roc_auc_score(trues, preds)
            if auc > best_auc:
                best_auc, no_improve, best_state = auc, 0, {k: v.clone() for k, v in gcn.state_dict().items()}
            else:
                no_improve += 1
                if no_improve >= 15:
                    break
        gcn.load_state_dict(best_state)
        gcn.eval()
        with torch.no_grad():
            for data in test_loader:
                out = gcn(data)
                for j, idx in enumerate(data.idx.tolist() if torch.is_tensor(data.idx) else [data.idx]):
                    pass
        # recompute per-graph to map back to idx correctly
        test_loader_single = GeoDataLoader(test_graphs, batch_size=1, shuffle=False)
        with torch.no_grad():
            for data in test_loader_single:
                out = gcn(data)
                oof_gcn[int(data.idx[0])] = out[0, 1].exp().item()

        # --- AttRNN ---
        train_ds = SmilesDataset([smiles_list[i] for i in train_idx], y[train_idx], train_idx.tolist(), vocab)
        test_ds = SmilesDataset([smiles_list[i] for i in test_idx], y[test_idx], test_idx.tolist(), vocab)
        train_loader_r = DataLoader(train_ds, batch_size=32, shuffle=True)
        test_loader_r = DataLoader(test_ds, batch_size=32, shuffle=False)

        rnn = AttRNN(vocab_size=len(vocab))
        opt_r = torch.optim.Adam(rnn.parameters(), lr=1e-3, weight_decay=1e-5)
        best_auc_r, no_improve_r, best_state_r = 0, 0, None
        for epoch in range(50):
            rnn.train()
            for xb, yb, ib in train_loader_r:
                opt_r.zero_grad()
                out = rnn(xb)
                loss = F.nll_loss(out, yb)
                loss.backward()
                opt_r.step()
            rnn.eval()
            preds, trues = [], []
            with torch.no_grad():
                for xb, yb, ib in test_loader_r:
                    out = rnn(xb)
                    preds.extend(out[:, 1].exp().tolist())
                    trues.extend(yb.tolist())
            auc = roc_auc_score(trues, preds)
            if auc > best_auc_r:
                best_auc_r, no_improve_r, best_state_r = auc, 0, {k: v.clone() for k, v in rnn.state_dict().items()}
            else:
                no_improve_r += 1
                if no_improve_r >= 10:
                    break
        rnn.load_state_dict(best_state_r)
        rnn.eval()
        with torch.no_grad():
            for xb, yb, ib in test_loader_r:
                out = rnn(xb)
                probs = out[:, 1].exp().tolist()
                for p, i in zip(probs, ib.tolist()):
                    oof_attrnn[i] = p

        print(f'Fold {fold} done in {time.time()-t0:.1f}s | XGB_AUC={roc_auc_score(y[test_idx], oof_xgb[test_idx]):.4f} '
              f'GCN_AUC={roc_auc_score(y[test_idx], oof_gcn[test_idx]):.4f} AttRNN_AUC={roc_auc_score(y[test_idx], oof_attrnn[test_idx]):.4f}', flush=True)

    # Save OOF predictions
    oof_df = pd.DataFrame({'label': y, 'oof_xgb': oof_xgb, 'oof_gcn': oof_gcn, 'oof_attrnn': oof_attrnn})
    oof_df.to_csv('manuscript/experiments/oof_predictions.csv', index=False)

    print()
    print('=== Individual OOF AUCs (full dataset) ===')
    print('XGB (fingerprint):', roc_auc_score(y, oof_xgb))
    print('GCN (graph):', roc_auc_score(y, oof_gcn))
    print('AttRNN (SMILES seq):', roc_auc_score(y, oof_attrnn))

    # FP-G-Ens (2-stream)
    w2 = optimize_weights(np.column_stack([oof_xgb, oof_gcn]), y)
    ens2 = oof_xgb * w2[0] + oof_gcn * w2[1]
    print()
    print(f'FP-G-Ens (weights={w2}): AUC = {roc_auc_score(y, ens2):.4f}')

    # FP-G-AttRNN (3-stream)
    w3 = optimize_weights(np.column_stack([oof_xgb, oof_gcn, oof_attrnn]), y)
    ens3 = oof_xgb * w3[0] + oof_gcn * w3[1] + oof_attrnn * w3[2]
    print(f'FP-G-AttRNN (weights={w3}): AUC = {roc_auc_score(y, ens3):.4f}')

    results = pd.DataFrame([
        {'model': 'FP-G-Ens', 'weights': str(w2.round(3).tolist()), 'auc': roc_auc_score(y, ens2)},
        {'model': 'FP-G-AttRNN', 'weights': str(w3.round(3).tolist()), 'auc': roc_auc_score(y, ens3)},
    ])
    results.to_csv('manuscript/experiments/ensemble_results.csv', index=False)


if __name__ == '__main__':
    main()
