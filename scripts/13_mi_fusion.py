"""
GIN molecular encoder + frozen text (ModernBERT) embedding, fused via mutual-information
maximization (MINE-style critic), following the technique in "Enhancing Molecular Property
Prediction with Knowledge from Large Language Models" (arXiv:2509.20664): fuse structural and
knowledge/text embeddings by maximizing I(graph_embedding ; text_embedding) as an auxiliary
training objective, rather than naive concatenation/ensembling.
"""
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GINConv, global_mean_pool, global_add_pool
from rdkit import Chem
from rdkit import RDLogger
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from transformers import AutoTokenizer, AutoModel
import time

RDLogger.DisableLog('rdApp.*')
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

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


def mol_to_graph(smiles, label, idx, text_emb):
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
    d.text_emb = torch.tensor(text_emb, dtype=torch.float).unsqueeze(0)
    return d


class GIN(nn.Module):
    def __init__(self, num_node_features, hidden_dim=64, num_layers=3):
        super().__init__()
        self.convs = nn.ModuleList()
        dim = num_node_features
        for _ in range(num_layers):
            mlp = nn.Sequential(nn.Linear(dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim))
            self.convs.append(GINConv(mlp))
            dim = hidden_dim

    def forward(self, x, edge_index, batch):
        for conv in self.convs:
            x = F.relu(conv(x, edge_index))
        return torch.cat([global_mean_pool(x, batch), global_add_pool(x, batch)], dim=1)  # 2*hidden_dim


class TextProjector(nn.Module):
    def __init__(self, in_dim=768, out_dim=128):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(in_dim, out_dim), nn.ReLU(), nn.LayerNorm(out_dim))

    def forward(self, x):
        return self.proj(x)


class MINECritic(nn.Module):
    """Donsker-Varadhan MI lower-bound estimator."""
    def __init__(self, dim1, dim2, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim1 + dim2, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1)
        )

    def forward(self, g, t):
        return self.net(torch.cat([g, t], dim=1)).squeeze(-1)


def mine_mi_loss(critic, g, t):
    t_shuffled = t[torch.randperm(t.size(0))]
    joint = critic(g, t)
    marginal = critic(g, t_shuffled)
    # Donsker-Varadhan lower bound (to maximize); return negative for minimization
    mi_lb = joint.mean() - torch.log(torch.mean(torch.exp(marginal)) + 1e-8)
    return -mi_lb


class FusionClassifier(nn.Module):
    def __init__(self, graph_dim, text_dim, num_classes=2):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(graph_dim + text_dim, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, g, t):
        return F.log_softmax(self.fc(torch.cat([g, t], dim=1)), dim=1)


def embed_texts(smiles_list, model_name='answerdotai/ModernBERT-base', batch_size=32):
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    model.eval()
    embeddings = []
    with torch.no_grad():
        for i in range(0, len(smiles_list), batch_size):
            batch = smiles_list[i:i + batch_size]
            inputs = tok(batch, return_tensors='pt', padding=True, truncation=True, max_length=256)
            outputs = model(**inputs)
            last_hidden = outputs.last_hidden_state
            mask = inputs['attention_mask'].unsqueeze(-1).float()
            pooled = (last_hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
            embeddings.append(pooled.numpy())
    return np.concatenate(embeddings, axis=0)


def train_one_fold(train_graphs, test_graphs, lambda_mi=0.1, max_epochs=40, patience=10):
    train_loader = DataLoader(train_graphs, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_graphs, batch_size=32, shuffle=False)

    gin = GIN(num_node_features=40)
    text_proj = TextProjector(in_dim=768, out_dim=128)
    critic = MINECritic(dim1=128, dim2=128)
    clf = FusionClassifier(graph_dim=128, text_dim=128)

    params = list(gin.parameters()) + list(text_proj.parameters()) + list(critic.parameters()) + list(clf.parameters())
    optimizer = torch.optim.Adam(params, lr=1e-3, weight_decay=1e-5)

    best_auc, no_improve, best_state = 0, 0, None
    for epoch in range(max_epochs):
        gin.train(); text_proj.train(); critic.train(); clf.train()
        for data in train_loader:
            optimizer.zero_grad()
            g_emb = gin(data.x, data.edge_index, data.batch)
            t_emb = text_proj(data.text_emb)
            mi_loss = mine_mi_loss(critic, g_emb, t_emb)
            out = clf(g_emb, t_emb)
            cls_loss = F.nll_loss(out, data.y)
            loss = cls_loss + lambda_mi * mi_loss
            loss.backward()
            optimizer.step()

        gin.eval(); text_proj.eval(); clf.eval()
        preds, trues = [], []
        with torch.no_grad():
            for data in test_loader:
                g_emb = gin(data.x, data.edge_index, data.batch)
                t_emb = text_proj(data.text_emb)
                out = clf(g_emb, t_emb)
                preds.extend(out[:, 1].exp().tolist())
                trues.extend(data.y.tolist())
        auc = roc_auc_score(trues, preds)
        if auc > best_auc:
            best_auc, no_improve = auc, 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break
    return best_auc


def main():
    df = pd.read_csv('features/merged_dili_padel_fingerprints_16092_ml_ready.csv')
    smiles_list = df['canon'].tolist()
    labels = df['label'].values

    print('Computing frozen ModernBERT text embeddings...', flush=True)
    t0 = time.time()
    text_embs = embed_texts(smiles_list)
    print(f'Text embeddings shape: {text_embs.shape} ({time.time()-t0:.1f}s)', flush=True)

    print('Building molecular graphs...', flush=True)
    graphs = [mol_to_graph(s, int(l), i, text_embs[i]) for i, (s, l) in enumerate(zip(smiles_list, labels))]

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    fold_aucs = []
    for fold, (train_idx, test_idx) in enumerate(skf.split(graphs, labels), 1):
        t0 = time.time()
        train_graphs = [graphs[i] for i in train_idx]
        test_graphs = [graphs[i] for i in test_idx]
        auc = train_one_fold(train_graphs, test_graphs)
        fold_aucs.append(auc)
        print(f'Fold {fold}: AUC={auc:.4f} ({time.time()-t0:.1f}s)', flush=True)

    fold_aucs = np.array(fold_aucs)
    print()
    print(f'=== GIN+Text MI-fusion 5-fold CV: AUC = {fold_aucs.mean():.4f} +- {fold_aucs.std():.4f} ===')
    pd.DataFrame({'fold': range(1, 6), 'auc': fold_aucs}).to_csv('manuscript/experiments/mi_fusion_results.csv', index=False)


if __name__ == '__main__':
    main()
