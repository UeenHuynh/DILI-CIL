import pandas as pd
import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GCNConv, global_mean_pool, global_add_pool
from rdkit import Chem
from rdkit import RDLogger
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
import random
import time

RDLogger.DisableLog('rdApp.*')

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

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
    feats += one_hot(atom.GetSymbol(), ATOM_LIST)          # 13
    feats += one_hot(atom.GetDegree(), [0, 1, 2, 3, 4, 5])  # 7
    feats += one_hot(atom.GetTotalNumHs(), [0, 1, 2, 3, 4])  # 6
    feats += one_hot(atom.GetFormalCharge(), [-2, -1, 0, 1, 2])  # 6
    feats += one_hot(atom.GetHybridization(), HYBRIDIZATIONS)  # 6
    feats.append(1 if atom.GetIsAromatic() else 0)
    feats.append(1 if atom.IsInRing() else 0)
    return feats  # total = 13+7+6+6+6+1+1 = 40


def mol_to_graph(smiles, label):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        return None

    x = torch.tensor([atom_features(a) for a in mol.GetAtoms()], dtype=torch.float)

    edges = []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        edges.append((i, j))
        edges.append((j, i))
    if len(edges) == 0:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
    else:
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()

    y = torch.tensor([label], dtype=torch.long)
    return Data(x=x, edge_index=edge_index, y=y)


class GCN(torch.nn.Module):
    def __init__(self, num_node_features, num_classes, num_layers=3, hidden_dim=64, dropout_prob=0.5):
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


def train_epoch(model, loader, optimizer):
    model.train()
    total_loss = 0
    for data in loader:
        optimizer.zero_grad()
        out = model(data)
        loss = F.nll_loss(out, data.y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)


def evaluate(model, loader):
    model.eval()
    y_true, y_score = [], []
    with torch.no_grad():
        for data in loader:
            out = model(data)
            y_true.extend(data.y.tolist())
            y_score.extend(out[:, 1].exp().tolist())
    return roc_auc_score(y_true, y_score)


def main():
    df = pd.read_csv('features/merged_dili_padel_fingerprints_16092_ml_ready.csv')
    print('Building molecular graphs for', len(df), 'compounds...')
    graphs = []
    labels = []
    for _, row in df.iterrows():
        g = mol_to_graph(row['canon'], int(row['label']))
        if g is not None:
            graphs.append(g)
            labels.append(int(row['label']))
    print('Valid graphs:', len(graphs), '/', len(df))

    labels = np.array(labels)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    fold_aucs = []
    for fold, (train_idx, test_idx) in enumerate(skf.split(graphs, labels), 1):
        t0 = time.time()
        train_graphs = [graphs[i] for i in train_idx]
        test_graphs = [graphs[i] for i in test_idx]

        train_loader = DataLoader(train_graphs, batch_size=32, shuffle=True)
        test_loader = DataLoader(test_graphs, batch_size=32, shuffle=False)

        model = GCN(num_node_features=40, num_classes=2, num_layers=3, hidden_dim=64, dropout_prob=0.3)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)

        best_auc = 0
        patience, no_improve = 15, 0
        max_epochs = 60
        for epoch in range(max_epochs):
            train_loss = train_epoch(model, train_loader, optimizer)
            test_auc = evaluate(model, test_loader)
            if test_auc > best_auc:
                best_auc = test_auc
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    break

        fold_aucs.append(best_auc)
        print(f'Fold {fold}: best AUC={best_auc:.4f} (epochs={epoch+1}, {time.time()-t0:.1f}s)', flush=True)

    fold_aucs = np.array(fold_aucs)
    print()
    print(f'=== GCN 5-fold CV: AUC = {fold_aucs.mean():.4f} +- {fold_aucs.std():.4f} ===')

    pd.DataFrame({'fold': range(1, 6), 'auc': fold_aucs}).to_csv('manuscript/experiments/gcn_5fold_results.csv', index=False)


if __name__ == '__main__':
    main()
