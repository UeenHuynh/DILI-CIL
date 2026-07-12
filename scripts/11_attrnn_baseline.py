import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
import time

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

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
    def __init__(self, smiles_list, labels, vocab):
        self.data = [encode(s, vocab) for s in smiles_list]
        self.labels = labels

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return torch.tensor(self.data[idx], dtype=torch.long), torch.tensor(self.labels[idx], dtype=torch.long)


class BahdanauAttention(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.W = nn.Linear(hidden_dim, hidden_dim)
        self.v = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, hidden_states, mask):
        # hidden_states: (B, T, H)
        scores = self.v(torch.tanh(self.W(hidden_states))).squeeze(-1)  # (B, T)
        scores = scores.masked_fill(mask == 0, -1e9)
        weights = F.softmax(scores, dim=1).unsqueeze(-1)  # (B, T, 1)
        context = (hidden_states * weights).sum(1)  # (B, H)
        return context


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


def train_epoch(model, loader, optimizer):
    model.train()
    total_loss = 0
    for x, y in loader:
        optimizer.zero_grad()
        out = model(x)
        loss = F.nll_loss(out, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)


def evaluate(model, loader):
    model.eval()
    y_true, y_score = [], []
    with torch.no_grad():
        for x, y in loader:
            out = model(x)
            y_true.extend(y.tolist())
            y_score.extend(out[:, 1].exp().tolist())
    return roc_auc_score(y_true, y_score)


def main():
    df = pd.read_csv('features/merged_dili_padel_fingerprints_16092_ml_ready.csv')
    smiles_list = df['canon'].tolist()
    labels = df['label'].values

    vocab = build_vocab(smiles_list)
    print('Vocab size:', len(vocab))

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    fold_aucs = []

    for fold, (train_idx, test_idx) in enumerate(skf.split(smiles_list, labels), 1):
        t0 = time.time()
        train_ds = SmilesDataset([smiles_list[i] for i in train_idx], labels[train_idx], vocab)
        test_ds = SmilesDataset([smiles_list[i] for i in test_idx], labels[test_idx], vocab)
        train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
        test_loader = DataLoader(test_ds, batch_size=32, shuffle=False)

        model = AttRNN(vocab_size=len(vocab))
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)

        best_auc = 0
        patience, no_improve = 10, 0
        for epoch in range(50):
            train_epoch(model, train_loader, optimizer)
            auc = evaluate(model, test_loader)
            if auc > best_auc:
                best_auc = auc
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    break

        fold_aucs.append(best_auc)
        print(f'Fold {fold}: best AUC={best_auc:.4f} (epochs={epoch+1}, {time.time()-t0:.1f}s)', flush=True)

    fold_aucs = np.array(fold_aucs)
    print()
    print(f'=== AttRNN 5-fold CV: AUC = {fold_aucs.mean():.4f} +- {fold_aucs.std():.4f} ===')
    pd.DataFrame({'fold': range(1, 6), 'auc': fold_aucs}).to_csv('manuscript/experiments/attrnn_5fold_results.csv', index=False)


if __name__ == '__main__':
    main()
