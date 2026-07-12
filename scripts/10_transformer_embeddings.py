import pandas as pd
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
import time

MODELS = {
    'distilbert-base': 'distilbert-base-uncased',
    'bert-base-smiles': 'unikei/bert-base-smiles',
    'ModernBERT-base': 'answerdotai/ModernBERT-base',
}


def embed_smiles(smiles_list, model_name, batch_size=32):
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


def main():
    df = pd.read_csv('features/merged_dili_padel_fingerprints_16092_ml_ready.csv')
    smiles_list = df['canon'].tolist()
    y = df['label'].values

    results = []
    for tag, model_name in MODELS.items():
        t0 = time.time()
        print(f'Embedding with {tag} ({model_name})...', flush=True)
        X = embed_smiles(smiles_list, model_name)
        print(f'  Embedding shape: {X.shape} ({time.time()-t0:.1f}s)', flush=True)

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        fold_aucs = []
        for train_idx, test_idx in skf.split(X_scaled, y):
            clf = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=300, random_state=42, early_stopping=True)
            clf.fit(X_scaled[train_idx], y[train_idx])
            pred = clf.predict_proba(X_scaled[test_idx])[:, 1]
            fold_aucs.append(roc_auc_score(y[test_idx], pred))

        mean_auc, std_auc = np.mean(fold_aucs), np.std(fold_aucs)
        print(f'{tag}: AUC = {mean_auc:.4f} +- {std_auc:.4f} (total {time.time()-t0:.1f}s)', flush=True)
        results.append({'model': tag, 'embedding_dim': X.shape[1], 'auc_mean': mean_auc, 'auc_std': std_auc})

    res_df = pd.DataFrame(results)
    res_df.to_csv('manuscript/experiments/transformer_embedding_results.csv', index=False)
    print()
    print(res_df.to_string(index=False))


if __name__ == '__main__':
    main()
