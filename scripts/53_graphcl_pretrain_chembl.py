"""Self-supervised GraphCL pretraining of a GIN encoder on unlabeled ChEMBL."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch_geometric.loader import DataLoader

from graph_ssl_common import GINEncoder, augment_batch, nt_xent, smiles_to_graph


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def project_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default="data/external/chembl37/chembl37_unlabeled_inductive_200k.csv.gz")
    parser.add_argument("--output", default="features/model_results/graphcl_chembl37_200k_gin.pt")
    parser.add_argument("--metadata", default="features/model_results/graphcl_chembl37_200k_gin.metadata.json")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--hidden", type=int, default=300)
    parser.add_argument("--layers", type=int, default=5)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--projection-dim", type=int, default=128)
    parser.add_argument("--node-mask-rate", type=float, default=0.15)
    parser.add_argument("--edge-drop-rate", type=float, default=0.15)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    return parser.parse_args()


class SmilesDataset(torch.utils.data.Dataset):
    def __init__(self, smiles: list[str]) -> None:
        self.smiles = smiles

    def __len__(self) -> int:
        return len(self.smiles)

    def __getitem__(self, index: int):
        return smiles_to_graph(self.smiles[index])


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    args = parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device))
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if device.type == "cuda": torch.cuda.manual_seed_all(args.seed)
    corpus_path = project_path(args.corpus)
    corpus = pd.read_csv(corpus_path, usecols=["canon"])
    if corpus.canon.duplicated().any() or corpus.canon.isna().any():
        raise ValueError("Corpus must contain unique non-null canon SMILES")
    loader = DataLoader(SmilesDataset(corpus.canon.astype(str).tolist()), batch_size=args.batch_size, shuffle=True, num_workers=args.workers, pin_memory=device.type == "cuda", persistent_workers=args.workers > 0)
    encoder = GINEncoder(args.hidden, args.layers, args.dropout).to(device)
    projector = nn.Sequential(nn.Linear(args.hidden, args.hidden), nn.ReLU(), nn.Linear(args.hidden, args.projection_dim)).to(device)
    optimizer = torch.optim.AdamW(list(encoder.parameters()) + list(projector.parameters()), lr=args.learning_rate, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    print(f"GraphCL pretraining | molecules={len(corpus)} device={device} epochs={args.epochs} batch={args.batch_size}", flush=True)
    history = []
    for epoch in range(1, args.epochs + 1):
        encoder.train(); projector.train(); losses = []
        for batch in loader:
            batch = batch.to(device, non_blocking=True)
            x1, edge1, assignment = augment_batch(batch, args.node_mask_rate, args.edge_drop_rate)
            x2, edge2, _ = augment_batch(batch, args.node_mask_rate, args.edge_drop_rate)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                loss = nt_xent(projector(encoder(x1, edge1, assignment)), projector(encoder(x2, edge2, assignment)), args.temperature)
            scaler.scale(loss).backward(); scaler.unscale_(optimizer); torch.nn.utils.clip_grad_norm_(list(encoder.parameters()) + list(projector.parameters()), 5.0); scaler.step(optimizer); scaler.update()
            losses.append(float(loss.detach().cpu()))
        value = float(np.mean(losses))
        history.append({"epoch": epoch, "contrastive_loss": value})
        print(f"epoch={epoch} contrastive_loss={value:.6f}", flush=True)
    output, metadata_path = project_path(args.output), project_path(args.metadata)
    output.parent.mkdir(parents=True, exist_ok=True); metadata_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"encoder_state_dict": encoder.state_dict(), "encoder_config": {"hidden": args.hidden, "layers": args.layers, "dropout": args.dropout}, "pretrain_args": vars(args), "corpus_sha256": sha256(corpus_path), "corpus_rows": len(corpus), "history": history}, output)
    metadata = {"checkpoint": str(output.relative_to(PROJECT_ROOT)), "corpus": str(corpus_path.relative_to(PROJECT_ROOT)), "corpus_rows": len(corpus), "corpus_sha256": sha256(corpus_path), "history": history, "parameters": vars(args)}
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote checkpoint: {output.relative_to(PROJECT_ROOT)}", flush=True)


if __name__ == "__main__":
    main()
