"""Shared graph construction and GraphCL components for scripts 53 and 54."""

from __future__ import annotations

import torch
from rdkit import Chem, RDLogger
from torch import nn
from torch_geometric.data import Data
from torch_geometric.nn import GINConv, global_mean_pool


ATOM_VOCAB = 120  # 0..118 atomic number plus 119 = masked atom token.
RDLogger.DisableLog("rdApp.warning")


def smiles_to_graph(smiles: str, label: float | None = None) -> Data:
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None or molecule.GetNumAtoms() == 0:
        raise ValueError(f"Invalid/empty SMILES: {smiles!r}")
    nodes = torch.tensor([[min(atom.GetAtomicNum(), ATOM_VOCAB - 2)] for atom in molecule.GetAtoms()], dtype=torch.long)
    edges: list[list[int]] = []
    for bond in molecule.GetBonds():
        start, end = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        edges.extend([[start, end], [end, start]])
    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous() if edges else torch.empty((2, 0), dtype=torch.long)
    graph = Data(x=nodes, edge_index=edge_index)
    if label is not None:
        graph.y = torch.tensor([label], dtype=torch.float32)
    return graph


def augment_batch(batch: Data, node_mask_rate: float, edge_drop_rate: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x = batch.x.squeeze(-1).clone()
    mask = torch.rand(len(x), device=x.device) < node_mask_rate
    x[mask] = ATOM_VOCAB - 1
    edge_keep = torch.rand(batch.edge_index.shape[1], device=batch.edge_index.device) >= edge_drop_rate
    return x, batch.edge_index[:, edge_keep], batch.batch


class GINEncoder(nn.Module):
    def __init__(self, hidden: int = 300, layers: int = 5, dropout: float = 0.1) -> None:
        super().__init__()
        self.hidden, self.layers, self.dropout_rate = hidden, layers, dropout
        self.embedding = nn.Embedding(ATOM_VOCAB, hidden)
        self.convolutions = nn.ModuleList()
        for _ in range(layers):
            network = nn.Sequential(nn.Linear(hidden, hidden), nn.BatchNorm1d(hidden), nn.ReLU(), nn.Linear(hidden, hidden))
            self.convolutions.append(GINConv(network, train_eps=True))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        values = self.embedding(x)
        for convolution in self.convolutions:
            values = self.dropout(torch.relu(convolution(values, edge_index)))
        return global_mean_pool(values, batch)


def nt_xent(first: torch.Tensor, second: torch.Tensor, temperature: float = 0.2) -> torch.Tensor:
    first, second = nn.functional.normalize(first, dim=1), nn.functional.normalize(second, dim=1)
    values = torch.cat((first, second), dim=0)
    logits = values @ values.t() / temperature
    logits.fill_diagonal_(-torch.inf)
    count = len(first)
    targets = torch.cat((torch.arange(count, 2 * count, device=values.device), torch.arange(0, count, device=values.device)))
    return nn.functional.cross_entropy(logits, targets)
