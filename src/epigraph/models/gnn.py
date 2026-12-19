"""Models of spec v0.3 §8. Requires torch and torch_geometric."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, GCNConv, global_mean_pool


class GlobalGAT(nn.Module):
    """M_Global (§8.1): GATConv(12->64 x4 heads) -> ELU -> GATConv(256->64, 1 head) -> ELU -> mean pool -> MLP."""

    def __init__(self, in_dim: int = 12, hidden: int = 64, heads: int = 4, dropout: float = 0.6, n_classes: int = 2):
        super().__init__()
        self.dropout = dropout
        self.conv1 = GATConv(in_dim, hidden, heads=heads, concat=True, dropout=dropout)
        self.conv2 = GATConv(hidden * heads, hidden, heads=1, concat=False, dropout=dropout)
        self.head = nn.Sequential(nn.Linear(hidden, 32), nn.ReLU(), nn.Dropout(0.5), nn.Linear(32, n_classes))

    def embed(self, x, edge_index, batch, return_attention: bool = False):
        x = F.dropout(x, self.dropout, self.training)
        x = F.elu(self.conv1(x, edge_index))
        x = F.dropout(x, self.dropout, self.training)
        if return_attention:
            x, (ei, alpha) = self.conv2(x, edge_index, return_attention_weights=True)
        else:
            x = self.conv2(x, edge_index)
        x = F.elu(x)
        g = global_mean_pool(x, batch)
        return (g, (ei, alpha)) if return_attention else g

    def forward(self, x, edge_index, batch):
        return self.head(self.embed(x, edge_index, batch))

    def encoder_parameters(self):
        return list(self.conv1.parameters()) + list(self.conv2.parameters())


class StudentGCN(nn.Module):
    """S2 student (§8.2)."""

    def __init__(self, in_dim: int = 12, hidden: int = 32, n_classes: int = 2):
        super().__init__()
        self.conv1 = GCNConv(in_dim, hidden)
        self.conv2 = GCNConv(hidden, hidden)
        self.head = nn.Sequential(nn.Linear(hidden, 16), nn.ReLU(), nn.Linear(16, n_classes))

    def forward(self, x, edge_index, batch):
        x = F.dropout(F.relu(self.conv1(x, edge_index)), 0.4, self.training)
        x = F.relu(self.conv2(x, edge_index))
        return self.head(global_mean_pool(x, batch))


def n_params(m: nn.Module, trainable_only: bool = False) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad or not trainable_only)
