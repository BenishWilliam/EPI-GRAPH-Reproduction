"""Turn the Stage A window arrays into torch_geometric Data objects."""
from __future__ import annotations

import numpy as np
import torch
from torch_geometric.data import Data


def unpack_adjacency(a_packed: np.ndarray, n_nodes: int = 23) -> np.ndarray:
    return np.unpackbits(a_packed, axis=-1)[..., :n_nodes].astype(bool)


def to_graphs(X: np.ndarray, adj: np.ndarray, y: np.ndarray, nodes=None) -> list[Data]:
    out = []
    for i in range(len(y)):
        x, a = X[i], adj[i]
        if nodes is not None:
            x, a = x[nodes], a[np.ix_(nodes, nodes)]
        ei = torch.from_numpy(np.array(np.nonzero(a), dtype=np.int64))
        out.append(Data(x=torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)), edge_index=ei,
                        y=torch.tensor(int(y[i]))))
    return out
