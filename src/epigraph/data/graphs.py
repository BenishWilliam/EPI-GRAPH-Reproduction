"""Functional-connectivity graphs (spec §7): Pearson r, binary edge if |r| > 0.70."""
from __future__ import annotations

import numpy as np

FC_THRESHOLD = 0.70


def correlation(windows: np.ndarray) -> np.ndarray:
    """windows [N, C, T] -> Pearson r [N, C, C]; NaN where a channel is flat."""
    x = windows - windows.mean(axis=-1, keepdims=True)
    cov = np.einsum("nct,ndt->ncd", x, x)
    sd = np.sqrt(np.einsum("ncc->nc", cov))
    with np.errstate(invalid="ignore", divide="ignore"):
        r = cov / (sd[:, :, None] * sd[:, None, :])
    return r


def adjacency(r: np.ndarray, threshold: float = FC_THRESHOLD) -> np.ndarray:
    """Binary, symmetric, no self-loops (self-loops are added inside GATConv)."""
    a = np.abs(r) > threshold
    idx = np.arange(a.shape[-1])
    a[:, idx, idx] = False
    return a


def edge_index(adj: np.ndarray) -> np.ndarray:
    """Single adjacency [C, C] -> edge_index [2, E] (both directions)."""
    src, dst = np.nonzero(adj)
    return np.stack([src, dst]).astype(np.int64)
