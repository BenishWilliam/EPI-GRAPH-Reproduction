"""Window validity checks (spec §5; [OWNER] D-2, 2026-12-15)."""
from __future__ import annotations

import numpy as np


def raw_constant_channels(raw: np.ndarray, sample_starts, win: int) -> np.ndarray:
    """Number of channels whose RAW (unfiltered) samples are exactly constant over the whole window.

    raw: [channels, samples] in physical units, before any filtering.
    A channel counts only if every one of its `win` samples has the same value (peak-to-peak == 0),
    so low-amplitude but varying signals are never counted. No amplitude threshold is used.
    """
    out = np.empty(len(sample_starts), dtype=np.int16)
    for j, s0 in enumerate(sample_starts):
        seg = raw[:, s0:s0 + win]
        out[j] = int((seg.max(axis=1) == seg.min(axis=1)).sum())
    return out
