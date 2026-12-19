"""CHB-MIT channel handling (spec §3).

The 23 nodes are the standard CHB-MIT bipolar derivations, including the
duplicated T8-P8 (owner decision O-1). Matching is by name; the n-th
occurrence of a duplicated name in the canonical list is matched to the n-th
occurrence in the file.
"""
from __future__ import annotations

CANONICAL_23 = [
    "FP1-F7", "F7-T7", "T7-P7", "P7-O1",
    "FP1-F3", "F3-C3", "C3-P3", "P3-O1",
    "FP2-F4", "F4-C4", "C4-P4", "P4-O2",
    "FP2-F8", "F8-T8", "T8-P8", "P8-O2",
    "FZ-CZ", "CZ-PZ", "P7-T7", "T7-FT9",
    "FT9-FT10", "FT10-T8", "T8-P8",
]


def _normalise(label: str) -> str:
    lab = label.strip().upper()
    # some readers rename duplicates, e.g. "T8-P8-0" / "T8-P8-1"
    for suffix in ("-0", "-1", "-2"):
        if lab.endswith(suffix) and lab[: -len(suffix)] in CANONICAL_23:
            return lab[: -len(suffix)]
    return lab


def select_channels(labels: list[str]) -> tuple[list[int] | None, list[str]]:
    """Return indices (into labels) for CANONICAL_23 in order, or None plus the missing names."""
    norm = [_normalise(l) for l in labels]
    used: set[int] = set()
    idx: list[int] = []
    missing: list[str] = []
    for name in CANONICAL_23:
        hit = next((i for i, n in enumerate(norm) if n == name and i not in used), None)
        if hit is None:
            missing.append(name)
        else:
            used.add(hit)
            idx.append(hit)
    return (None if missing else idx), missing
