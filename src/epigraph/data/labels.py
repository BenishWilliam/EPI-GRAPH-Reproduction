"""Pre-ictal / inter-ictal labelling on the absolute timeline (spec §5).

Label codes: 1 = pre-ictal, 0 = inter-ictal, -1 = excluded.
All parameters are [ASSUMPTION-ACCEPTED] in spec v0.3.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LabelParams:
    sop_s: float = 30 * 60        # pre-ictal (seizure occurrence) period
    sph_s: float = 5 * 60         # prediction horizon between pre-ictal end and onset
    lead_gap_s: float = 30 * 60   # min time since previous seizure end for a leading seizure
    interictal_buffer_s: float = 60 * 60
    min_coverage: float = 0.5     # min usable fraction of the pre-ictal period
    postictal_s: float = 30 * 60  # [OWNER] D-1 (2026-12-15): no pre-ictal window within 30 min after any seizure


def leading_seizures(seizures: list[tuple[float, float]], gap_s: float) -> list[int]:
    lead = []
    for i, (on, _) in enumerate(seizures):
        if i == 0 or on - seizures[i - 1][1] >= gap_s:
            lead.append(i)
    return lead


def recorded_seconds(a: float, b: float, segments: list[tuple[float, float]]) -> float:
    return float(sum(max(0.0, min(b, e) - max(a, s)) for s, e in segments))


def _usable_seconds(a, b, segments, seizures, postictal_s):
    """Recorded seconds in [a, b] outside every ictal period and its post-ictal exclusion."""
    t = np.arange(a, b, 1.0) + 0.5
    ok = np.zeros(t.shape, dtype=bool)
    for s, e in segments:
        ok |= (t >= s) & (t < e)
    for on, off in seizures:
        ok &= ~((t >= on) & (t < off + postictal_s))
    return float(ok.sum())


def preictal_intervals(seizures, segments, p: LabelParams):
    """Return (kept, dropped): kept = list of (seizure_index, start, end) pre-ictal intervals."""
    kept, dropped = [], []
    for i in leading_seizures(seizures, p.lead_gap_s):
        on = seizures[i][0]
        a, b = on - p.sph_s - p.sop_s, on - p.sph_s
        cov = _usable_seconds(a, b, segments, seizures, p.postictal_s) / p.sop_s
        (kept if cov >= p.min_coverage else dropped).append((i, a, b, round(cov, 3)))
    return [(i, a, b) for i, a, b, _ in kept], dropped


def label_windows(starts: np.ndarray, win_s: float, seizures, segments, p: LabelParams):
    """starts: absolute window start times. Returns (labels, seizure_index)."""
    ends = starts + win_s
    lab = np.full(starts.shape, -1, dtype=np.int8)
    sz_id = np.full(starts.shape, -1, dtype=np.int16)
    kept, _ = preictal_intervals(seizures, segments, p)
    for i, a, b in kept:
        m = (starts >= a) & (ends <= b)
        lab[m] = 1
        sz_id[m] = i
    # A window that overlaps any ictal period is never pre-ictal (bug found in
    # Stage A on chb01: SOP+SPH = 35 min exceeds the 30 min lead gap, so a
    # pre-ictal interval can reach back into the previous seizure).
    for on, off in seizures:
        ictal = (starts < off + p.postictal_s) & (ends > on)   # ictal + post-ictal (D-1)
        lab[ictal] = -1
        sz_id[ictal] = -1
    far = np.ones(starts.shape, dtype=bool)
    for on, off in seizures:
        far &= (ends <= on - p.interictal_buffer_s) | (starts >= off + p.interictal_buffer_s)
    inter = far & (lab != 1)
    lab[inter] = 0
    return lab, sz_id
