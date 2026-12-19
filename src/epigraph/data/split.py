"""Chronological target-subject split with filter guard bands (spec §10.2, §4)."""
from __future__ import annotations

import math

import numpy as np


def split_times(seizures, kept_preictal, sop_sph_s: float):
    """Split time between adaptation and test parts.

    kept_preictal: list of (seizure_index, start, end) for usable leading seizures (time-sorted).
    First ceil(n/2) leading seizures -> adaptation, the rest -> test.
    T = midpoint between last adaptation seizure offset and first test pre-ictal start;
    if they overlap, T = last adaptation seizure offset.
    """
    n = len(kept_preictal)
    if n < 2:
        raise ValueError("need at least 2 usable leading seizures for a chronological split")
    n_adapt = math.ceil(n / 2)
    last_adapt = kept_preictal[n_adapt - 1][0]
    first_test_start = kept_preictal[n_adapt][1]
    off = seizures[last_adapt][1]
    t = (off + first_test_start) / 2.0 if first_test_start > off else off
    return t, n_adapt


def guard_mask(starts: np.ndarray, win_s: float, boundary: float, guard_s: float) -> np.ndarray:
    """True for windows whose filter support [start - guard, end + guard] does not cross the boundary."""
    return (starts + win_s + guard_s <= boundary) | (starts - guard_s >= boundary)


def assign_parts(starts, labels, win_s, t_split, guard_s, val_fraction=0.2):
    """Return part codes: 0 = adapt-train, 1 = adapt-validation, 2 = test, -1 = unused (excluded/guard)."""
    part = np.full(starts.shape, -1, dtype=np.int8)
    ok = (labels >= 0) & guard_mask(starts, win_s, t_split, guard_s)
    adapt = ok & (starts + win_s <= t_split)
    test = ok & (starts >= t_split)
    part[test] = 2
    a_idx = np.nonzero(adapt)[0]
    if a_idx.size:
        order = a_idx[np.argsort(starts[a_idx])]
        cut = order[int(math.floor((1 - val_fraction) * order.size))]
        t_val = starts[cut]
        keep = guard_mask(starts, win_s, t_val, guard_s)
        part[adapt & (starts < t_val) & keep] = 0
        part[adapt & (starts >= t_val) & keep] = 1
    return part


def assign_parts_v2(starts, labels, win_s, seizures, kept_preictal, guard_s):
    """Target-subject split with chronological, seizure-bounded validation ([OWNER] D-3 principles, 2026-12-15).

    Codes: 0 = adaptation-train, 1 = adaptation-validation, 2 = test, -1 = unused.
    - Test: everything after the split time T (split_times); never used for training or validation.
    - Validation: one contiguous block taken only from the adaptation part: from the offset of the seizure
      that precedes the last adaptation leading seizure, up to T. It therefore holds that seizure's whole
      pre-ictal period and the inter-ictal windows recorded since the previous seizure.
    - Training: adaptation windows before that block.
    - Boundaries: a window is dropped if it, or its filter support (guard_s), comes within one window
      length of a boundary, so no overlapping or adjacent windows sit on both sides of a boundary.
    - If the adaptation part has only one leading seizure, no validation block is formed (returned info says so).
    Returns (part, info).
    """
    t_split, n_adapt = split_times(seizures, kept_preictal, 0)
    gap = guard_s + win_s
    part = np.full(starts.shape, -1, dtype=np.int8)
    ok = (labels >= 0) & guard_mask(starts, win_s, t_split, gap)
    part[ok & (starts >= t_split)] = 2
    adapt = ok & (starts + win_s <= t_split)
    info = {"t_split": float(t_split), "n_adapt_seizures": int(n_adapt), "t_val": None, "limitation": None}
    if n_adapt < 2:
        part[adapt] = 0
        info["limitation"] = "only one adaptation seizure: no pre-ictal validation block possible"
        return part, info
    i_last = kept_preictal[n_adapt - 1][0]
    t_val = float(seizures[i_last - 1][1])          # offset of the seizure before the last adaptation seizure
    info["t_val"] = t_val
    keep = guard_mask(starts, win_s, t_val, gap)
    part[adapt & keep & (starts + win_s <= t_val)] = 0
    part[adapt & keep & (starts >= t_val)] = 1
    v = part == 1
    info["val_preictal"] = int((labels[v] == 1).sum()); info["val_interictal"] = int((labels[v] == 0).sum())
    if info["val_interictal"] == 0:
        info["limitation"] = "validation block has no inter-ictal windows"
    return part, info


def assign_parts_v3(starts, labels, seizure_id, win_s, seizures, kept_preictal, guard_s, val_fraction=0.2,
                    all_adaptation=False):
    """Target-subject split, option 2 ([OWNER] D-3, approved 2026-12-15).

    Codes: 0 = adaptation-train, 1 = adaptation-validation, 2 = test, -1 = unused.
    - Test: windows after the split time T (split_times), with a boundary gap; never used before testing.
    - Validation (adaptation data only):
        pre-ictal  = all pre-ictal windows of the last adaptation leading seizure;
        inter-ictal = the chronologically last `val_fraction` of the adaptation inter-ictal windows.
    - Training: all other adaptation windows.
    - Boundary gap: wherever training and validation windows meet in time, and at T, any window whose
      span plus filter reach (guard_s) comes within one window length of the boundary is dropped.
    all_adaptation=True ([OWNER] 2026-12-15, decision 3.4): the whole recording is adaptation data (no test part
    in it), used for chb01 when chb21 is the test recording of the same patient; validation rule unchanged.
    Returns (part, info); info reports counts and how many training windows lie after the first
    validation window (the disclosed non-chronological part).
    """
    if all_adaptation:
        t_split, n_adapt = float("inf"), len(kept_preictal)
    else:
        t_split, n_adapt = split_times(seizures, kept_preictal, 0)
    gap = guard_s + win_s
    part = np.full(starts.shape, -1, dtype=np.int8)
    ok = (labels >= 0) & guard_mask(starts, win_s, t_split, gap)
    part[ok & (starts >= t_split)] = 2
    adapt = ok & (starts + win_s <= t_split)
    info = {"t_split": float(t_split), "n_adapt_seizures": int(n_adapt), "rule": "option 2", "limitation": None}
    if n_adapt < 2:
        part[adapt] = 0
        info["limitation"] = "only one adaptation seizure: no pre-ictal validation possible"
        return part, info
    last = kept_preictal[n_adapt - 1][0]
    val = adapt & (labels == 1) & (seizure_id == last)
    ii = np.nonzero(adapt & (labels == 0))[0]
    ii = ii[np.argsort(starts[ii], kind="stable")]
    val[ii[int(math.floor((1 - val_fraction) * ii.size)):]] = True
    trn = adapt & ~val
    # boundaries = time points where the sorted adaptation sequence switches between train and validation
    a_idx = np.nonzero(adapt)[0]; a_idx = a_idx[np.argsort(starts[a_idx], kind="stable")]
    is_val = val[a_idx]
    bounds = [(starts[a_idx[k - 1]] + win_s + starts[a_idx[k]]) / 2.0 for k in range(1, a_idx.size) if is_val[k] != is_val[k - 1]]
    keep = np.ones(starts.shape, dtype=bool)
    for b in bounds:
        keep &= guard_mask(starts, win_s, b, gap)
    part[trn & keep] = 0
    part[val & keep] = 1
    v, t = part == 1, part == 0
    info.update({"val_preictal": int((labels[v] == 1).sum()), "val_interictal": int((labels[v] == 0).sum()),
                 "train_preictal": int((labels[t] == 1).sum()), "train_interictal": int((labels[t] == 0).sum()),
                 "n_boundaries": len(bounds), "dropped_by_gaps": int((adapt & ~keep).sum()),
                 "train_windows_after_first_val_window": int((t & (starts > starts[v].min())).sum()) if v.any() else 0})
    if info["val_interictal"] == 0 or info["val_preictal"] == 0:
        info["limitation"] = "validation lacks one class"
    return part, info
