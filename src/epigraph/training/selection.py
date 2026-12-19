"""Checkpoint selection on the target validation set ([OWNER] D-3, approved 2026-12-15).

"Best validation F1" as in the paper (p. 591), computed with class-balanced sample weights so that the
class mix of the validation set cannot favour a constant prediction. A checkpoint is eligible only if
(a) its validation AUC is above 0.5 and (b) its balanced F1 beats the balanced F1 of predicting every
window as pre-ictal. If no checkpoint is eligible, the subject is flagged "validation uninformative" and
the caller must use the fallback epoch count taken from M_Global's own validation (training subjects only).
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score


def balanced_weights(y: np.ndarray) -> np.ndarray:
    n1, n0 = (y == 1).sum(), (y == 0).sum()
    return np.where(y == 1, 0.5 / max(n1, 1), 0.5 / max(n0, 1))


def balanced_f1(y, pred) -> float:
    return float(f1_score(y, pred, sample_weight=balanced_weights(y), zero_division=0))


def trivial_balanced_f1(y) -> float:
    """Balanced F1 of predicting every window as pre-ictal (= 2/3 whenever both classes are present)."""
    return balanced_f1(y, np.ones_like(y))


def val_metrics(y, prob, thr: float = 0.5) -> dict:
    pred = (prob >= thr).astype(int)
    return {"f1": float(f1_score(y, pred, zero_division=0)), "f1_balanced": balanced_f1(y, pred),
            "auc": float(roc_auc_score(y, prob)) if len(set(y.tolist())) == 2 else float("nan")}


def select_checkpoint(curve: list[dict], trivial: float):
    """curve: per-epoch dicts with 'epoch', 'f1_balanced', 'auc'. Returns (best_epoch or None, eligible_epochs)."""
    eligible = [c for c in curve if c["auc"] > 0.5 and c["f1_balanced"] > trivial]
    if not eligible:
        return None, []
    best = max(eligible, key=lambda c: (c["f1_balanced"], -c["epoch"]))   # ties -> earlier epoch
    return best["epoch"], [c["epoch"] for c in eligible]
