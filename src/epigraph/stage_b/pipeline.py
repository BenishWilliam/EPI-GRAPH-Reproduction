"""Stage B pipeline (spec v0.5 + owner decisions up to E-4, 2026-12-15). Requires torch, torch_geometric, sklearn.

Implements, without changing any approved rule:
- subjects (22; chb01+chb21 one patient: chb01 adaptation, chb21 test only, decision 3.4);
- LOPO folds, 3 whole validation subjects per fold drawn with numpy default_rng(fold) (B-4, E-4 draw);
- feature standardisation from the 18 M_Global training subjects only (§10.1);
- balanced sampling per epoch, Adam 1e-3, batch 64, cap 100, stopping on class-balanced validation loss
  (patience 10, min delta 1e-4), checkpoint = best class-balanced F1 among eligible epochs (§9, D-3, B-3);
- S1-S4 (§11, B-1, B-2), the shape-matched GCN for the ablation (E-2);
- validation-size rule N_min = 123 inter-ictal windows (R-1), fixed-epoch fallback calibrated on the fold's
  3 validation subjects as pseudo-targets (F-1, E-4);
- timing per E-3 (perf_counter from model creation to the stopping epoch, data preparation excluded).
Test windows are only evaluated, after all selection, and never influence any choice.
"""
from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from torch_geometric.nn import GCNConv, global_mean_pool

from ..models.gnn import GlobalGAT, StudentGCN
from ..models.strategies import kd_loss
from ..training.selection import balanced_f1, balanced_weights, select_checkpoint, trivial_balanced_f1

N_NODES = 23
WIN_S = 4.0
N_MIN_VAL_INTER = 123          # R-1
CAP = 100                      # B-3
PATIENCE = 10
MIN_DELTA = 1e-4
LR = 1e-3
BATCH = 64
GATE = 0.88

CASES = ["chb01"] + [f"chb{i:02d}" for i in range(2, 24) if i != 21]   # subject order; chb01 = chb01+chb21
SUBJECT_NAME = {c: ("chb01+chb21" if c == "chb01" else c) for c in CASES}


# ----------------------------------------------------------------------------- data
@dataclass
class Subject:
    name: str
    X: np.ndarray            # [n, 23, 12] float32 (raw features)
    A: np.ndarray            # [n, 23, 3] uint8 packed adjacency
    y: np.ndarray            # [n] int64 (0 inter, 1 pre)
    part: np.ndarray         # [n] int8: 0 adapt-train, 1 validation, 2 test, -1 unused
    start: np.ndarray        # [n] float64 (s, per case timeline)
    case: np.ndarray         # [n] int8: 0 first case, 1 = chb21 (for chb01+chb21)
    seizure: np.ndarray      # [n] int16

    def idx(self, code):
        return np.nonzero(self.part == code)[0]

    @property
    def n_val_inter(self):
        return int(((self.part == 1) & (self.y == 0)).sum())

    @property
    def n_val_pre(self):
        return int(((self.part == 1) & (self.y == 1)).sum())

    @property
    def validation_usable(self):
        return self.n_val_pre > 0 and self.n_val_inter >= N_MIN_VAL_INTER


def load_case(root: Path, case: str):
    """Load a case from either <case>_transfer.npz (checksummed) or <case>_windows.npz + revised_3x parts."""
    t = root / f"{case}_transfer.npz"
    if t.exists():
        import importlib.util, sys
        spec = importlib.util.spec_from_file_location("pack", Path(__file__).resolve().parents[3] / "scripts" / "pack_for_transfer.py")
        mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
        d = mod.unpack(t)
        return d["X"], d["A_packed"], d["label"], d["part_revised_3x"], d["start_s"], d["seizure_id"]
    z = np.load(root / f"{case}_windows.npz")
    part = np.load(root / "revised_3x" / f"{case}_parts.npz")["part"]
    return z["X"], z["A_packed"], z["label"], part, z["start_s"], z["seizure_id"]


def load_subjects(root: Path, cases=CASES) -> dict[str, Subject]:
    out = {}
    for c in cases:
        parts = [load_case(root, c)] + ([load_case(root, "chb21")] if c == "chb01" else [])
        cat = [np.concatenate([p[k] for p in parts]) for k in range(6)]
        which = np.concatenate([np.full(len(p[2]), i, np.int8) for i, p in enumerate(parts)])
        out[SUBJECT_NAME[c]] = Subject(SUBJECT_NAME[c], cat[0].astype(np.float32), cat[1], cat[2].astype(np.int64),
                                       cat[3].astype(np.int8), cat[4], which, cat[5])
    return out


def fold_validation_subjects(fold: int, names: list[str]) -> list[str]:
    """B-4 / E-4: numpy default_rng(fold).choice(other 21 subjects, 3, replace=False)."""
    rest = [s for s in names if s != names[fold]]
    return [str(s) for s in np.random.default_rng(fold).choice(rest, 3, replace=False)]


class Standardiser:
    def __init__(self, Xs: list[np.ndarray]):
        flat = np.concatenate([x.reshape(-1, x.shape[-1]) for x in Xs]).astype(np.float64)
        self.mu = flat.mean(0).astype(np.float32); self.sd = (flat.std(0) + 1e-8).astype(np.float32)

    def __call__(self, X):
        return (X - self.mu) / self.sd


@dataclass
class GraphSet:
    """Windows of one or more subjects, standardised, ready for fast batching."""
    X: torch.Tensor          # [n, k, 12]
    adj: torch.Tensor        # [n, k, k] bool
    y: torch.Tensor          # [n]
    meta: dict = field(default_factory=dict)

    def __len__(self):
        return len(self.y)

    def subgraph(self, nodes):
        nodes = torch.as_tensor(nodes)
        return GraphSet(self.X[:, nodes], self.adj[:, nodes][:, :, nodes], self.y, dict(self.meta, nodes=nodes.tolist()))


def make_set(X, A, y, std: Standardiser, meta=None) -> GraphSet:
    adj = np.unpackbits(A, axis=-1)[..., :N_NODES].astype(bool)
    return GraphSet(torch.from_numpy(np.ascontiguousarray(std(X), dtype=np.float32)), torch.from_numpy(adj),
                    torch.from_numpy(np.asarray(y, dtype=np.int64)), meta or {})


def batch(gs: GraphSet, idx):
    """Same graphs and edge order as Stage A's per-graph Data objects (row-major nonzero per graph)."""
    idx = torch.as_tensor(idx)
    X, adj, y = gs.X[idx], gs.adj[idx], gs.y[idx]
    b, k = X.shape[0], X.shape[1]
    nz = adj.nonzero()
    ei = torch.stack([nz[:, 0] * k + nz[:, 1], nz[:, 0] * k + nz[:, 2]])
    return X.reshape(-1, X.shape[-1]), ei, torch.arange(b).repeat_interleave(k), y


# ----------------------------------------------------------------------------- models
class GlobalGCN(nn.Module):
    """E-2 shape-matched GCN: GCNConv(12->256) ELU, GCNConv(256->64) ELU, mean pool, head 64-32-2; dropout 0.6 on node features."""

    def __init__(self, in_dim=12, dropout=0.6):
        super().__init__()
        self.dropout = dropout
        self.conv1 = GCNConv(in_dim, 256); self.conv2 = GCNConv(256, 64)
        self.head = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Dropout(0.5), nn.Linear(32, 2))

    def forward(self, x, edge_index, batch_):
        x = F.dropout(x, self.dropout, self.training)
        x = F.elu(self.conv1(x, edge_index))
        x = F.dropout(x, self.dropout, self.training)
        x = F.elu(self.conv2(x, edge_index))
        return self.head(global_mean_pool(x, batch_))

    def encoder_parameters(self):
        return list(self.conv1.parameters()) + list(self.conv2.parameters())


def new_global(arch: str):
    return GlobalGAT() if arch == "gat" else GlobalGCN()


# ----------------------------------------------------------------------------- evaluation
@torch.no_grad()
def predict(model, gs: GraphSet, bs=2048):
    model.eval(); out = []
    for i in range(0, len(gs), bs):
        x, ei, b, _ = batch(gs, torch.arange(i, min(i + bs, len(gs))))
        out.append(model(x, ei, b))
    return torch.cat(out) if out else torch.zeros(0, 2)


def val_eval(logits, y):
    y_np = y.numpy(); prob = F.softmax(logits, -1)[:, 1].numpy(); pred = (prob >= 0.5).astype(int)
    ce = F.cross_entropy(logits, y, reduction="none").numpy()
    both = len(set(y_np.tolist())) == 2
    return {"val_loss_balanced": float((ce * balanced_weights(y_np)).sum()), "val_loss_plain": float(ce.mean()),
            "f1": float(f1_score(y_np, pred, zero_division=0)), "f1_balanced": balanced_f1(y_np, pred),
            "auc": float(roc_auc_score(y_np, prob)) if both else float("nan")}


def test_metrics(logits, y, inter_hours):
    """Window-level metrics; 'not computable' where a class is absent (decision 3.2)."""
    y_np = y.numpy(); prob = F.softmax(logits, -1)[:, 1].numpy(); pred = (prob >= 0.5).astype(int)
    has_pre, has_inter = bool((y_np == 1).any()), bool((y_np == 0).any())
    nc = "not computable"
    m = {"n": int(len(y_np)), "n_preictal": int(has_pre and (y_np == 1).sum()), "n_interictal": int((y_np == 0).sum()),
         "recall": float(recall_score(y_np, pred, pos_label=1, zero_division=0)) if has_pre else nc}
    if has_pre and has_inter:
        fp = int(((pred == 1) & (y_np == 0)).sum())
        m.update({"precision": float(precision_score(y_np, pred, zero_division=0)),
                  "f1": float(f1_score(y_np, pred, zero_division=0)), "f1_balanced": balanced_f1(y_np, pred),
                  "specificity": float(recall_score(y_np, pred, pos_label=0, zero_division=0)),
                  "auc": float(roc_auc_score(y_np, prob)),
                  "false_positive_windows_per_hour": fp / inter_hours if inter_hours else nc})
    else:
        m.update({k: nc for k in ("precision", "f1", "f1_balanced", "specificity", "auc", "false_positive_windows_per_hour")})
    return m


# ----------------------------------------------------------------------------- training
def train_run(model, train: GraphSet, val: GraphSet | None, seed: int, fixed_epochs: int | None = None,
              teacher=None, t_start=None, params=None, m1_best_loss_fallback=False):
    """One training run under the approved rules. Returns (final model in selected state, record).

    With val (and fixed_epochs None): early stopping on class-balanced val loss, checkpoint = best balanced F1 among
    eligible epochs; if none eligible -> record['selected_epoch'] = None (caller applies the fallback).
    With fixed_epochs: exactly that many epochs, last epoch used, no validation-based decision.
    """
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    t0 = time.perf_counter() if t_start is None else t_start
    opt = torch.optim.Adam([p for p in (params or model.parameters()) if p.requires_grad], lr=LR)
    y = train.y.numpy(); pos, neg = np.nonzero(y == 1)[0], np.nonzero(y == 0)[0]
    cap = fixed_epochs if fixed_epochs is not None else CAP
    curve, states, best_loss, wait, stop_cause = [], {}, math.inf, 0, "cap"
    best_loss_epoch = None
    trivial = trivial_balanced_f1(val.y.numpy()) if val is not None else None
    for ep in range(1, cap + 1):
        k = min(len(pos), len(neg))
        idx = np.concatenate([rng.choice(pos, k, replace=False), rng.choice(neg, k, replace=False)]) if k else np.arange(len(y))
        perm = torch.randperm(len(idx), generator=torch.Generator().manual_seed(seed * 1000 + ep)).numpy()
        idx = idx[perm]
        model.train(); tl = 0.0
        for i in range(0, len(idx), BATCH):
            x, ei, b, yb = batch(train, idx[i:i + BATCH])
            opt.zero_grad()
            out = model(x, ei, b)
            if teacher is not None:
                with torch.no_grad():
                    tout = teacher(x, ei, b)
                loss = kd_loss(out, tout, yb)
            else:
                loss = F.cross_entropy(out, yb)
            loss.backward(); opt.step(); tl += loss.item() * len(yb)
        rec = {"epoch": ep, "train_loss": tl / max(len(idx), 1), "elapsed_s": time.perf_counter() - t0}
        if val is not None and fixed_epochs is None:
            rec.update(val_eval(predict(model, val), val.y))
            states[ep] = copy.deepcopy(model.state_dict())
            if rec["val_loss_balanced"] < best_loss - MIN_DELTA:
                best_loss, wait, best_loss_epoch = rec["val_loss_balanced"], 0, ep
            else:
                wait += 1
        curve.append(rec)
        if val is not None and fixed_epochs is None and wait >= PATIENCE:
            stop_cause = "early stopping"; break
    elapsed = time.perf_counter() - t0
    record = {"cap": cap, "epochs_run": len(curve), "stop_cause": stop_cause if fixed_epochs is None else f"fixed-epoch fallback ({fixed_epochs})",
              "time_s": elapsed, "curve": curve}
    if fixed_epochs is None and val is not None:
        best, eligible = select_checkpoint(curve, trivial)
        record.update({"selected_epoch": best, "eligible_epochs": eligible, "trivial_val_f1_balanced": trivial,
                       "converged": stop_cause == "early stopping",
                       "flag": None if stop_cause == "early stopping" else "cap reached without convergence: review"})
        record["best_val_loss_epoch"] = best_loss_epoch
        if best is None and m1_best_loss_fallback and best_loss_epoch is not None:
            # Decision M-1 (owner, 2026-12-16), M_Global only: no eligible epoch -> lowest class-balanced val loss epoch
            best = best_loss_epoch
            record.update({"selected_epoch": best, "selection_rule": "M-1: no eligible epoch; lowest balanced val loss",
                           "flag": "; ".join(x for x in (record.get("flag"), "M_Global: no eligible epoch; best-validation-loss checkpoint (M-1)") if x)})
        elif best is not None:
            record["selection_rule"] = "best balanced F1 among eligible epochs"
        if best is not None:
            model.load_state_dict(states[best])
            record["val_at_selected"] = {k: curve[best - 1][k] for k in ("f1", "f1_balanced", "auc", "val_loss_balanced")}
    else:
        record.update({"selected_epoch": len(curve), "converged": None})
    return model, record


def salience_top5(model, gs: GraphSet, bs=2048):
    """S3 step 1-2: layer-2 attention received per node, averaged over adaptation-train graphs; top 5 nodes."""
    model.eval(); total = torch.zeros(N_NODES)
    with torch.no_grad():
        for i in range(0, len(gs), bs):
            x, ei, b, _ = batch(gs, torch.arange(i, min(i + bs, len(gs))))
            _, (e, alpha) = model.embed(x, ei, b, return_attention=True)
            recv = torch.zeros(x.shape[0]).index_add_(0, e[1], alpha.mean(-1))
            total += recv.view(-1, N_NODES).sum(0)
    sal = total / max(len(gs), 1)
    return torch.sort(torch.topk(sal, 5).indices).values, sal


def run_strategy(name, m_global, train: GraphSet, val: GraphSet | None, seed: int, fixed_epochs=None):
    """S1-S4 (§11). Timing per E-3 starts here (model creation) and includes S3 salience and sub-graphs."""
    t0 = time.perf_counter()
    teacher, nodes, params = None, None, None
    if name == "S1":
        model = copy.deepcopy(m_global)
        for p in model.encoder_parameters():
            p.requires_grad_(False)
    elif name == "S2":
        teacher = copy.deepcopy(m_global).eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        torch.manual_seed(seed); model = StudentGCN()
    elif name == "S3":
        nodes, sal = salience_top5(m_global, train)
        train = train.subgraph(nodes); val = val.subgraph(nodes) if val is not None else None
        model = copy.deepcopy(m_global)
    elif name == "S4":
        model = copy.deepcopy(m_global)
    else:
        raise ValueError(name)
    if name != "S1":
        for p in model.parameters():
            p.requires_grad_(True)
    model, rec = train_run(model, train, val, seed, fixed_epochs, teacher=teacher, t_start=t0)
    rec["strategy"] = name; rec["nodes"] = nodes.tolist() if nodes is not None else None
    return model, rec


def median_round_half_up(v):
    m = float(np.median(v)); return int(math.floor(m + 0.5))
