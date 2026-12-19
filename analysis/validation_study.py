"""D-3 study on chb01 using ADAPTATION data only (part 0 and 1). Test windows (part 2) are dropped on load
and never used. Outputs counts for the validation options and a diagnosis of checkpoint selection.
Label: Preliminary / diagnostic. Not a result of the paper's protocol.
"""
from __future__ import annotations

import argparse, json, sys
from pathlib import Path
import numpy as np
import torch, torch.nn.functional as F
from sklearn.metrics import f1_score, roc_auc_score, balanced_accuracy_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from epigraph.data.split import guard_mask
from epigraph.models.data import unpack_adjacency, to_graphs
from epigraph.models.gnn import GlobalGAT
from torch_geometric.loader import DataLoader

WIN, GUARD = 4.0, 3.30078125
GAP = WIN + GUARD


def load(files, manifest):
    ps = [np.load(f) for f in files]
    d = {k: np.concatenate([p[k] for p in ps]) for k in ps[0].files}
    keep = d["part"] != 2                                   # drop the test part immediately
    d = {k: v[keep] for k, v in d.items()}
    assert (d["part"] != 2).all()
    m = json.load(open(manifest))
    assert d["start_s"].max() + WIN <= m["split_d3"]["info"]["t_split"]
    return d, m


def counts(lab, mask):
    return {"preictal": int(((lab == 1) & mask).sum()), "interictal": int(((lab == 0) & mask).sum())}


def train_curve(Xn, adj, lab, tr, va, seed, epochs=60):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    gtr = to_graphs(Xn[tr], adj[tr], lab[tr]); gva = to_graphs(Xn[va], adj[va], lab[va])
    ytr = lab[tr]; pos = np.nonzero(ytr == 1)[0]; neg = np.nonzero(ytr == 0)[0]
    model = GlobalGAT(); opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    vl = DataLoader(gva, batch_size=512); yv = lab[va]; curve = []
    for ep in range(epochs):
        k = min(len(pos), len(neg))
        idx = np.concatenate([rng.choice(pos, k, replace=False), rng.choice(neg, k, replace=False)])
        model.train()
        for b in DataLoader([gtr[i] for i in idx], batch_size=64, shuffle=True,
                            generator=torch.Generator().manual_seed(seed * 1000 + ep)):
            opt.zero_grad(); F.cross_entropy(model(b.x, b.edge_index, b.batch), b.y).backward(); opt.step()
        model.eval(); p = []; losses = []
        with torch.no_grad():
            for b in vl:
                o = model(b.x, b.edge_index, b.batch); p.append(F.softmax(o, -1)[:, 1].numpy())
                losses.append(F.cross_entropy(o, b.y, reduction="none").numpy())
        p = np.concatenate(p); l = np.concatenate(losses); pred = (p >= 0.5).astype(int)
        w = np.where(yv == 1, 0.5 / (yv == 1).sum(), 0.5 / (yv == 0).sum())       # class-balanced weights
        curve.append({"epoch": ep + 1, "f1": f1_score(yv, pred, zero_division=0),
                      "f1_balanced_weights": f1_score(yv, pred, sample_weight=w, zero_division=0),
                      "bal_acc": balanced_accuracy_score(yv, pred), "auc": roc_auc_score(yv, p),
                      "loss": float(l.mean()), "loss_balanced": float((l * w).sum()),
                      "p_pre_median_preictal": float(np.median(p[yv == 1])), "p_pre_median_interictal": float(np.median(p[yv == 0]))})
    return curve, model


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--manifest", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d, m = load(a.data, a.manifest)
    st, lab = d["start_s"], d["label"]; sz = m["seizures_abs_s"]; kept = m["preictal_kept"]
    info = m["split_d3"]["info"]; t_split, n_adapt = info["t_split"], info["n_adapt_seizures"]
    adapt_kept = kept[:n_adapt]
    # block boundaries: offset of the seizure immediately preceding each adaptation leading seizure (after the first)
    bounds = [float(sz[i - 1][1]) for i, _, _ in adapt_kept[1:]]
    edges = [0.0] + bounds + [t_split]
    block = np.full(len(st), -1)
    for j in range(len(edges) - 1):
        ok = (st >= edges[j]) & (st + WIN <= edges[j + 1]) & guard_mask(st, WIN, edges[j], GAP) & guard_mask(st, WIN, edges[j + 1], GAP)
        block[ok] = j
    out = {"note": "adaptation data only; test part dropped on load", "t_split_h": t_split / 3600,
           "block_edges_h": [e / 3600 for e in edges],
           "blocks": {f"B{j+1}": {**counts(lab, block == j), "hours": [edges[j] / 3600, edges[j + 1] / 3600]} for j in range(len(edges) - 1)},
           "dropped_by_block_gaps": int(((block == -1) & (lab >= 0)).sum())}
    # interictal: time since previous seizure offset
    offs = np.array([s[1] for s in sz]); ons = np.array([s[0] for s in sz])
    def since_prev(t):
        prev = offs[offs <= t]; return (t - prev.max()) / 3600 if len(prev) else np.inf
    def to_next(t):
        nxt = ons[ons >= t]; return (nxt.min() - t) / 3600 if len(nxt) else np.inf
    # ---- options
    p = d["part"]
    o1_val = p == 1; o1_tr = p == 0
    ii = np.nonzero((lab == 0))[0]; ii = ii[np.argsort(st[ii])]
    v_ii = np.zeros(len(st), bool); v_ii[ii[int(0.8 * len(ii)):]] = True
    last_pre = (lab == 1) & (d["seizure_id"] == adapt_kept[-1][0])
    o2_val = v_ii | last_pre
    # boundary gaps for option 2: drop training windows within GAP of any val window run boundary
    order = np.argsort(st); vs = o2_val[order]; tt = st[order]
    run_bounds = [tt[i] for i in range(1, len(tt)) if vs[i] != vs[i - 1]]
    gap_ok = np.ones(len(st), bool)
    for b in run_bounds:
        gap_ok &= guard_mask(st, WIN, b, GAP)
    o2_tr = ~o2_val & gap_ok & (lab >= 0); o2_val = o2_val & gap_ok
    later_train = int(((st > st[o2_val].min()) & o2_tr).sum())
    out["options"] = {
        "1_current_block": {"train": counts(lab, o1_tr), "validation": counts(lab, o1_val)},
        "2_last20pct_interictal": {"train": counts(lab, o2_tr), "validation": counts(lab, o2_val),
                                   "train_windows_later_than_first_validation_window": later_train,
                                   "validation_runs": int(len(run_bounds) // 2 + 1), "dropped_by_gaps": int((~gap_ok & (lab >= 0)).sum())},
        "rolling_origin": {"fold1": {"train": "B1", "validation": "B2", **{"train_" + k: v for k, v in counts(lab, block == 0).items()},
                                     **{"val_" + k: v for k, v in counts(lab, block == 1).items()}},
                           "fold2": {"train": "B1+B2", "validation": "B3", **{"train_" + k: v for k, v in counts(lab, (block == 0) | (block == 1)).items()},
                                     **{"val_" + k: v for k, v in counts(lab, block == 2).items()}}},
    }
    tsp = np.array([since_prev(t) for t in st]); tnx = np.array([to_next(t) for t in st])
    out["interictal_time_since_previous_seizure_h"] = {
        name: {"median": float(np.median(tsp[msk & (lab == 0)])), "min": float(np.min(tsp[msk & (lab == 0)])),
               "median_to_next_seizure_h": float(np.median(tnx[msk & (lab == 0)]))}
        for name, msk in (("option1_train", o1_tr), ("option1_val", o1_val), ("option2_val", o2_val))}
    # ---- diagnosis: per-epoch validation curves for option 1 and both rolling-origin folds (no early stopping, 60 epochs)
    X = d["X"].astype(np.float32); adj = unpack_adjacency(d["A_packed"])
    def norm(tr):
        mu = X[tr].reshape(-1, 12).mean(0); sd = X[tr].reshape(-1, 12).std(0) + 1e-8; return (X - mu) / sd
    out["curves"] = {}
    for name, tr, va in (("option1", o1_tr, o1_val), ("option2", o2_tr, o2_val),
                         ("fold1_B1_to_B2", block == 0, block == 1), ("fold2_B12_to_B3", (block == 0) | (block == 1), block == 2)):
        Xn = norm(tr); out["curves"][name] = []
        for seed in (0, 1, 2):
            c, _ = train_curve(Xn, adj, lab, np.nonzero(tr & (lab >= 0))[0], np.nonzero(va & (lab >= 0))[0], seed)
            out["curves"][name].append(c)
            best = {k: max(c, key=lambda r: r[k])["epoch"] for k in ("f1", "f1_balanced_weights", "bal_acc", "auc")}
            best["loss"] = min(c, key=lambda r: r["loss"])["epoch"]; best["loss_balanced"] = min(c, key=lambda r: r["loss_balanced"])["epoch"]
            print(name, seed, "best epoch by", best, "auc@1,10,30,60", [round(c[e]["auc"], 3) for e in (0, 9, 29, 59)],
                  "f1bw@...", [round(c[e]["f1_balanced_weights"], 3) for e in (0, 9, 29, 59)], flush=True)
    json.dump(out, open(a.out, "w"), indent=1, default=float)
    print(json.dumps({k: out[k] for k in ("blocks", "dropped_by_block_gaps", "options", "interictal_time_since_previous_seizure_h")}, indent=1, default=float))


if __name__ == "__main__":
    main()
