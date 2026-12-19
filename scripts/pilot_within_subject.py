"""PRELIMINARY within-subject sanity pilot (Stage A). NOT the paper's protocol.

Trains a fresh GlobalGAT on the chronologically earlier part of ONE subject and tests on the later part.
Not LOPO, not an adaptation strategy (S1-S4), no M_Global. Results are labelled "Preliminary" and are
not comparable with any published number. Purpose: check that the data, labels, graphs, split, model and
training loop work end to end and that the model learns something above chance.
"""
from __future__ import annotations

import argparse, json, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score, roc_auc_score, recall_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from epigraph.data.split import split_times, assign_parts
from epigraph.models.data import unpack_adjacency, to_graphs
from epigraph.models.gnn import GlobalGAT, n_params
from torch_geometric.loader import DataLoader


def evaluate(model, loader):
    model.eval(); ys, ps, losses = [], [], []
    with torch.no_grad():
        for b in loader:
            out = model(b.x, b.edge_index, b.batch)
            losses.append(F.cross_entropy(out, b.y, reduction="sum").item())
            ys.append(b.y.numpy()); ps.append(F.softmax(out, -1)[:, 1].numpy())
    y, p = np.concatenate(ys), np.concatenate(ps)
    pred = (p >= 0.5).astype(int)
    return {"loss": sum(losses) / len(y), "f1": f1_score(y, pred, zero_division=0),
            "sensitivity": recall_score(y, pred, pos_label=1, zero_division=0),
            "specificity": recall_score(y, pred, pos_label=0, zero_division=0),
            "auc": roc_auc_score(y, p) if len(set(y)) == 2 else float("nan"),
            "n": int(len(y)), "n_preictal": int(y.sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, nargs="+"); ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=100); ap.add_argument("--patience", type=int, default=10)
    a = ap.parse_args()
    parts = [np.load(f) for f in a.data]
    d = {k: np.concatenate([q[k] for q in parts]) for k in parts[0].files}
    m = json.load(open(a.manifest))
    starts, lab = d["start_s"], d["label"]
    # Split = the build's D-3 split (assign_parts_v2): chronological validation from adaptation data only,
    # test part never used for training or validation.
    part = d["part"].astype(int)
    t_split = m["split_d3"]["info"]["t_split"]; n_adapt = m["split_d3"]["info"]["n_adapt_seizures"]
    t_val = m["split_d3"]["info"]["t_val"]
    X = d["X"].astype(np.float32); adj = unpack_adjacency(d["A_packed"])
    tr = part == 0
    mu, sd = X[tr].reshape(-1, 12).mean(0), X[tr].reshape(-1, 12).std(0) + 1e-8   # train-part statistics only
    Xn = (X - mu) / sd
    sets = {k: np.nonzero(part == v)[0] for k, v in (("train", 0), ("val", 1), ("test", 2))}
    counts = {k: {"n": int(len(v)), "preictal": int((lab[v] == 1).sum()),
                  "seizures": sorted(set(int(s) for s in d["seizure_id"][v] if s >= 0))} for k, v in sets.items()}
    assert starts[sets["train"]].max() + 4 <= t_val <= starts[sets["val"]].min()
    assert starts[sets["val"]].max() + 4 <= t_split <= starts[sets["test"]].min()
    graphs = {k: to_graphs(Xn[v], adj[v], lab[v]) for k, v in sets.items()}
    results = []
    for seed in a.seeds:
        torch.manual_seed(seed); rng = np.random.default_rng(seed)
        model = GlobalGAT(); opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        ytr = lab[sets["train"]]; pos = np.nonzero(ytr == 1)[0]; neg = np.nonzero(ytr == 0)[0]
        val_loader = DataLoader(graphs["val"], batch_size=256); test_loader = DataLoader(graphs["test"], batch_size=256)
        best = {"f1": -1}; best_state = None; best_loss = np.inf; wait = 0; curve = []; t0 = time.time()
        for ep in range(a.epochs):
            k = min(len(pos), len(neg))
            idx = np.concatenate([rng.choice(pos, k, replace=False), rng.choice(neg, k, replace=False)])
            loader = DataLoader([graphs["train"][i] for i in idx], batch_size=64, shuffle=True,
                                generator=torch.Generator().manual_seed(seed * 1000 + ep))
            model.train(); tl = 0.0
            for b in loader:
                opt.zero_grad(); loss = F.cross_entropy(model(b.x, b.edge_index, b.batch), b.y)
                loss.backward(); opt.step(); tl += loss.item() * b.num_graphs
            v = evaluate(model, val_loader); curve.append({"epoch": ep, "train_loss": tl / len(idx), **v})
            if v["f1"] > best["f1"]:
                best = v; best_state = {kk: vv.clone() for kk, vv in model.state_dict().items()}; best_ep = ep
            if v["loss"] < best_loss - 1e-4:
                best_loss = v["loss"]; wait = 0
            else:
                wait += 1
                if wait >= a.patience:
                    break
        model.load_state_dict(best_state)
        res = {"seed": seed, "epochs_run": ep + 1, "best_epoch": best_ep, "val_at_best": best,
               "test": evaluate(model, test_loader), "train_time_s": round(time.time() - t0, 1), "curve": curve}
        results.append(res)
        print(f"seed {seed}: epochs {ep+1}, best {best_ep}, val F1 {best['f1']:.3f}, test {res['test']}", flush=True)
    out = {"validation_rule_used": "D-3 block: from offset of seizure preceding last adaptation seizure to split time",
           "features_dtype_note": "features transferred as float16 (max abs error 0.004 in log10 power)",
           "label": "PRELIMINARY within-subject sanity pilot; not LOPO, not S1-S4, not comparable with published results",
           "data": a.data, "split_time_s": t_split, "n_adapt_seizures": n_adapt, "counts": counts,
           "standardisation": "z-score with chb01 adaptation-train statistics (pilot only; spec uses training-subject statistics)",
           "model_params": n_params(GlobalGAT()), "torch": torch.__version__, "results": results}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
