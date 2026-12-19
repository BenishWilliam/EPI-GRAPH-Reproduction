"""PRELIMINARY within-subject sanity pilot, version 4 (Stage A). NOT the paper's protocol.

Fresh GlobalGAT trained on earlier data of ONE subject, tested on later data. Not LOPO, no M_Global,
not S1-S4; not comparable with published results.
Split: option 2 (split.assign_parts_v3). Selection: class-balanced validation F1 among eligible epochs
(validation AUC > 0.5 and balanced F1 above the always-pre-ictal baseline). Early stopping: CLASS-BALANCED
validation loss (each class weighted 0.5), patience 10 ([OWNER] 2026-12-15). The selected checkpoint is saved. If no epoch is eligible the seed is flagged "validation uninformative"; the
spec's fallback (fixed epoch count from M_Global) does not exist in a within-subject pilot, so such a seed
is reported without a test evaluation.
The test part is evaluated once per seed, after selection.
"""
from __future__ import annotations

import argparse, json, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score, roc_auc_score, recall_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from epigraph.data.split import assign_parts_v3
from epigraph.models.data import unpack_adjacency, to_graphs
from epigraph.models.gnn import GlobalGAT
from epigraph.training.selection import val_metrics, trivial_balanced_f1, select_checkpoint, balanced_f1, balanced_weights
from torch_geometric.loader import DataLoader


def predict(model, loader):
    model.eval(); ys, ps, ls = [], [], []
    with torch.no_grad():
        for b in loader:
            o = model(b.x, b.edge_index, b.batch)
            ys.append(b.y.numpy()); ps.append(F.softmax(o, -1)[:, 1].numpy())
            ls.append(F.cross_entropy(o, b.y, reduction="none").numpy())
    y, l = np.concatenate(ys), np.concatenate(ls)
    return y, np.concatenate(ps), float(l.mean()), float((l * balanced_weights(y)).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, nargs="+"); ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=100); ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--checkpoints", default="checkpoints/stage_a")
    a = ap.parse_args()
    ps = [np.load(f) for f in a.data]
    d = {k: np.concatenate([q[k] for q in ps]) for k in ps[0].files}
    m = json.load(open(a.manifest))
    starts, lab, sid = d["start_s"], d["label"], d["seizure_id"]
    part, split_info = assign_parts_v3(starts, lab, sid, m["config"]["window_s"], m["seizures_abs_s"],
                                       m["preictal_kept"], m["filter"]["half_length_s"])
    X = d["X"].astype(np.float32); adj = unpack_adjacency(d["A_packed"])
    tr = part == 0
    mu, sd = X[tr].reshape(-1, 12).mean(0), X[tr].reshape(-1, 12).std(0) + 1e-8
    Xn = (X - mu) / sd
    sets = {k: np.nonzero(part == v)[0] for k, v in (("train", 0), ("val", 1), ("test", 2))}
    assert starts[sets["val"]].max() + 4 <= split_info["t_split"] <= starts[sets["test"]].min()
    graphs = {k: to_graphs(Xn[v], adj[v], lab[v]) for k, v in sets.items()}
    yv = lab[sets["val"]]; trivial = trivial_balanced_f1(yv)
    results = []
    for seed in a.seeds:
        torch.manual_seed(seed); rng = np.random.default_rng(seed)
        model = GlobalGAT(); opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        ytr = lab[sets["train"]]; pos = np.nonzero(ytr == 1)[0]; neg = np.nonzero(ytr == 0)[0]
        vl = DataLoader(graphs["val"], batch_size=512)
        states, curve = {}, []; best_loss, wait = np.inf, 0; t0 = time.time()
        for ep in range(1, a.epochs + 1):
            k = min(len(pos), len(neg))
            idx = np.concatenate([rng.choice(pos, k, replace=False), rng.choice(neg, k, replace=False)])
            model.train(); tl = 0.0
            for b in DataLoader([graphs["train"][i] for i in idx], batch_size=64, shuffle=True,
                                generator=torch.Generator().manual_seed(seed * 1000 + ep)):
                opt.zero_grad(); loss = F.cross_entropy(model(b.x, b.edge_index, b.batch), b.y)
                loss.backward(); opt.step(); tl += loss.item() * b.num_graphs
            y, p, vloss_plain, vloss = predict(model, vl)
            curve.append({"epoch": ep, "train_loss": tl / len(idx), "val_loss_plain": vloss_plain,
                          "val_loss_balanced": vloss, **val_metrics(y, p)})
            states[ep] = {kk: vv.clone() for kk, vv in model.state_dict().items()}
            if vloss < best_loss - 1e-4:
                best_loss, wait = vloss, 0
            else:
                wait += 1
                if wait >= a.patience:
                    break
        best_ep, eligible = select_checkpoint(curve, trivial)
        res = {"seed": seed, "epochs_run": len(curve), "eligible_epochs": eligible, "selected_epoch": best_ep,
               "train_time_s": round(time.time() - t0, 1), "curve": curve}
        if best_ep is None:
            res["flag"] = "validation uninformative: no eligible epoch; fallback needs M_Global, not available in pilot; test not evaluated"
        else:
            res["val_at_selected"] = curve[best_ep - 1]
            model.load_state_dict(states[best_ep])
            ck = Path(a.checkpoints) / f"chb01_pilot_v4_seed{seed}_epoch{best_ep}.pt"
            ck.parent.mkdir(parents=True, exist_ok=True); torch.save(states[best_ep], ck)
            res["checkpoint"] = str(ck)
            y, p, _, _ = predict(model, DataLoader(graphs["test"], batch_size=512)); pred = (p >= 0.5).astype(int)
            res["test"] = {"f1": float(f1_score(y, pred, zero_division=0)), "f1_balanced": balanced_f1(y, pred),
                           "sensitivity": float(recall_score(y, pred, pos_label=1, zero_division=0)),
                           "specificity": float(recall_score(y, pred, pos_label=0, zero_division=0)),
                           "auc": float(roc_auc_score(y, p)), "n": int(len(y)), "n_preictal": int(y.sum())}
        results.append(res)
        print(f"seed {seed}: epochs {len(curve)}, eligible {eligible}, selected {best_ep}, "
              f"val {res.get('val_at_selected', {})}, test {res.get('test', res.get('flag'))}", flush=True)
    out = {"label": "PRELIMINARY within-subject sanity pilot v4 (early stopping on class-balanced validation loss); not LOPO, not S1-S4, not comparable with published results",
           "split": split_info, "early_stopping": {"monitor": "class-balanced validation loss", "patience": a.patience, "min_delta": 1e-4}, "trivial_val_f1_balanced": trivial,
           "counts": {k: {"n": int(len(v)), "preictal": int((lab[v] == 1).sum())} for k, v in sets.items()},
           "features_dtype_note": "features transferred as float16 (max abs error 0.004 in log10 power)",
           "torch": torch.__version__, "results": results}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1, default=float)
    print(json.dumps(split_info))


if __name__ == "__main__":
    main()
