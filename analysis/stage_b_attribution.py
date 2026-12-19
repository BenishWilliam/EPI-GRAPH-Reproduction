"""E-1 attribution maps (approved 2026-12-15). REPRODUCED values of this reconstruction.
I_i = |dS/dX_i| with S = pre-ictal logit, L2 over node i's 12 features, normalised to sum 1 per window.
Windows: all TEST pre-ictal windows of the target (read only after all selection; nothing is selected from them).
Models: (a) deployed = ACAS choice (S3 scored on its 5 nodes, others 0; S2 = student), (b) zero-shot M_Global.
Order: windows -> seizure, seizures -> subject-seed, seeds -> subject, subjects -> group. Duplicate T8-P8 averaged.
usage: python stage_b_attribution.py <data_dir> <runs_dir/gat_threshold> <out.json>"""
import json, glob, os, sys, itertools
from pathlib import Path
import numpy as np, torch
from scipy.stats import spearmanr
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from epigraph.stage_b import pipeline as P
from epigraph.models.gnn import GlobalGAT, StudentGCN
from epigraph.data.channels import CANONICAL_23

torch.set_num_threads(4)
data, rdir, out = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
subjects = P.load_subjects(data)
DUP = (14, 22)
DERIV = [c for i, c in enumerate(CANONICAL_23) if i != 22]          # 22 unique derivations
ELEC = sorted({e for d in DERIV for e in d.split("-")})

class Std:
    def __init__(self, mu, sd): self.mu, self.sd = np.asarray(mu, np.float32), np.asarray(sd, np.float32)
    def __call__(self, X): return (X - self.mu) / self.sd

def to22(v):
    v = v.copy(); v[DUP[0]] = (v[DUP[0]] + v[DUP[1]]) / 2; return np.delete(v, DUP[1])

def electrode(v22):
    return np.array([np.mean([v22[j] for j, d in enumerate(DERIV) if e in d.split("-")]) for e in ELEC])

def window_maps(model, gs, nodes=None, bs=512):
    model.eval(); maps = []
    for i in range(0, len(gs), bs):
        x, ei, b, _ = P.batch(gs, torch.arange(i, min(i + bs, len(gs))))
        x = x.clone().requires_grad_(True)
        out = model(x, ei, b); out[:, 1].sum().backward()
        g = x.grad.view(-1, gs.X.shape[1], gs.X.shape[2]).norm(dim=-1).numpy()
        full = np.zeros((g.shape[0], P.N_NODES), np.float64)
        full[:, nodes if nodes is not None else slice(None)] = g
        full /= np.maximum(full.sum(1, keepdims=True), 1e-12)
        maps.append(full)
    return np.concatenate(maps)

def subject_seed_map(model, subj, std, nodes):
    i = subj.idx(2); i = i[subj.y[i] == 1]
    if len(i) == 0: return None, 0
    gs = P.make_set(subj.X[i], subj.A[i], subj.y[i], std)
    if nodes is not None: gs = gs.subgraph(nodes)
    w = window_maps(model, gs, nodes)
    sz = subj.case[i].astype(np.int64) * 1000 + subj.seizure[i]   # chb01+chb21: seizure ids per case
    per_seizure = [w[sz == s].mean(0) for s in np.unique(sz)]
    return np.mean(per_seizure, 0), len(per_seizure)

res = {"deployed": {}, "zero_shot": {}, "skipped": []}
for f in sorted(glob.glob(str(rdir / "fold*_seed*.json"))):
    r = json.load(open(f)); tgt = r["target"]; seed = r["seed"]; std = Std(r["standardiser"]["mu"], r["standardiser"]["sd"])
    stem = Path(f).stem; subj = subjects[tgt]
    mg = GlobalGAT(); mg.load_state_dict(torch.load(rdir / f"{stem}_mglobal.pt")); v, ns = subject_seed_map(mg, subj, std, None)
    if v is not None: res["zero_shot"].setdefault(tgt, {})[seed] = {"map": v.tolist(), "n_seizures": ns}
    ch = (r.get("acas") or {}).get("choice")
    if ch == "M_Global": model, nodes = mg, None
    elif ch in r["strategies"] and r["strategies"][ch].get("status") != "halted":
        model = StudentGCN() if ch == "S2" else GlobalGAT()
        model.load_state_dict(torch.load(rdir / f"{stem}_{ch}.pt")); nodes = r["strategies"][ch].get("nodes")
    else:
        res["skipped"].append({"run": stem, "target": tgt, "reason": f"ACAS choice {ch} has no model (halted)"}); continue
    v, ns = subject_seed_map(model, subj, std, nodes)
    if v is not None: res["deployed"].setdefault(tgt, {})[seed] = {"map": v.tolist(), "n_seizures": ns, "model": ch}
    print(stem, tgt, ch, ns, flush=True)

summary = {}
for kind in ("deployed", "zero_shot"):
    subj_maps, seed_rho = {}, {}
    for tgt, seeds in res[kind].items():
        ms = [to22(np.array(s["map"])) for s in seeds.values()]
        subj_maps[tgt] = np.mean(ms, 0)
        if len(ms) > 1: seed_rho[tgt] = float(np.mean([spearmanr(a, b).statistic for a, b in itertools.combinations(ms, 2)]))
    group = np.mean(list(subj_maps.values()), 0)
    top3 = {t: [ELEC[j] for j in np.argsort(-electrode(m))[:3]] for t, m in subj_maps.items()}
    claim = {e: sum(e in v for v in top3.values()) for e in ("FP1", "FP2", "F7")}
    between = [spearmanr(a, b).statistic for a, b in itertools.combinations(subj_maps.values(), 2)]
    summary[kind] = {"n_subjects": len(subj_maps), "group_derivation": dict(zip(DERIV, group.tolist())),
                     "group_electrode": dict(zip(ELEC, electrode(group).tolist())),
                     "per_subject_top3_electrodes": top3,
                     "paper_claim_check": {"claim (Published)": "Fp1, Fp2 and F7 had the highest scores in most patients",
                                           "subjects_with_electrode_in_top3 (Reproduced)": claim,
                                           "subjects_with_all_three_in_top3": sum(all(e in v for e in ("FP1", "FP2", "F7")) for v in top3.values())},
                     "stability_spearman_across_seeds_mean": float(np.mean(list(seed_rho.values()))) if seed_rho else None,
                     "stability_spearman_between_subjects_mean": float(np.mean(between)) if between else None,
                     "per_subject_derivation": {t: dict(zip(DERIV, m.tolist())) for t, m in subj_maps.items()}}
summary["foci_alignment"] = "not testable: CHB-MIT provides no per-patient seizure foci (E-1)"
summary["electrode_level_note"] = "electrode score = mean of the bipolar derivations containing it; not uniquely attributable"
summary["skipped"] = res["skipped"]; summary["label"] = "REPRODUCED (this reconstruction)"
json.dump(summary, open(out, "w"), indent=1, default=float)
print(json.dumps({k: summary[k]["paper_claim_check"] for k in ("deployed", "zero_shot")}, indent=1))
