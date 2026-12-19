"""Stage B: one LOPO fold x one run seed (spec v0.5, owner decisions to E-4, 2026-12-15).

For fold f (target = subject f) and seed s:
  1. M_Global (arch gat | gcn) on 18 subjects; 3 whole validation subjects (rng(fold)); standardisation from the 18.
  2. Target zero-shot: validation (P_initial) and test metrics.
  3. Strategies (gat: S1-S4; gcn: S1, S2, S4 per E-2) on the target's adaptation-train part, selected on its
     validation part if usable (R-1: >= 123 inter-ictal windows); otherwise, or if no epoch is eligible, the
     fixed-epoch fallback calibrated on the fold's validation subjects as pseudo-targets (F-1, E-4).
  4. ACAS on validation (O-8 option A, O-8b plain F1, gate 0.88; R-2: not evaluable -> S4, flagged).
  5. Test metrics of zero-shot, every strategy and the ACAS choice (test never used for any decision).
Writes <out>/<arch>_<graph>/fold<f>_seed<s>.json and the M_Global / selected strategy states.
Results are REPRODUCED (not published) values; nothing here inserts paper numbers.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from epigraph.stage_b import pipeline as P  # noqa: E402


def env_record():
    rec = {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
           "platform": platform.platform(), "machine": platform.machine(), "cpu_count": os.cpu_count(),
           "torch_threads": torch.get_num_threads(), "deterministic": torch.are_deterministic_algorithms_enabled(),
           "gpu": None, "loadavg_start": os.getloadavg()}
    try:
        import torch_geometric, sklearn, scipy
        rec.update({"torch_geometric": torch_geometric.__version__, "sklearn": sklearn.__version__, "scipy": scipy.__version__})
    except Exception:
        pass
    try:
        rec["cpu_model"] = next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
        rec["mem_total_kb"] = int(next(l.split()[1] for l in open("/proc/meminfo") if l.startswith("MemTotal")))
    except Exception:
        pass
    return rec


def full_graph(gs):
    """Fully connected graph ablation (§13): all 253 pairs in both directions, no self loops."""
    adj = torch.ones_like(gs.adj); idx = torch.arange(adj.shape[1]); adj[:, idx, idx] = False
    return P.GraphSet(gs.X, adj, gs.y, gs.meta)


def subject_sets(subj, std, codes, graph):
    out = {}
    for name, code in codes.items():
        i = subj.idx(code) if code is not None else np.nonzero(subj.y >= 0)[0]
        gs = P.make_set(subj.X[i], subj.A[i], subj.y[i], std, {"subject": subj.name})
        out[name] = full_graph(gs) if graph == "full" else gs
    return out


def concat_sets(sets):
    return P.GraphSet(torch.cat([s.X for s in sets]), torch.cat([s.adj for s in sets]), torch.cat([s.y for s in sets]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--fold", type=int, required=True); ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--arch", default="gat", choices=["gat", "gcn"]); ap.add_argument("--graph", default="threshold", choices=["threshold", "full"])
    ap.add_argument("--smoke", action="store_true", help="development only: tiny cap, results marked SMOKE TEST")
    ap.add_argument("--smoke-cases", nargs="+", default=None, help="development only: subset of cases")
    a = ap.parse_args()
    torch.set_num_threads(4); torch.use_deterministic_algorithms(True)
    if a.smoke:
        P.CAP = 3; P.PATIENCE = 2
        if a.smoke_cases:
            P.CASES[:] = a.smoke_cases
    out_dir = Path(a.out) / f"{a.arch}_{a.graph}"; out_dir.mkdir(parents=True, exist_ok=True)
    res_path = out_dir / f"fold{a.fold:02d}_seed{a.seed}.json"
    if res_path.exists() and not a.smoke:
        print("exists", res_path); return
    names = [P.SUBJECT_NAME[c] for c in P.CASES]
    subjects = P.load_subjects(Path(a.data))
    target = names[a.fold]
    vsubj = P.fold_validation_subjects(a.fold, names)
    tsubj = [n for n in names if n not in vsubj and n != target]
    assert (a.smoke or len(tsubj) == 18) and target not in vsubj and target not in tsubj
    rec = {"label": "SMOKE TEST (not a result)" if a.smoke else "REPRODUCED (Stage B run)",
           "fold": a.fold, "seed": a.seed, "arch": a.arch, "graph": a.graph, "target": target,
           "validation_subjects": vsubj, "training_subjects": tsubj, "env": env_record(),
           "rules": {"cap": P.CAP, "patience": P.PATIENCE, "min_delta": P.MIN_DELTA, "lr": P.LR, "batch": P.BATCH,
                     "n_min_val_inter": P.N_MIN_VAL_INTER, "gate": P.GATE}}
    std = P.Standardiser([subjects[n].X[subjects[n].y >= 0] for n in tsubj])
    rec["standardiser"] = {"mu": std.mu.tolist(), "sd": std.sd.tolist()}

    # 1. M_Global
    g_train = concat_sets([subject_sets(subjects[n], std, {"all": None}, a.graph)["all"] for n in tsubj])
    g_val = concat_sets([subject_sets(subjects[n], std, {"all": None}, a.graph)["all"] for n in vsubj])
    torch.manual_seed(a.seed)
    m_global = P.new_global(a.arch)
    m_global, grec = P.train_run(m_global, g_train, g_val, a.seed, m1_best_loss_fallback=True)
    if grec["selected_epoch"] is None:
        grec["flag"] = "M_Global: no checkpoint selectable, REVIEW"
    grec["n_train"] = len(g_train); grec["n_val"] = len(g_val)
    rec["m_global"] = grec
    del g_train, g_val
    torch.save(m_global.state_dict(), out_dir / f"fold{a.fold:02d}_seed{a.seed}_mglobal.pt")
    print(f"M_Global: epochs {grec['epochs_run']} selected {grec['selected_epoch']} time {grec['time_s']:.0f}s", flush=True)

    # 2. target sets
    tgt = subjects[target]
    sets = subject_sets(tgt, std, {"train": 0, "val": 1, "test": 2}, a.graph)
    inter_hours = float((sets["test"].y == 0).sum()) * P.WIN_S / 3600
    usable = tgt.validation_usable
    rec["target_counts"] = {k: {"preictal": int((v.y == 1).sum()), "interictal": int((v.y == 0).sum())} for k, v in sets.items()}
    rec["validation_usable"] = usable
    rec["validation_flag"] = (None if usable and tgt.n_val_inter >= 385 else
                              "validation below recommended size (123-384): lower reliability" if usable else
                              f"validation insufficient: {tgt.n_val_inter} inter-ictal windows (minimum {P.N_MIN_VAL_INTER})")
    zs_val = P.val_eval(P.predict(m_global, sets["val"]), sets["val"].y) if len(sets["val"]) and usable else None
    rec["zero_shot"] = {"val": zs_val, "test": P.test_metrics(P.predict(m_global, sets["test"]), sets["test"].y, inter_hours)}

    # 3. strategies
    strategies = ["S1", "S2", "S3", "S4"] if a.arch == "gat" else ["S1", "S2", "S4"]
    calib_cache = {}

    def calibrate(s):
        if s in calib_cache:
            return calib_cache[s]
        sel, used = [], []
        for n in vsubj:
            ps = subjects[n]
            if not ps.validation_usable:
                continue
            pset = subject_sets(ps, std, {"train": 0, "val": 1}, a.graph)
            _, r = P.run_strategy(s, m_global, pset["train"], pset["val"], a.seed)
            if r["selected_epoch"] is not None:
                sel.append(r["selected_epoch"]); used.append(n)
        c = {"pseudo_targets_used": used, "selected_epochs": sel,
             "fixed_epochs": P.median_round_half_up(sel) if sel else None,
             "flag": None if len(sel) > 1 else ("calibrated on 1 subject" if sel else "NOT CALIBRATABLE: halted for owner decision (E-4)")}
        calib_cache[s] = c
        return c

    rec["strategies"] = {}
    finals = {}
    for s in strategies:
        model, r = (P.run_strategy(s, m_global, sets["train"], sets["val"], a.seed) if usable else (None, None))
        if r is None or r["selected_epoch"] is None:
            c = calibrate(s)
            reason = "validation insufficient (R-1)" if r is None else "validation uninformative: no eligible epoch"
            if c["fixed_epochs"] is None:
                rec["strategies"][s] = {"status": "halted", "reason": reason, "calibration": c, "first_attempt": r}
                continue
            model, r2 = P.run_strategy(s, m_global, sets["train"], None, a.seed, fixed_epochs=c["fixed_epochs"])
            r2.update({"fallback": True, "fallback_reason": reason, "calibration": c, "first_attempt": r})
            r = r2
        else:
            r["fallback"] = False
        test = sets["test"].subgraph(r["nodes"]) if r.get("nodes") else sets["test"]
        r["test"] = P.test_metrics(P.predict(model, test), test.y, inter_hours)
        if usable:   # ACAS P_final on validation (validation usable); for a fallback model it is measured, not used to train/select
            v = sets["val"].subgraph(r["nodes"]) if r.get("nodes") else sets["val"]
            r["val_final"] = P.val_eval(P.predict(model, v), v.y)
        r["cost_min"] = r["time_s"] / 60
        rec["strategies"][s] = r; finals[s] = model
        torch.save(model.state_dict(), out_dir / f"fold{a.fold:02d}_seed{a.seed}_{s}.pt")
        print(f"{s}: epochs {r['epochs_run']} sel {r['selected_epoch']} fallback {r['fallback']} "
              f"time {r['time_s']:.0f}s test f1 {r['test']['f1']}", flush=True)

    # 4. ACAS (gat only; E-2: no ACAS for the GCN ablation)
    if a.arch == "gat":
        acas = {"rule": "O-8 option A on validation; plain F1; gate 0.88; R-2 default S4 if not evaluable"}
        if not usable:
            acas.update({"evaluable": False, "choice": "S4", "flag": "ACAS not evaluable; S4 by Algorithm 1 default (R-2)"})
        else:
            p0 = zs_val["f1"]; acas.update({"evaluable": True, "P_initial": p0})
            if p0 >= P.GATE:
                acas.update({"choice": "M_Global", "note": "P_initial >= 0.88: no adaptation"})
            else:
                caps = {}
                for s in strategies:
                    r = rec["strategies"].get(s, {})
                    if "val_final" not in r:
                        caps[s] = {"P_final": None, "caps": 0.0, "note": "no validation-selected model (fallback/halted)"}
                        continue
                    pf = r["val_final"]["f1"]
                    raw = (pf - p0) / r["cost_min"] if r["cost_min"] > 0 else None
                    # Algorithm 1: only strategies reaching the gate are candidates; raw CAPS kept for reporting
                    caps[s] = {"P_final": pf, "cost_min": r["cost_min"], "meets_gate": pf >= P.GATE,
                               "caps_raw": raw, "caps": raw if (pf >= P.GATE and raw is not None) else 0.0}
                best = max(caps, key=lambda s: caps[s]["caps"])
                if caps[best]["caps"] <= 0:
                    acas.update({"choice": "S4", "flag": "below threshold: no strategy reached 0.88 on validation"})
                else:
                    acas["choice"] = best
                acas["caps"] = caps
        ch = acas["choice"]
        acas["test"] = rec["zero_shot"]["test"] if ch == "M_Global" else rec["strategies"].get(ch, {}).get("test")
        acas["cost_min"] = 0.0 if ch == "M_Global" else rec["strategies"].get(ch, {}).get("cost_min")
        rec["acas"] = acas
        print("ACAS:", ch, acas.get("flag", ""), flush=True)
    rec["env"]["loadavg_end"] = os.getloadavg()
    final_path = res_path if not a.smoke else out_dir / f"SMOKE_fold{a.fold:02d}_seed{a.seed}.json"
    tmp = final_path.with_suffix(".json.tmp")
    json.dump(rec, open(tmp, "w"), indent=1, default=float); os.replace(tmp, final_path)
    print("wrote", final_path)


if __name__ == "__main__":
    main()
