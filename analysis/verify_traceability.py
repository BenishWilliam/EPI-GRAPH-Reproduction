"""Traceability check (packaging, 2026-12-17).

Recomputes the headline numbers of the Stage A and Stage B reports directly from the per-run JSON
records, independently of analysis/stage_b_aggregate.py, and compares them with the values printed in
the reports. It reads results only; it changes nothing.

Usage (from the repository root):  python analysis/verify_traceability.py [--runs runs/stage_b] [--out results/TRACEABILITY.json]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import statistics as st

GATE = 0.88


def load_runs(d):
    return [json.load(open(f)) for f in sorted(glob.glob(os.path.join(d, "fold*_seed*.json")))]


def gate_subjects(runs):
    """Subjects with inter-ictal test windows (3.2/R-3: recall-only subjects are not in the 0.88 average)."""
    out = {}
    for r in runs:
        out.setdefault(r["target"], r["zero_shot"]["test"]["n_interictal"] > 0)
    return sorted(s for s, ok in out.items() if ok), sorted(s for s, ok in out.items() if not ok)


def per_subject(runs, getter):
    """{subject: [f1 of each seed, or None if that seed halted]}"""
    d = {}
    for r in runs:
        d.setdefault(r["target"], []).append(getter(r))
    return d


def means(per, subjects):
    head_vals, sens_vals, table = [], [], {}
    for s in subjects:
        vals = per.get(s, [])
        done = [v for v in vals if v is not None]
        halted = len(vals) - len(done)
        table[s] = {"completed_seeds": len(done), "halted_seeds": halted,
                    "headline_value": st.mean(done) if done else None,
                    "sensitivity_value": st.mean([v if v is not None else 0.0 for v in vals]) if vals else None}
        if done:
            head_vals.append(st.mean(done))
        sens_vals.append(table[s]["sensitivity_value"])
    return {"headline_mean": st.mean(head_vals), "headline_n": len(head_vals),
            "sensitivity_mean": st.mean(sens_vals), "sensitivity_n": len(sens_vals),
            "n_at_or_above_0.88_headline": sum(v["headline_value"] is not None and v["headline_value"] >= GATE for v in table.values()),
            "subjects": table}


def acas_f1(r):
    t = r["acas"].get("test")
    return None if t is None else t["f1"]


def acas_bf1(r):
    t = r["acas"].get("test")
    return None if t is None else t["f1_balanced"]


def arm(name):
    def g(r):
        if name == "zero_shot":
            return r["zero_shot"]["test"]["f1"]
        s = r["strategies"].get(name)
        if s is None or s.get("status") == "halted" or s.get("test") is None:
            return None
        return s["test"]["f1"]
    return g


def summarise(runs, arms):
    gs, ro = gate_subjects(runs)
    out = {"n_runs": len(runs), "gate_subjects_n": len(gs), "recall_only": ro}
    if all("acas" in r for r in runs):
        out["acas_plain_f1"] = means(per_subject(runs, acas_f1), gs)
        out["acas_balanced_f1_headline"] = means(per_subject(runs, acas_bf1), gs)["headline_mean"]
        out["acas_runs_completed"] = sum(acas_f1(r) is not None for r in runs if r["target"] in gs)
        out["acas_runs_gate_total"] = sum(1 for r in runs if r["target"] in gs)
        out["halted_acas_runs"] = sorted(f'{r["target"]} seed {r["seed"]}' for r in runs if acas_f1(r) is None)
    for a in arms:
        m = means(per_subject(runs, arm(a)), gs)
        out[f"arm_{a}"] = {"mean": m["headline_mean"], "n": m["headline_n"]}
    out["median_mglobal_min"] = st.median(r["m_global"]["time_s"] for r in runs) / 60
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs/stage_b")
    ap.add_argument("--stage-a", default="results/preliminary/chb01_pilot_v4.json")
    ap.add_argument("--out", default="results/TRACEABILITY.json")
    a = ap.parse_args()

    res = {"label": "Traceability check: recomputed from run records (REPRODUCED / PRELIMINARY values, not published values)"}
    main_runs = load_runs(os.path.join(a.runs, "gat_threshold"))
    res["main_gat_threshold"] = summarise(main_runs, ["zero_shot", "S1", "S2", "S3", "S4"])
    res["ablation_gcn_threshold"] = summarise(load_runs(os.path.join(a.runs, "gcn_threshold")), ["zero_shot", "S1", "S2", "S4"])
    res["ablation_gat_full"] = summarise(load_runs(os.path.join(a.runs, "gat_full")), ["zero_shot", "S1", "S2", "S3", "S4"])

    times = {}
    for r in main_runs:
        for s, v in r["strategies"].items():
            if v.get("status") != "halted" and "time_s" in v:
                times.setdefault(s, []).append(v["time_s"])
    res["main_median_strategy_seconds"] = {s: st.median(v) for s, v in sorted(times.items())}

    pa = json.load(open(a.stage_a))["results"]
    res["stage_a_pilot_v4"] = {k: {"mean": st.mean(r["test"][k] for r in pa), "sd": st.stdev(r["test"][k] for r in pa)}
                               for k in ("f1", "f1_balanced", "sensitivity", "specificity", "auc")}

    # values printed in the frozen reports
    rep = {
        ("main_gat_threshold", "acas_plain_f1", "headline_mean"): 0.231,
        ("main_gat_threshold", "acas_plain_f1", "headline_n"): 17,
        ("main_gat_threshold", "acas_plain_f1", "sensitivity_mean"): 0.184,
        ("main_gat_threshold", "acas_plain_f1", "sensitivity_n"): 18,
        ("main_gat_threshold", "acas_plain_f1", "n_at_or_above_0.88_headline"): 0,
        ("main_gat_threshold", "acas_balanced_f1_headline"): 0.525,
        ("main_gat_threshold", "acas_runs_completed"): 47,
        ("main_gat_threshold", "acas_runs_gate_total"): 54,
        ("main_gat_threshold", "arm_zero_shot", "mean"): 0.180,
        ("main_gat_threshold", "arm_S1", "mean"): 0.226, ("main_gat_threshold", "arm_S1", "n"): 16,
        ("main_gat_threshold", "arm_S2", "mean"): 0.223, ("main_gat_threshold", "arm_S2", "n"): 18,
        ("main_gat_threshold", "arm_S3", "mean"): 0.195, ("main_gat_threshold", "arm_S3", "n"): 16,
        ("main_gat_threshold", "arm_S4", "mean"): 0.232, ("main_gat_threshold", "arm_S4", "n"): 17,
        ("ablation_gcn_threshold", "arm_zero_shot", "mean"): 0.186,
        ("ablation_gcn_threshold", "arm_S1", "mean"): 0.216, ("ablation_gcn_threshold", "arm_S1", "n"): 13,
        ("ablation_gcn_threshold", "arm_S2", "mean"): 0.194,
        ("ablation_gcn_threshold", "arm_S4", "mean"): 0.237, ("ablation_gcn_threshold", "arm_S4", "n"): 17,
        ("ablation_gat_full", "acas_plain_f1", "headline_mean"): 0.236,
        ("ablation_gat_full", "acas_plain_f1", "headline_n"): 17,
        ("ablation_gat_full", "acas_plain_f1", "sensitivity_mean"): 0.208,
        ("ablation_gat_full", "acas_balanced_f1_headline"): 0.549,
        ("ablation_gat_full", "median_mglobal_min"): 10.8,
        ("main_gat_threshold", "median_mglobal_min"): 1.65,
        ("stage_a_pilot_v4", "f1", "mean"): 0.196,
        ("stage_a_pilot_v4", "f1_balanced", "mean"): 0.781,
        ("stage_a_pilot_v4", "sensitivity", "mean"): 0.873,
        ("stage_a_pilot_v4", "auc", "mean"): 0.772,
    }
    checks, ok_all = [], True
    for path, reported in rep.items():
        v = res
        for k in path:
            v = v[k]
        dec = 0 if isinstance(reported, int) else len(str(reported).split(".")[1])
        ok = round(v, dec) == reported if dec else v == reported
        ok_all &= ok
        checks.append({"value": ".".join(path), "reported": reported, "recomputed": v, "match": ok})
    res["checks"] = checks
    res["all_match"] = ok_all
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    for c in checks:
        print(("OK  " if c["match"] else "DIFF"), c["value"], "reported", c["reported"], "recomputed", c["recomputed"])
    print("ALL MATCH" if ok_all else "SOME VALUES DIFFER")


if __name__ == "__main__":
    main()
