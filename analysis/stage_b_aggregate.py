"""Aggregate Stage B runs (REPRODUCED, this reconstruction). Usage: python stage_b_aggregate.py <runs_dir>/<arch>_<graph> <out.json>
Rules: 3.2 recall-only subjects excluded from the 0.88 average; per-subject value = mean over available seeds (count stated);
B-6 tests: Shapiro-Wilk + paired t (paper) and Wilcoxon, Holm, 95% CI (additions). Missing (halted / not computable) values are
dropped pairwise and the n is reported. Nothing is substituted."""
import json, glob, sys, os, math
import numpy as np
from scipy import stats

RECALL_ONLY = {"chb11", "chb13", "chb16", "chb19"}
d, out = sys.argv[1], sys.argv[2]
runs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(d, "fold*_seed*.json")))]
num = lambda v: v if isinstance(v, (int, float)) and not (isinstance(v, float) and math.isnan(v)) else None
arms = ["zero_shot", "S1", "S2", "S3", "S4", "ACAS"]
metrics = ["f1", "f1_balanced", "recall", "precision", "specificity", "auc", "false_positive_windows_per_hour"]

def test_of(r, arm):
    if arm == "zero_shot": return r["zero_shot"].get("test") or {}
    if arm == "ACAS": return (r.get("acas") or {}).get("test") or {}
    return (r["strategies"].get(arm) or {}).get("test") or {}

subj = {}
for r in runs:
    s = subj.setdefault(r["target"], {"seeds": [], "arms": {a: {m: [] for m in metrics} for a in arms}, "acas_choice": [],
                                       "halted": [], "mglobal_rule": [], "flags": set()})
    s["seeds"].append(r["seed"]); s["acas_choice"].append((r.get("acas") or {}).get("choice"))
    s["mglobal_rule"].append(r["m_global"].get("selection_rule"))
    for a in arms:
        t = test_of(r, a)
        for m in metrics: s["arms"][a][m].append(num(t.get(m)))
    for k, v in r["strategies"].items():
        if v.get("status") == "halted": s["halted"].append(f"seed{r['seed']}:{k}")
    if r.get("validation_flag"): s["flags"].add(str(r["validation_flag"]))
    if (r.get("acas") or {}).get("flag"): s["flags"].add(r["acas"]["flag"])

table = {}
for name, s in sorted(subj.items()):
    row = {"seeds": sorted(s["seeds"]), "acas_choices": s["acas_choice"], "halted": s["halted"], "flags": sorted(s["flags"]),
           "recall_only": name.split("+")[0] in RECALL_ONLY, "mglobal_rule": s["mglobal_rule"]}
    for a in arms:
        for m in metrics:
            vals = [v for v in s["arms"][a][m] if v is not None]
            row[f"{a}.{m}"] = float(np.mean(vals)) if vals else None
            row[f"{a}.{m}.n_seeds"] = len(vals)
    table[name] = row

gate_subjects = [n for n, r in table.items() if not r["recall_only"]]
gate_vals = {n: table[n]["ACAS.f1"] for n in gate_subjects}
present = {n: v for n, v in gate_vals.items() if v is not None}
gate = {"definition": "unweighted mean over gate subjects of per-subject ACAS test plain F1 (mean of available seeds)",
        "n_gate_subjects": len(gate_subjects), "n_with_value": len(present),
        "missing": sorted(set(gate_subjects) - set(present)),
        "mean_plain_f1": float(np.mean(list(present.values()))) if present else None,
        "n_at_or_above_0.88": int(sum(v >= 0.88 for v in present.values())),
        "mean_balanced_f1 (reported separately)": float(np.mean([table[n]["ACAS.f1_balanced"] for n in present
                                                                if table[n]["ACAS.f1_balanced"] is not None]))
        if present else None}

def compare(a, b, metric="f1"):
    pairs = [(table[n][f"{a}.{metric}"], table[n][f"{b}.{metric}"]) for n in gate_subjects]
    pairs = [(x, y) for x, y in pairs if x is not None and y is not None]
    n = len(pairs)
    if n < 3: return {"n": n, "note": "too few pairs"}
    diff = np.array([x - y for x, y in pairs])
    sw = stats.shapiro(diff) if n >= 3 else None
    tt = stats.ttest_rel([x for x, _ in pairs], [y for _, y in pairs])
    try: wx = stats.wilcoxon(diff)
    except ValueError: wx = None
    se = diff.std(ddof=1) / math.sqrt(n); tc = stats.t.ppf(0.975, n - 1)
    return {"n": n, "mean_diff": float(diff.mean()), "ci95": [float(diff.mean() - tc * se), float(diff.mean() + tc * se)],
            "shapiro_p": float(sw.pvalue), "ttest_p": float(tt.pvalue), "wilcoxon_p": float(wx.pvalue) if wx else None}

uniform = {}   # CAPS ablation (U1-U4 = one strategy applied to every subject), same gate subjects and rule as ACAS
for arm in arms:
    if arm not in table[gate_subjects[0]] and f"{arm}.f1" not in table[gate_subjects[0]]: continue
    v = {n: table[n][f"{arm}.f1"] for n in gate_subjects if table[n][f"{arm}.f1"] is not None}
    uniform[arm] = {"n_with_value": len(v), "missing": sorted(set(gate_subjects) - set(v)),
                    "mean_plain_f1": float(np.mean(list(v.values()))) if v else None,
                    "n_at_or_above_0.88": int(sum(x >= 0.88 for x in v.values()))}

comps = {f"ACAS_vs_{b}": compare("ACAS", b) for b in ["zero_shot", "S1", "S2", "S3", "S4"]}
for fam in ("ttest_p", "wilcoxon_p"):      # Holm within the family of 5 comparisons
    ks = [k for k in comps if comps[k].get(fam) is not None]
    order = sorted(ks, key=lambda k: comps[k][fam]); m = len(order); running = 0.0
    for i, k in enumerate(order):
        running = max(running, min(1.0, (m - i) * comps[k][fam])); comps[k][fam + "_holm"] = running

res = {"label": "REPRODUCED (this reconstruction; not the published values)", "source_dir": d, "n_runs": len(runs),
       "subjects": table, "gate_0.88": gate, "per_arm_gate_means (U1-U4 = S1-S4 uniform)": uniform, "comparisons_plain_f1": comps}
json.dump(res, open(out, "w"), indent=1, default=float)
print(json.dumps({"n_runs": len(runs), "gate": gate}, indent=1, default=float))
