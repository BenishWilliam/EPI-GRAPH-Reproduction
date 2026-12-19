"""Apply owner decisions 3.1 and 3.4 (2026-12-15) to the Stage B step 1 builds. No training.

3.1: a seizure is usable only if at least 50 % of its 30 min pre-ictal windows (225 of 450) were saved
     after montage skips and validity checks. Excluded seizures are listed with file and reason.
3.4: chb01 + chb21 are one patient. chb01 = adaptation recording (all_adaptation split), chb21 = test
     recording (all its windows are test; none used for selection).
Build outputs are not modified: revised part arrays go to data_processed/stage_b/revised_3x/.

Usage: python analysis/stage_b_revised_split.py data_processed/stage_b results/stage_b/step1_revised_counts.json
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from epigraph.data.split import assign_parts_v3  # noqa: E402

PART = {0: "train", 1: "validation", 2: "test", -1: "unused"}


def counts(part, lab, sz, starts):
    out = {}
    for code, name in PART.items():
        m = part == code
        out[name] = {"windows": int(m.sum()), "preictal": int(((lab == 1) & m).sum()),
                     "interictal": int(((lab == 0) & m).sum()),
                     "seizures": sorted({int(s) for s in sz[m & (lab == 1)]}),
                     "interictal_hours": round(float(((lab == 0) & m).sum()) * 4 / 3600, 2)}
    return out


def seizure_file(m, idx):
    on = m["seizures_abs_s"][idx][0]
    for f in m["files"]:
        if f["summary_start_s"] <= on < f["summary_end_s"]:
            return f["file"], f.get("status")
    return None, "onset not inside any listed file"


def revise(d, case, all_adaptation=False, all_test=False):
    m = json.load(open(d / f"{case}_manifest.json"))
    z = np.load(d / f"{case}_windows.npz")
    lab, sz, st = z["label"], z["seizure_id"], z["start_s"]
    win = m["config"]["window_s"]; need = 0.5 * m["config"]["sop_min"] * 60 / win
    kept_initial = [tuple(k) for k in m["preictal_kept"]]
    kept, excluded = [], []
    for k in kept_initial:
        n = int(((lab == 1) & (sz == k[0])).sum())
        if n >= need:
            kept.append(k)
        else:
            fn, status = seizure_file(m, int(k[0]))
            excluded.append({"seizure_index": int(k[0]), "onset_abs_s": m["seizures_abs_s"][int(k[0])][0],
                             "file": fn, "file_status": status, "preictal_windows_saved": n,
                             "required": int(need)})
    # pre-ictal windows of an excluded seizure would be unused (none exist in this data)
    if all_test:
        part = np.where(lab >= 0, 2, -1).astype(np.int8)
        info = {"rule": "decision 3.4: whole recording is test (chb21)", "limitation": None}
    else:
        part, info = assign_parts_v3(st, lab, sz, win, m["seizures_abs_s"], kept,
                                     m["filter"]["half_length_s"], all_adaptation=all_adaptation)
        info["rule"] = "option 2" + (" (decision 3.4: whole recording is adaptation, chb01)" if all_adaptation else "")
    dropped_pre = int(((lab == 1) & ~np.isin(sz, [k[0] for k in kept])).sum())
    part[(lab == 1) & ~np.isin(sz, [k[0] for k in kept])] = -1
    return m, part, info, {"usable_initial": len(kept_initial), "usable_final": len(kept),
                           "excluded": excluded, "preictal_windows_of_excluded": dropped_pre,
                           "n_adapt": 0 if all_test else info.get("n_adapt_seizures"),
                           "counts": counts(part, lab, sz, st), "limitation": info.get("limitation")}


def main():
    d, out = Path(sys.argv[1]), Path(sys.argv[2])
    rd = d / "revised_3x"; rd.mkdir(exist_ok=True)
    cases = sorted(p.name.split("_")[0] for p in d.glob("chb*_manifest.json"))
    rows = {}
    for c in cases:
        kw = {"all_adaptation": c == "chb01", "all_test": c == "chb21"}
        m, part, info, r = revise(d, c, **kw)
        np.savez(rd / f"{c}_parts.npz", part=part)
        r["split_info"] = {k: v for k, v in info.items() if k != "t_split"}
        rows[c] = r
    # subject-level view (22 subjects; chb01 + chb21 = one patient)
    subjects = {}
    for c, r in rows.items():
        if c == "chb21":
            continue
        s = dict(r)
        if c == "chb01":
            t = rows["chb21"]["counts"]["test"]
            s = {"cases": ["chb01 (adaptation)", "chb21 (test)"],
                 "usable_initial": r["usable_initial"] + rows["chb21"]["usable_initial"],
                 "usable_final": r["usable_final"] + rows["chb21"]["usable_final"],
                 "excluded": r["excluded"] + rows["chb21"]["excluded"],
                 "n_adapt": r["n_adapt"], "n_test": len(t["seizures"]),
                 "counts": {"train": r["counts"]["train"], "validation": r["counts"]["validation"], "test": t},
                 "limitation": "cross-session test: chb21 recorded about 1.5 years after chb01 (same patient)"}
        else:
            s["cases"] = [c]; s["n_test"] = len(r["counts"]["test"]["seizures"])
        t = s["counts"]["test"]; v = s["counts"]["validation"]
        s["test_has_both_classes"] = t["preictal"] > 0 and t["interictal"] > 0
        s["gate_average"] = s["test_has_both_classes"]
        s["validation_both_classes"] = v["preictal"] > 0 and v["interictal"] > 0
        subjects["chb01+chb21" if c == "chb01" else c] = s
    res = {"cases": rows, "subjects": subjects,
           "totals": {"usable_initial": sum(r["usable_initial"] for r in rows.values()),
                      "usable_final": sum(r["usable_final"] for r in rows.values()),
                      "subjects": len(subjects),
                      "subjects_in_gate_average": sum(s["gate_average"] for s in subjects.values())}}
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out, "w"), indent=1, default=float)
    print(json.dumps(res["totals"]))
    for k, s in subjects.items():
        c = s["counts"]
        print(k, s["usable_initial"], s["usable_final"], s["n_adapt"], s["n_test"],
              "tr", c["train"]["preictal"], c["train"]["interictal"], "val", c["validation"]["preictal"],
              c["validation"]["interictal"], "test", c["test"]["preictal"], c["test"]["interictal"],
              c["test"]["interictal_hours"], "gate" if s["gate_average"] else "NO-GATE", s.get("limitation"))
    for c, r in rows.items():
        for e in r["excluded"]:
            print("EXCLUDED", c, e)


if __name__ == "__main__":
    main()
