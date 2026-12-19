"""Stage B step 1: collect per-case counts from the build manifests (no training, no model).

Usage: python analysis/stage_b_counts.py data_processed/stage_b results/stage_b/step1_counts.json
Reads <case>_manifest.json and the label / seizure_id / part arrays of <case>_windows.npz.
"""
import json
import sys
from pathlib import Path

import numpy as np

PART = {0: "train", 1: "validation", 2: "test", -1: "guard"}


def case_row(d: Path, case: str) -> dict:
    m = json.load(open(d / f"{case}_manifest.json"))
    z = np.load(d / f"{case}_windows.npz")
    lab, sz, part = z["label"], z["seizure_id"], z["part"]
    files = m["files"]
    status = {}
    for f in files:
        s = f.get("status", "?")
        key = "ok" if s == "ok" else s.split(" [")[0] if s.startswith("skipped: missing") else s
        status[key] = status.get(key, 0) + 1
    skipped = [{"file": f["file"], "status": f.get("status"),
                "seizures_in_file": f.get("n_seizures_in_file", 0)} for f in files if f.get("status") != "ok"]
    sha = {"ok": sum(f.get("sha256_ok") is True for f in files),
           "mismatch": [f["file"] for f in files if f.get("sha256_ok") is False],
           "not_listed": sum("sha256_ok" not in f for f in files)}
    kept = m["preictal_kept"]
    kept_ids = [int(k[0]) for k in kept]
    pre_by_sz = {i: int(((lab == 1) & (sz == i)).sum()) for i in kept_ids}
    sop_windows = int(30 * 60 / 4)
    info = m["split_d3_option2"]["info"]; counts = m["split_d3_option2"]["counts"]
    excluded = sum(f.get("n_excluded", 0) for f in files)
    row = {
        "case": case,
        "files_total": len(files), "files_status": status, "files_skipped": skipped, "sha256": sha,
        "seizures_in_summary": len(m["seizures_abs_s"]),
        "leading_seizures": len(m["leading_seizure_indices"]),
        "usable_seizures": len(kept_ids),
        "dropped_low_coverage": len(m["preictal_dropped_low_coverage"]),
        "preictal_windows_per_usable_seizure": pre_by_sz,
        "usable_seizures_with_lt50pct_windows_saved": [i for i, n in pre_by_sz.items() if n < 0.5 * sop_windows],
        "usable_seizures_with_no_windows_saved": [i for i, n in pre_by_sz.items() if n == 0],
        "windows_total": sum(f.get("n_windows", 0) for f in files),
        "windows_saved": int(len(lab)), "preictal": int((lab == 1).sum()), "interictal": int((lab == 0).sum()),
        "excluded_by_labelling": excluded,
        "invalid_removed": m["totals"]["invalid_windows_removed"], "invalid_reasons": m["totals"]["invalid_reasons"],
        "edges_per_graph": m["totals"]["edges_per_graph"],
        "n_adapt_seizures": info.get("n_adapt_seizures"),
        "split": {k: {kk: v[kk] for kk in ("preictal", "interictal", "seizures")} for k, v in counts.items()},
        "split_limitation": info.get("limitation"),
        "test_seizures": len(counts["test"]["seizures"]),
        "cache_key": m.get("cache_key"),
    }
    # Consistency: part array matches the manifest counts
    for code, name in PART.items():
        key = "unused_guard" if name == "guard" else name
        if key in counts:
            assert int((part == code).sum()) == counts[key]["windows"], (case, name)
    flags = []
    if row["usable_seizures"] <= 2:
        flags.append("only 2 usable seizures (B-5: fallback, lower reliability)")
    if row["test_seizures"] == 1:
        flags.append("single test seizure (B-5 limitation)")
    if row["split_limitation"]:
        flags.append(f"validation: {row['split_limitation']}")
    if row["usable_seizures_with_no_windows_saved"]:
        flags.append(f"usable seizure(s) {row['usable_seizures_with_no_windows_saved']} have no saved pre-ictal windows")
    elif row["usable_seizures_with_lt50pct_windows_saved"]:
        flags.append(f"usable seizure(s) {row['usable_seizures_with_lt50pct_windows_saved']} have <50% of pre-ictal windows saved")
    if sha["mismatch"]:
        flags.append(f"checksum mismatch {sha['mismatch']}")
    if any(s["status"] != "ok" for s in skipped):
        flags.append(f"{len(skipped)} file(s) skipped")
    row["flags"] = flags
    return row


def main():
    d, out = Path(sys.argv[1]), Path(sys.argv[2])
    cases = sorted(p.name.split("_")[0] for p in d.glob("chb*_manifest.json"))
    rows = [case_row(d, c) for c in cases]
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(rows, open(out, "w"), indent=1, default=int)
    for r in rows:
        print(r["case"], r["usable_seizures"], r["preictal"], r["interictal"], r["invalid_removed"],
              r["split"]["validation"]["preictal"], r["split"]["validation"]["interictal"], r["test_seizures"],
              "|", "; ".join(r["flags"]))


if __name__ == "__main__":
    main()
