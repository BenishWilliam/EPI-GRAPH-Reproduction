"""D-2 evidence: describe windows whose log10 band power is extremely low (read-only).

Usage: python analysis/inspect_low_power.py --raw <data/raw> --case chb01 --windows <npz> --manifest <json>
       [--log10-below -3] --out <json>
Reads the raw EDF samples of each flagged window (unfiltered and filtered) and reports amplitude
statistics per channel. Nothing is removed or changed.
"""
from __future__ import annotations

import argparse, json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from epigraph.data.edf import read_edf
from epigraph.data.channels import select_channels, CANONICAL_23
from epigraph.data.filtering import design_bandpass, apply_zero_phase


def stats(seg):
    sd = seg.std(axis=1); ptp = seg.max(axis=1) - seg.min(axis=1)
    return {"std_uv_min": float(sd.min()), "std_uv_median": float(np.median(sd)), "std_uv_max": float(sd.max()),
            "ptp_uv_min": float(ptp.min()), "ptp_uv_median": float(np.median(ptp)), "ptp_uv_max": float(ptp.max()),
            "abs_mean_uv_median": float(np.median(np.abs(seg.mean(axis=1))))}


def main():
    ap = argparse.ArgumentParser()
    for k in ("--raw", "--case", "--windows", "--manifest", "--out"):
        ap.add_argument(k, required=True)
    ap.add_argument("--log10-below", type=float, default=-3.0)
    a = ap.parse_args()
    d = np.load(a.windows); m = json.load(open(a.manifest))
    X = d["X"]; thr = a.log10_below
    flagged = np.unique(np.argwhere(X < thr)[:, 0])
    fs = 256.0; h = design_bandpass(fs, 0.5, 40.0)
    # reference: the same statistics for all windows of the same files (typical EEG in that recording)
    out = {"criterion": f"any feature log10 band power < {thr}", "n_windows": int(len(flagged)),
           "feature_percentiles_all_windows": {str(p): float(np.percentile(X, p)) for p in (0.01, 1, 50, 99)},
           "windows": [], "file_reference": {}}
    by_file = {}
    for w in flagged:
        by_file.setdefault(int(d["file_idx"][w]), []).append(int(w))
    for fi, ws in by_file.items():
        info = m["files"][fi]; f0 = info["summary_start_s"]
        edf = read_edf(Path(a.raw) / a.case / info["file"])
        idx, _ = select_channels(edf.labels)
        raw = edf.data[idx]; filt = apply_zero_phase(raw, h)
        nwin = raw.shape[1] // 1024
        all_sd = np.array([filt[:, k * 1024:(k + 1) * 1024].std(axis=1) for k in range(nwin)])
        out["file_reference"][info["file"]] = {"filtered_std_uv_median_all_windows": float(np.median(all_sd)),
                                               "filtered_std_uv_p1_all_windows": float(np.percentile(all_sd, 1))}
        for w in ws:
            t_rel = float(d["start_s"][w] - f0); s0 = int(round(t_rel * fs))
            r = raw[:, s0:s0 + 1024]; fl = filt[:, s0:s0 + 1024]
            n_low = int((X[w] < thr).any(axis=1).sum())
            uniq = [int(len(np.unique(r[c]))) for c in range(r.shape[0])]
            out["windows"].append({
                "file": info["file"], "start_in_file_s": t_rel, "label": int(d["label"][w]),
                "n_channels_with_low_feature": n_low,
                "min_feature_log10": float(X[w].min()), "median_feature_log10": float(np.median(X[w])),
                "raw": stats(r), "filtered": stats(fl),
                "raw_distinct_values_per_channel_min_max": [min(uniq), max(uniq)],
                "raw_exact_zero_fraction": float((r == 0).mean()),
                "neighbours_filtered_std_uv_median": [float(np.median(filt[:, max(0, s0 + k * 1024):s0 + (k + 1) * 1024].std(axis=1)))
                                                      for k in (-2, -1, 1, 2) if 0 <= s0 + k * 1024 and s0 + (k + 1) * 1024 <= filt.shape[1]],
            })
    json.dump(out, open(a.out, "w"), indent=1)
    for w in out["windows"]:
        print(w["file"], w["start_in_file_s"], w["label"], w["n_channels_with_low_feature"],
              round(w["raw"]["std_uv_median"], 4), round(w["raw"]["ptp_uv_max"], 3), round(w["filtered"]["std_uv_median"], 5),
              w["raw_distinct_values_per_channel_min_max"], round(w["raw_exact_zero_fraction"], 3),
              [round(v, 2) for v in w["neighbours_filtered_std_uv_median"]])
    print(json.dumps(out["file_reference"]))


if __name__ == "__main__":
    main()
