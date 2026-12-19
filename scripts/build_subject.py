"""Stage A: build labelled graph windows for one CHB-MIT case (spec v0.3 §2-§7).

Usage: python scripts/build_subject.py --raw <data/raw> --case chb01 --out <outdir>
Reads EDFs read-only. Writes <out>/<case>_windows.npz and <out>/<case>_manifest.json.
Only numpy/scipy are required.
"""
from __future__ import annotations

import argparse, hashlib, json, os, platform, sys, time
from pathlib import Path

import numpy as np
import scipy

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from epigraph.data.edf import read_edf
from epigraph.data.channels import CANONICAL_23, select_channels
from epigraph.data.annotations import parse_summary, all_seizures
from epigraph.data.filtering import design_bandpass, apply_zero_phase, filter_half_length_s
from epigraph.data.labels import LabelParams, label_windows, preictal_intervals, leading_seizures
from epigraph.data.features import band_power_features, SUB_BANDS
from epigraph.data.graphs import correlation, adjacency
from epigraph.data.split import assign_parts_v3
from epigraph.data.validity import raw_constant_channels


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--case", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-seconds", type=float, default=0,
                    help="stop after this many seconds; finished files are cached, so re-running resumes")
    ap.add_argument("--config", default=str(Path(__file__).resolve().parents[1] / "configs" / "stage_a.json"))
    args = ap.parse_args()
    cfg = {k: v["value"] for k, v in json.load(open(args.config)).items() if not k.startswith("_")}
    t0 = time.time()
    raw = Path(args.raw); case_dir = raw / args.case
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    sums = {}
    sumfile = raw / "SHA256SUMS.txt"
    if sumfile.exists():
        for line in sumfile.read_text().splitlines():
            parts = line.split()
            if len(parts) == 2:
                sums[parts[1].lstrip("*")] = parts[0]

    files = parse_summary(case_dir / f"{args.case}-summary.txt")
    seizures = all_seizures(files)
    segments = [(f.start, f.end) for f in files]
    p = LabelParams(sop_s=cfg["sop_min"] * 60, sph_s=cfg["sph_min"] * 60, lead_gap_s=cfg["lead_gap_min"] * 60,
                    interictal_buffer_s=cfg["interictal_buffer_h"] * 3600, min_coverage=cfg["min_preictal_coverage"],
                    postictal_s=cfg["postictal_exclusion_min"] * 60)
    kept, dropped = preictal_intervals(seizures, segments, p)
    lead = leading_seizures(seizures, p.lead_gap_s)

    fs = float(cfg["sfreq_hz"]); win = int(cfg["window_s"] * fs); step = int(cfg["step_s"] * fs)
    h = design_bandpass(fs, *cfg["bandpass_hz"])
    guard_s = filter_half_length_s(h, fs)

    cfg_hash = hashlib.sha256((json.dumps(cfg, sort_keys=True) + Path(__file__).read_text()
                               + "".join((Path(__file__).resolve().parents[1] / "src" / "epigraph" / "data" / m).read_text()
                                         for m in ("edf.py", "channels.py", "annotations.py", "filtering.py",
                                                   "labels.py", "features.py", "graphs.py"))).encode()).hexdigest()[:12]
    cache = out / "cache" / f"{args.case}_{cfg_hash}"; cache.mkdir(parents=True, exist_ok=True)
    incomplete = False
    X, A, R_nan, starts_all, lab_all, sz_all, file_all, rc_all = [], [], [], [], [], [], [], []
    per_file = []
    for fi, f in enumerate(files):
        rec_info = {"file": f.name, "summary_start_s": f.start, "summary_end_s": f.end,
                    "n_seizures_in_file": len(f.seizures_rel)}
        path = case_dir / f.name
        if not path.exists():
            rec_info["status"] = "missing EDF"; per_file.append(rec_info); continue
        rel = f"{args.case}/{f.name}"
        cache_npz = cache / f"{f.name}.npz"; cache_js = cache / f"{f.name}.json"
        if cache_js.exists():                         # cached result (incl. its checksum and any skip reason)
            rec_info = json.load(open(cache_js))
            if rec_info.get("status") == "ok" and rec_info.get("n_saved", 0) > 0:
                c = np.load(cache_npz)
                X.append(c["X"]); A.append(c["A"]); starts_all.append(c["start"]); lab_all.append(c["label"])
                sz_all.append(c["sz"]); rc_all.append(c["rc"]); file_all.append(np.full(len(c["label"]), fi, dtype=np.int16))
            per_file.append(rec_info); continue
        if args.max_seconds and time.time() - t0 > args.max_seconds:
            print(f"time budget reached before {f.name}; re-run to resume", flush=True); incomplete = True; break
        if rel in sums:
            rec_info["sha256_ok"] = (sha256(path) == sums[rel])
        edf = read_edf(path)
        idx, missing = select_channels(edf.labels)
        rec_info.update({"edf_labels": edf.labels, "edf_duration_s": edf.duration_s,
                         "edf_start_time": edf.start_time})
        if idx is None:
            rec_info["status"] = f"skipped: missing channels {missing}"
        elif not np.allclose(edf.sfreq[idx], fs):
            rec_info["status"] = f"skipped: sampling rate {set(edf.sfreq[idx].tolist())}"
        if rec_info.get("status", "").startswith("skipped"):
            json.dump(rec_info, open(cache_js, "w"), default=float)   # cache the skip so re-runs do not re-read it
            per_file.append(rec_info); print(f"{f.name}: {rec_info['status']}", flush=True); continue
        raw_sel = edf.data[idx]
        del edf.data                                   # free memory (long 4 h files)
        sig = np.empty_like(raw_sel)
        for c in range(raw_sel.shape[0]):             # channel by channel: identical result, less memory
            sig[c] = apply_zero_phase(raw_sel[c][None], h)[0]
        n = (sig.shape[1] - win) // step + 1
        starts_rel = np.arange(n) * cfg["step_s"]
        starts = f.start + starts_rel
        labels, sz_id = label_windows(starts, cfg["window_s"], seizures, segments, p)
        keep = labels >= 0
        rec_info.update({"n_windows": int(n), "n_preictal": int((labels == 1).sum()),
                         "n_interictal": int((labels == 0).sum()), "n_excluded": int((labels == -1).sum())})
        if keep.any():
            ks = np.nonzero(keep)[0]
            feats_l, r_l, sd_l = [], [], []
            for c0 in range(0, len(ks), 450):        # windows in chunks: identical result, less memory
                w = np.stack([sig[:, k * step:k * step + win] for k in ks[c0:c0 + 450]])   # [n, 23, 1024]
                feats_l.append(band_power_features(w, fs, cfg["welch"]["nperseg"], cfg["welch"]["noverlap"]))
                r_l.append(correlation(w)); sd_l.append(w.std(axis=-1)); del w
            feats, r, sd = np.concatenate(feats_l), np.concatenate(r_l), np.concatenate(sd_l)
            # D-2 ([OWNER] 2026-12-15): a window is invalid if any RAW channel is exactly constant for all 4 s
            raw_const = raw_constant_channels(raw_sel, ks * step, win)
            flat = (sd < cfg["flat_channel_std_uv"]).any(axis=1)
            nonfinite = ~np.isfinite(feats).all(axis=(1, 2)) | np.isnan(r).any(axis=(1, 2))
            rawc = raw_const > 0
            bad = flat | nonfinite | rawc
            rec_info["n_invalid_windows"] = int(bad.sum())
            rec_info["invalid_reasons"] = {"raw_constant_channel": int(rawc.sum()), "filtered_flat": int(flat.sum()),
                                           "nonfinite": int(nonfinite.sum()),
                                           "raw_constant_only": int((rawc & ~flat & ~nonfinite).sum())}
            good = ~bad
            fx, fa = feats[good], np.packbits(adjacency(np.nan_to_num(r[good])), axis=-1)
            fs_, fl, fz, frc = starts[ks][good], labels[ks][good], sz_id[ks][good], raw_const[good]
            X.append(fx); A.append(fa); starts_all.append(fs_); lab_all.append(fl); sz_all.append(fz); rc_all.append(frc)
            file_all.append(np.full(int(good.sum()), fi, dtype=np.int16))
            rec_info["n_saved"] = int(good.sum())
            np.savez(cache_npz, X=fx, A=fa, start=fs_, label=fl, sz=fz, rc=frc)
        rec_info["status"] = "ok"
        json.dump(rec_info, open(cache_js, "w"), default=float)
        per_file.append(rec_info)
        print(f"{f.name}: windows={n} pre={rec_info['n_preictal']} inter={rec_info['n_interictal']} invalid={rec_info.get('n_invalid_windows', 0)}", flush=True)

    if incomplete:
        sys.exit(3)
    X = np.concatenate(X); A = np.concatenate(A)
    starts_all = np.concatenate(starts_all); lab_all = np.concatenate(lab_all)
    sz_all = np.concatenate(sz_all); file_all = np.concatenate(file_all); rc_all = np.concatenate(rc_all)
    part, split_info = assign_parts_v3(starts_all, lab_all, sz_all, cfg["window_s"], seizures, kept, guard_s)
    split_counts = {name: {"windows": int((part == code).sum()), "preictal": int(((part == code) & (lab_all == 1)).sum()),
                           "interictal": int(((part == code) & (lab_all == 0)).sum()),
                           "seizures": sorted(set(int(z) for z in sz_all[part == code] if z >= 0))}
                    for name, code in (("train", 0), ("validation", 1), ("test", 2), ("unused_guard", -1))}
    adj = np.unpackbits(A, axis=-1)[..., :23].astype(bool)
    n_edges = adj.sum(axis=(1, 2)) // 2
    np.savez_compressed(out / f"{args.case}_windows.npz", X=X, A_packed=A, start_s=starts_all, label=lab_all,
                        seizure_id=sz_all, file_idx=file_all, raw_constant_channels=rc_all, part=part, channels=np.array(CANONICAL_23),
                        sub_bands=np.array(SUB_BANDS))
    manifest = {
        "case": args.case, "spec_version": "0.3", "config": cfg,
        "filter": {"n_taps": int(h.size), "half_length_s": guard_s,
                   "guard_band_windows": int(np.ceil(guard_s / cfg["window_s"]))},
        "seizures_abs_s": seizures, "leading_seizure_indices": lead,
        "preictal_kept": kept, "preictal_dropped_low_coverage": dropped,
        "files": per_file,
        "totals": {"windows_saved": int(len(lab_all)), "preictal": int((lab_all == 1).sum()),
                   "interictal": int((lab_all == 0).sum()),
                   "edges_per_graph": {"mean": float(n_edges.mean()), "min": int(n_edges.min()),
                                       "max": int(n_edges.max()), "graphs_without_edges": int((n_edges == 0).sum())},
                   "feature_finite": bool(np.isfinite(X).all()),
                   "invalid_windows_removed": int(sum(f.get("n_invalid_windows", 0) for f in per_file)),
                   "invalid_reasons": {k: int(sum(f.get("invalid_reasons", {}).get(k, 0) for f in per_file))
                                       for k in ("raw_constant_channel", "filtered_flat", "nonfinite", "raw_constant_only")},
                   "saved_windows_with_raw_constant_channel": int((rc_all > 0).sum())},
        "split_d3_option2": {"info": split_info, "counts": split_counts},
        "runtime_s_last_invocation": round(time.time() - t0, 1), "cache_key": cfg_hash,
        "environment": {"python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__,
                        "platform": platform.platform(), "machine": platform.machine(),
                        "cpu_count": os.cpu_count()},
    }
    json.dump(manifest, open(out / f"{args.case}_manifest.json", "w"), indent=1, default=float)
    print(json.dumps(manifest["totals"], indent=1))


if __name__ == "__main__":
    main()
