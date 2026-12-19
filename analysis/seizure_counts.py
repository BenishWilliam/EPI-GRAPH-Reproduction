"""Usable leading seizures per case under spec v0.4 labelling rules, from the summary text files only.
No EEG signal is read. Usage: python analysis/seizure_counts.py <data/raw> <out.json>"""
import json, sys, math
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from epigraph.data.annotations import parse_summary, all_seizures
from epigraph.data.labels import LabelParams, preictal_intervals, leading_seizures

raw = Path(sys.argv[1]); out = {}
for c in [f"chb{i:02d}" for i in range(1, 24)]:
    try:
        files = parse_summary(raw / c / f"{c}-summary.txt")
    except Exception as e:  # noqa
        out[c] = {"error": str(e)}; continue
    sz = all_seizures(files); seg = [(f.start, f.end) for f in files]
    kept, dropped = preictal_intervals(sz, seg, LabelParams())
    rec_h = sum(e - s for s, e in seg) / 3600
    n = len(kept)
    out[c] = {"files": len(files), "recorded_h": round(rec_h, 1), "seizures": len(sz),
              "leading": len(leading_seizures(sz, 1800)), "usable": n, "dropped_low_coverage": len(dropped),
              "adapt_test_split": [math.ceil(n / 2), n - math.ceil(n / 2)] if n >= 2 else None}
    print(c, out[c])
json.dump(out, open(sys.argv[2], "w"), indent=1)
