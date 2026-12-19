"""Unit tests for the Stage A data pipeline (stdlib unittest; numpy/scipy only)."""
import sys, unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from epigraph.data.channels import CANONICAL_23, select_channels
from epigraph.data.annotations import parse_summary, all_seizures
from epigraph.data.filtering import design_bandpass, apply_zero_phase, filter_half_length_s
from epigraph.data.labels import LabelParams, label_windows, leading_seizures, preictal_intervals
from epigraph.data.features import SUB_BANDS, band_power_features
from epigraph.data.graphs import correlation, adjacency
from epigraph.data.split import split_times, assign_parts, guard_mask, assign_parts_v2, assign_parts_v3
from epigraph.data.edf import read_edf

FS = 256.0


class TestChannels(unittest.TestCase):
    def test_23_with_duplicate(self):
        self.assertEqual(len(CANONICAL_23), 23)
        self.assertEqual(CANONICAL_23.count("T8-P8"), 2)

    def test_select_standard_and_renamed(self):
        idx, miss = select_channels(list(CANONICAL_23))
        self.assertEqual(idx, list(range(23))); self.assertEqual(miss, [])
        renamed = [c for c in CANONICAL_23]; renamed[14] = "T8-P8-0"; renamed[22] = "T8-P8-1"
        idx, _ = select_channels(["-"] + renamed)
        self.assertEqual(idx, list(range(1, 24)))

    def test_missing(self):
        idx, miss = select_channels(CANONICAL_23[:-1])
        self.assertIsNone(idx); self.assertEqual(miss, ["T8-P8"])


class TestAnnotations(unittest.TestCase):
    def test_midnight_and_24h_clock(self):
        p = Path(self._tmp()) / "x-summary.txt"
        p.write_text("File Name: a.edf\nFile Start Time: 23:00:00\nFile End Time: 24:00:00\n"
                     "Number of Seizures in File: 1\nSeizure Start Time: 100 seconds\nSeizure End Time: 150 seconds\n\n"
                     "File Name: b.edf\nFile Start Time: 00:30:00\nFile End Time: 1:30:00\nNumber of Seizures in File: 0\n")
        f = parse_summary(p)
        self.assertEqual((f[0].start, f[0].end), (0.0, 3600.0))
        self.assertEqual((f[1].start, f[1].end), (5400.0, 9000.0))
        self.assertEqual(all_seizures(f), [(100.0, 150.0)])

    def _tmp(self):
        import tempfile; return tempfile.mkdtemp()


class TestFilter(unittest.TestCase):
    def test_passband_and_stopband(self):
        h = design_bandpass(FS, 0.5, 40.0)
        self.assertEqual(h.size % 2, 1)
        t = np.arange(int(60 * FS)) / FS
        x = np.sin(2 * np.pi * 10 * t) + np.sin(2 * np.pi * 60 * t) + 5.0
        y = apply_zero_phase(x[None], h)[0]
        mid = slice(int(10 * FS), int(50 * FS))
        self.assertAlmostEqual(np.std(y[mid]) * np.sqrt(2), 1.0, delta=0.02)  # 10 Hz kept, 60 Hz and DC removed
        self.assertLess(abs(np.mean(y[mid])), 0.01)

    def test_zero_phase(self):
        h = design_bandpass(FS, 0.5, 40.0)
        t = np.arange(int(60 * FS)) / FS
        x = np.sin(2 * np.pi * 10 * t)
        y = apply_zero_phase(x[None], h)[0]
        mid = slice(int(20 * FS), int(40 * FS))
        self.assertGreater(np.corrcoef(x[mid], y[mid])[0, 1], 0.999)

    def test_guard_length(self):
        h = design_bandpass(FS, 0.5, 40.0)
        self.assertAlmostEqual(filter_half_length_s(h, FS), ((h.size - 1) // 2) / FS)
        self.assertLessEqual(filter_half_length_s(h, FS), 4.0)   # guard fits in one 4 s window


class TestLabels(unittest.TestCase):
    p = LabelParams()

    def test_leading(self):
        sz = [(10000, 10060), (11000, 11030), (20000, 20050)]  # 2nd within 30 min of 1st
        self.assertEqual(leading_seizures(sz, self.p.lead_gap_s), [0, 2])

    def test_preictal_and_interictal(self):
        sz = [(20000.0, 20060.0)]
        seg = [(0.0, 40000.0)]
        starts = np.arange(0, 40000 - 4, 4.0)
        lab, sid = label_windows(starts, 4.0, sz, seg, self.p)
        pre = starts[lab == 1]
        self.assertAlmostEqual(pre.min(), 20000 - 35 * 60); self.assertLessEqual(pre.max() + 4, 20000 - 5 * 60)
        self.assertEqual((lab == 1).sum(), 30 * 60 // 4)
        inter = starts[lab == 0]
        self.assertTrue(np.all((inter + 4 <= 20000 - 3600) | (inter >= 20060 + 3600)))
        self.assertTrue(np.all(sid[lab == 1] == 0))

    def test_low_coverage_dropped(self):
        sz = [(5000.0, 5050.0)]
        seg = [(4000.0, 6000.0)]  # pre-ictal 2900-4700 only 700 s recorded < 50 %
        kept, dropped = preictal_intervals(sz, seg, self.p)
        self.assertEqual(kept, []); self.assertEqual(len(dropped), 1)


    def test_preictal_never_overlaps_ictal_or_postictal(self):
        # seizure 2 starts 60 min after seizure 1 ends: its pre-ictal begins 25 min after seizure 1 ends,
        # so its first 5 min fall in the 30 min post-ictal exclusion (D-1); 83 % coverage -> kept
        sz = [(3000.0, 3040.0), (3040.0 + 60 * 60, 3100.0 + 60 * 60)]
        seg = [(0.0, 20000.0)]
        starts = np.arange(0, 19000, 4.0)
        lab, sid = label_windows(starts, 4.0, sz, seg, self.p)
        for on, off in sz:
            ov = (starts < off + 1800) & (starts + 4.0 > on)
            self.assertTrue((lab[ov] != 1).all())
        self.assertTrue((sid == 1).any())
        self.assertEqual(int((sid == 1).sum()), 1500 // 4)

    def test_postictal_drops_low_coverage(self):
        sz = [(3000.0, 3040.0), (3040.0 + 45 * 60, 3100.0 + 45 * 60)]   # only 10 of 30 min usable
        kept, dropped = preictal_intervals(sz, [(0.0, 20000.0)], self.p)
        self.assertEqual([k[0] for k in kept], [0]); self.assertEqual(dropped[0][0], 1)


class TestFeatures(unittest.TestCase):
    def test_edges(self):
        self.assertEqual(len(SUB_BANDS), 12)
        self.assertAlmostEqual(SUB_BANDS[0][0], 0.5); self.assertAlmostEqual(SUB_BANDS[-1][1], 30.0)
        for (a, b) in SUB_BANDS: self.assertGreater(b, a)
        self.assertAlmostEqual(SUB_BANDS[4][0], 4 + 4 / 3)

    def test_sine_lands_in_right_sub_band(self):
        t = np.arange(1024) / FS
        x = np.sin(2 * np.pi * 10.5 * t)  # alpha second third: 9.667-11.333
        f = band_power_features(np.tile(x, (1, 23, 1)), FS)
        self.assertEqual(f.shape, (1, 23, 12))
        self.assertEqual(int(np.argmax(f[0, 0])), 7)

    def test_total_power_parseval(self):
        rng = np.random.default_rng(0)
        x = rng.standard_normal((1, 1, 1024))
        f = 10 ** band_power_features(x, FS)[0, 0]
        # white noise of unit variance: density 2/FS per Hz over 0.5-30 Hz
        self.assertAlmostEqual(f.sum(), 29.5 * 2 / FS, delta=0.25 * 29.5 * 2 / FS)


class TestGraphs(unittest.TestCase):
    def test_threshold_and_symmetry(self):
        rng = np.random.default_rng(1)
        base = rng.standard_normal(1024)
        w = rng.standard_normal((1, 23, 1024))
        w[0, 1] = base; w[0, 2] = base + 0.1 * rng.standard_normal(1024); w[0, 3] = -base
        a = adjacency(correlation(w))
        self.assertTrue((a == a.transpose(0, 2, 1)).all())
        self.assertFalse(a[0].diagonal().any())
        self.assertTrue(a[0, 1, 2] and a[0, 1, 3])          # |r| > 0.7, including negative r
        self.assertEqual(int(a[0].sum()), 6)                 # only pairs among nodes 1-3


class TestSplit(unittest.TestCase):
    def test_chronological_with_guard(self):
        sz = [(10000.0, 10060.0), (30000.0, 30060.0), (50000.0, 50060.0)]
        kept = [(0, 7900.0, 9700.0), (1, 27900.0, 29700.0), (2, 47900.0, 49700.0)]
        t, n_adapt = split_times(sz, kept, 2100.0)
        self.assertEqual(n_adapt, 2)
        self.assertAlmostEqual(t, (30060.0 + 47900.0) / 2)
        starts = np.arange(0, 60000, 4.0)
        lab = np.zeros(starts.shape, dtype=np.int8)
        part = assign_parts(starts, lab, 4.0, t, 3.3)
        self.assertTrue(np.all(starts[part == 2] >= t))
        self.assertTrue(np.all(starts[(part == 0) | (part == 1)] + 4 <= t))
        self.assertTrue(np.all(starts[part == 0].max() < starts[part == 1].min()))
        # guard: nothing within 3.3 s of the split time
        used = part >= 0
        self.assertTrue(np.all(guard_mask(starts[used], 4.0, t, 3.3)))



class TestValidationSplit(unittest.TestCase):
    def test_v2_blocks_are_chronological_and_separated(self):
        p = LabelParams()
        sz = [(10000.0, 10050.0), (30000.0, 30060.0), (50000.0, 50040.0), (70000.0, 70050.0)]
        seg = [(0.0, 90000.0)]
        starts = np.arange(0, 89000, 4.0)
        lab, _ = label_windows(starts, 4.0, sz, seg, p)
        kept, _ = preictal_intervals(sz, seg, p)
        part, info = assign_parts_v2(starts, lab, 4.0, sz, kept, 3.3)
        tr, va, te = (starts[part == k] for k in (0, 1, 2))
        self.assertTrue(len(tr) and len(va) and len(te))
        self.assertLess(tr.max() + 4.0, va.min()); self.assertLess(va.max() + 4.0, te.min())
        self.assertEqual(info["t_val"], 10050.0)   # 2 adaptation seizures; block starts at seizure 1 offset
        self.assertTrue((lab[part == 1] == 1).any() and (lab[part == 1] == 0).any())
        for b in (info["t_val"], info["t_split"]):                # no window within one window + guard of a boundary
            used = part >= 0
            self.assertTrue(guard_mask(starts[used], 4.0, b, 7.3).all())


if __name__ == "__main__":
    unittest.main(verbosity=2)


class TestValidity(unittest.TestCase):
    def test_raw_constant_only_counts_exactly_constant_channels(self):
        from epigraph.data.validity import raw_constant_channels
        rng = np.random.default_rng(0)
        raw = rng.standard_normal((3, 4096)) * 20
        raw[0, :1024] = 7.25                       # window 0: channel 0 exactly constant
        raw[1, 1024:2048] = 1e-4 * rng.standard_normal(1024)   # window 1: tiny but varying -> valid
        raw[2, 2048:3071] = 0.0                    # window 2: constant except the last sample -> valid
        c = raw_constant_channels(raw, [0, 1024, 2048, 3072], 1024)
        self.assertEqual(c.tolist(), [1, 0, 0, 0])


class TestValidationOption2(unittest.TestCase):
    def test_v3_all_adaptation(self):
        # decision 3.4: chb01 as pure adaptation recording; no window may be test, validation = last seizure + last 20 % inter
        from epigraph.data.split import assign_parts_v3
        starts = np.arange(0, 40000, 4.0)
        labels = np.zeros(starts.size, dtype=int); sid = np.full(starts.size, -1)
        kept = [(0, 5000.0, 6800.0), (1, 25000.0, 26800.0)]
        for k, (i, a, b) in enumerate(kept):
            m = (starts >= a) & (starts + 4 <= b); labels[m] = 1; sid[m] = i
        part, info = assign_parts_v3(starts, labels, sid, 4.0, [(7100.0, 7150.0), (27100.0, 27150.0)], kept, 3.3,
                                     all_adaptation=True)
        self.assertFalse((part == 2).any())
        self.assertEqual(info["n_adapt_seizures"], 2)
        self.assertTrue(((part == 1) & (labels == 1) & (sid == 1)).any())
        self.assertFalse(((part == 1) & (labels == 1) & (sid == 0)).any())

    def test_v3_separation_and_content(self):
        p = LabelParams()
        sz = [(10000.0, 10050.0), (30000.0, 30060.0), (50000.0, 50040.0), (70000.0, 70050.0)]
        seg = [(0.0, 90000.0)]
        starts = np.arange(0, 89000, 4.0)
        lab, sid = label_windows(starts, 4.0, sz, seg, p)
        kept, _ = preictal_intervals(sz, seg, p)
        part, info = assign_parts_v3(starts, lab, sid, 4.0, sz, kept, 3.3)
        t = info["t_split"]
        self.assertTrue((starts[part == 2] >= t).all()); self.assertTrue((starts[(part == 0) | (part == 1)] + 4 <= t).all())
        self.assertTrue(set(sid[(part == 1) & (lab == 1)].tolist()) == {kept[info["n_adapt_seizures"] - 1][0]})
        self.assertFalse(((part == 0) & (lab == 1) & (sid == kept[info["n_adapt_seizures"] - 1][0])).any())
        self.assertGreater(info["val_interictal"], 0); self.assertGreater(info["train_interictal"], 0)
        # no train window within one window + filter reach of any validation window
        tr, va = starts[part == 0], starts[part == 1]
        d = np.abs(tr[:, None] - va[None, :])
        self.assertGreaterEqual(d.min(), 4.0 + 3.3 + 4.0 - 1e-9)
        ii = (part == 1) & (lab == 0)
        self.assertGreaterEqual(starts[ii].min(), np.percentile(starts[((part == 0) | (part == 1)) & (lab == 0)], 75))



class TestSelection(unittest.TestCase):
    def test_balanced_f1_and_eligibility(self):
        from epigraph.training.selection import trivial_balanced_f1, select_checkpoint, val_metrics
        y = np.array([1] * 73 + [0] * 27)
        self.assertAlmostEqual(trivial_balanced_f1(y), 2 / 3)
        curve = [{"epoch": 1, "f1_balanced": 0.70, "auc": 0.10},     # high F1 but inverted ranking -> not eligible
                 {"epoch": 2, "f1_balanced": 0.60, "auc": 0.80},     # below trivial -> not eligible
                 {"epoch": 3, "f1_balanced": 0.80, "auc": 0.85}]
        self.assertEqual(select_checkpoint(curve, 2 / 3), (3, [3]))
        self.assertEqual(select_checkpoint(curve[:2], 2 / 3), (None, []))
        m = val_metrics(y, np.ones(100))
        self.assertAlmostEqual(m["f1_balanced"], 2 / 3)
