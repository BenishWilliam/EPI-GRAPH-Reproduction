# Stage A plan: data pipeline

Status: PLAN ONLY. No code written yet. Starts after the Stage A decisions in `METHODOLOGY_DISCREPANCIES.md` (Parts 2 and 4) are answered.

## Location and safety
- Work only in `<PROJECT_ROOT>/EPI_GRAPH_reconstruction/`. The original files stay untouched.
- Raw EDFs are read in place from `..\data\raw` (read-only). New outputs go to `EPI_GRAPH_reconstruction\data_processed\` (git-ignored). Existing `data\processed` is never overwritten.
- Every run writes `run_manifest.json`: config, git commit, package versions, seeds, patient IDs, counts, timestamps, hardware.

## Planned files
```
EPI_GRAPH_reconstruction/
  configs/preprocess.yaml        every parameter, each tagged with its source (P / T / assumption)
  src/epigraph/data/annotations.py   parse chbXX-summary.txt (seizure start/end per file)
  src/epigraph/data/channels.py      23 bipolar channel list, montage checks
  src/epigraph/data/labels.py        pre-ictal / inter-ictal / excluded window labelling
  src/epigraph/data/features.py      12 node features (decision D)
  src/epigraph/data/graphs.py        Pearson FC, abs(r) > 0.70, binary undirected edge_index
  src/epigraph/data/build_dataset.py CLI: per-patient processing, resumable, writes manifest
  tests/test_annotations.py, test_labels.py, test_features.py, test_graphs.py
  docs/ (this folder), CHANGELOG.md
```

## Steps
1. **Annotation parser** with tests on every `chbXX-summary.txt` (counts must match the 198 seizures stated in P, or the difference is reported).
2. **Channel audit**: per EDF, which of the 23 channels exist; report files skipped (GAP-7).
3. **Labelling**: pre-ictal window = within GAP-1 before an onset; inter-ictal = at least GAP-2 from any seizure; everything else excluded. Seizures across file boundaries handled using recording start times from the summary files. Tests with synthetic annotation timelines.
4. **Signal processing**: 0.5-40 Hz band-pass (+ 60 Hz notch), 256 Hz, 4 s windows.
5. **Features** (decision D) and **graphs** (Pearson, abs(r) > 0.70, no stored self-loops). Tests on synthetic signals with known correlation and known band power.
6. **Validity checks** per window: NaN/Inf, flat channels, all-zero features, empty graphs; counts reported, no silent drops.
7. **Leakage guard**: every graph carries `patient_id`, `file`, `window_start`, `seizure_id`; split code asserts no patient overlap between train and target, and no window overlap between target adaptation and target test.
8. **Small test**: one patient (chb01) end-to-end on CPU; report counts per class and runtime.
9. **Full build**: all included patients; dataset summary table (per patient: files, seizures, pre-ictal windows, inter-ictal windows, excluded windows).

## Stage A report will contain
Files inspected, files created, decisions with sources, tests run with real outcomes, counts, limitations, next step (Stage B).

## Needs from you
Decisions A, B, C, D, E (E is for Stage B but cheap to settle now), GAP-1, GAP-2, GAP-9, GAP-23. Everything else in Stage A has a stated default that you can override.
