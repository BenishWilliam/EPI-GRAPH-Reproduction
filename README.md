# EPI-GRAPH: an independent reproduction attempt on CHB-MIT

This repository is an **independent reproduction** of the method described in:

> B. William, M. Munwer, R. Haider, A. Rauf, M. Hussain. "EPI-GRAPH: An Adaptive and Explainable Graph Neural Network Framework for Personalized Epileptic Seizure Prediction Using EEG Signals." *The Asian Bulletin of Big Data Management* 6(1):582-597, 2026. doi:[10.62019/grjjx660](https://doi.org/10.62019/grjjx660)

The method was rebuilt from the paper's text, on the public CHB-MIT Scalp EEG Database, under a written specification with every unspecified value decided and recorded before any training. **It does not reproduce the paper's headline result: the paper's 0.88 F1 target was not reached by any subject.**

## Main result

| | Value | Label |
|---|---|---|
| Paper: ACAS reaches the 0.88 F1 target | 0.88 | Published |
| This reproduction, headline (mean plain F1 of the ACAS-chosen model, 17 subjects with at least one completed seed) | **0.231** | Reproduced |
| This reproduction, sensitivity analysis (18 subjects, all 7 halted runs counted as F1 = 0) | **0.184** | Reproduced |
| Subjects at or above 0.88 | **0 of 17** (headline) and **0 of 18** (sensitivity) | Reproduced |

The two reproduction averages use different denominators and are not equivalent; see `docs/STAGE_B_REPORT.md` §2. Other reproduced findings:

- No adaptation strategy or ACAS comparison is significantly different from zero-shot after Holm correction.
- A shape-matched GCN performs like the GAT (S4 0.237 vs 0.232).
- The thresholded functional-connectivity graph (|r| > 0.70) performs like a fully connected graph (ACAS 0.231 vs 0.236).
- The paper's claim that Fp1, Fp2 and F7 carry the highest attribution in most patients was **not reproduced**: each is in a subject's top 3 for only 1-3 subjects, and the group map is led by the midline electrodes Pz, Cz and Fz.
- Training costs were measured on CPU and are not comparable with the paper's GPU minutes.

Result labels used throughout: **Published** (a number from the paper), **Reproduced** (from this reconstruction's LOPO runs), **Preliminary** (the single-subject Stage A pilot), **Simulated** (none in this repository).

## What was done

1. **Specification.** `docs/METHODOLOGY_SPECIFICATION.md` (v0.5) rebuilds the method with the paper as the primary source. Every value the paper does not state is marked as an owner decision or an accepted assumption. Differences between the paper, the authors' thesis and the original code are listed in `docs/METHODOLOGY_DISCREPANCIES.md`. All decisions, with dates, are in `docs/DECISION_LOG.md`.
2. **Stage A (Preliminary).** Pipeline built and tested on chb01 only: `docs/STAGE_A_REPORT.md`.
3. **Stage B (Reproduced).** Leave-one-patient-out over 22 subjects (chb01-chb23, with chb01 and chb21 treated as one patient; chb24 excluded), seeds 0-2, global GAT, strategies S1-S4, the ACAS selector, a GCN ablation, a full-graph ablation, a timing noise check and attribution: `docs/STAGE_B_REPORT.md`.
4. **Packaging checks.** Code audit against the approved methods (`docs/CODE_AUDIT_FINAL.md`) and recomputation of every headline number from the run records (`docs/TRACEABILITY.md`, all 33 values match). From a clean copy of this release, the 30 tests pass, `analysis/stage_b_aggregate.py` reproduces `results/stage_b/main_gat_threshold.json` exactly, and a fresh re-run of one fold (fold 1 = chb02, seed 0) gave a run record identical to the archived one apart from timings.

## Deviations from the paper and limitations

The full list is in `docs/METHODOLOGY_DISCREPANCIES.md`, `docs/STAGE_B_REPORT.md` §7 and `docs/STAGE_B_DATA_ACCOUNTING.md`. The main ones:

- **Unspecified values were filled by documented decisions.** Pre-ictal 30 min, SPH 5 min, inter-ictal buffer 1 h, post-ictal exclusion 30 min, Welch settings, sub-band edges, the classifier head and the S2 student sizes are not given in the paper. They are labelled `[ASSUMPTION-ACCEPTED]` or "code-derived" and are not claimed as the original method.
- **Validation and model selection.**
  - **Target validation (D-3).** It comes from the adaptation part only: all pre-ictal windows of the last adaptation leading seizure, plus the chronologically last 20 % of adaptation inter-ictal windows. Windows near the boundaries are dropped. This split is not strictly chronological, and the overlap is reported per subject.
  - **Global model validation (B-4).** It uses 3 whole held-out training subjects per fold, drawn with seed = fold number.
  - **Training and checkpoints (ES, B-3, D-3).** Training stops when the class-balanced validation loss has not improved for 10 epochs (minimum change 1e-4, cap 100 epochs). The checkpoint is the epoch with the best class-balanced F1 among eligible epochs. An epoch is eligible if its validation AUC is above 0.5 and its class-balanced F1 beats always predicting pre-ictal.
  - **Global model without an eligible epoch (M-1).** The epoch with the lowest class-balanced validation loss is used, and the fold is flagged.
  - **Target without a usable selection (R-1, F-1, E-4).** This covers targets with fewer than 123 inter-ictal validation windows and targets with no eligible epoch. They are trained for a fixed number of epochs, calibrated on the fold's 3 validation subjects used as stand-in targets. If no stand-in can calibrate, the run halts and no value is substituted.
  - **ACAS (O-8, O-8b).** It chooses on validation plain F1 with the 0.88 gate. The chosen model is then reported once on the untouched test part. Test data is never used for stopping, checkpoint selection, calibration or strategy choice.
- **Halted runs.** When a strategy had no eligible epoch and no validation subject could calibrate a fixed-epoch fallback, the run halted under the pre-approved rule instead of substituting a value. This was a methodological stop, not a computational failure. It affected 7 ACAS runs among gate subjects: chb07 (3), chb08 (1), chb12 (2) and chb14 (1). It also affected 2 runs for chb13, which is recall-only (its recall of 0.92 therefore comes from seed 0 alone), and 5 runs in the full-graph ablation (chb07 x3, chb12 seed 2, chb23 seed 2). All halted records and partial results are kept.
- **Subjects outside the 0.88 average.** chb11, chb13, chb16 and chb19 have no inter-ictal test windows, so only recall is reported for them. chb11, chb19 and chb23 have too little validation data for ACAS and use S4 with calibrated fixed epochs (flagged).
- **Small and correlated test sets.** 9 subjects have a single test seizure, and window-level samples are correlated, so confidence intervals are optimistic.
- **Data exclusions.** 31 EDF files lacked montage channels and were skipped. 2 of 109 seizures had too little usable pre-ictal data. 618 windows had a constant raw channel and were removed. All are listed in `docs/STAGE_B_DATA_ACCOUNTING.md`.
- **Hardware.** CPU only (4 cores, no GPU). Runs are deterministic for a given seed; timings vary by 10-20 %.

## Repository layout

```
src/epigraph/        data pipeline (EDF reading, filtering, labels, features, graphs, split), models, selection, Stage B pipeline
scripts/             data build, Stage B runner and drivers, Stage A pilots; device_build/ = helper scripts used for the data build
analysis/            split revision, counts, aggregation and statistics, attribution, traceability check
tests/               unit tests (30), including filter equality with MNE
configs/             preprocessing configuration with the source of every value
docs/                specification, discrepancies, decision log, Stage A/B reports, code audit, traceability; archive/ = superseded versions
results/             aggregated results (Stage A, Stage B, preliminary pilots), per-subject data manifests, checkpoint SHA-256 list
runs/stage_b/        one JSON record per run (fold x seed) for every experiment, plus run logs
logs/device_build/   data build logs
LICENSE              MIT License for the reproduction code (scope: see License below)
RELEASE_SHA256.txt   SHA-256 of every file in this release
```

Run records (`runs/stage_b/*/fold*_seed*.json`) contain the fold's training and validation subjects, the standardiser, every epoch's validation metrics, the stop cause, the selected checkpoint and why, fallbacks and halts, ACAS inputs and choice, and test metrics. `runs/stage_b/_superseded_M1_last_epoch/` holds 3 early runs made before decision M-1 under an unapproved rule; they are kept for transparency and not used.

The `.sh` helpers were made repository-relative for this release; their logic is unchanged, and no Python code was changed (see `docs/CODE_AUDIT_FINAL.md` note E).

Model checkpoints (845 files: 842 Stage B and 3 Stage A, about 64 MB) and processed feature files are **not** in this repository. Their SHA-256 hashes are in `results/CHECKPOINTS_SHA256.txt`.

## Installation

Python 3.10 or newer (the reported runs used 3.13 for training and 3.10 for the data build).

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # CPU wheels are enough
python -m pytest tests             # 30 tests
```

PyTorch Geometric may need the install command for your platform; see its documentation.

## Dataset

This repository contains **no EEG data**. Download the CHB-MIT Scalp EEG Database (v1.0.0) from PhysioNet: https://physionet.org/content/chbmit/1.0.0/

Use it under PhysioNet's terms for that database, and cite it as PhysioNet asks. Put it in `data/raw/` so that you have `data/raw/chb01/chb01_01.edf ...`, `data/raw/chb01/chb01-summary.txt` and `data/raw/SHA256SUMS.txt`. The build checks every EDF against `SHA256SUMS.txt`. `data/` is ignored by git.

## Reproducing the results

Commands are run from the repository root. On 4 CPU cores the three Stage B experiments took roughly 30 hours of wall time in total, most of it for the fully connected graph ablation.

All scripts resolve paths relative to the repository root. The shell helpers accept optional `DATA_DIR`, `OUT_DIR`, `RAW_DIR` and `PYTHON` environment variables. In documents, logs and result files, `<PROJECT_ROOT>` stands for the folder that held the original project and `<DATA_DIR>` for the processed-feature folder used for the runs.

```bash
# 1. Build windows, labels, features and graphs per case (chb01-chb23); writes <case>_windows.npz and <case>_manifest.json
for c in chb01 chb02 ... chb23; do
  python scripts/build_subject.py --raw data/raw --case $c --out data_processed/stage_b
done

# 2. Apply the approved adaptation/validation/test split (writes data_processed/stage_b/revised_3x/)
python analysis/stage_b_revised_split.py data_processed/stage_b results/stage_b/step1_revised_counts.json

# 3. Stage B: one run per fold (0-21) and seed (0-2); one at a time if timings matter (E-3)
python scripts/stage_b_run.py --data data_processed/stage_b --out runs/stage_b --fold 0 --seed 0 --arch gat --graph threshold
#    ablations: --arch gcn --graph threshold   and   --arch gat --graph full
#    or all folds and seeds, resumable:  bash scripts/stage_b_driver.sh gat threshold

# 4. Aggregate, statistics, attribution, traceability
python analysis/stage_b_aggregate.py runs/stage_b/gat_threshold results/stage_b/main_gat_threshold.json
python analysis/stage_b_attribution.py data_processed/stage_b runs/stage_b/gat_threshold results/stage_b/attribution_gat_threshold.json
python analysis/verify_traceability.py
```

`scripts/build_subject.py` accepts `--max-seconds` so that long cases can be built in several calls; it caches per file. `bash scripts/device_build/run_queue.sh 3 chb02 chb03 ...` builds several cases in parallel (3 at a time on the build machine; 4 ran out of memory. The 4 h-file cases chb04, chb06, chb07, chb09 and chb23 were built one at a time with `run_long.sh`). The Stage A pilot is `scripts/pilot_within_subject_v4.py`.

Re-running with the same seeds and library versions on CPU should give the same run records apart from timings. That is how the noise check in `runs/stage_b/noise_check/` was made.

## Citation

If you use this reproduction, cite the original paper above and refer to this repository as an independent reproduction. A `CITATION.cff` can be added on request.

## License

The original reproduction code in this repository (`src/`, `scripts/`, `analysis/`, `tests/`, `configs/`) is released under the **MIT License** (see `LICENSE`).

The license does **not** cover, and this repository claims no ownership of:
- the published paper, its text, figures and results, which remain under the paper's own license and copyright (quotations in `docs/` are cited to the paper);
- the authors' thesis, which is not included; `docs/` refers to it only by paraphrase and section number;
- the original EPI_GRAPH implementation, which is not included;
- the CHB-MIT Scalp EEG Database, which is not included and must be obtained from PhysioNet under the terms stated there;
- third-party libraries listed in `requirements.txt`, which keep their own licenses.

No code from third parties is vendored in this repository. The filter in `src/epigraph/data/filtering.py` re-implements the published design rule of MNE-Python's default FIR filter and is tested against MNE (installed separately, BSD-3-Clause).
