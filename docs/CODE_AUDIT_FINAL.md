# Final code audit against the approved methodology

Date: 2026-12-17. Scope: `src/epigraph/`, `scripts/`, `analysis/` in the reconstruction working copy. Reference: `METHODOLOGY_SPECIFICATION.md` v0.5 and `DECISION_LOG.md`.

**No code was changed during this audit.** Where the code differs from a document, the difference is recorded here and nothing is edited, so that the code that produced the results is the code that is published.

The test suite was run before packaging: **30 tests pass** (`tests/test_against_mne.py`, `tests/test_models.py`, `tests/test_pipeline.py`).

The code on the owner's computer (data build) and the code in the cloud container (Stage B training) were compared by SHA-256: every file present in both places is identical. Container-only files: Stage B pipeline, run, driver, aggregation and attribution scripts. Device-only files: the three build helper scripts, now copied to `scripts/device_build/`.

## 1. Data pipeline

| Approved item | Where in code | Matches? |
|---|---|---|
| 0.5-40 Hz zero-phase FIR (MNE default firwin/Hamming) | `src/epigraph/data/filtering.py` | Yes; `tests/test_against_mne.py` checks equality with MNE |
| 23 bipolar nodes incl. duplicated T8-P8 (O-1) | `data/channels.py` | Yes |
| 4 s windows, no overlap (O-2) | `scripts/build_subject.py` config `window_s 4.0, step_s 4.0` | Yes (also recorded in every manifest) |
| 12 Welch features, equal-third sub-bands (O-3) | `data/features.py`: Hann, nperseg 512, noverlap 256, trapezoid integration, log10 | Yes. Welch settings are `[ASSUMPTION-ACCEPTED]` |
| Graph edge if \|r\| > 0.70 | `data/graphs.py` (`FC_THRESHOLD = 0.70`) | Yes |
| Pre-ictal 30 min, SPH 5 min, lead gap 30 min, inter-ictal buffer 1 h, coverage >= 0.5 | `data/labels.py` `LabelParams` | Yes |
| D-1 post-ictal exclusion 30 min | `data/labels.py` `postictal_s` | Yes |
| D-2 raw-constant window rejection | `data/validity.py` | Yes. See note A |
| 3.1 usable seizure >= 225 of 450 pre-ictal windows | `analysis/stage_b_revised_split.py` | Yes |
| B-5 ceil(n/2) adaptation seizures; D-3 option 2 validation (last adaptation seizure's pre-ictal + last 20 % of adaptation inter-ictal, gaps) | `data/split.py` `assign_parts_v3` (`val_fraction=0.2`), applied by `analysis/stage_b_revised_split.py` | Yes |
| 3.4 chb01 adaptation, chb21 test only | `analysis/stage_b_revised_split.py`; `stage_b/pipeline.py` `CASES`, `SUBJECT_NAME` | Yes |
| 22 subjects, chb24 excluded | `stage_b/pipeline.py` `CASES` | Yes |

## 2. Models

| Approved item | Where in code | Matches? |
|---|---|---|
| M_Global GAT: GATConv 12->64x4, 256->64, ELU, mean pool, dropout 0.6; head 64-32-2 (B-1, code-derived) | `models/gnn.py` `GlobalGAT` | Yes, 22,562 parameters |
| S2 student GCN 12-32-32 + head (B-1) | `models/gnn.py` `StudentGCN` | Yes, 2,034 parameters. Dropout 0.4 is code-derived and labelled as an assumption |
| E-2 ablation GCN 12->256->64, head 64-32-2 | `stage_b/pipeline.py` `GlobalGCN` | Yes, 21,922 parameters |
| B-2 KD: T = 3, 0.5·T²·KL + 0.5·CE, frozen teacher | `models/strategies.py` `kd_loss`; teacher frozen in `pipeline.run_strategy` | Yes |

## 3. Training, selection and adaptation

| Approved item | Where in code | Matches? |
|---|---|---|
| Adam lr 1e-3, batch 64, balanced sampling per epoch | `stage_b/pipeline.py` `LR`, `BATCH`, `train_run` | Yes |
| B-3 cap 100, patience 10 on class-balanced val loss, min delta 1e-4; stop cause, best epoch, convergence logged; non-converged cap hits flagged | `pipeline.py` `CAP`, `PATIENCE`, `MIN_DELTA`, `train_run` record | Yes |
| D-3/ES checkpoint = best balanced F1 among eligible epochs (AUC > 0.5 and better than always-pre-ictal) | `training/selection.py` `select_checkpoint`, `trivial_balanced_f1` | Yes. See note B |
| M-1 M_Global without eligible epoch -> lowest balanced val loss epoch, flagged | `pipeline.train_run(m1_best_loss_fallback=True)`, called only for M_Global in `scripts/stage_b_run.py` | Yes |
| B-4 3 validation subjects per fold, seed = fold | `pipeline.fold_validation_subjects` (`default_rng(fold)`) | Yes |
| Feature standardisation from training subjects only | `scripts/stage_b_run.py` (`Standardiser` on the 18 training subjects) | Yes; no target or validation-subject data used |
| S1 freeze encoder, train head | `pipeline.run_strategy` | Yes |
| S3 top-5 salience (layer-2 attention received, adaptation-train graphs), fine-tune all on induced subgraph (O-5) | `pipeline.salience_top5`, `run_strategy` | Yes. See note C |
| S4 fine-tune all parameters (O-6) | `pipeline.run_strategy` | Yes |
| R-1 N_min 123 validation inter-ictal windows | `pipeline.N_MIN_VAL_INTER`, `Subject.validation_usable` | Yes |
| F-1/E-4 fallback: median best epoch over usable pseudo-targets; 1 usable flagged; 0 usable -> halt, nothing substituted | `scripts/stage_b_run.py` `calibrate` | Yes. Halted strategies are written to the run JSON with status `halted`, the reason and the calibration record |
| R-2 not evaluable -> S4, flagged | `scripts/stage_b_run.py` ACAS block | Yes |
| O-8 option A, O-8b plain F1, gate 0.88, CAPS = ΔF1/cost among strategies meeting the gate, S4 default | `scripts/stage_b_run.py` ACAS block | Yes. Test metrics are recorded for every model but no selection or ACAS step reads them |
| B-7 seeds 0-2, deterministic algorithms, 4 threads | `scripts/stage_b_run.py` `main` | Yes |
| E-3 timing from model creation incl. patience epochs | `pipeline.run_strategy` (`t0` before model creation) | Yes |

## 4. Analysis

| Approved item | Where in code | Matches? |
|---|---|---|
| H-1 headline (completed seeds, subjects with >= 1 completed seed) and sensitivity (halted = 0) | `analysis/stage_b_aggregate.py` | Yes; numbers re-checked in `TRACEABILITY.md` |
| B-6 Shapiro-Wilk, paired t, Wilcoxon, Holm, 95 % CI | `analysis/stage_b_aggregate.py` | Yes |
| E-1 attribution normalisation and averaging | `analysis/stage_b_attribution.py` | Yes |

## 5. Notes (documented, not changed)

**A. Additional numerical validity checks.** `scripts/build_subject.py` also rejects a window if a filtered channel has standard deviation below 0.001 µV (`filtered_flat`) or if a feature or correlation is not finite. Over all 23 manifests these two checks rejected **no window that the approved raw-constant check had not already rejected** (raw-constant 618, filtered-flat 553, non-finite 0, total invalid 618). They therefore do not change any count or result. The specification lists "NaN/Inf, flat channels" as validity checks (§5).

**B. Stale docstring in `training/selection.py`.** The module docstring says the fallback epoch count is "taken from M_Global's own validation". The approved and implemented rule is F-1 (pseudo-target calibration, in `scripts/stage_b_run.py`). Only the comment is out of date; the behaviour follows F-1.

**C. Two implementations of S1-S4.** `models/strategies.py` (`prepare_s1` ... `prepare_s4`, `node_salience`) was used in Stage A tests. Stage B uses its own equivalent implementation in `stage_b/pipeline.py` (`run_strategy`, `salience_top5`) for speed. The Stage B results come from `pipeline.py`. `models/strategies.py` is kept because `kd_loss` is imported from it and the tests use it.

**D. Manifest `spec_version`.** Data manifests record `spec_version: "0.3"`, the version current when the build code was written. Their `config` block matches spec v0.5 for every data item. This is cosmetic and was left as is.

**E. Machine-specific paths (release copy).** The run and build orchestration scripts (`scripts/stage_b_driver.sh`, `stage_b_queue.sh`, `stage_b_queue2.sh`, `scripts/device_build/*.sh`) originally contained the absolute paths of the machines used for the runs. In this release they resolve paths relative to the repository root, with optional `DATA_DIR`, `OUT_DIR`, `RAW_DIR` and `PYTHON` overrides. Their loop order, arguments and skip/resume logic are unchanged, and no Python code was changed. In documents, logs and result files, absolute machine paths were replaced by `<PROJECT_ROOT>` (the folder that held the original project) and `<DATA_DIR>` (the processed-feature folder). No value was changed. The working copy keeps the scripts and files exactly as run, and its hashes are in `docs/FROZEN_MANIFEST.sha256`.

## 6. Conclusion

Every approved decision has a matching implementation. No discrepancy was found that changes a reported number. The notes above are disclosed in the release instead of being edited away.
