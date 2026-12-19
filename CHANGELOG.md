# Change log: EPI_GRAPH_reconstruction

All work happens in this folder. Files outside it in `<PROJECT_ROOT>` are not modified.

## 2026-12-14
- Created this working folder.
- Added `docs/METHODOLOGY_SPECIFICATION.md`, `docs/METHODOLOGY_DISCREPANCIES.md`, `docs/STAGE_A_PLAN.md` (drafts v0.1).
- No code written. No original files changed, moved or deleted.

## 2026-12-14 (v0.2)
- Owner decisions recorded: paper is primary; LOPO; 0.5-40 Hz; paper's Welch PSD features; 2-class cross-entropy; S4 per paper.
- Spec rewritten as v0.2 with proposed values for every item the paper leaves open, and 7 open items (O-1 to O-7).
- Added `analysis/timeline.py` (read-only analysis of CHB-MIT summary files: seizures, leading seizures, inter-ictal hours per case).
- No pipeline code written. No original files changed.

## 2026-12-14 (v0.3)
- Owner decisions recorded: O-1 23 nodes; O-2 4 s windows, no overlap; O-3 equal-third sub-bands; O-4 chronological target split; O-5 S3 fine-tuned on the top-5 sub-graph; O-6 S4 fine-tunes all parameters from M_Global; O-7 CAPS ablation included (four uniform-strategy variants); chb01+chb21 one subject, chb24 excluded.
- `docs/METHODOLOGY_SPECIFICATION.md` rewritten as v0.3 with source labels PAPER / PAPER+CODE / THESIS / DATASET / OWNER / DEFAULT. v0.2 archived in `docs/archive/`.
- Added `docs/OPEN_ITEMS_EVIDENCE.md` (evidence for each open item).
- No pipeline code written. No original files changed.

## 2026-12-14 (Stage A, chb01 only)
- Added preprocessing code `src/epigraph/data/` (EDF reader, channels, annotations, MNE-identical zero-phase FIR, labels, Welch features, graphs, chronological split), `scripts/build_subject.py`, `configs/stage_a.json`.
- Added models `src/epigraph/models/` (GlobalGAT, StudentGCN, S1-S4 preparation, KD loss, S3 salience/sub-graph) and `scripts/pilot_within_subject.py`.
- Tests: `tests/test_pipeline.py` (16), `tests/test_against_mne.py` (2), `tests/test_models.py` (6); all pass.
- Fixed during Stage A: filter design now identical to MNE; pre-ictal windows overlapping a seizure are excluded; build resumes from per-file cache.
- Built chb01: `data_processed/chb01_windows.npz`, `chb01_manifest.json` (not for Git). Preliminary pilot: `results/preliminary/chb01_pilot.json`.
- Report: `docs/STAGE_A_REPORT.md`. Open: D-1 post-ictal length, D-2 flat-signal threshold, D-3 validation rule, O-8.
- No other patient processed. No original files changed.

## 2026-12-15
- Owner decision D-1: pre-ictal windows exclude each seizure and the 30 min after it; coverage rule applied after the exclusion. Implemented in `labels.py` (`postictal_s`), config, spec §5/§17; tests updated (17 pass). chb01 now has 5 usable seizures (2 and 4 dropped). chb01 not yet rebuilt (waiting on D-2, D-3).
- D-2 (owner): flat threshold not changed. Added `analysis/inspect_low_power.py`; evidence in `results/stage_a/chb01_low_power_windows.json` and report §5a. Build now records `raw_constant_channels` per window (diagnostic only, nothing removed).
- D-3 (owner principles): `split.assign_parts_v2` (chronological validation block from adaptation data only, boundary gap = one window + filter reach); spec §10.2 updated; test added (18 preprocessing tests pass).
- chb01 rebuilt into `data_processed/r2_d1d3/` (first build kept). Pilot re-run on all windows: `results/preliminary/chb01_pilot_r2.json` (first pilot result kept). Report revision 2; revision 1 archived.
- D-2 approved: raw-constant check (`src/epigraph/data/validity.py`, test added; 19 preprocessing tests pass). chb01 rebuilt into `data_processed/r3_d2/` (10 invalid windows removed, all inter-ictal). Earlier builds kept.
- D-3 study on adaptation data only (`analysis/validation_study.py`, `results/stage_a/chb01_validation_study.json`); test part not used. Report revision 3; revision 2 archived.
- D-3 approved (option 2 + class-balanced F1 + eligibility checks + fallback): `split.assign_parts_v3`, `src/epigraph/training/selection.py`, tests (21 preprocessing/selection tests pass). Build script now records the option 2 split (`split_d3_option2`); chb01 not re-built for this (features unchanged).
- Pilot v3 (`scripts/pilot_within_subject_v3.py`, `results/preliminary/chb01_pilot_v3.json`); earlier pilot results kept. Report revision 4; revision 3 archived.
- Owner approved early stopping on class-balanced validation loss (patience 10): `scripts/pilot_within_subject_v4.py`, spec §9; pilot v4 result `results/preliminary/chb01_pilot_v4.json`; selected checkpoints saved in `checkpoints/stage_a/` (not for Git). Earlier results kept.
- Report revision 5: §7c (pilot v4) and §12 (full O-8 description, options, recommendation; not decided). Revision 4 archived.
- O-8 decided by owner: option A (ACAS selection on validation, final performance on untouched test; option B rejected); O-8b: plain F1 for the 0.88 gate, class-balanced F1 reported alongside. Spec updated to v0.4 (v0.3 archived).
- Complete final Stage A report written (`docs/STAGE_A_REPORT.md`); revision 5 archived. Stage B not started.
- Owner approved Stage A as a preliminary single-patient milestone (chb01); results stay labelled Preliminary.
- Added `docs/STAGE_B_OPEN_DECISIONS.md` (B-1 to B-7, proposals only) and `analysis/seizure_counts.py` (summary files only, no EEG read; output `results/stage_a/usable_seizures_summary_only.json`). Stage B not started.
- B-5 approved by owner (split rule; chb11/chb19 kept with fallback and flagged; 9 one-test-seizure subjects kept with limitation; per-subject metrics incl. false alarms/h). Spec §10.2 and decisions doc updated. Stage B on hold.
- B-1 approved: code-derived teacher head and student (labelled [ASSUMPTION]).
- B-2 approved: T=3, 0.5 x T^2 x KL + 0.5 x CE (T^2 scaling explicit), frozen teacher, random student, labelled adaptation windows only; recorded as assumptions.
- B-3 approved: epoch cap 100 for all, per-run stop/convergence logging, non-converged cap hits flagged; recorded as assumption.
- B-4 approved: 3 held-out validation subjects per fold, seed = fold number; recorded as assumption.
- B-6 approved: paper tests plus Wilcoxon, Holm and 95% CI as labelled additions.
- B-7 approved: run seeds 0,1,2, splits fixed, deterministic mode. All Stage B decisions B-1..B-7 approved; Stage B not started.
- Stage B step 1 (build only, no training): chb01-chb23 built into `data_processed/stage_b/` (per-case manifests, `results/stage_b/step1_counts.json`, `docs/STAGE_B_STEP1_COUNTS.md`). chb01 rebuild identical to r3_d2. Memory/speed-only code changes: channel-wise filtering and chunked features in `build_subject.py`, cached skips/checksums, signal-wise `edf.py` (bitwise identical on 4 files; previous reader kept in `analysis/_edf_previous_for_equivalence.py`); chb04 per-file cache carried over to the new cache key with a note. New scripts: `scripts/run_builds.sh`, `run_queue.sh`, `run_long.sh`, `analysis/stage_b_counts.py`. Four open data issues (3.1-3.4) raised; nothing decided.
- Owner decisions 3.1-3.4 applied (no training): usable seizures counted on saved windows (109 -> 107), recall-only handling for subjects without inter-ictal test data, chb23 flagged, chb01 adaptation / chb21 cross-session test. `split.assign_parts_v3` gains `all_adaptation` (test added, 22 pipeline tests pass); `analysis/stage_b_revised_split.py` writes `results/stage_b/step1_revised_counts.json` and new part arrays in `data_processed/stage_b/revised_3x/` (step 1 builds unchanged). New `docs/STAGE_B_DATA_ACCOUNTING.md`; spec v0.5 (v0.4 archived). Found: chb13 now has no inter-ictal test windows (18 subjects in the 0.88 average). Open: R-1 (minimum validation size, chb23), R-2 (ACAS without usable validation), R-3 (confirm chb13).
- R-1 approved: target validation with fewer than 100 windows of either class is insufficient and uses the existing fixed-epoch fallback (chb23 only). R-2 written up (ACAS for subjects without usable validation); R-3 open.
- Owner confirmed revised accounting, chb13 recall-only and the 18-subject 0.88 average (R-3). R-1 reopened: the earlier 100-window choice is provisional and not applied; analysis added as STAGE_B_DATA_ACCOUNTING.md §8 (per-subject validation counts, estimation and gate bounds, effects). Correction: a chance-level model rarely passes the eligibility checks; the issues are metric noise and a trivially passable plain-F1 gate.
- R-1 approved: N_min = 123 inter-ictal validation windows (fallback below; 123-384 flagged; >=385 recommended); chb23 fallback, chb08 flagged. Fallback epoch count written up as F-1 (§9): no value exists before M_Global is trained; readings A (E_global) and B (pseudo-target calibration on M_Global's validation subjects) described, none applied.
- F-1 approved: fallback epoch count = median selected epoch of each strategy on M_Global's 3 held-out validation subjects as pseudo-targets (per fold, seed, strategy; no target data).
- R-2 approved: ACAS gate not evaluable for chb11, chb19, chb23 -> S4 by Algorithm 1 default with calibrated fixed epochs, flagged. All Stage B data/selection decisions recorded; training not started.
- E-1 approved (attribution aggregation as proposed; foci comparison limited to the paper's Fp1/Fp2/F7 claim; alignment with clinical foci reported as untestable on CHB-MIT).
- E-2 approved (shape-matched GCN 12-256-64, 21,922 params; zero-shot + S1/S2/S4; S3 n/a; no ACAS for GCN).
- E-3 approved (timing from model creation through the early-stopping epoch incl. patience; sequential runs, 4 threads; 3 seeds + noise check; hardware/software logged; CPU minutes not comparable to paper GPU minutes).
- E-4 approved (median of usable stand-ins, count recorded, 1 flagged; none usable -> halt for owner). All E-1..E-4 approved; owner authorised Stage B training under the settled specification.

## 2026-12-16 — Stage B main runs; decision M-1
- All 23 cases transferred to the cloud container and SHA-verified. Driver `scripts/stage_b_driver.sh` (sequential, seed-major, resumable).
- First 3 real runs (folds 0-2, seed 0): M_Global had no eligible epoch; code had kept the last epoch (unapproved). Runs paused and moved to `runs/stage_b/_superseded_M1_last_epoch/` (kept, not used).
- M-1 APPROVED (option A): if M_Global has no eligible epoch, use the lowest class-balanced validation loss epoch; flagged. Implemented in `train_run(m1_best_loss_fallback=True)`, global model only. `stage_b_run.py` now also logs raw CAPS with `meets_gate` (selection unchanged). Main runs restarted from scratch.
- 2026-12-16: 66 main GAT runs done; GCN ablation (66) done; E-3 noise check (fold 1 x3) done; E-1 attribution done. Aggregation `analysis/stage_b_aggregate.py` (adds U1-U4 per-arm gate means), attribution `analysis/stage_b_attribution.py`. Draft report `docs/STAGE_B_REPORT.md`, interim table `results/stage_b/MAIN_RESULTS_INTERIM.md` (all REPRODUCED). Open: H-1 (halted runs in 0.88 average), fully connected graph ablation (running, ~12 min/run).
- 2026-12-17: fully connected graph ablation done (66 runs, `runs/stage_b/gat_full/`, `results/stage_b/ablation_gat_full.json`); report §4b added. No threshold-vs-full difference detected. Only H-1 remains open.
- 2026-12-17: H-1 APPROVED (option C). Headline 0.231 (n = 17, chb07 excluded, 47 of 54 ACAS runs completed); sensitivity 0.184 (n = 18, all 7 halted gate-subject ACAS runs set to 0 for that calculation only). Report §2 rewritten: halt cause (methodological, E-4 rule; no computational failure), retained partial results, non-equivalence of the two averages. Report status: complete, awaiting owner review.
- 2026-12-17: owner confirmed option B zeros all 7 halted runs (0.184) and headline 0.231. Report §2.6 added: explicit aggregation steps and per-subject, per-seed table with completed-seed denominators (47 of 54).

## 2026-12-17: Final packaging (owner approval of Stage B report and aggregation)
- Stage A and Stage B reports marked FINAL/FROZEN (status lines only; no content change).
- Added docs/DECISION_LOG.md, docs/CODE_AUDIT_FINAL.md (no code changed), docs/TRACEABILITY.md, analysis/verify_traceability.py, results/TRACEABILITY.json (33/33 reported values match the run records).
- Preserved device records: logs/device_build/ (build logs), results/stage_b/step1_*.json, results/stage_b/manifests/ (23 data manifests), results/stage_a/usable_seizures_summary_only.json, scripts/device_build/.
- docs/FROZEN_MANIFEST.sha256: SHA-256 of every file of the working copy (incl. checkpoints) at freeze time.
- Release candidate assembled in release/EPI_GRAPH-reproduction/ (no data, no checkpoints, no license). Not published.

## 2026-12-17: Package revisions requested by the owner
- STAGE_B_REPORT.md revision 1: halted-run disclosures added (chb13: 2 halted ACAS runs, recall 0.92 from seed 0 only; full-graph ablation: 5 halted ACAS runs listed with per-subject table) in §2.4, §2.5, §4b and §7. No experimental value changed. Pre-revision text is recoverable from the hash in docs/FROZEN_MANIFEST.sha256 (superseded) and docs/archive/STAGE_B_REPORT_frozen_pre_r1.md.
- Release copy: machine-specific paths replaced by <PROJECT_ROOT>/<DATA_DIR>; orchestration shell scripts made repository-relative (logic unchanged; no Python code changed); MIT License added for the reproduction code with a scope notice.

- Release copy only (owner decision 2026-12-17, "keep facts, paraphrase thesis"): verbatim quotations from the unpublished thesis in docs/ were replaced by short paraphrases with section references. Findings about the original code are unchanged. The working copy's documents are not modified.

## Revision 2 (2026-12-17)

Documentation

* Expanded the README's validation and model-selection description to document target validation, global model validation, checkpoint eligibility, early stopping, fallback calibration and ACAS selection.
* Corrected the 0.88 achievement denominators to distinguish the headline calculation (0 of 17 subjects) from the sensitivity calculation (0 of 18 subjects).
* Added historical-status banners to earlier decision documents and clarified superseded recommendations.
* Updated the Stage B results summary to identify final values and distinguish recall-only results from F1 results.
* Updated the Stage B report and traceability documentation to use consistent denominators.
* Added a note to the methodology specification (§9, model-selection row) clarifying that the earlier fallback wording is superseded by the F-1/E-4 decision.

No changes to source code, experimental methods, run records or numerical results.
