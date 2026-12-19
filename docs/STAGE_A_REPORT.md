# Stage A final report: chb01

**FROZEN. Approved by the owner on 2026-12-15 as a preliminary chb01 milestone; frozen on 2026-12-17 for packaging. The body below is unchanged from the approved text and describes the state as at 2026-12-15 (Stage B had not started then; it has since been completed, see `STAGE_B_REPORT.md`). Results here stay labelled Preliminary.**

Version: final, 2026-12-15. Specification: `docs/METHODOLOGY_SPECIFICATION.md` v0.4. Earlier report revisions 1-5 are kept in `docs/archive/`.

Scope: CHB-MIT case chb01 only. No other patient was processed, and Stage B (LOPO, global model, S1-S4, ACAS) has not started. No original file in `<PROJECT_ROOT>` was changed, moved or deleted; all outputs are inside `EPI_GRAPH_reconstruction/`.

Result labels:
- **Published**: numbers from the paper.
- **Reproduced**: none yet.
- **Preliminary**: the within-subject chb01 pilot below. It is not the paper's protocol and is not comparable with any published number.
- **Simulated**: none.

---

## 1. Summary

- **Pipeline.** The preprocessing pipeline is built and tested: 29 unit tests pass, and the filter is identical to MNE's. It processed all 42 chb01 files, which all match PhysioNet's checksums.
- **Data after preprocessing.** chb01 yields 5 usable seizures, 2,180 pre-ictal windows and 26,244 inter-ictal windows (4 s each), with 12 features per node on 23 nodes.
- **Validation, stopping and checkpoints.** Validation, early stopping and checkpoint selection follow your decisions D-3, ES and O-8b (§2), and use adaptation data only.
- **Preliminary pilot.** A fresh GAT was trained on chb01's earlier seizures and tested on later ones (3 seeds):

| Measure | Result |
|---|---|
| Plain F1 | 0.196 |
| Class-balanced F1 | 0.781 |
| Sensitivity | 0.873 |
| Specificity | 0.639 |
| AUC | 0.772 |

  In plain terms, the pipeline learns something that carries over to later seizures, with many false alarms.
- **ACAS.** The selection procedure is specified (O-8 option A) but not yet run; it needs the global model from Stage B.

## 2. Decision log

| ID | Decision | Date |
|---|---|---|
| Patients | chb01-chb23 with chb01+chb21 as one subject (22 subjects); chb24 excluded | 2026-12-14 |
| O-1 to O-7 | 23 nodes; 4 s windows, no overlap; equal-third sub-bands; chronological target split; S3 = fine-tune on top-5 sub-graph; S4 = fine-tune all parameters from M_Global; CAPS ablation as U1-U4 | 2026-12-14 |
| Defaults | Six implementation assumptions provisionally accepted, labelled [ASSUMPTION-ACCEPTED] (spec §17) | 2026-12-14 |
| D-1 | Pre-ictal windows exclude each seizure and the 30 min after it | 2026-12-15 |
| D-2 | Window invalid if any raw channel is exactly constant for the whole 4 s; no 1 µV threshold | 2026-12-15 |
| D-3 | Validation option 2, class-balanced F1 selection, AUC and baseline eligibility, fallback | 2026-12-15 |
| ES | Early stopping on class-balanced validation loss, patience 10; best checkpoint saved | 2026-12-15 |
| O-8 | Option A: ACAS selects on validation data; final performance on untouched test data; option B rejected as leakage | 2026-12-15 |
| O-8b | Plain F1 for the 0.88 gate; class-balanced F1 reported alongside, clearly labelled | 2026-12-15 |

## 3. Final methodology for Stage A

### 3.1 Data and patient identification

- **Source.** `data/raw/chb01`: 42 EDF files and `chb01-summary.txt`. They are read in place and never modified. All 42 files match PhysioNet's `SHA256SUMS.txt`.
- **Timeline.** Each file's absolute time comes from the summary file's start and end times, with midnight roll-over handled. That gives 40.6 h recorded, including three short files: chb01_20 (44 min), chb01_26 (39 min) and chb01_27 (10 min).
- **Seizures.** chb01 has 7 seizures, all leading seizures (at least 30 min after the previous one ended).
- **chb21.** It is the same person recorded later. It is not touched in Stage A and joins chb01 only in the LOPO stage.

### 3.2 Channels

- **Channel set.** Every file has the same 23 bipolar derivations at 256 Hz, matched by name, including the duplicated T8-P8 (positions 15 and 23). All 23 are nodes (O-1), and no file was skipped.
- **Effect of the duplicate.** The two T8-P8 copies are identical signals, so every graph has at least that one edge.

### 3.3 Preprocessing

| Step | Setting | Source |
|---|---|---|
| Band-pass | 0.5-40 Hz zero-phase FIR (1,691 taps, Hamming, built exactly as MNE does; verified identical coefficients and output), per whole file | PAPER band; filter ASSUMPTION-ACCEPTED |
| Filter reach | 3.30 s each side; boundary gaps in §3.6 | ASSUMPTION-ACCEPTED |
| Windows | 4 s (1,024 samples), no overlap | OWNER O-2 |
| Pre-ictal | 30 min ending 5 min before a leading seizure; excludes any window overlapping a seizure or the 30 min after any seizure's offset; seizure dropped if under 50 % of its pre-ictal period remains | ASSUMPTION-ACCEPTED; post-ictal OWNER D-1 |
| Inter-ictal | at least 1 h from any seizure | ASSUMPTION-ACCEPTED |
| Validity | removed if any raw channel is exactly constant for the whole window (D-2), any filtered channel has std < 0.001 µV, or features/correlations are not finite | OWNER D-2 |

**chb01 outcome**

| Item | Value |
|---|---|
| Usable seizures | 5 of 7 (seizures 1, 3, 5, 6, 7 by time) |
| Seizures dropped by D-1 | Seizure 2 (1 % of pre-ictal left) and seizure 4 (41 % left) |
| Pre-ictal windows | 2,180 (2.4 h) |
| Inter-ictal windows | 26,244 (29.2 h) |
| Invalid windows removed | 10, all inter-ictal in chb01_42: 7 by the raw-constant rule alone, 3 by both rules |
| Low-amplitude windows kept | 4 (they vary normally) |

### 3.4 Features

- **Method.** Welch PSD per channel and window (Hann, 512-sample segments, 50 % overlap), integrated by the trapezoid rule over 12 equal-third sub-bands of delta, theta, alpha and beta (0.5-30 Hz), then log10.
- **Output.** Array of 28,424 × 23 × 12, all values finite.
- **Standardisation.** Z-score per feature using training statistics only. In the pilot these are the target's training part; in Stage B they will be the training subjects.
- **Sources.** Bands PAPER; sub-band edges OWNER O-3; Welch settings and standardisation ASSUMPTION-ACCEPTED.

### 3.5 Graphs

- **Edges.** Pearson correlation of the 23 filtered signals in each window; an edge wherever |r| > 0.70. Edges are undirected and binary, with no stored self-loops (PAPER Eq. 1-2).
- **chb01.** Edges per graph: mean 11.6, minimum 2, maximum 97. No graph is empty.

### 3.6 Target split, validation, stopping and selection

| Part | Rule | chb01 |
|---|---|---|
| Split time | First ceil(n/2) usable seizures go to adaptation, the rest to test; the split time lies between them (DEFAULT, spec §10.2) | Adaptation: seizures 1, 3, 5. Test: seizures 6, 7 |
| Training | Adaptation windows not in validation | 898 pre-ictal / 7,980 inter-ictal |
| Validation (option 2, D-3) | Pre-ictal of the last adaptation seizure, plus the chronologically last 20 % of adaptation inter-ictal windows | 448 / 1,994 |
| Test | After the split time; used once, after all choices are made | 834 / 16,266 (4.9 % pre-ictal) |
| Boundary gaps | A window is dropped if its span plus the 3.3 s filter reach comes within one window of a train/validation or adaptation/test boundary | 3 train/validation boundaries; 4 windows dropped |
| Disclosed non-chronology | Training windows recorded after the first validation window | 448 (seizure 3's pre-ictal period) |

**Stopping and selection**
- **Early stopping** uses class-balanced validation loss, patience 10, minimum improvement 1e-4.
- **Checkpoint selection** takes the best class-balanced validation F1 among eligible epochs. An epoch is eligible if validation AUC > 0.5 and its balanced F1 beats the "always pre-ictal" value of 0.667.
- **Fallback.** If no epoch is eligible, the subject is flagged "validation uninformative" and trained for a fixed number of epochs taken from M_Global's validation on the training subjects.
- **Test data** are never used for stopping, selection or thresholds.

### 3.7 ACAS strategy selection (O-8 option A, O-8b): specified, not yet run

1. **Zero-shot.** Compute P_initial = plain F1 of M_Global on the target's validation part. If P_initial ≥ 0.88, M_Global is deployed with no adaptation.
2. **Run all four strategies.** Otherwise, S1-S4 each run on the adaptation part with §3.6's stopping and selection. P_final(S) is the plain validation F1 of the selected checkpoint; cost(S) is wall-clock training time.
3. **Score and choose.** For strategies with P_final(S) ≥ 0.88, CAPS(S) = (P_final(S) - P_initial) / cost(S); otherwise CAPS = 0. S* is the highest CAPS. If no strategy reaches 0.88, S4 is used and flagged.
4. **Report on test.** The reported ACAS performance is the test performance of S* (or of M_Global), as plain F1, class-balanced F1, sensitivity, specificity and AUC. The test results of every strategy are reported too, but never used for any choice. Test-selected results are not produced.
5. **Limitation stated with every result.** The validation part is small and can be optimistic.

### 3.8 Models (checked, not yet trained in the paper's protocol)

- **GlobalGAT.** GATConv(12→64, 4 heads) → ELU → GATConv(256→64) → ELU → mean pool → 64-32-2 head, with dropout 0.6 and 22,562 parameters.
- **StudentGCN.** Used for S2.
- **Strategy preparation.** S1 trains the head only; S2 distils into the student with a frozen teacher; S3 builds the top-5 attention sub-graph; S4 fine-tunes everything.
- **Tests.** They confirm the shapes, that gradients flow, the per-strategy freezing, and that **the teacher model is never changed**. This fixes the original code's bug.

## 4. Tests

29 unit tests pass:
- 21 on preprocessing, split and selection;
- 6 on the models;
- 2 cross-checks against MNE.

The MNE comparison runs in the cloud environment, because MNE isn't installed on your computer; it uses the same code. The preprocessing tests also pass on your computer.

## 5. Results (Preliminary)

Design: within chb01 only, with a fresh GAT (no M_Global, not LOPO, not S1-S4), 3 seeds. Result file: `results/preliminary/chb01_pilot_v4.json`.

**Validation, at the selected epochs 7, 10 and 12**

| Measure | Range across seeds |
|---|---|
| Plain F1 | 0.70-0.75 |
| Class-balanced F1 | 0.90-0.92 |
| AUC | 0.90 |

**Test, at the natural ratio (4.9 % pre-ictal)**

| Measure | Mean ± sd |
|---|---|
| Plain F1 | 0.196 ± 0.004 |
| Class-balanced F1 | 0.781 ± 0.004 |
| Sensitivity | 0.873 ± 0.018 |
| Specificity | 0.639 ± 0.018 |
| AUC | 0.772 ± 0.004 |

**Saved checkpoints (not for Git):** `checkpoints/stage_a/chb01_pilot_v4_seed{0,1,2}_epoch{7,10,12}.pt`.

**History of pilot versions (all kept, none comparable with the paper)**

| Version | Change | Test result | Why superseded |
|---|---|---|---|
| v1 | 1 in 9 inter-ictal windows; last 20 % validation | F1 0.73 | Wrong class ratio; validation adjacent to training |
| v2 | D-1, D-3 block validation | F1 0.17 | Selection failed (see §6) |
| v3 | Option 2, balanced F1 selection | F1 0.195 | Stopping on plain loss |
| v4 | Balanced-loss stopping | F1 0.196, AUC 0.77 | This report |

## 6. Findings that matter for Stage B

- **State confound (hypothesis).**
  - What happened: with the D-3 block validation, any model trained on chb01's seizures 1 and 3 ranked a 04:00 inter-ictal stretch above seizure 5's real pre-ictal windows (AUC about 0). A plain logistic regression did the same.
  - What it suggests: the learned "pre-ictal" pattern (high slow-wave power, low beta) may partly reflect sleep depth or time of day.
  - What follows: time of day will be recorded for every window, and per-seizure results will be reported.
- **Plain F1 depends strongly on the class mix.** It was 0.70-0.75 on validation (18 % pre-ictal) but 0.20 on test (4.9 %). With the 0.88 gate in plain F1 (O-8b), many subjects may fail the gate on realistic test ratios. That would be a finding, not something to tune away.
- **The loss rises while F1 improves.** Validation loss (plain or balanced) bottoms out at epochs 1-2, because the model becomes over-confident on its errors. So training stops at about epoch 11-12.

## 7. Limitations

- **One subject only.** chb01 is a single case with 5 usable seizures, only 3 of them in adaptation. Nothing about the paper's results has been tested yet.
- **The pilot is not the paper's protocol** (no M_Global, LOPO, S1-S4 or ACAS). Its numbers say nothing about the published 0.65 zero-shot F1, the 0.89-0.95 strategy F1s or the 0.90 ACAS F1.
- **Option 2 validation** is not strictly chronological (448 training windows lie after validation data) and was optimistic in chb01 (validation AUC 0.90 against test AUC 0.77). ACAS choices made on it may not hold on test; this will be reported per subject.
- **Small validation sets.** Some subjects may have too few seizures for a validation part. The fallback and the flags are defined, but haven't been exercised yet.
- **Float16 transfer.** Features were moved from your computer to the cloud environment as float16, with a maximum error of 0.004 in log10 power.
- **Labelling assumptions.** Pre-ictal and inter-ictal definitions, Welch settings and sub-band edges are reproduction choices; the paper does not give them.
- **Times are not comparable.** Training times depend on hardware and cannot be compared with the paper's RTX workstation times.

## 8. Deviations from the published paper

| Topic | Paper | This reproduction | Why |
|---|---|---|---|
| Patients | 22 patients, not listed; Table 2 quotes whole-database totals (24 cases, 198 seizures) | chb01-chb23 with chb01+chb21 merged; chb24 excluded | Same subject in chb01/chb21; chb24 lacks times and demographics (OWNER) |
| Loss | Binary cross-entropy (Eq. 7) | 2-class cross-entropy | OWNER; mathematically equivalent role |
| Window length / step | "fixed-length sliding windows", values not given | 4 s, no overlap | OWNER O-2 (thesis value) |
| Sub-band edges | 3 sub-bands per band, edges not given | Equal thirds | OWNER O-3 |
| Pre-ictal / inter-ictal / post-ictal definitions | Not given | 30 min SOP, 5 min horizon, 30 min lead gap, 30 min post-ictal exclusion, 1 h inter-ictal buffer, 50 % coverage | ASSUMPTION-ACCEPTED, OWNER D-1 |
| Invalid windows | Not described | Raw-constant and flat checks | OWNER D-2 |
| Target split and validation | Not described for the target patient | Chronological split; option 2 validation with boundary gaps | OWNER O-4, D-3 |
| Checkpoint selection | "early stopping criterion on the validation F1" (p. 591) | Class-balanced validation F1 with AUC and baseline eligibility | OWNER D-3 |
| Early stopping | "validation-loss convergence" (p. 591) | Class-balanced validation loss, patience 10 | OWNER (ES) |
| ACAS evaluation data | "Evaluate(MGlobal, X new)", not specified | Validation for every choice, test for reporting | OWNER O-8 |
| Gate metric | F1 ≥ 0.88 | Plain F1 as in the paper, balanced F1 reported alongside | OWNER O-8b (follows paper) |
| CAPS formula | Eq. 9 prints "≥ 0"; text says ≥ τ_F1 | ≥ 0.88, as in the text | Spec §12 |
| S3 | "attention-salient electrode subgraph" | Fine-tune all parameters on the top-5 induced sub-graph | OWNER O-5 |
| S4 | "updated all parameters" / "full retraining" | Fine-tune all parameters from M_Global | OWNER O-6 |
| Duplicate channel | 23 nodes, not discussed | Both T8-P8 copies kept as nodes | OWNER O-1 |
| Filter design, Welch settings, standardisation | Not given | MNE-style FIR; Hann, 2 s, 50 %; log10, z-score on training data | ASSUMPTION-ACCEPTED |
| Classifier head, student, KD settings, epoch cap | Not given | From the original code (64-32-2 head; 32-hidden GCN; T = 3, α = 0.5; 100 epochs) | DEFAULT, approval needed before Stage B |

Separately from these method deviations, the Phase 1 audit found that the published F1 and cost values (Tables 3-4) are hard-coded constants in the original code, and the thesis calls them simulated (`docs/METHODOLOGY_DISCREPANCIES.md` Part 1). The reproduction will therefore produce new numbers, labelled Reproduced and kept apart from the Published ones.

## 9. Files

| Kind | Files |
|---|---|
| Preprocessing code | `src/epigraph/data/` (edf, channels, annotations, filtering, labels, features, graphs, split, validity) |
| Training and model code | `src/epigraph/training/selection.py`, `src/epigraph/models/` |
| Scripts | `scripts/build_subject.py`, `scripts/pilot_within_subject_v4.py` (v1-v3 kept) |
| Analysis | `analysis/inspect_low_power.py`, `analysis/validation_study.py`, `analysis/timeline.py` |
| Builds (not for Git) | `data_processed/` (first build), `r2_d1d3/`, `r3_d2/` (current) |
| Results | `results/stage_a/` (low-power windows, validation study), `results/preliminary/` (pilots v1-v4) |
| Checkpoints | `checkpoints/stage_a/` |
| Documents | spec v0.4, `CHANGELOG.md`, `.gitignore` |

## 10. Approval needed

1. **Approve Stage A** as described in this report.
2. **Before Stage B**, decide the remaining [DEFAULT] items in spec §17:
   - head and student sizes, KD settings, epoch cap;
   - how M_Global's 3 validation subjects are chosen;
   - the split-point rule;
   - statistics additions (Wilcoxon and Holm correction);
   - attribution aggregation and the CAPS interpretation rule;
   - seed values.
3. **Next step after approval:** build the other 22 cases, chb02-chb23 (chb21 is merged with chb01 into subject 1) with the same script, and report per-case counts before any training.
