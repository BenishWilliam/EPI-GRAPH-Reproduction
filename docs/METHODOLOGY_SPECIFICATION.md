# EPI-GRAPH Reproduction Specification

**Version 0.5 (2026-12-15).** Adds the owner's Stage B data decisions 3.1-3.4 (§10.3, §17; details in `docs/STAGE_B_DATA_ACCOUNTING.md`). v0.4 added D-1, D-2, D-3, early stopping, O-8 and O-8b. Earlier versions are kept in `docs/archive/`.
Stage A code exists for chb01 only. The original files in `<PROJECT_ROOT>` are untouched; all work happens in `EPI_GRAPH_reconstruction/`.

## 0. How to read this document

Every setting carries one source label. The labels are kept separate on purpose, so that nobody can mistake a reconstruction choice for part of the published method.

| Label | Meaning |
|---|---|
| **[PAPER]** | Stated in the published paper. Page numbers are journal pages (582-597) |
| **[PAPER+CODE]** | Stated in the paper and also confirmed by the original implementation |
| **[THESIS]** | The paper is silent; the value comes from the final thesis (`Revised/EPI-GRAPH(Thesis_Final).docx`) and does not contradict the paper |
| **[DATASET]** | A fact about CHB-MIT from PhysioNet documentation or the dataset's own files |
| **[OWNER]** | Decided by the project owner (2026-12-14 or 2026-12-15) where the paper is silent or ambiguous. Not part of the published method |
| **[ASSUMPTION-ACCEPTED]** | Implementation assumption (not in paper or thesis) proposed by the reproducer and **provisionally accepted by the owner on 2026-12-14**. It is an assumption of this reproduction, **not** confirmed original methodology |
| **[DEFAULT]** | Implementation assumption the paper and thesis leave open, proposed with a justification and **not yet approved** (needed from Stage B on; listed in §17) |

Published paper: B. William, M. Munwer, R. Haider, A. Rauf, M. Hussain, "EPI-GRAPH: An Adaptive and Explainable Graph Neural Network Framework for Personalized Epileptic Seizure Prediction Using EEG Signals", *The Asian Bulletin of Big Data Management* 6(1):582-597, 2026, doi:10.62019/grjjx660.

Results produced by this reproduction will always be labelled **Reproduced**, kept apart from **Published** numbers, and never adjusted towards them. Evidence for each decision: `docs/OPEN_ITEMS_EVIDENCE.md`. Conflicts between paper, thesis and code: `docs/METHODOLOGY_DISCREPANCIES.md`.

---

## 1. Task

| Setting | Value | Source |
|---|---|---|
| Problem | Seizure **prediction**: classify each EEG window as pre-ictal (1) or inter-ictal (0) | [PAPER] p. 588, Table I |
| Primary metric | **Plain F1** of the pre-ictal class (unweighted, at the natural class ratio of the data it is computed on) | [PAPER] p. 591 §E |
| Additional metric | **Class-balanced F1** (each class weighted 0.5), always reported next to plain F1 and always named as such; never substituted for plain F1 in the 0.88 gate | [OWNER] O-8b, 2026-12-15 |
| Clinical viability threshold | tau_F1 = 0.88 | [PAPER] p. 588-589 |

## 2. Data and patient selection

| Setting | Value | Source |
|---|---|---|
| Dataset | CHB-MIT Scalp EEG Database (PhysioNet), Open Data Commons Attribution v1.0 | [PAPER] p. 590; licence [DATASET] |
| Subjects | **22 subjects = cases chb01-chb23, with chb01 and chb21 treated as one subject** | [OWNER] |
| Reason | chb01 and chb21 are the same female subject, chb21 recorded 1.5 years later. chb01-chb23 are 23 cases from 22 subjects, 5 male and 17 female | [DATASET] PhysioNet; `SUBJECT-INFO`. Matches [PAPER] Table 2 "22 pediatric patients (5 male, 17 female)" |
| chb24 | **Excluded** | [OWNER] |
| Reason | chb24 was added to the database later, has no entry in `SUBJECT-INFO`, and its summary file has no recording start/end times (and lists 12 of its 22 files), so pre-ictal periods cannot be located across files | [DATASET] |
| Note | Paper Table 2's "198 seizures" and "24 cases" describe the whole database (198 = 182 in chb01-chb23 + 16 in chb24). The paper does not list the cases it used | [DATASET], counted from summary files |
| Raw data handling | Read in place from `..\data\raw` (read-only); never copied into the repository | project rule |

## 3. Channels

| Setting | Value | Source |
|---|---|---|
| Number of nodes | **23** | [PAPER] p. 586, Table I, Table 2; [OWNER] (O-1) |
| Node identity | The 23 CHB-MIT bipolar derivations, in this order: FP1-F7, F7-T7, T7-P7, P7-O1, FP1-F3, F3-C3, C3-P3, P3-O1, FP2-F4, F4-C4, C4-P4, P4-O2, FP2-F8, F8-T8, T8-P8, P8-O2, FZ-CZ, CZ-PZ, P7-T7, T7-FT9, FT9-FT10, FT10-T8, T8-P8 | [DATASET] channel list; confirmed by the original 23-node pipeline (`code/01_data_pipeline.py`, checked in `chb01_01_graphs.pt`) |
| Duplicate T8-P8 | Kept as two nodes (identical signals, so a permanent edge between them). Documented as a property of the dataset | [OWNER] (O-1) |
| Channel matching | By name, not by position. EDF readers that rename duplicates (e.g. `T8-P8-0`, `T8-P8-1`) are handled explicitly; the original main pipeline lost this channel because of such renaming | [ASSUMPTION-ACCEPTED] |
| Files lacking any of the 23 derivations | Skipped and counted; no imputation | [ASSUMPTION-ACCEPTED] |
| Non-EEG / dummy signals (ECG, VNS, "-") | Ignored | [DATASET] |

## 4. Preprocessing

| Setting | Value | Source |
|---|---|---|
| Sampling rate | 256 Hz, no resampling | [PAPER] Table 2 |
| Band-pass | 0.5-40 Hz | [PAPER] p. 591 §B; [OWNER] |
| Filter design | Zero-phase FIR (MNE default design), applied to each whole EDF file before windowing | [ASSUMPTION-ACCEPTED] |
| Leakage control for the non-causal filter | A zero-phase filter uses samples up to half its length (L/2) before **and after** each point. (1) Files are filtered separately, so nothing leaks across recordings. (2) The exact L is computed from the filter and logged (expected about 6.6 s for a 0.5 Hz high-pass transition, so L/2 of about 3.3 s). (3) At every chronological boundary inside a file (adaptation/validation and adaptation/test split times, §10.2), windows whose filter support crosses the boundary are dropped: a guard band of ceil(L/2) rounded up to whole windows (expected 1 window = 4 s) on each side. (4) Pre-ictal windows end 5 min before onset and inter-ictal windows are at least 1 h from seizures, so no ictal samples can enter a labelled window through the filter. (5) A unit test checks that the guard band is applied | [ASSUMPTION-ACCEPTED] for the filter; guard band added in v0.3 final at the owner's request |
| Notch | Not applied (60 Hz lies outside the pass-band) | [ASSUMPTION-ACCEPTED] |
| Raw-signal normalisation | None (Pearson r is scale-invariant; features are standardised in §6) | [ASSUMPTION-ACCEPTED] |

## 5. Windows and labels

| Setting | Value | Source |
|---|---|---|
| Window length | **4 s** (1,024 samples) | [OWNER] (O-2), value from [THESIS]; paper says only "fixed-length sliding windows" (p. 591) |
| Step | **4 s, no overlap** | [OWNER] (O-2); matches all original implementations, none of which overlap |
| Leading seizures | A seizure that starts less than 30 min after the previous seizure ended is not a separate prediction target | [ASSUMPTION-ACCEPTED] (Truong et al. 2018) |
| Pre-ictal | The 30 min ending 5 min before a leading seizure's onset (seizure occurrence period 30 min, prediction horizon 5 min) | [ASSUMPTION-ACCEPTED] (Maiwald et al. 2004; Truong et al. 2018) |
| Inter-ictal | Windows at least 1 h from any seizure (before onset or after offset); a 4 h sensitivity analysis is reported separately on the subjects that remain eligible | [ASSUMPTION-ACCEPTED]. 4 h as primary would leave chb12 with no inter-ictal data (measured) |
| Excluded | Ictal, post-ictal, the 5 min horizon, and any window that is neither pre-ictal nor inter-ictal | [ASSUMPTION-ACCEPTED] |
| Post-ictal exclusion | No pre-ictal window may overlap any seizure or the 30 min after its offset; the 50 % coverage rule is applied to what remains (chb01: seizures 2 and 4 dropped, 5 of 7 usable) | [OWNER] D-1, 2026-12-15 |
| Leading seizure with less than 50 % of its pre-ictal period recorded | Dropped and counted | [ASSUMPTION-ACCEPTED] |
| Cross-file timing | Absolute time from the file start/end times in each `chbXX-summary.txt` (handles seizures early in a file and gaps between files) | [DATASET] |
| Validity checks per window | NaN/Inf, flat channels, all-zero features; failing windows removed and counted | [OWNER] (Stage A instructions) |
| Raw-constant check | A window is invalid if at least one raw (unfiltered) EEG channel is exactly constant (all 1,024 samples identical) for the whole 4 s window. No amplitude threshold; low-amplitude varying signals are kept. The earlier filtered-signal check (std < 0.001 µV) is kept as well; the 1 µV threshold is not used | [OWNER] D-2, approved 2026-12-15 |

## 6. Node features (12 per node)

| Setting | Value | Source |
|---|---|---|
| Method | Welch PSD per channel per window; band power integrated over 12 sub-bands | [PAPER] p. 587 |
| Bands | delta 0.5-4, theta 4-8, alpha 8-13, beta 13-30 Hz, three sub-bands each | [PAPER] p. 587 |
| Sub-band edges | **Equal thirds**: delta 0.5-1.667-2.833-4; theta 4-5.333-6.667-8; alpha 8-9.667-11.333-13; beta 13-18.667-24.333-30 Hz | [OWNER] (O-3). Edges are a reconstruction choice; no original values exist |
| Welch settings | Hann window, 2 s segments (512 samples), 50 % overlap (3 segments per 4 s window, 0.5 Hz resolution) | [ASSUMPTION-ACCEPTED] |
| Integration | Trapezoid rule over PSD bins inside each sub-band | [ASSUMPTION-ACCEPTED] |
| Transform | log10 of band power | [ASSUMPTION-ACCEPTED] |
| Standardisation | z-score per feature using statistics of the **training subjects of the fold only**; the target subject is transformed with those statistics and never refits them | [ASSUMPTION-ACCEPTED] |

## 7. Graph construction

| Setting | Value | Source |
|---|---|---|
| Connectivity | Pearson correlation between the 23 band-passed signals of each window (253 pairs) | [PAPER] Eq. 1, p. 591 §C |
| Edges | Undirected, binary: edge if abs(r) > 0.70, stored in both directions | [PAPER] Eq. 2, p. 586 |
| Edge weights | None (binary adjacency) | [PAPER] p. 586 |
| Self-loops | Not stored; GATConv adds self-loops internally | [ASSUMPTION-ACCEPTED] |
| Graphs without edges | Kept; count reported | [ASSUMPTION-ACCEPTED] |
| Stored per graph | x [23 x 12], edge_index, y, subject id, case id, file, window start time, seizure id (for leakage checks) | [OWNER] (Stage A instructions) |

## 8. Models

### 8.1 Teacher: global GAT (M_Global)

| Setting | Value | Source |
|---|---|---|
| Layer 1 | GATConv(12 -> 64, 4 heads, concatenated -> 256) | [PAPER+CODE] Table I; `GlobalGAT` |
| Layer 2 | GATConv(256 -> 64, 1 head) | [PAPER+CODE] Table I |
| Activation | ELU after each GAT layer | [PAPER] Table I; applied after each layer per [THESIS] Table 10 |
| Dropout | 0.6 on node features and attention | [THESIS] Table 10; same in original code |
| Readout | Global mean pooling per graph | [THESIS] Table 10 |
| Classifier head | Linear(64 -> 32) -> ReLU -> Dropout(0.5) -> Linear(32 -> 2) | [OWNER] B-1, 2026-12-15; values from original code that never ran on real data ([ASSUMPTION], not paper evidence); thesis says "MLP" only |
| Output | 2 logits (pre-ictal, inter-ictal) | [PAPER] Table I |

### 8.2 Student for S2

| Setting | Value | Source |
|---|---|---|
| Type | Two GCNConv layers + classifier | [THESIS] §3.8.3; paper says "a smaller student" (p. 591) |
| Layers | GCNConv(12 -> 32) -> ReLU -> Dropout(0.4) -> GCNConv(32 -> 32) -> ReLU -> mean pool -> Linear(32 -> 16) -> ReLU -> Linear(16 -> 2) | [OWNER] B-1, 2026-12-15; values from original `StudentGNN` code that never ran on real data ([ASSUMPTION]) |

## 9. Training settings (global model and all strategies)

| Setting | Value | Source |
|---|---|---|
| Loss | 2-class cross-entropy | [OWNER] (paper writes BCE, Eq. 7) |
| Optimiser | Adam | [PAPER] Table I |
| Learning rate | 1e-3, identical for every strategy | [PAPER] Table I, p. 591 §F |
| Batch size | 64 graphs | [PAPER] Table I, p. 591 §F |
| Class balance | Each training epoch uses all pre-ictal windows and an equal-size random sample of inter-ictal windows, re-drawn every epoch. Validation and test sets keep their natural class ratio | [DEFAULT] for "controlled sampling" ([PAPER] p. 591 §B) |
| Epoch cap | **100 epochs**, identical for M_Global and S1-S4; early stopping (§9 Stopping) normally ends training. Every run records: the cap, the actual stopping epoch, whether early stopping or the cap ended training, the best validation epoch and its checkpoint, and whether the run showed convergence (validation loss had stopped improving for 10 epochs). A run that reaches 100 epochs without convergence is **flagged for review**, not silently accepted | Cap exists [PAPER] p. 591; value [OWNER] B-3, 2026-12-15, recorded as [ASSUMPTION] (neither paper nor thesis gives it) |
| Model selection | Checkpoint with best validation F1 ([PAPER] p. 591 §F), with F1 computed using class-balanced sample weights. Eligible only if validation AUC > 0.5 and balanced F1 exceeds that of predicting every window pre-ictal (2/3). If no epoch is eligible: subject flagged "validation uninformative" and trained for a fixed epoch count taken from M_Global's validation on the training subjects (no target data) [Superseded for Stage B by F-1/E-4, §10.3]. Plain F1 is still reported | [OWNER] D-3, approved 2026-12-15 (`training/selection.py`) |
| Stopping | Stop when the **class-balanced** validation loss (cross-entropy, each class weighted 0.5) has not improved by more than 1e-4 for 10 epochs ("validation-loss convergence"); the selected checkpoint (best class-balanced F1 among eligible epochs) is saved and reported. Test data are never used for stopping or selection | "validation-loss convergence" [PAPER] p. 591 §D; class-balanced loss and patience 10 [OWNER] 2026-12-15 |
| Weight decay, LR schedule | None | [DEFAULT] (none stated) |

## 10. Evaluation protocol

### 10.1 Global model (LOPO)

| Setting | Value | Source |
|---|---|---|
| Folds | 22 leave-one-subject-out folds: 21 subjects train M_Global, 1 subject is the unseen target | [PAPER] p. 591 §D |
| Subject 1 | chb01 and chb21 always together (both in training, or both the target) | [OWNER] |
| Validation for M_Global | 3 of the 21 training subjects held out whole (chb01+chb21 never split); the other 18 train M_Global. Drawn at random with seed = fold number, identical for all run seeds and strategies, listed in the run log. Uses the approved stopping (class-balanced loss, patience 10) and checkpoint rule (class-balanced F1 with AUC check). Feature standardisation from the 18 training subjects only | "held-out validation subset" [PAPER] p. 591; subject-level, size 3 and draw rule [OWNER] B-4, 2026-12-15, recorded as [ASSUMPTION] |

### 10.2 Target subject: adaptation and test split

| Setting | Value | Source |
|---|---|---|
| Principle | **Chronological**: earlier data for adaptation, later data for testing | [OWNER] (O-4) |
| Split point | Leading seizures sorted by time; the first ceil(n/2) belong to the adaptation part, the rest to the test part. The split time is the midpoint between the last adaptation seizure's offset and the first test seizure's pre-ictal start; inter-ictal windows are assigned by that same time | [DEFAULT] |
| Validation | **Option 2**, from the adaptation part only: pre-ictal = all windows of the last adaptation leading seizure; inter-ictal = the chronologically last 20 % of adaptation inter-ictal windows. Training = all other adaptation windows. The test part is never used. Not strictly chronological: the number of training windows recorded after the first validation window is reported per subject. With only one adaptation seizure no validation is formed (reported) | [OWNER] D-3, approved 2026-12-15 (`split.assign_parts_v3`) |
| Boundary gaps | Wherever training and validation windows meet in time, and at the split time, a window is dropped if its span plus filter reach (3.3 s) comes within one window (4 s) of the boundary | [OWNER] D-3; gap size [ASSUMPTION] |
| Split point (approved) | The rule above is approved | [OWNER] B-5, 2026-12-15 |
| Subjects with 2 usable leading seizures (chb11, chb19) | Kept: 1 seizure for adaptation, 1 for test; no target validation, so the approved fallback applies (fixed epoch count from M_Global's validation). Flagged in every record and report as low-reliability, with the uncertainty explained | [OWNER] B-5, 2026-12-15 |
| Subjects tested on one seizure (9: chb02, chb04, chb07, chb11, chb16, chb17, chb18, chb19, chb22) | Kept; limitation stated; no strong conclusions from their individual F1 | [OWNER] B-5, 2026-12-15 |
| Per-subject reporting | Usable seizures (adaptation/test), precision, recall, plain and class-balanced F1, specificity, false alarms per hour of inter-ictal test recording | [OWNER] B-5, 2026-12-15 |
| P_initial | Zero-shot plain F1 of M_Global on the target's **validation part** (same data as P_final). Zero-shot test F1 is also reported, never used for any decision | [OWNER] O-8 (2026-12-15); zero-shot step from [PAPER] Algorithm 1 |
| Leakage checks | Assert no subject overlap between training and target; no time overlap between adaptation and test windows | [OWNER] |

### 10.3 Stage B data decisions ([OWNER] 2026-12-15, issues 3.1-3.4)

| Item | Rule | Source |
|---|---|---|
| Usable seizure | A leading seizure is usable only if at least 50 % of its pre-ictal windows (225 of 450) were saved after montage skips and validity checks. Initial (summary-rule) and final counts are both reported: 109 -> 107 (chb12 #21 in chb12_29.edf, chb13 #2 in chb13_40.edf, both in montage-skipped files) | [OWNER] 3.1 |
| Test part without inter-ictal windows | Recall only; precision, specificity, F1 and false alarms/h "not computable"; excluded from the 0.88 average; never presented as equivalent to full results. Applies to chb11, chb13, chb16, chb19 (chb13 confirmed by owner 2026-12-15) | [OWNER] 3.2 |
| 0.88 average | Unweighted mean over subjects of per-subject test plain F1 (mean of seeds 0-2) for the deployed model, over subjects whose test part has both classes (18 of 22); reported with n, the count >= 0.88 and mean class-balanced F1 (labelled) | [OWNER] 3.2; calculation in STAGE_B_DATA_ACCOUNTING.md §5 |
| chb23 | Kept; flagged as a serious validation limitation (16 inter-ictal validation windows); unstable validation metrics must not drive checkpoint or ACAS selection; only approved fallbacks may be used. R-1 approved: N_min = 123 inter-ictal validation windows for all subjects. Below 123: fixed-epoch fallback, validation not used for selection, flagged (chb23; chb11/chb19 have none). 123-384: validation-based selection, flagged lower reliability (chb08). >= 385: recommended size met. Sizes are lower bounds (correlated windows). Fallback epoch count (F-1, approved): per fold, seed and strategy, the median selected epoch when that strategy is run with the approved rules on M_Global's 3 held-out validation subjects as pseudo-targets (no target data); <= 100; no early stopping; last epoch used; logged before target training | [OWNER] 3.3; R-1 2026-12-15 |
| chb01 + chb21 | One patient. chb01 = adaptation recording (option 2 validation inside chb01, `assign_parts_v3(..., all_adaptation=True)`); chb21 = test recording only, never used for any selection; reported as cross-session testing on a later recording of the same patient | [OWNER] 3.4 |

## 11. Adaptation strategies

All four start from the fold's trained M_Global (a fresh copy for each strategy), use only the target's adaptation part, and share the training settings of §9.

| Strategy | Specification | Source |
|---|---|---|
| **S1 Fine-tuning** | Both GAT layers frozen; only the classifier head is trained | "restricted subset of parameters" [PAPER] p. 591; head-only [THESIS] Table 11 and original code |
| **S2 Knowledge distillation** | Student (§8.2) initialised randomly with the run seed; teacher = the fold's M_Global, frozen. Loss = 0.5 x T^2 x KL( softmax(teacher_logits / T) || softmax(student_logits / T) ) + 0.5 x CE(student_logits, labels), with **T = 3** and the standard **T^2 scaling of the KL term** stated explicitly. Trained only on the target's labelled adaptation-training windows; no unlabelled windows (neither near-seizure nor test-period). Stopping, checkpoint rule, learning rate, batch size and cap identical to the other strategies. Deployed model = student. No temperature sensitivity runs unless separately approved | Soft-label transfer to a smaller student [PAPER] p. 591; KL [THESIS]; T, weights, T^2 scaling and data restriction: [OWNER] B-2, 2026-12-15, values from code that never ran on real data, recorded as [ASSUMPTION], not original methodology |
| **S3 Sub-graph focusing** | (1) Salience: layer-2 attention received by each node, averaged over the adaptation windows. (2) Keep the top 5 nodes. (3) Build the induced sub-graph (those 5 nodes, their features, edges among them). (4) Fine-tune all parameters of a copy of M_Global on the sub-graphs. (5) Test on the same 5-node sub-graphs of the test windows | "attention-salient electrode subgraph" [PAPER] p. 591; k = 5 and attention ranking [THESIS] and original code; fine-tuning on the sub-graph [OWNER] (O-5); all parameters [DEFAULT] |
| **S4 Full retraining** | Fine-tune **all** parameters of a copy of M_Global on the full 23-node graphs | "updated all parameters" [PAPER] p. 591, "update M_Global" Algorithm 1 p. 589; [OWNER] (O-6); matches original real experiments ("Full Fine-tuning" logs) |
| Repeats | Each strategy run with 3 seeds per target subject | [PAPER] p. 591 §G |

## 12. CAPS and ACAS (Algorithm 1)

| Setting | Value | Source |
|---|---|---|
| Step 1 | Compute P_initial. If P_initial >= 0.88, no adaptation; M_Global is deployed | [PAPER] Algorithm 1, p. 589 |
| Data used for selection | **Option A.** P_initial, P_final(S), the 0.88 gate, CAPS and S* are all computed on the target's **validation** part (§10.2). The reported ACAS performance is the **test** performance of the chosen strategy (or of M_Global if no adaptation). Test results are never used to select strategies, thresholds or checkpoints. Test-selected results (option B) are not produced. Limitation to report with every result: option 2 validation is small and can be optimistic relative to test (chb01 pilot: validation AUC 0.90, test AUC 0.77) | [OWNER] O-8, 2026-12-15. Paper unspecified ("Evaluate(MGlobal, X new)", p. 589; "at deployment, before any knowledge...", p. 593) |
| Metric in the gate | **Plain F1** for P_initial, P_final and the 0.88 gate, as the paper defines it; class-balanced F1 reported alongside, clearly labelled | [OWNER] O-8b, 2026-12-15; [PAPER] p. 588-589, 591 |
| Step 2 | Run S1-S4 and **measure** P_final(S) and cost(S) | [PAPER] Algorithm 1 ("estimate" not defined); measurement [THESIS] §3.9.1 |
| CAPS | CAPS(S) = (P_final(S) - P_initial) / cost(S) if P_final(S) >= 0.88; otherwise 0 | [PAPER] Eq. 8-9 and text p. 588-589 (Eq. 9 prints ">= 0"; the text gives tau_F1) |
| Step 3 | S* = argmax CAPS. If no strategy reaches 0.88: S4, and a "below threshold" flag is logged | [PAPER] Algorithm 1 |
| Cost | Wall-clock minutes from model initialisation to the stopping point, excluding data loading; GPU synchronised before each timestamp | [PAPER] p. 591 §D; synchronisation [DEFAULT] |
| Reported per subject | P_initial, P_final and cost of each strategy, S*, and whether it is above threshold (all on validation), plus test plain F1, test class-balanced F1, sensitivity, specificity and AUC of every strategy and of S* | [PAPER]; test reporting of all strategies [OWNER] O-8 |
| Reported overall | Mean F1 under ACAS; mean adaptation time under ACAS vs uniform S4 (the paper's "68 % reduction" comparison); strategy allocation percentages, whatever they turn out to be | [PAPER] p. 593-594 |
| Additional transparency | Total time to evaluate all four strategies per subject (what running ACAS costs in practice) | [DEFAULT] |

Allocation percentages are **outputs**. Nothing is tuned to reproduce the paper's 62 / 24 / 9 / 5 %.

## 13. Ablations

| Ablation | Procedure | Source |
|---|---|---|
| **GAT -> GCN** | Replace both GATConv layers with GCNConv(12 -> 64) -> ELU -> GCNConv(64 -> 64) -> ELU; same readout, head, training, LOPO and adaptation. Report zero-shot and adapted F1 | [PAPER] p. 595; layer sizes [DEFAULT] (matched to the GAT output width) |
| **Fully connected graph** | All 253 edges (no threshold); everything else unchanged. Report F1 stability across seeds and the spatial spread of attribution maps | [PAPER] p. 595 |
| **Without CAPS selection** | Remove the ACAS selection and apply **one fixed strategy to every target subject**, giving four experiments: **U1** = S1 for all 22 subjects, **U2** = S2 for all, **U3** = S3 for all, **U4** = S4 for all. "Everyone" includes subjects whose zero-shot F1 is already >= 0.88 (the paper's wording: "applying it to everyone") | [OWNER] (O-7); grounded in [PAPER] p. 592: "is the per patient selection by ACAS really superior to just choosing one strategy and applying it to everyone?" |
| How the runs are obtained | No extra training. ACAS already runs S1-S4 for every subject and seed (§12), so U1-U4 reuse exactly the same trained models, splits and seeds. ACAS and U1-U4 therefore differ **only** in the selection rule, which makes the comparison paired and isolates the contribution of CAPS | [OWNER] (O-7) procedure |
| Measures per policy (ACAS, U1-U4) | Mean +/- std test F1 over subjects; per-subject test F1; mean adaptation time (min); number of subjects below 0.88; accuracy, precision, recall | [PAPER] metrics |
| Contribution of CAPS | For each k = 1..4: delta F1_k = F1(ACAS) - F1(Uk) and delta time_k = time(ACAS) - time(Uk), per subject, then mean +/- std. Time reduction vs U4 = 1 - time(ACAS) / time(U4) (the paper's "68 %" quantity, p. 593). Significance: Shapiro-Wilk on the per-subject differences, paired two-tailed t-test (alpha = 0.05), Wilcoxon alongside if non-normal, Holm correction over the 4 comparisons | [PAPER] tests p. 591; Wilcoxon/Holm [DEFAULT] |
| Interpretation rule | CAPS "contributes" if ACAS is not significantly worse in F1 than the uniform policy with the highest F1 while using significantly less time, or is significantly better in F1 than the uniform policy with similar time. Both deltas are always reported, whatever the outcome | [DEFAULT] |
| Comparison with the paper | The paper reports "overall F1 ... decreased to 0.87" without CAPS selection (p. 595), against ACAS mean F1 0.90 (p. 582, 593). Reproduced U1-U4 F1 values are shown next to the published 0.87, labelled Published vs Reproduced. No single Uk is claimed to be the paper's ablation, because its procedure is not described | [PAPER] value; [OWNER] labelling |
| **Per-subject variance** | Variance of per-subject F1 for zero-shot vs ACAS | [PAPER] p. 595 |
| 4 h inter-ictal sensitivity | ACAS results with a 4 h inter-ictal buffer on subjects that remain eligible | [DEFAULT] (see §5) |

## 14. Explainability

| Setting | Value | Source |
|---|---|---|
| Attribution | I_i = abs(dS / dX_i), S = pre-ictal logit, X_i = node i's feature vector | [PAPER] Eq. 10 |
| Per-node score | L2 norm of I_i over the 12 features | [DEFAULT] |
| Model and windows | Each subject's deployed model (ACAS choice; M_Global if no adaptation), on that subject's test pre-ictal windows; averaged per subject, then across subjects | [DEFAULT] |
| S3 / S2 models | Attribution for S3 covers its 5 nodes only; for S2 it uses the student | [DEFAULT] |
| Scalp map | Each derivation placed at the midpoint of its two electrodes (10-20 positions); both T8-P8 nodes drawn at the same place and averaged | [DEFAULT] |

## 15. Statistics and reporting

| Setting | Value | Source |
|---|---|---|
| Runs | 3 run seeds (0, 1, 2) per experiment | count [PAPER] p. 591 §G; values [OWNER] B-7 |
| Aggregation | Per subject: mean over seeds. Reported: mean +/- std over the 22 subjects | [PAPER] "+/- std"; order [DEFAULT] |
| Normality | Shapiro-Wilk on paired per-subject differences | [PAPER] p. 591 |
| Comparison | Paired two-tailed t-test, alpha = 0.05, for each pair of strategies (and ACAS vs each uniform strategy) | [PAPER] p. 591-592 |
| If not normal | Wilcoxon signed-rank reported alongside the t-test, labelled as an addition | [OWNER] B-6, 2026-12-15 (addition, not in paper) |
| Multiple comparisons | Uncorrected p-values (as the paper) plus Holm-corrected p-values over the comparison family (6 strategy pairs, ACAS vs U1-U4, zero-shot vs ACAS), labelled as an addition | [OWNER] B-6, 2026-12-15 (addition) |
| Effect size | Mean paired difference with 95 % confidence interval, labelled as an addition | [OWNER] B-6, 2026-12-15 (addition) |
| Low-reliability subjects | The 9 subjects tested on one seizure and the 2 without validation are marked in every per-subject table | [OWNER] B-5, B-6 |
| Result labels | Every table states Published or Reproduced; single-subject pilot results are labelled Preliminary | [OWNER] |

## 16. Reproducibility settings

| Setting | Value | Source |
|---|---|---|
| Seeds | Run seeds **0, 1, 2** seed Python, NumPy and PyTorch (initialisation, balanced sampling, batch order, S2 student init). Within a run seed all strategies of a subject start from the same M_Global (paired). Splits are not run-seeded: LOPO folds and target splits deterministic; validation subjects seeded by fold number (B-4). `torch.use_deterministic_algorithms(True)`; any non-deterministic operation listed in the run log | "Random seeds and subject level splits were fixed", three runs [PAPER] p. 591; values and mechanism [OWNER] B-7, 2026-12-15, recorded as [ASSUMPTION] |
| Configuration | One YAML file per experiment; every value above, with its source label | [OWNER] |
| Per-run record | Config, seeds, fold and subject ids, window counts per class, training/validation curves, checkpoint, metrics, timings, hardware (CPU/GPU model), package versions, git commit | [OWNER] |
| Environment | Pinned `requirements.txt` / `environment.yml` (Python, PyTorch, PyTorch Geometric, MNE, SciPy, NumPy) | [DEFAULT] |
| Outputs | Written only inside `EPI_GRAPH_reconstruction/`; generated data and checkpoints excluded from Git | [OWNER] |
| Execution order | Static checks, unit tests, small preprocessing test, small forward/backward test, one-subject pilot, full experiments, statistics, comparison with published results | [OWNER] |
| Hardware note | Times depend on hardware; reproduced costs are not directly comparable to the paper's RTX workstation times | [PAPER] p. 588, 591 |

## 17. Approval status

**Owner decisions (approved 2026-12-14):** patient selection (chb01+chb21 one subject, chb24 excluded); O-1 23 nodes; O-2 4 s windows without overlap; O-3 equal-third sub-bands; O-4 chronological split; O-5 S3 on the top-5 sub-graph; O-6 S4 fine-tunes all parameters from M_Global; O-7 CAPS ablation as U1-U4; band-pass 0.5-40 Hz; LOPO; Welch PSD features; 2-class cross-entropy.

**Implementation assumptions provisionally accepted by the owner (2026-12-14), labelled [ASSUMPTION-ACCEPTED].** These are choices of this reproduction, not confirmed original methodology:
1. Pre-ictal = 30 min ending 5 min before onset; leading-seizure gap 30 min; 50 % coverage rule (§5)
2. Inter-ictal >= 1 h from any seizure; 4 h sensitivity analysis (§5)
3. Welch: Hann, 2 s segments, 50 % overlap, trapezoid integration, log10 (§6)
4. Feature standardisation with training-subject statistics only (§6)
5. Zero-phase FIR on whole files with guard bands at chronological boundaries, no notch; channels matched by name; incomplete files skipped and counted (§3, §4)
6. No stored self-loops; empty graphs kept and counted (§7)

**Owner decision 2026-12-15:** D-1 post-ictal exclusion 30 min (§5).

**Owner decisions 2026-12-15:** D-2 raw-constant check approved (no 1 µV threshold); D-3 option 2 validation with boundary gaps; selection by class-balanced validation F1 with eligibility checks and fallback (§9, §10.2).

**Owner decision 2026-12-15:** early stopping on class-balanced validation loss, patience 10 (§9).

**Owner decisions 2026-12-15:** O-8 option A (ACAS selection on validation data, final performance on untouched test data; option B rejected as leakage); O-8b plain F1 for the 0.88 gate, class-balanced F1 reported alongside (§1, §12).

**Open for Stage A:** none. Stage A awaits the owner's approval of the final report.

**Owner decisions 2026-12-15 (Stage B):** B-1 head and student sizes; B-2 KD settings (T = 3, 0.5 x T^2 x KL + 0.5 x CE, labelled adaptation windows only); B-3 epoch cap 100 with per-run logging; B-4 3 held-out validation subjects per fold; B-5 split rule and low-seizure subjects; B-6 statistics additions; B-7 seeds 0, 1, 2.

**Not yet approved, needed for later stages (not for starting Stage B):** [DEFAULT] items: attribution aggregation, CAPS interpretation rule, GCN ablation sizes, cost-timing synchronisation.

**Owner decisions 2026-12-15 (Stage B data):** 3.1 usable seizures counted on saved windows (107); 3.2 recall-only reporting and exclusion from the 0.88 average for subjects without inter-ictal test data; 3.3 chb23 kept and flagged, no reliance on unstable validation metrics, no new fallback without approval; 3.4 chb01 adaptation / chb21 cross-session test (§10.3). R-3 confirmed (chb13 recall-only; 18 subjects in the 0.88 average). R-1 approved (N_min 123, bands 123-384 flagged, >=385 recommended). F-1 approved (pseudo-target calibration). R-2 approved: subjects without usable validation (chb11, chb19, chb23) get S4 by Algorithm 1's default, gate "not evaluable", flagged. Stage B training still needs explicit go-ahead. Stage B training on hold.

## References for [DEFAULT] values

- N. D. Truong et al., "Convolutional neural networks for seizure prediction using intracranial and scalp electroencephalogram", *Neural Networks* 105:104-111, 2018 (preprint arXiv:1707.01976).
- T. Maiwald et al., "Comparison of three nonlinear seizure prediction methods by means of the seizure prediction characteristic", *Physica D* 194:357-368, 2004.
- CHB-MIT Scalp EEG Database, PhysioNet, https://physionet.org/content/chbmit/1.0.0/
