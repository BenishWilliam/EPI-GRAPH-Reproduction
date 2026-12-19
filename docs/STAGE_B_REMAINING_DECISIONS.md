# Stage B: the four remaining decisions (E-1 to E-4)

> **HISTORICAL RECORD**
>
> This document records proposals and evidence from its original decision stage, written 2026-12-15. Every item has since been decided. The binding decisions are in `docs/DECISION_LOG.md` and `docs/METHODOLOGY_SPECIFICATION.md` v0.5. Superseded recommendations: none of E-1 to E-4 was replaced; all four were approved on 2026-12-15 (E-1, E-3, E-4 as proposed; E-2 as recorded below). The header note "Proposals only … No training has started" describes the situation when it was written. **E-4 §4 prediction overtaken by the runs:** the pre-training check found no fold with 0 usable stand-ins, but the case it allowed for (a stand-in with no eligible epoch) did occur after training and caused every halted run: 9 ACAS runs in the main experiment and 5 in the full-graph ablation (`STAGE_B_REPORT.md` §2.3-2.5). This document is retained unchanged in substance as a record of what was proposed.

Date: 2026-12-15. **Proposals only.** Each decision is presented and approved separately. No training has started, and no earlier decision is changed.

Labels used below:
- **[PAPER]** the published article;
- **[CODE]** the original project files (code that ran only on random data or mocks is not evidence);
- **[DATA]** what CHB-MIT provides;
- **[ASSUMPTION]** a reproduction choice proposed here.

---

## E-1. Attribution aggregation and comparison with seizure foci

**E-1 APPROVED 2026-12-15 as proposed.**

**1. Paper.**
- I_i = |dS/dX_i|, where S is "the output logit" and X_i is node i's feature vector (Eq. 10, p. 588).
- "High-attribution channels are projected onto a scalp topographic map so that the model's spatial focus can be compared against clinically reported seizure-onset regions."
- Results (p. 594-595): "Fp1, Fp2, and F7 had the highest scores in most patients". The paper adds that high attribution does not imply causality.
- The abstract says the attributions align "with clinically reported seizure foci".
- The paper does not say:
  - how windows, seizures, seeds or patients are combined;
  - which windows are used;
  - where the clinical foci come from.

**2. Original code.**
- There is no attribution implementation.
- `epigraph_implementation.py` maps the 23 node indices to the electrode names Fp1, Fp2, F7, ... A1, A2, ECG, VEO. These do not match the CHB-MIT nodes, which are bipolar derivations such as FP1-F7, and the list includes non-EEG channels. That naming is not evidence for how electrodes should be labelled.

**3. Data.**
- CHB-MIT gives seizure onset and offset times only. It has no per-patient onset zone or focus, and SUBJECT-INFO gives sex and age.
- So **a per-patient comparison with clinically reported foci cannot be made from this dataset.**

**4. Proposal [ASSUMPTION].**
- **Per window.** I_i = |dS/dX_i| with S = the pre-ictal logit (already in spec §14). Each node's score is the L2 norm over its 12 features. Scores are then normalised to sum to 1 within the window, so every window carries equal weight whatever the model's logit scale.
- **Windows.** All test pre-ictal windows of the subject, using the deployed model (ACAS choice, or M_Global). The test part is only read here, after all selection is finished, and nothing is selected from it.
- **Order of aggregation:**
  1. mean over windows within each test seizure;
  2. mean over the subject's test seizures, so each seizure counts equally;
  3. mean over seeds 0-2;
  4. mean over subjects for the group map, each subject counting equally. chb01+chb21 counts as one subject.
- **Duplicate T8-P8.** The two identical T8-P8 nodes are averaged, giving 22 derivations.
- **Two levels are reported:**
  - derivation level, which is what the model sees;
  - electrode level, for comparison with the paper's electrode names. An electrode's score is the mean of the derivations that contain it. A bipolar score cannot be assigned to one electrode uniquely, and this limitation is stated.
- **S3 and S2.** S3 models are scored on their 5 nodes, with the other nodes set to 0. S2 uses the student. A second map uses zero-shot M_Global for every subject, so one model type is compared across subjects.
- **Stability.** Spearman rank agreement of the per-subject maps across seeds, and between subjects.
- **Comparison with foci.**
  - (a) The paper's published claim is checked directly: in how many subjects are Fp1, Fp2 and F7 among the top 3 electrodes? This is labelled Published vs Reproduced.
  - (b) The report states that alignment with clinically reported foci **cannot be tested** with CHB-MIT, because it has no per-patient foci. No external foci source is imported unless you provide a citable per-patient source.
  - Applies to subjects in the recall-only group too, since only pre-ictal windows are used. chb11, chb13, chb16 and chb19 are included and flagged.

**5. Why a decision is needed.** The paper gives the formula but no aggregation and no source for the foci, so different choices would give different maps.

**6. Effects.**
- *Reproducibility:* deterministic, given the saved checkpoints.
- *Fairness:* equal weight per seizure and per subject, so subjects with many seizures do not dominate.
- *Compute:* one backward pass per test pre-ictal window, which is minutes in total.

**7. Alternatives.**
- (i) No per-window normalisation: maps are then dominated by windows or models with large logits.
- (ii) Gradient x input instead of the plain gradient: not the paper's Eq. 10.
- (iii) Contrast maps, pre-ictal minus inter-ictal.
- (iv) Electrode level by splitting each derivation's score half and half between its two electrodes.
- (v) Correctly classified pre-ictal windows only: a smaller and outcome-selected set.

---

## E-2. GCN sizes for the GAT -> GCN ablation

**E-2 APPROVED 2026-12-15: shape-matched GCN 12-256-64 (21,922 parameters); zero-shot plus S1, S2 and S4; S3 not applicable; no ACAS.**

**1. Paper.**
- "replacing the Graph Attention Network with a regular Graph Convolutional Network, which dropped the F1-score from 0.84" (p. 595). The sentence is truncated.
- Also on p. 595: "GCN ... F1 = 0.84, compared to a F1 = 0.89 for GAT".
- No layer sizes are given. It does not say whether 0.84 is zero-shot or after adaptation.

**2. Original code.** GCN classes exist only in mock or unrun code (`StudentGNN` in `epigraph_implementation.py`, `EEGGCN` in `m.py`, and GCNConv(12 -> 16) in `code/02_model_definition.py`). None ran this ablation on real data, so they are not evidence.

**3. What the ablation replaces.**
- The ablation replaces the **teacher M_Global**. It does not replace the S2 student.
- The S2 student stays the approved StudentGCN (12-32-32, 2,034 parameters). In the ablation its teacher is the GCN M_Global.
- That is how the ablation stays comparable with the main student model: the student, its KD settings (B-2) and all training rules are unchanged.

**4. Proposal [ASSUMPTION]: a shape-matched GCN.**
- The network is GCNConv(12 -> 256), ELU, then GCNConv(256 -> 64), ELU.
- Dropout 0.6 is applied on node features, matching GAT's feature dropout; GCN has no attention to drop.
- The readout is the same mean pool, and the head is the same 64-32-2 with dropout 0.5.
- **Parameters: 21,922 against GAT's 22,562 (97 %).**
- Every layer output has the same width as in the GAT (layer 1: 256 = 4 heads x 64; layer 2: 64). The only difference left is attention-weighted against degree-normalised fixed aggregation, which is what the paper says it tests.
- Everything else is identical: LOPO folds, splits, seeds 0-2, optimiser, learning rate, batch, the 100 cap, stopping and selection rules, and the B-4 validation subjects.

**Scope.**
- (a) Zero-shot test F1 of the GCN M_Global against the GAT M_Global, as the primary comparison.
- (b) S1, S2 and S4 adapted test F1, each against the same GAT strategy.
- **S3 is not applicable,** because its salience is defined by GAT attention and a GCN has none.
- So no ACAS is run for the GCN. Results are labelled Reproduced, next to the published 0.84 / 0.89.

**5. Why a decision is needed.** Sizes are unspecified, and S3 cannot be defined for a GCN.

**6. Effects.**
- *Reproducibility:* the architecture is fully specified.
- *Fairness:* matched widths and parameters, so capacity is not the confound.
- *Compute:* 66 extra M_Global runs plus 3 strategies x 22 subjects x 3 seeds of adaptation. That is roughly doubling the global training time estimated earlier (6-27 h); GCN layers are faster than GAT.

**7. Alternatives.**
- (i) Width 64 throughout (GCNConv 12 -> 64 -> 64): 7,138 parameters, a third of the GAT, so capacity is confounded. This was the earlier spec default.
- (ii) Parameter-matched with hidden 128 throughout: 22,370 parameters, but the layer widths differ from the GAT.
- (iii) Zero-shot only: halves the ablation compute.
- (iv) An S3 variant using gradient salience: this would be a new method, not the paper's.

---

## E-3. Adaptation-cost timing

**E-3 APPROVED 2026-12-15 as proposed.**

**1. Paper.**
- "Adaptation time was measured as wall-clock time from initialization to validation-loss convergence, excluding data-loading I/O" (p. 591 §D).
- The CAPS denominator is wall-clock time. The paper acknowledges it is hardware-dependent, and leaves FLOPs as future work (p. 588).
- Hardware: "an NVIDIA RTX-series workstation", with no model, CPU or software versions given (p. 591 §F).
- Published costs: 10 / 20 / 40 / 120 min.

**2. Original code.**
- The published costs are hard-coded constants (`COST_SIMULATION`).
- A `time.time()` pair exists only in the mock `adaptive_training_workflow.py`.
- Neither is evidence.

**3. Proposal [ASSUMPTION].**

*Clock.* `time.perf_counter()`.

*Included* (from "initialization" to "convergence"):
- creating the strategy's model: copying M_Global, or the student's random initialisation;
- freezing layers (S1);
- S3's salience computation and sub-graph construction on the adaptation windows, because S3 requires it;
- S2's teacher forward passes;
- every training epoch;
- the per-epoch validation pass needed to detect convergence;
- the epochs up to the one where early stopping fires. That includes the 10 patience epochs, because convergence is only known then.
- For fallback subjects: the fixed-epoch training. Their calibration runs are timed and reported separately, not added.

*Excluded:*
- reading data from disk and building tensors;
- feature and graph construction (precomputed, shared by all strategies);
- M_Global training (shared);
- P_initial;
- test evaluation;
- checkpoint file writes;
- logging and plotting.

*Conditions:*
- Runs execute **one at a time** on an otherwise idle machine, with `torch.set_num_threads(4)` fixed for every strategy.
- Every strategy uses the same data-loader settings and batch size 64.
- There is no GPU: the cloud container has 4 CPUs, so no GPU synchronisation is needed.

*Repeats:*
- Every run is timed, which gives 3 timings per subject and strategy (seeds 0-2).
- Reported per strategy: the median and range per subject, then the mean over subjects.
- A noise check: one fold's four strategies re-run 3 times with the same seed. Same seed means same epochs, so only the time varies. This measures pure timing noise.

*Recorded:*
- CPU model, core count, RAM, OS and kernel;
- Python, PyTorch, PyG, NumPy and SciPy versions;
- thread count and deterministic mode;
- load average before and after each run.

*Also logged:*
- the epochs run and optimiser steps taken, as a hardware-independent secondary cost, labelled as an addition;
- time per epoch.

*Labelling.* Reproduced times are CPU minutes on this container. They are **not comparable in absolute value** with the paper's GPU minutes, and are never presented as such. Ratios such as ACAS against S4 (the paper's 68 %) can be compared.

**4. Why a decision is needed.** The paper's sentence leaves open what "initialization" covers, whether patience epochs count, and how timing is repeated. CAPS, and therefore ACAS's choice, depends on it.

**5. Effects.**
- *Reproducibility:* ACAS's choice depends on measured times, so a re-run can in rare close cases choose differently. The noise check quantifies how often that could happen, and all times are logged.
- *Fairness:* identical boundaries and conditions for all strategies.
- *Compute:* runs one at a time, with no parallel jobs. That lengthens the total, which is still within the earlier estimate. The noise check adds about 12 short runs.

**6. Alternatives.**
- (i) Stop the clock at the best checkpoint instead of the stop epoch. This understates real cost, because you only know it was best later.
- (ii) Optimiser steps or FLOPs as the primary cost: hardware-independent, but not the paper's definition.
- (iii) Run jobs in parallel for speed: the timings would be contaminated.

---

## E-4. Fallback-calibration edge case (F-1 implementation)

**E-4 APPROVED 2026-12-15 as proposed.** All of E-1 to E-4 are approved, and Stage B training may begin under the settled specification (owner, 2026-12-15).

**1. Paper.** Nothing on this; F-1 is a reproduction rule.

**2. Original code.** Nothing.

**3. The edge case.**
- F-1 calibrates each strategy on M_Global's 3 held-out validation subjects (B-4), used as stand-in targets.
- A stand-in can only give a selected epoch if its own validation is usable:
  - at least 123 inter-ictal windows (R-1);
  - an eligible epoch.
- chb11, chb19 and chb23 can never qualify. Some folds therefore have fewer than 3 usable stand-ins, and in principle a fold could have none.

**4. Measured with the proposed draw** (B-4: `numpy.random.default_rng(fold).choice(other 21 subjects, 3, replace=False)`, folds numbered 0-21 in the order chb01+chb21, chb02, ..., chb23):
- **No fold has 0 usable stand-ins.**
- Folds with 2: chb05, chb07, chb08, chb13, chb16 and chb22 as targets.
- Folds with 1: chb10, chb14 and chb17.
- The three folds that need the fallback by design (targets chb11, chb19, chb23) each have 3 usable stand-ins.
- Whether a stand-in has no eligible epoch is only known after training.

**5. Proposal [ASSUMPTION].**
- **Rule.** The calibration count is the median of the usable stand-ins' selected epochs, rounded to the nearest integer with halves rounded up. The number of stand-ins used (1-3) is recorded with it, and a count from 1 stand-in is flagged "calibrated on 1 subject".
- **If 0 stand-ins are usable,** which is possible only if a stand-in has no eligible epoch, the fold's fallback count is "not calibratable":
  - that run stops and is reported;
  - it waits for your decision;
  - no substitute is chosen automatically.
- **No test data.** Stand-ins use only their own adaptation-train and validation parts, never their test parts. chb21 is never used, because chb01+chb21's stand-in role uses chb01's adaptation data only. The target subject is never a stand-in in its own fold, because it is held out of the fold entirely. **No test data of any subject is used for calibration.**
- **When it runs.** Only in folds where a target run needs the fallback. Calibration uses no target data, so running it on demand changes nothing.

**6. Effect on the fallback subjects.**
- chb11, chb19 and chb23 each get a count calibrated on 3 stand-ins with the current draws.
- Any other subject that falls back because no epoch was eligible gets its fold's count, with the number of stand-ins shown.

**7. Alternatives.**
- (i) Redraw validation subjects until 3 qualify: this changes the approved B-4 draw.
- (ii) Use training subjects as stand-ins: biased, because M_Global was trained on them.
- (iii) Pool counts across folds: mixes folds, and in some folds would use the target's own adaptation data.
- (iv) Use M_Global's own selected epoch (F-1 reading A) when 0 stand-ins qualify: you did not choose reading A.
