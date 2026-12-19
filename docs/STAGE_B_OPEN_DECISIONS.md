# Stage B open decisions (for owner review)

> **HISTORICAL RECORD**
>
> This document records proposals and evidence from its original decision stage, written 2026-12-15. Every item has since been decided. The binding decisions are in `docs/DECISION_LOG.md` and `docs/METHODOLOGY_SPECIFICATION.md` v0.5. Superseded recommendations: **"Later items" table:** superseded by E-1 (attribution aggregation, not "L2 norm per node; test pre-ictal windows"), E-2 (shape-matched GCN 12-256-64, not 12→64→64) and E-3 (timing from model creation including patience epochs). **B-5 fallback wording:** "fixed epochs from M_Global" was replaced by F-1/E-4 (fixed epochs calibrated on the fold's 3 validation subjects as stand-in targets; halt if none can calibrate). The **status line** ("Stage B has not started") and the **practical compute note** (transfer in 2.5 MB parts; the actual transfer used 4 MB chunks) are outdated; Stage B was authorised on 2026-12-15 and completed on 2026-12-17. This document is retained unchanged in substance as a record of what was proposed.

Date: 2026-12-15. Status: **B-1 to B-7 all approved by the owner (2026-12-15). Stage B has not started and awaits the owner's go-ahead.** Stage A is approved as a preliminary chb01 milestone (`docs/STAGE_A_REPORT.md`).

Sources quoted:
- **Paper**: published paper, journal page numbers.
- **Thesis**: `Revised/EPI-GRAPH(Thesis_Final).docx`.
- **Code**: original implementation in `<PROJECT_ROOT>`, read-only. Note that the original model scripts ran on random mock data and returned hard-coded results (Phase 1 audit), so their values show what the authors *wrote*, not what produced the published numbers.

Evidence produced for this document:
- **Usable seizures per case.** `results/stage_a/usable_seizures_summary_only.json`, from `analysis/seizure_counts.py`. It reads only the CHB-MIT summary text files and applies the Stage A labelling rules; no EEG signal was processed.
- **Speed.** Training speed was measured on synthetic 23-node graphs in the cloud environment: 4 CPU cores, 15 GB RAM, no GPU. GlobalGAT trains about 8,200 graphs/s and evaluates about 15,700 graphs/s; StudentGCN trains about 16,300 graphs/s.

Size of the problem:
- chb01-chb23 hold 962 h of recording, about 865,000 4-s windows.
- They contain 109 usable leading seizures. That is roughly 48,000 pre-ictal windows; about 600,000 windows are labelled in total.

---

## B-1. Teacher (M_Global) and student sizes

**1. What the paper specifies**
- **Teacher:** 12 input features; 23 nodes; GATConv layer 1 with 4 heads; GATConv layer 2 with 1 head; 64 hidden channels; ELU; 2 output classes (Table I, p. 587).
- **No classifier head, no dropout.**
- **Student:** only "a smaller student" (p. 591).

**2. What the original implementation contains**
- **Teacher.** `GlobalGAT` uses exactly the paper's layers, with dropout 0.6 in both GAT layers and a head of Linear(64→32) → ReLU → Dropout(0.5) → Linear(32→2) (`epigraph_implementation.py` lines 70-80).
- **Teacher in the thesis.** Table 10 gives the same layers and dropout 0.6, and describes the head only as a multi-layer perceptron, without sizes.
- **Student.** `StudentGNN(12, 32, 2)`: GCNConv(12→32) → ReLU → Dropout(0.4) → GCNConv(32→32) → mean pool → Linear(32→16) → ReLU → Linear(16→2) (lines 131-145; hidden = `HIDDEN_CHANNELS // 2`).
- **Student in the thesis.** Two standard GCNConv layers followed by a classifier (paraphrased).

**3. Proposal**
- Keep the teacher exactly as the paper states, with the code's dropout 0.6 and its 64-32-2 head (22,562 parameters, already tested in Stage A).
- Keep the code's student (about 2,000 parameters, roughly a tenth of the teacher).
- No size search.

**4. Why a decision is needed**
- The head and the student are not in the paper, so any choice is a reproduction assumption.
- The paper says the architecture "kept fixed before the ACAS was evaluated, to ensure that performance differences are due to strategy choice and not to search of the architecture" (p. 587). That argues for taking the authors' own code values rather than tuning.

**5. Effect on results and compute**
- A different head or student size would change S2's F1 and cost, and therefore which strategy ACAS picks.
- The proposed sizes are small. The teacher trains about 8,200 graphs/s and the student about 16,300 graphs/s on CPU, so S2 is the cheapest strategy per epoch.
- Alternative: a student of the same width as the teacher (64 hidden). That would make S2 less "small", contrary to the paper's description.

---

**Owner decision (2026-12-15): B-1 APPROVED, code-derived head and student.**
- Teacher: the paper's layers, with dropout 0.6 from the thesis.
- Head: 64-32-2 with dropout 0.5.
- Student: GCN 12-32-32 with a 32-16-2 head and dropout 0.4.
- These are labelled [ASSUMPTION] taken from code that never ran on real data. They are not evidence of the paper's settings.

---

## B-2. Knowledge-distillation settings (S2)

**1. What the paper specifies**
- "S2 transferred soft-label representations from the global model to a smaller student" (p. 591).
- No temperature, no loss weights, and no statement on which data are used.

**2. What the original implementation contains**
- Temperature T = 3.0.
- Loss = 0.5 × T² × KL(student ∥ teacher soft labels) + 0.5 × cross-entropy (`TEMPERATURE = 3.0`, `ALPHA = 0.5`; lines 29-30, 219-225).
- Learning rate 1e-3; the student starts from random weights.
- **Thesis:** KL divergence, on a mix of labelled and unlabelled patient data (paraphrased).

**3. Proposal**
- T = 3 and weight 0.5 / 0.5, from the code.
- Student initialised randomly with the run seed.
- Distillation uses only the target's **labelled adaptation-training windows**; the teacher is frozen.
- No unlabelled data: the only unlabelled windows are near seizures or in the test period, and using test-period windows would be leakage.
- Same learning rate, batch size, early stopping and checkpoint rule as the other strategies (paper p. 591: these were "fixed throughout all four strategies").

**4. Why a decision is needed**
- T and the loss weights change what the student learns.
- The thesis's mention of unlabelled data could be read as permission to use test-period windows. That has to be ruled out explicitly.

**5. Effect on results and compute**
- Higher T gives softer targets and usually smoother but less sharp students. T = 3 is a common middle value. A sensitivity check (T = 1, 3, 5) would triple S2's runs; it is not proposed unless you want it.
- Compute is small: S2 runs on one subject's adaptation data, a few thousand graphs per epoch, in seconds.

---

**Owner decision (2026-12-15): B-2 APPROVED, with explicit KL scaling.**
- Settings: T = 3; KL weight 0.5 with the standard T² scaling written explicitly; cross-entropy weight 0.5.
- Teacher frozen; student initialised randomly.
- Training data: labelled adaptation windows only. No near-seizure or test-period unlabelled windows.
- All other settings are the same as for the other strategies.
- All of these are recorded as reproduction assumptions. No temperature sensitivity runs unless separately approved.

---

## B-3. Epoch cap

**1. What the paper specifies**
- "the learning rate (1 × 10⁻³), batch size (64) and epoch cap were fixed throughout all four strategies" (p. 591).
- A cap exists, but its value is not given.

**2. What the original implementation contains** (no consistent value)
- Global model: 3 epochs on mock data (`epigraph_implementation.py` line 421).
- Adaptation: 15 epochs (line 171) and 10 epochs (`epigraph_model.py` line 267).
- `m.py`: 10 epochs.
- `model_trainer.py`: 200 epochs, but that file's training curves are scripted.
- The only real logs (`transfer_learning_results_*.txt`, patient 24) report "Best Val F1 achieved at Epoch 1".

**3. Proposal**
- A cap of **100 epochs** for the global model and for every strategy (the same cap for S1-S4, as the paper requires).
- Early stopping (class-balanced validation loss, patience 10, approved) will normally end training well before the cap.
- Every run records whether the cap was reached.

**4. Why a decision is needed**
- If the cap is too low, it truncates training and favours fast-converging strategies.
- If it is too high, it only costs time, because early stopping and checkpoint selection decide the result.

**5. Effect on results and compute**
- In the chb01 pilot every run stopped at epoch 11-12, so a cap of 100 would not have mattered there.
- Global model, per LOPO fold: about 80,000 balanced training graphs per epoch plus about 80,000 validation graphs. That is roughly 15 s per epoch on this CPU, so at most 25 min per run at the cap, and about 5-8 min if training stops around epoch 20-30.
- 22 folds × 3 seeds = 66 global runs: at most about 27 h, likely 6-9 h.
- A cap of 50 halves the worst case. Adaptation runs are small (seconds to a few minutes each).

---

**Owner decision (2026-12-15): B-3 APPROVED.**
- Cap: 100 epochs for M_Global and all four strategies. Early stopping with patience 10 (approved procedure) is kept.
- Per run, record: the cap, the actual stopping epoch, what ended training (early stopping or the cap), the best validation epoch and its checkpoint, and evidence of convergence.
- Any run that reaches 100 epochs without converging is flagged for review.
- The value of 100 is recorded as a reproduction assumption.

---

## B-4. Validation subjects for the global model

**1. What the paper specifies**
- "in each fold, 21 patients' data trained the global GAT, the 22nd served as the unseen target. Within the training pool, a held-out validation subset guided early stopping" (p. 591).
- It does not say whether the validation subset is whole subjects or a share of windows, or how it is chosen.

**2. What the original implementation contains**
- No LOPO code exists.
- **Thesis:** 20 training subjects and 4 target subjects, 5-fold cross-validation for the global model, and a 70/15/15 stratified window split (§3.5, Table 9). This conflicts with the paper's LOPO, so per your rule the paper governs.
- `model_trainer.py` prints an 80/10/10 split (mock).

**3. Proposal**
- **Whole held-out subjects:** in each fold, 3 of the 21 training subjects form the validation subset; the other 18 train M_Global.
- They are drawn at random, with the seed equal to the fold number, so the draw is fixed and identical for all 3 run seeds and all strategies.
- chb01+chb21 count as one subject and are never split.
- The draws are listed in the run log.

**4. Why a decision is needed**
- Window-level validation (thesis style) puts windows of the same subject in both training and validation. Early stopping would then reward memorising those subjects, which is not what the target faces: an unseen subject.
- Subject-level validation matches the LOPO goal.

**5. Effect on results and compute**
- Training uses 18 instead of 21 subjects (about 14 % less data), which may lower zero-shot F1 slightly.
- The validation signal is more honest, and the number of validation subjects trades data for stability.
- Alternatives are 2 subjects (more training data, noisier stopping) or 4 subjects. Compute is roughly unchanged.

---

## B-5. Target split-point rule

**1. What the paper specifies**
- Nothing about how the target patient's data are divided into adaptation and test.
- Algorithm 1 only uses "X_new" (p. 589).

**2. What the original implementation contains**
- No target split exists in the real code.
- **Thesis:** 70/15/15 stratified windows (no time order).
- Real logs: patient 24 with an unknown split.

**3. Proposal** (current [DEFAULT] in spec §10.2)
- Order the target's usable leading seizures by time.
- The first ceil(n/2) form the adaptation part and the rest the test part.
- The split time is midway between the last adaptation seizure's end and the first test seizure's pre-ictal start, and inter-ictal windows follow the same time.
- For the merged chb01+chb21 subject, chb21's recording follows chb01's in time.

Evidence (summary files only), usable seizures per subject under the Stage A rules:

| Usable seizures | Subjects | Adaptation / test |
|---|---|---|
| 2 | chb11, chb19 | 1 / 1, so **no validation is possible** (option 2 needs 2 adaptation seizures) |
| 3 | chb02, chb04, chb07, chb16, chb17, chb18, chb22 | 2 / 1 |
| 4 | chb09, chb13 | 2 / 2 |
| 5 | chb05, chb08, chb14, chb20, chb23 | 3 / 2 |
| 6-10 | chb03 (6), chb10 (7), chb15 (9), chb06 (10), chb12 (10) | 3-5 / 3-5 |
| 9 (merged) | chb01 (5) + chb21 (4) | 5 / 4 |

**4. Why a decision is needed**
- The rule sets how much each subject can adapt on and how many seizures the reported test F1 rests on.
- It also decides which subjects have no validation set.

**5. Effect on results and compute**
- **Proposed rule:** with ceil(n/2), 9 subjects are tested on a single seizure (the 7 with 3 seizures and the 2 with 2), so their test F1 will be noisy.
- **floor(n/2) instead:** gives more test seizures, but leaves 9 subjects (those with 2 or 3 seizures) with only 1 adaptation seizure and therefore no validation.
- **For the 2-seizure subjects (chb11, chb19)**, the choice is either:
  - keep them, with no validation, using the approved fallback (fixed epochs from M_Global, flagged "validation uninformative"; ACAS's P_initial/P_final cannot be computed on validation and would be flagged); or
  - exclude them from the adaptation analysis and report them as zero-shot only.
- **Recommendation:** keep them, flagged, because the paper reports all 22 subjects.
- **Compute:** no effect.

---

**Owner decision (2026-12-15): B-5 APPROVED.**
- **Split rule.** The proposed rule is approved: the first ceil(n/2) usable seizures go to adaptation.
- **chb11 and chb19 are kept** (2 usable seizures each). They use the approved fallback: no target validation, and a fixed epoch count taken from M_Global's validation on the training subjects. They are flagged "2 usable seizures, no validation" in every experiment record and report. Their results must not be presented as equally reliable, and the limited validation data and resulting uncertainty are explained wherever they appear. For ACAS, P_initial and P_final cannot be computed on validation for them; how they are handled is reported per subject.
- **The 9 subjects tested on one seizure are kept**, with the limitation stated. These are chb02, chb04, chb07, chb16, chb17, chb18, chb22 (3 usable seizures) and chb11, chb19.
- **Required per-subject reporting:** usable seizures (adaptation / test), precision, recall (sensitivity), F1 (plain and class-balanced), specificity, and false alarms per hour of inter-ictal test recording, where computable.
- **Interpretation.** No strong conclusions are drawn from an individual F1 that rests on one test seizure.
- **Rationale.** The paper reports 22 subjects, so all eligible subjects are retained rather than excluded for low seizure counts.

---

**Owner decision (2026-12-15): B-4 APPROVED.**
- 3 whole held-out subjects per fold validate M_Global; the other 18 train it.
- The draw is seeded by the fold number and fixed across run seeds and strategies.
- Recorded as a reproduction assumption.

---

## B-6. Additional statistics

**1. What the paper specifies**
- "The normality of data was confirmed using the Shapiro-Wilk test before the use of paired two-tailed t tests (α = 0.05) to compare the strategies" (p. 591-592).
- Metrics are means over three runs, ± std (p. 591).

**2. What the original implementation contains**
- No statistical tests exist in the code.

**3. Proposal**
- Keep exactly the paper's tests: Shapiro-Wilk on the per-subject paired differences, then a paired two-tailed t-test, α = 0.05.
- **Add, reported next to them and clearly labelled as additions:**
  1. **Wilcoxon signed-rank test** for any comparison whose differences are not normal.
  2. **Holm-corrected p-values** alongside the uncorrected ones, because the paper makes many comparisons: 6 strategy pairs, plus ACAS against U1-U4.
  3. **Mean paired difference with its 95 % confidence interval**, so the size of an effect is visible, not only significance.
- The unit of analysis is the subject: the mean over 3 seeds, n = 22, or fewer where a subject is excluded.

**4. Why a decision is needed**
- The paper's procedure leaves open what happens when normality fails.
- Many uncorrected tests at α = 0.05 will produce some false positives.

**5. Effect on results and compute**
- The additions never change the paper-style results; they sit beside them.
- Some comparisons that are "significant" uncorrected may not survive Holm correction, and both are reported.
- Compute is negligible.

---

**Owner decision (2026-12-15): B-6 APPROVED.**
- The paper's Shapiro-Wilk test and paired two-tailed t-test (α = 0.05) are kept unchanged.
- Added, and labelled as additions: Wilcoxon wherever normality fails; Holm-corrected p-values; mean paired differences with 95 % CIs.
- The unit of analysis is the subject (mean over 3 seeds).

---

## B-7. Random seeds

**1. What the paper specifies**
- "Random seeds and subject level splits were fixed for all strategies. Metrics are means over three independent runs" (p. 591).
- No seed values.

**2. What the original implementation contains**
- `np.random.seed(42)` and `torch.manual_seed(seed)` for mock-data generation (lines 389-401).
- No seeds for real training.

**3. Proposal**
- Run seeds **0, 1, 2** (as in the Stage A pilot). Each seeds Python, NumPy and PyTorch, and controls weight initialisation, balanced sampling and batch order for M_Global and every strategy.
- Within a run, all four strategies of a subject start from the same M_Global of that seed (a paired design).
- Splits are not run-seeded:
  - LOPO folds and target splits are deterministic;
  - global validation subjects use the fold number as seed (B-4).
- Deterministic algorithms are switched on. Any operation that cannot be made deterministic is listed in the log.

**4. Why a decision is needed**
- The paper fixes seeds but does not give them.
- Separating "run seeds" (training randomness) from "split seeds" (fixed) keeps the three runs comparable across strategies, as the paper requires.

**5. Effect on results and compute**
- The values themselves do not matter scientifically; they make the runs repeatable.
- Three runs triple the compute (already included in B-3).
- Results are reported as the mean ± std over the 3 seeds per subject, then over subjects.

---

**Owner decision (2026-12-15): B-7 APPROVED.**
- Run seeds 0, 1 and 2 for training randomness.
- Splits fixed separately: deterministic folds and target splits; validation subjects seeded by the fold number.
- Deterministic mode on.
- Recorded as a reproduction assumption.

---

## Later items (not needed before Stage B starts; listed so they are not forgotten)

| Item | Needed by | Current proposal (spec) |
|---|---|---|
| CAPS interpretation rule for the U1-U4 ablation | Ablation stage | Spec §13 |
| GCN ablation layer sizes | Ablation stage | GCNConv 12→64→64, same head (spec §13) |
| Attribution aggregation (explainability) | Explainability stage | L2 norm per node; deployed model; test pre-ictal windows (spec §14) |
| Cost timing | ACAS stage | Wall-clock from model initialisation to the stopping point, data loading excluded; CPU timings not comparable with the paper's GPU |

## Practical compute note (all options)

- **Where things run.** Stage B training would run in the cloud environment (4 CPU cores, 15 GB RAM, no GPU). Your computer's environment has no PyTorch and no network.
- **Data transfer.** Feature files must be copied from your computer to the cloud environment in small parts. About 330 MB in float16 for all 23 cases means roughly 130 parts of 2.5 MB; this worked reliably in Stage A.
- **Long runs.** Training will be split into resumable chunks with saved checkpoints, because long jobs can be interrupted between sessions.

## Decisions requested

All seven decisions are approved (2026-12-15). Stage B starts only on the owner's explicit go-ahead.
