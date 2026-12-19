# EPI-GRAPH Methodology Discrepancies

Status: v0.3 companion (2026-12-14). All O-1 to O-7 and patient-selection decisions are final; see METHODOLOGY_SPECIFICATION.md v0.3 for the resulting method. Earlier text: DRAFT v0.2 (2026-12-14). v0.2 records the owner's decisions of 2026-12-14; the paper is the primary reference and the thesis is used only where the paper is silent. Companion to `METHODOLOGY_SPECIFICATION.md` (same source tags: P = published paper, T = final thesis, C = existing code).

Nothing here changes the paper or the original project. Each item lists the options and a recommendation; **items marked DECISION need your answer before the related stage starts.**

---

## Part 1. Provenance of the published results (read first)

These facts are recorded so the reconstruction never mixes published and reproduced numbers.

1. **Hard-coded values in code.** P Tables 3-4 (F1 0.65 / 0.89 / 0.92 / 0.94 / 0.95; costs 10 / 20 / 40 / 120 min) are constants in `epigraph_implementation.py` (`F1_SIMULATION`, `COST_SIMULATION`, `INITIAL_F1_SCORE = 0.65`), `epigraph_model.py` and `strategy_selector.py`. The training loops in those files run on random tensors.
2. **The thesis describes them as simulated** (paraphrased; the thesis is not public). T §4.1.2 presents the results as coming from a single representative unseen case ("Patient-X") in a simulated clinical setting, and T Table 11 labels its cost column as simulated. An earlier thesis draft (T-old §4.3) stated that the global GAT was trained on simulated data of about 1,000 graph samples. This matches `simulate_global_training()` in C (1,000 random graphs). The revised thesis instead describes the global model as pre-trained on data from 20 subjects.
3. **Different baseline numbers in T and P.** T Table 13 baseline: accuracy 0.8115, precision 0.5560, recall 0.7680, F1 0.6500. P Table 4 baseline: accuracy 0.682, precision 0.641, recall 0.620, F1 0.650. Same F1, different components; neither set is in any log.
4. **Top-5 channels.** T §4.3.1 reports ['Fp1','Fp2','F7','F3','Fz'], which are indices 0-4 of the `EEG_CHANNELS` list in C. This is consistent with (but does not prove) the list being produced by the mock pipeline.
5. **Claims with no implementation evidence:** LOPO over 22 patients, mean +/- std over 3 runs, Shapiro-Wilk and t-tests, ACAS allocation 62/24/9/5 %, mean ACAS time 38 min and 68 % reduction, GCN ablation F1 0.84, no-CAPS ablation F1 0.87, gradient attribution maps.
6. **Only real logs:** `transfer_learning_results_*.txt`, patient 24, test F1 0.44-0.49, produced by a script that is not in the folder.

Consequence for this project: the reconstruction will produce **new** numbers. They will be labelled "Reproduced (this work)" and never merged with "Published (P)". It is very likely they will differ from P.

**Recommendation (outside the code work, your call):** because P presents these numbers as CHB-MIT LOPO results, please discuss with your co-authors and supervisor whether the journal should be contacted about a correction. I will not contact anyone or change the paper.

---

## Part 2. Paper vs thesis conflicts: decisions

| ID | Topic | Paper (P) | Thesis (T) | Decision (2026-12-14) |
|---|---|---|---|---|
| A | Patients and protocol | 22 subjects; LOPO | 24 patients; 20/4 split | **LOPO, as P** (owner). Patient selection proposed in spec §2: chb01-chb23 with chb01+chb21 merged = 22 subjects (matches P Table 2: 5 M / 17 F); chb24 excluded (no recording times, no demographics). Awaiting approval |
| B | Band-pass | 0.5-40 Hz | 0.5-70 Hz | **0.5-40 Hz** (owner) |
| C | Windowing | "fixed-length sliding windows", no length or step | 4 s, non-overlapping | Length 4 s from T (P silent). Step is **OPEN (O-2)**, flagged as requested |
| D | Node features | 12 Welch band powers, 3 sub-bands per band | 8 time + 4 PSD | **P's 12 Welch sub-band powers** (owner). Sub-band edges not in P: equal-width proposal, **OPEN (O-3)** |
| E | Loss | BCE | NLL / BCE | **2-class cross-entropy** (owner) |
| F | S4 | "updated all parameters" / "full retraining" | re-initialise, train on patient | Follow P (owner). Three readings of P listed, **OPEN (O-6)**; recommendation: fine-tune all parameters from the global model |
| G | No viable strategy | default to S4 | flag human intervention | P: default to S4, flag logged |

## Part 3. Code vs specification (what the reconstruction will fix)

| Area | Existing code | Specification | Action |
|---|---|---|---|
| Labels | ictal overlap = 1 (`eeg_processor.py:123-128`) | pre-ictal vs inter-ictal | Rebuild labelling |
| Filter | 0.5-30 Hz | 0.5-40 Hz (P) | Rebuild |
| Resampling | 128 Hz | 256 Hz (P); down-sampling optional (T) | Keep 256 Hz unless you decide otherwise |
| Window | 5 s | 4 s (T) | Rebuild |
| Features | 2 (var, mean) | 12 (decision D) | Rebuild |
| Threshold | abs(r) > 0.6 | abs(r) > 0.70 | Rebuild |
| Channel list in model code | includes A1, A2, ECG, VEO | CHB-MIT channels | Replace with real channel names |
| Batching | batch size 1, `x.mean(dim=0)` (pools over the whole batch if batch > 1) | batch 64 | Use `global_mean_pool(x, batch)` |
| LR | 1e-3 / 1e-4 / 5e-4 | 1e-3 fixed | Use 1e-3 |
| **Bug** | `_train_epoch_hard` (`epigraph_implementation.py:183`) always forwards `self.teacher_model`, while the optimiser holds the copy's parameters; the copy never trains and the teacher's gradients accumulate | S1/S3 must train the copy | Fix, with a unit test that checks which parameters change |
| S3 | classifier-only on full graph | top-5 attention sub-graph | Rebuild (GAP-18) |
| S4 | sub-graph KD | full retraining (decision F) | Rebuild |
| Results | hard-coded | measured | Remove all hard-coded scores from the reconstruction |
| `get_node_importance` | uses layer-2 attention, Python loop | attention averaged over patient data (T) | Vectorise with `scatter_add`; keep layer choice documented (**GAP**: P/T do not say which layer; propose layer 2 as in C) |
| `code/02_model_definition.py` | `GATConv(..., return_attention_weights=True)` in the constructor (invalid argument) | n/a | Not reused |

---

## Part 4. Gaps not covered by the paper: proposals (see spec for full justification)

| ID | Gap | Proposal | Status |
|---|---|---|---|
| GAP-1 | Pre-ictal length | 30 min ending 5 min before onset of a leading seizure (Truong et al. 2018; Maiwald et al. 2004) | proposed |
| GAP-2 | Inter-ictal distance | >= 1 h from any seizure; 4 h as sensitivity analysis. 4 h would leave chb12 with no inter-ictal data and break P's 22-subject LOPO (measured) | proposed |
| GAP-3 | Ictal / post-ictal | excluded | proposed |
| GAP-4 | Which 22 subjects | chb01-chb23, chb01+chb21 merged; chb24 excluded | proposed |
| GAP-6 | Node identity | the 23 CHB-MIT bipolar derivations; duplicate T8-P8 is **O-1** | proposed / open |
| GAP-7 | Missing channels | skip file, count it | proposed |
| GAP-9 | Normalisation | log10 band power, z-scored with training-subject statistics only | proposed |
| GAP-11 | Class balancing | 1:1 inter-ictal undersampling per epoch, training only | proposed |
| GAP-12/13 | Sub-band edges, Welch settings | equal-width thirds (**O-3**); Hann, 2 s segments, 50 % overlap | proposed / open |
| GAP-14 | Self-loops | not stored (GATConv adds them) | proposed |
| GAP-23 | Target split | chronological by leading seizure (first half adapt, rest test; last 20 % of adapt = validation); leave-one-seizure-out is **O-4** | proposed / open |

## Part 5. Gaps for later stages (proposals now in spec §8-15)

GAP-15 (MLP head size; propose C's 64-32-2), GAP-16 (student size; propose C's 32 hidden), GAP-17 (KD T = 3, alpha = 0.5 from C), GAP-18 (S3 parameter set), GAP-19 (unlabelled data use), GAP-20/21 (epoch cap, patience), GAP-22 (validation fraction), GAP-24 (pairing unit for t-tests: per patient), GAP-25 (seeds), GAP-26 (ACAS runs all four strategies and measures), GAP-27/28 (ablation configs), GAP-29/30 (attribution aggregation). Any value adopted from the old code will be labelled "taken from earlier implementation, not stated in paper/thesis".

## Part 6. Internal inconsistencies in the paper (for the record, not to be "fixed" in code)

1. Eq. 9 constraint printed as P_final(S) >= 0; text says >= tau_F1.
2. Table 4 baseline: P = 0.641, R = 0.620 give F1 = 0.630, not 0.650.
3. Allocation 62/24/9/5 % with costs 10/40/20/120 min gives mean 23.6 min, not 38 min.
4. ACAS must run all four strategies to compute CAPS (~190 min/patient) unless gains are estimated; the paper does not describe estimation.
5. 62 % / 5 % of 22 patients are not whole numbers of patients.
6. GCN ablation sentence truncated ("dropped the F1-score from 0.84").
7. Figure 4 caption calls S4 "the most efficient measure", contradicting Table 3.
8. "ACAS mean F1 0.90" vs "No patient fell below 0.88" with 62 % at S1 (0.89): plausible but cannot be checked.
9. References: Jia et al. 2022 and Wang et al. 2023 duplicated; three references (sensor networks, visual sensor nodes) unrelated to EEG.
