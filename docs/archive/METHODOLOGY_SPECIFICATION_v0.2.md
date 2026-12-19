# EPI-GRAPH Methodology Specification

Status: **DRAFT v0.2 (2026-12-14), awaiting approval. No code has been written.**

## Ground rules (from the project owner)
1. The published paper (**P**) is the primary specification. The thesis (**T**) is used only where P is silent, and never to replace something P states.
2. Where neither source states a detail, a value is **proposed** here with its justification, labelled **[PROPOSED]**, and is not presented as part of the original research.
3. Existing code (**C**) is evidence only.
4. Results will always be labelled Published / Reproduced / Preliminary / Simulated and kept apart.

Sources: P = William et al., *Asian Bull. Big Data Manag.* 6(1):582-597, 2026, doi:10.62019/grjjx660 (page numbers are journal pages). T = `Final thesis chapters/Revised/EPI-GRAPH(Thesis_Final).docx`. Data facts below were computed from the CHB-MIT `chbXX-summary.txt` and `SUBJECT-INFO` files in `data/raw` (script: `analysis/timeline.py`, to be added to the repo).

Labels: **[P]** stated in paper. **[P+T]** paper silent, thesis supplies it, no conflict. **[OWNER]** decided by the project owner on 2026-12-14. **[PROPOSED]** my proposal, needs approval. **[OPEN]** needs an explicit choice from you.

---

## 1. Task
| Item | Specification | Label |
|---|---|---|
| Task | Binary classification of each EEG window: **pre-ictal (1) vs inter-ictal (0)**. Seizure *prediction*, not detection | [P] p. 588, Table I |
| Primary metric | F1 on the pre-ictal class | [P] p. 591 §E |
| Clinical threshold | tau_F1 = 0.88 | [P] p. 588-589 |

## 2. Patients and protocol
**Facts from the data:** `SUBJECT-INFO` lists cases chb01-chb23: 5 male, 18 female cases, but chb21 is the same girl as chb01 recorded 1.5 years later, giving **22 subjects (5 male, 17 female)**. This matches P Table 2 exactly. chb24 has no demographic entry and its summary file has **no file start/end times**, so the gaps between its recordings are unknown. The 198 seizures in P Table 2 equal the total over all 24 cases, i.e. Table 2 describes the whole database.

| Item | Specification | Label |
|---|---|---|
| Subjects | 22 subjects = chb01-chb23, with **chb01 and chb21 merged into one subject** | [PROPOSED], justified by P Table 2 (22 subjects, 5 M / 17 F) |
| chb24 | Excluded: no demographics and no recording times, so pre-ictal and inter-ictal periods cannot be placed on a timeline | [PROPOSED] |
| Protocol | LOPO: 22 folds; in each fold 21 subjects train the global GAT, 1 subject is the unseen target | [P] p. 591 §D, [OWNER] |
| Duplicate subject rule | When subject 1 (chb01+chb21) is the target, neither recording is in training; when it is in training, both are | [PROPOSED] (prevents subject leakage) |
| Global validation set | "held-out validation subset" of the training pool [P]. Proposed: 3 of the 21 training subjects, chosen by a fixed seed per fold, used only for early stopping | [PROPOSED] (patient-wise, so early stopping reflects unseen-patient behaviour) |

## 3. Channels
| Item | Specification | Label |
|---|---|---|
| Nodes | 23 nodes [P]. CHB-MIT records 23 **bipolar derivations** in a fixed order: FP1-F7, F7-T7, T7-P7, P7-O1, FP1-F3, F3-C3, C3-P3, P3-O1, FP2-F4, F4-C4, C4-P4, P4-O2, FP2-F8, F8-T8, T8-P8, P8-O2, FZ-CZ, CZ-PZ, P7-T7, T7-FT9, FT9-FT10, FT10-T8, T8-P8 | [P] count; channel names from the dataset |
| Duplicate channel | T8-P8 appears twice in CHB-MIT (identical signal). Keeping it gives P's 23 nodes but creates one permanent r = 1 edge | **[OPEN] O-1**: keep 23 (faithful to P, recommended) or drop to 22 |
| Electrode names in P (Fp1, Fp2, F7) | Attribution will be reported per derivation, and mapped to the scalp at the midpoint of its two electrodes for the topographic map | [PROPOSED] |
| Files missing any of the 23 derivations | Skipped and counted; no imputation | [PROPOSED] |

## 4. Preprocessing
| Item | Specification | Label |
|---|---|---|
| Sampling rate | 256 Hz, no resampling | [P] Table 2 |
| Band-pass | 0.5-40 Hz, zero-phase FIR (MNE default design) | [P] p. 591 §B, [OWNER]; filter design [PROPOSED] |
| Notch | none needed: 60 Hz is outside the 0.5-40 Hz pass-band | [PROPOSED] |
| Filtering scope | per EDF file, before windowing (avoids edge effects in every window) | [PROPOSED] |
| Signal normalisation | none on raw signals (Pearson r and the log band powers below do not need it) | [PROPOSED] |

## 5. Windows and labels
| Item | Specification | Label |
|---|---|---|
| Window length | P: "fixed-length sliding windows", length not given. T: 4 s (1,024 samples). Use **4 s** | [P+T] |
| Window step | P says "sliding" but gives no step; T says non-overlapping | **[OPEN] O-2**: step 4 s (non-overlapping, recommended) or 2 s (50 % overlap) |
| Leading seizures | A seizure starting less than 30 min after the previous seizure ended is not a separate prediction target | [PROPOSED] (standard in CHB-MIT prediction: Truong et al. 2018) |
| Pre-ictal | The **30 min ending 5 min before** each leading seizure's onset (occurrence period 30 min, prediction horizon 5 min). Only windows inside recorded time count | [PROPOSED] (SOP/SPH framework: Maiwald et al. 2004; 30/5 min used on CHB-MIT by Truong et al. 2018) |
| Inter-ictal | Windows at least **1 h** from any seizure (before onset or after offset) | [PROPOSED], see note |
| Excluded | Ictal windows, the 5 min horizon, post-ictal and everything between pre-ictal and inter-ictal | [PROPOSED] |
| Leading seizures with less than 50 % of their pre-ictal period recorded | dropped and counted | [PROPOSED] |

**Note on the inter-ictal distance.** The usual choice is 4 h (Truong et al. 2018), but measured on these recordings a 4 h buffer leaves chb12 with **0 h** of inter-ictal data, chb08 with 1.0 h and chb15 with 1.6 h. Truong et al. kept only 13 of 23 cases for this reason. P's design uses all 22 subjects, so 4 h would break it. With a 1 h buffer every subject keeps inter-ictal data (minimum: chb12, 5.7 h). Proposal: 1 h as primary, plus a 4 h sensitivity analysis on the subjects that remain eligible, reported separately.

Measured availability (30/5 min pre-ictal, 50 % coverage rule):

| Subject | Leading seizures usable | Inter-ictal h (1 h buffer) | Inter-ictal h (4 h buffer) |
|---|---|---|---|
| chb01 (+chb21) | 7 (+4) | 29.2 (+28.4) | 14.4 (+23.4) |
| chb02 | 3 | 30.2 | 26.0 |
| chb03 | 6 | 30.4 | 27.4 |
| chb04 | 4 | 149.8 | 131.9 |
| chb05 | 5 | 29.9 | 14.4 |
| chb06 | 10 | 49.3 | 24.8 |
| chb07 | 3 | 61.8 | 51.3 |
| chb08 | 5 | 11.1 | 1.0 |
| chb09 | 4 | 61.0 | 48.6 |
| chb10 | 7 | 37.4 | 24.3 |
| chb11 | 2 | 32.0 | 32.0 |
| chb12 | 10 | 5.7 | 0.0 |
| chb13 | 5 | 22.7 | 15.1 |
| chb14 | 6 | 16.9 | 4.7 |
| chb15 | 9 | 18.1 | 1.6 |
| chb16 | 5 | 10.3 | 5.6 |
| chb17 | 3 | 17.1 | 12.8 |
| chb18 | 3 | 30.0 | 26.4 |
| chb19 | 2 | 27.0 | 27.0 |
| chb20 | 6 | 20.4 | 19.1 |
| chb22 | 3 | 26.0 | 17.1 |
| chb23 | 5 | 17.5 | 14.2 |

These counts come from the annotation files only. Stage A will confirm them from the EDFs (some files may be skipped for missing channels).

## 6. Node features (12 per node)
| Item | Specification | Label |
|---|---|---|
| Content | Band power from Welch PSD, delta 0.5-4, theta 4-8, alpha 8-13, beta 13-30 Hz, each split into **three sub-bands**, giving 12 values per node | [P] p. 587, [OWNER] |
| Sub-band edges | Not given in P or T. Proposed: **three equal-width sub-bands per band**: delta 0.5-1.67-2.83-4, theta 4-5.33-6.67-8, alpha 8-9.67-11.33-13, beta 13-18.67-24.33-30 Hz | [PROPOSED] (the only split that adds no assumption beyond "three per band"). **[OPEN] O-3** if you prefer another split |
| Welch settings | Hann window, 2 s segments (512 samples), 50 % overlap within each 4 s window (3 averaged segments, 0.5 Hz resolution) | [PROPOSED] (averaging is what P says Welch is used for; 0.5 Hz resolution puts at least 2 frequency bins in every sub-band) |
| Band power | integral of the PSD over the sub-band (trapezoid rule), then log10 | [PROPOSED] (EEG band power is strongly right-skewed; log is standard before standardisation) |
| Feature standardisation | z-score per feature, with mean and std computed **only on the training subjects of each fold**. The target subject is transformed with those statistics, never refit | [PROPOSED] (no target information leaks into P_initial or adaptation) |

## 7. Graph construction
| Item | Specification | Label |
|---|---|---|
| Connectivity | Pearson r between the 23 band-passed signals of each 4 s window (253 pairs) | [P] Eq. 1, p. 591 §C |
| Edges | undirected, binary, edge if abs(r) > 0.70; stored in both directions | [P] Eq. 2 |
| Self-loops | not stored; GATConv adds self-loops internally (PyG default), so every node sees itself | [PROPOSED] |
| Windows with no edges | kept (the model still works through self-loops); count reported | [PROPOSED] |

## 8. Teacher (global GAT)
| Item | Specification | Label |
|---|---|---|
| Layers | GATConv(12 -> 64, 4 heads, concat) -> ELU -> GATConv(256 -> 64, 1 head) -> ELU | [P] Table I; ELU after layer 2 [P+T] |
| Dropout | 0.6 on inputs and attention | [P+T] (T Table 10) |
| Readout | global mean pooling per graph | [P+T] (T Table 10) |
| Classifier | Linear(64 -> 32) -> ReLU -> Dropout(0.5) -> Linear(32 -> 2) | [PROPOSED]: T says "MLP" only; sizes taken from earlier code and labelled as such |
| Loss | 2-class cross-entropy | [OWNER] |

## 9. Training (shared by global training and all strategies)
| Item | Specification | Label |
|---|---|---|
| Optimiser, LR, batch | Adam, 1e-3, batch 64, identical for all strategies | [P] Table I, p. 591 §F |
| Class balance | each epoch uses all pre-ictal training windows and an equal-size random sample of inter-ictal windows (re-drawn every epoch); validation and test keep the natural ratio | [PROPOSED] for P's "controlled sampling" |
| Epoch cap | 100 | [PROPOSED] (P says a fixed cap exists but not its value) |
| Early stopping | model selection on best validation F1 [P]; training stops when validation loss has not improved for 10 epochs ("validation-loss convergence", P p. 591 §D) | patience [PROPOSED] |
| Seeds | 3 runs per experiment, seeds 0, 1, 2 | count [P]; values [PROPOSED] |

## 10. Target-subject split (adaptation vs test)
P does not describe it, but without it the adapted F1 would be measured on training data.

| Item | Specification | Label |
|---|---|---|
| Split | **Chronological.** Leading seizures sorted by time; the first ceil(n/2) form the adaptation part, the rest the test part. Inter-ictal windows are split at the same point in time | [PROPOSED] (mirrors deployment: adapt on the past, evaluate on the future; no temporal leakage) |
| Validation inside adaptation | the chronologically last 20 % of the adaptation part | [PROPOSED] |
| P_initial | zero-shot F1 of the global model on the **same test part** used for P_final, so delta F1 compares like with like | [PROPOSED] |
| Subjects with 2 leading seizures (chb11, chb19) | 1 seizure for adaptation, 1 for test | [PROPOSED]; results flagged as low-sample |

Alternative **[OPEN] O-4**: leave-one-seizure-out inside each target (more data-efficient, about 6x more runs).

## 11. Adaptation strategies
All start from the trained global model of the fold and use only the target's adaptation part.

| Strategy | What P says (p. 591 §D) | Specification | Label |
|---|---|---|---|
| S1 Fine-tuning | "fine-tuned a restricted subset of parameters" | Freeze both GAT layers; train the classifier head only | subset from T Table 11 [P+T] |
| S2 Distillation | "transferred soft-label representations from the global model to a smaller student" | Student: GCNConv(12 -> 32) -> ReLU -> GCNConv(32 -> 32) -> ReLU -> mean pool -> Linear(32 -> 16) -> ReLU -> Linear(16 -> 2). Loss = 0.5 x KL(teacher/T, student/T) x T^2 + 0.5 x cross-entropy, T = 3. Teacher frozen. Student is the deployed model | GCN student [P+T]; sizes, T, alpha [PROPOSED] (from earlier code, labelled) |
| S3 Sub-graph | "limited updates to the attention-salient electrode subgraph" | Rank nodes by mean layer-2 attention received, averaged over the target's adaptation windows; keep the top 5; fine-tune the global model on the **induced 5-node subgraph** (features and edges of those nodes only); test on the same subgraph | top-5 [P+T]; rest **[OPEN] O-5** |
| S4 Full retraining | "updated all parameters"; elsewhere "full retraining" | **[OPEN] O-6** (see below) | |

**O-5 (S3), options:** (a) induced 5-node subgraph, all parameters trainable (recommended: matches "subgraph"); (b) full graph, but features of the other 18 nodes set to zero (a feature-masking variant described in T); (c) induced subgraph, classifier head only.

**O-6 (S4), options:** (a) start from the global model and fine-tune **all** parameters on the target's adaptation data (recommended: the only operational statement in P is "updated all parameters", and Algorithm 1 applies Execute(S*, M_Global, X_new) to the global model); (b) re-initialise and train only on the target (T Table 11; conflicts with "updated" and is a thesis detail that changes P); (c) retrain the global model from scratch on the 21 training subjects plus the target's adaptation data (fits "full retraining" and its 120 min cost, but P never mentions pooling).

## 12. CAPS and ACAS
| Item | Specification | Label |
|---|---|---|
| Step 1 | If P_initial >= 0.88: no adaptation, record and stop | [P] Algorithm 1 |
| Step 2 | Run all four strategies and **measure** P_final and cost (P does not say how to "estimate" them; T says they are based on measured performance) | [P+T] |
| CAPS | (P_final - P_initial) / cost_minutes if P_final >= 0.88, else 0 | [P] Eq. 8-9 (Eq. 9's ">= 0" read as ">= tau_F1", per P's own text) |
| Step 3 | S* = argmax CAPS; if none reaches 0.88, S4 (and a flag is logged) | [P] |
| Cost | wall-clock minutes from model initialisation to the early-stopping point, excluding data loading; measured with CUDA synchronisation on GPU | [P] p. 591 §D; sync detail [PROPOSED] |
| ACAS reporting | per-subject chosen strategy, mean F1 under ACAS, mean adaptation time under ACAS vs uniform S4. Also reported: the total time of evaluating all four strategies (what ACAS actually costs per patient) | [P] + extra transparency [PROPOSED] |

## 13. Evaluation and statistics
| Item | Specification | Label |
|---|---|---|
| Metrics | accuracy, precision, recall, F1 (pre-ictal positive), on each target's test part | [P] |
| Aggregation | per subject: mean of 3 seeds; reported: mean +/- std over the 22 subjects | [P] (3 runs); aggregation order [PROPOSED] |
| Tests | Shapiro-Wilk on paired per-subject differences; if normal, paired two-tailed t-test, alpha = 0.05; otherwise also Wilcoxon signed-rank (reported alongside, not instead) | [P]; non-normal fallback [PROPOSED] |
| Multiple comparisons | P reports none. The 6 strategy pairs will be reported uncorrected (as P) and with Holm correction | extra [PROPOSED] |

## 14. Ablations (P p. 594-595)
| Ablation | Specification | Label |
|---|---|---|
| GCN instead of GAT | GCNConv(12 -> 64) -> ELU -> GCNConv(64 -> 64) -> ELU, same head and training | [P]; sizes [PROPOSED] (match the GAT's output size) |
| Fully connected graph | all 253 edges (no threshold) | [P] |
| Without CAPS selection | P does not say what replaces it. Proposed: uniform S1 for every subject (the cheapest fixed policy) and, separately, best-F1 selection | **[OPEN] O-7** |
| Per-subject variance | variance of F1 across subjects before and after ACAS | [P] |

## 15. Attribution (P Eq. 10)
| Item | Specification | Label |
|---|---|---|
| Score | I_i = L2 norm over the 12 features of abs(dS / dX_i), S = pre-ictal logit | [P]; L2 aggregation [PROPOSED] |
| Model and data | the deployed model of each subject (ACAS choice), on that subject's test pre-ictal windows; averaged per subject, then across subjects | [PROPOSED] |

## 16. Logging per experiment
Config file, seeds, fold and subject IDs, window counts, training/validation curves, checkpoint, metrics, wall-clock times, GPU/CPU model, package versions.

---

## Open items needing your answer
O-1 duplicate T8-P8 channel; O-2 window step; O-3 sub-band edges; O-4 target split variant; O-5 S3 definition; O-6 S4 definition; O-7 no-CAPS ablation.
And approval (or changes) for every [PROPOSED] item.

## References for proposed values
- N. D. Truong et al., "Convolutional neural networks for seizure prediction using intracranial and scalp electroencephalogram", *Neural Networks* 105:104-111, 2018 (preprint arXiv:1707.01976): CHB-MIT, SPH 5 min, SOP 30 min, inter-ictal >= 4 h, seizures < 30 min apart merged, 13 of 23 cases eligible.
- T. Maiwald et al., "Comparison of three nonlinear seizure prediction methods by means of the seizure prediction characteristic", *Physica D* 194:357-368, 2004: SPH/SOP definitions.
