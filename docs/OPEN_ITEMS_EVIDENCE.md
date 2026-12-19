# Evidence for open items O-1 to O-7 and patient selection

> **HISTORICAL RECORD**
>
> This document records proposals and evidence from its original decision stage, written 2026-12-14. Every item has since been decided. The binding decisions are in `docs/DECISION_LOG.md` and `docs/METHODOLOGY_SPECIFICATION.md` v0.5. Superseded recommendations: **O-7:** the recommendation to record the CAPS ablation as "not reproducible" was not adopted; the owner decided on a uniform S1-S4 ablation (decision log, O-7). **O-4:** the target-split recommendation ("Target-patient adaptation and testing") was replaced by the later decisions D-3 (validation, option 2) and B-5 (ceil(n/2) adaptation seizures). This document is retained unchanged in substance as a record of what was proposed.

Status: 2026-12-14. Read-only evidence; no code written; original files untouched.
P = published paper (journal page numbers). C = original implementation in `<PROJECT_ROOT>` (scripts, processed data, checkpoints, logs). T = final thesis (used only where P is silent).
Each item separates **Published** (what P states), **Original implementation** (what C shows), and **Recommendation** (labelled as an assumption where P is silent).

How C was checked: source code read in full; processed `.pt` files and `.pth` checkpoints inspected by reading tensor sizes from the files (no code executed); `grep` for Welch/PSD across all `.py` and `.html` files.

---

## Patient selection

**Published.** Table 2 (p. 590): "22 pediatric patients (5 male, 17 female)", "24 cases (including 2 re-evaluations)", 198 seizures, ~983 h. Text (p. 590): "22 different subjects included in this study (two of which are re-evaluations)". LOPO with 21 training subjects and 1 target (p. 591). P does not list which cases were used.

**Dataset documentation (PhysioNet CHB-MIT page and local `SUBJECT-INFO`).** 23 cases (chb01-chb23) from 22 subjects, 5 male and 17 female. chb01 and chb21 are the same female subject; chb21 was recorded 1.5 years later (`SUBJECT-INFO`: chb01 F age 11, chb21 F age 13). chb24 was added in December 2010 and is not in `SUBJECT-INFO`. Local `chb24-summary.txt` has no file start or end times and lists only 12 of its 22 EDF files. 198 seizures is the count over all 24 cases (I counted it from the summary files: 182 in chb01-chb23 + 16 in chb24).

**Original implementation.** `eeg_processor.py` processed all `chbXX` folders, including chb24 (only the 12 files listed in its summary). No script selects patients or defines LOPO folds. The only real logs are for "Patient_24".

**Reading.** P's "22 subjects (5 M, 17 F)" matches exactly the PhysioNet description of chb01-chb23. P's "24 cases including 2 re-evaluations" does not match the dataset: there is one re-evaluation (chb21), and chb24 is a separate case of unknown subject. 198 seizures and ~983 h describe the whole database, not necessarily the cases used.

**Recommendation (assumption, P does not list the cases).** 22 LOPO folds = 22 subjects, chb01 and chb21 kept in the same fold. Exclude chb24 because (1) it is not one of P's 22 subjects as characterised by sex, and (2) without recording times its pre-ictal windows cannot be located when a seizure starts early in a file.

---

## O-1. Number of graph nodes (duplicate T8-P8)

**Published.** "The node set V = {v1, ..., v23} corresponds to the 23 scalp electrodes in the 10-20 system" (p. 586); Table I "Number of Nodes 23"; Table 2 "23 (standardized across subjects)"; "all 23 x 22 / 2 = 253 electrode pairs were correlated" (p. 591). P does not list the channels and does not mention bipolar derivations or the duplicated T8-P8.

**Original implementation.**
- `code/01_data_pipeline.py` takes the **first 23 signals** of each EDF, which for the standard CHB-MIT montage includes T8-P8 twice. Checked in `data/processed/chb01/chb01_01_graphs.pt`: 3,600 graphs, node features 23 x 5. So this pipeline used **23 nodes including the duplicate**.
- `eeg_processor.py` (the pipeline that produced the main `*_s5s.pt` files) selects 23 names, but 4 of them (PZ-OZ, T8-T7, FC1-FC2, P3-P4) do not exist in CHB-MIT, and MNE renames the duplicated T8-P8, so it is also not matched. Checked in `chb24_01_graphs_s5s.pt`: 720 graphs, node features **18 x 2**. So these graphs have **18 nodes**, which matches neither P nor the thesis.
- Model code assumes 23 nodes with an invented name list (includes A1, A2, ECG, VEO).

**Recommendation.** 23 nodes = the 23 standard CHB-MIT derivations, selected by name (not position), including both T8-P8 entries. This is the only reading that gives P's 23 nodes and 253 pairs, and it matches the original 23-node pipeline. The duplicate creates one constant edge (r = 1); this will be documented as a property of the dataset. (22 unique channels would contradict P's 23 nodes and 253 pairs.)

---

## O-2. Window length and step

**Published.** "Signals were band-pass filtered at 0.5-40 Hz ..., then segmented into fixed-length sliding windows [20]" (p. 591). **No window length and no step are given anywhere in P.**

**Original implementation.**
- `eeg_processor.py`: **5 s, non-overlapping** (step 5 s), after resampling to 128 Hz; this produced the main processed dataset (`*_s5s.pt`).
- `code/01_data_pipeline.py`: 1 s, non-overlapping, 256 Hz.
- `EPI-GRAPH Methodology Equations.docx` and the earlier thesis text: 5 s at 128 Hz (640 samples).
- Final thesis: **4 s, non-overlapping**, 256 Hz (1,024 samples), with a justification.
- No implementation anywhere uses overlapping windows.

**Recommendation (P silent; assumption).** Use the final thesis value: **4 s windows, non-overlapping** (step 4 s). The final thesis is the later, documented statement, and it keeps 256 Hz as P states (the 5 s versions depended on resampling to 128 Hz, which P does not mention). "Sliding" in P is read as consecutive fixed windows, because no original material uses overlap. If you prefer the original processed-data setting, the alternative is 5 s non-overlapping; I will not use overlap unless you ask.

---

## O-3. PSD sub-band edges

**Published.** "Each node v_i carries a 12-dimensional feature vector h_i constructed from band-specific power. PSD is estimated using Welch's method ... Power is integrated across delta (0.5-4 Hz), theta (4-8 Hz), alpha (8-13 Hz), and beta (13-30 Hz) bands, yielding a 12-dimensional vector (three sub-bands per canonical band)" (p. 587). **No sub-band boundaries, no Welch segment length, and no statement that the thirds are equal.**

**Original implementation.** **No Welch or PSD code exists** anywhere in the project (`grep` for "welch", "psd", "band power" finds only a comment in `eeg_processor.py` saying PSD features "might" be needed). Node features in C are variance and mean (2), five statistics (5), random numbers (12), or 10 features of unknown origin (the source-trained checkpoint has a 10-feature input). The thesis defines 12 features differently (8 time-domain + 4 PSD), which you decided not to use.

**Recommendation (P silent; assumption).** The boundaries cannot be recovered from any source. Options: (a) **equal-width thirds** of each band (recommended: adds nothing beyond "three sub-bands per band"); (b) another split, if you or a co-author can supply the original values. Whatever is used will be labelled as a reconstruction assumption in all outputs. Welch settings (Hann, 2 s segments, 50 % overlap) are also an assumption.

---

## O-4. Target-patient adaptation and testing

**Published.** LOPO: "in each fold, 21 patients' data trained the global GAT, the 22nd served as the unseen target. Within the training pool, a held-out validation subset guided early stopping" (p. 591 §D). "The early stopping criterion on the validation F1 was applied equally to all patients to avoid overfitting when adapting to the patient" (p. 591 §F), which implies a validation set inside each target's adaptation data. Zero-shot F1 is computed first, then each strategy (Algorithm 1, p. 589). **P does not say how a target patient's data is divided into adaptation, validation and test data.**

**Original implementation.** The only real logs (`transfer_learning_results_*.txt`, Patient_24) report "Zero-Shot Val F1", "Best Val F1" and "Final Test F1", so the earlier real experiments used a **train / validation / test split inside the target patient**. Proportions and method are not recorded; the mock `model_trainer.py` prints "Target Train/Val/Test Graphs: 80/10/10". No LOPO code exists.

**Recommendation (split method is an assumption).** Follow P's design (LOPO; zero-shot then adaptation) and the original practice (train/val/test inside the target). For the split itself, use a **chronological split** (earlier seizures and their inter-ictal periods for adaptation, the last part of that as validation, later seizures for testing) rather than a random split of windows. Neighbouring 4 s windows are nearly identical, so a random split would put almost the same data in training and test and inflate F1. I withdraw leave-one-seizure-out as an option, because it is not in P or C.

---

## O-5. S3 (sub-graph strategy)

**Published.** "S3 limited updates to the attention-salient electrode subgraph" (p. 591 §D); named "SubGraphXAI (S3)" (p. 583) and "sub-graph focusing" (abstract). **P does not give the number of channels, how salience is computed, or which parameters are updated.** The number five does not appear in P.

**Original implementation.**
- `epigraph_implementation.py`: ranks channels by layer-2 GAT attention received, summed over the patient's graphs, keeps the **top 5**, then fine-tunes **only the classifier head on the full graph** (the sub-graph is computed but not used for S3).
- `epigraph_model.py`: same top-5 ranking, then fine-tunes **all** teacher parameters on the full graph.
- A sub-graph filtering function exists (keeps the top-5 nodes and edges among them) but is used only for the code's S4.
- Thesis: top-5 by average attention; adaptation updates only the features and weights of that sub-graph (paraphrased).

**Recommendation (k and attention ranking from T and C; update rule is an assumption).** Salience = layer-2 attention averaged over the target's adaptation windows; k = 5 (thesis and both original scripts agree). Adapt by fine-tuning on the **induced 5-node sub-graph**, which is the only option that actually "limits updates to the subgraph" as P says; neither original script does this. Parameters updated: all (the head-only version would make S3 identical to S1 except for the input). This needs your approval because P does not state it.

---

## O-6. S4 (full retraining)

**Published.** "S4 updated all parameters" (p. 591 §D). Also "full retraining (S4, 120 min)" (p. 589), "Full retraining on 120 minutes of compute per patient" (p. 583), Figure 5 caption "S4 (standard full network adaptation)" (p. 594), and Algorithm 1 Step 4: "Execute the selected strategy S* to update M_Global" (p. 589). P never says "from scratch" or "re-initialised".

**Original implementation.**
- `epigraph_implementation.py` / `epigraph_model.py`: S4 is distillation into a student on the top-5 sub-graph. The code's own comment says "S4 is a misnomer". This does not match P.
- The real experiments (logs + checkpoints): `best_model_source_trained.pth` (trained on source patients) was followed by `best_finetuned_model_full*.pth` with "Layer Strategy: Full Fine-tuning" on Patient_24, i.e. **all parameters fine-tuned starting from the pre-trained model**.
- Thesis: re-initialised and trained from scratch on the patient.

**Recommendation.** **Fine-tune all parameters of M_Global on the target's adaptation data.** This follows P's only operational statement ("updated all parameters"), Algorithm 1 ("update M_Global"), Figure 5 ("full network adaptation"), and the original real experiments. The thesis's from-scratch version is not used, per your rule.

---

## O-7. "Without CAPS selection" ablation

**Published.** "When the CAPS-based strategy selection was removed, then the overall F1 was decreased to 0.87, showing that cost-aware selection contributes to the system optimization independent of CAPS-based selection" (p. 595). **No procedure is described** (what replaced the selector is not stated). The GCN ablation sentence on the same page is incomplete ("dropped the F1-score from 0.84"; p. 595 later gives GCN 0.84 vs GAT 0.89).

**Original implementation.** No ablation code exists for any of the three ablations. The thesis has no ablation section.

**Recommendation.** This ablation **cannot be reproduced as published**, because its procedure is unknown. Record it as "not reproducible: procedure not specified" and do not invent one. If you want an optional analysis later, it would be labelled as a new experiment and not as a reproduction. The GCN-replacement and fully-connected-graph ablations are defined well enough in P to be reproduced (layer sizes matched to the GAT, labelled as an assumption).

---

## Summary

| Item | Published (P) | Original implementation (C) | Recommendation | Type |
|---|---|---|---|---|
| Subjects | 22 subjects, 5 M / 17 F; LOPO | all 24 processed; no fold code | chb01-chb23, chb01+chb21 one subject; chb24 excluded | assumption consistent with P |
| O-1 | 23 nodes, 253 pairs | 23 incl. duplicate (old pipeline); 18 (main pipeline, a bug) | 23 incl. duplicate | follows P |
| O-2 | "fixed-length sliding", no values | 5 s / 1 s, never overlapping; thesis 4 s | 4 s, non-overlapping | assumption (thesis) |
| O-3 | 3 sub-bands per band, no edges | no PSD code | equal thirds unless you have the originals | assumption |
| O-4 | LOPO; no target split given | train/val/test inside target | chronological train/val/test | assumption consistent with P and C |
| O-5 | "limited updates to the attention-salient subgraph" | top-5 attention; never trained on the sub-graph | top-5, induced sub-graph, all parameters | assumption |
| O-6 | "updated all parameters" | real runs: full fine-tuning from pre-trained model | fine-tune all from M_Global | follows P and C |
| O-7 | result only, no procedure | none | mark as not reproducible | none |
