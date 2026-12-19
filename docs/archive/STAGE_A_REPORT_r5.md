# Stage A report: chb01 only (spec v0.3), revision 5 (final draft for review)

Revision 5 (2026-12-15): early stopping now monitors class-balanced validation loss (approved), the chb01 pilot was re-run (§7c), and O-8 is described in full for your decision (§12). Revision 4 is in `docs/archive/STAGE_A_REPORT_r4.md`.

Revision 4 (2026-12-15): your D-3 decision (option 2 + class-balanced F1 + eligibility checks) is implemented and the chb01 pilot re-run (§7b). Revision 3 is in `docs/archive/STAGE_A_REPORT_r3.md`.

Revision 3 (2026-12-15): D-2 raw-constant check implemented and chb01 rebuilt into `data_processed/r3_d2/` (§5b); the three validation options compared and the checkpoint-selection failure investigated using adaptation data only (§9). The test part was not used for anything in revision 3. Revision 2 is in `docs/archive/STAGE_A_REPORT_r2.md`.

Revision 2 (2026-12-15) applies your decisions D-1 (30 min post-ictal exclusion), D-2 (threshold unchanged; evidence in §5a) and D-3 (chronological validation from adaptation data only; §7a). chb01 was rebuilt into `data_processed/r2_d1d3/`; the first build in `data_processed/` and the first pilot result are kept unchanged. Revision 1 of this report is in `docs/archive/STAGE_A_REPORT_r1.md`. Sections 2-8 below describe the first build unless marked "rev 2".

Date: 2026-12-14. Scope: chb01 only, as instructed. No other patient was processed. No original file was changed, moved or deleted; all outputs are inside `EPI_GRAPH_reconstruction/`.

Result labels used here: **Reproduced** (none yet), **Preliminary** (the pilot in §7), **Simulated** (none). No published number is reproduced or compared in this report.

## 1. What was run, and where

| Step | Where | Outcome |
|---|---|---|
| Unit tests, preprocessing (16) | your computer (Python 3.10, numpy 2.2.6, scipy 1.15.3) and container | all pass |
| Filter vs MNE 1.13.2 (2) | container (MNE is not on your computer) | pass: identical coefficients (atol 1e-12) and identical filtered signal |
| Model tests (6) | container (torch 2.5.1, torch_geometric 2.6.1) | all pass |
| chb01 graph build | your computer, next to the raw EDFs | 42/42 files processed, ~70 s per pass |
| Preliminary pilot | container, on a subset copied from your computer | see §7 |

Commands: `python -m unittest tests.test_pipeline tests.test_against_mne tests.test_models`; `python scripts/build_subject.py --raw <data/raw> --case chb01 --out data_processed [--max-seconds 140]` (files are cached, so a re-run resumes); `python scripts/pilot_within_subject.py --data ... --manifest ... --out results/preliminary/chb01_pilot.json`.

## 2. Data loading and patient identification

- Source: `data/raw/chb01` (42 EDF files, `chb01-summary.txt`). EDFs are read by a small numpy reader (`src/epigraph/data/edf.py`), read-only.
- Integrity: all 42 files match PhysioNet's `SHA256SUMS.txt`.
- Timeline: absolute time from the summary file start/end times (handles the midnight roll-over). Recorded: 40.6 h in 42 files (two short files: chb01_20 44 min, chb01_26 39 min, chb01_27 10 min).
- Seizures: 7, all leading (gaps from the previous seizure's end are >= 30 min). Pre-ictal coverage 100 % for all 7 (none dropped by the 50 % rule).
- chb21 (same person, recorded 1.5 years later) was not touched; it is merged with chb01 only at the LOPO stage.

## 3. Channels and graph construction

- Every file has the same 23 labels in the canonical order, including the duplicated `T8-P8` (positions 15 and 23). All 23 are used as nodes (O-1). Sampling rate 256 Hz in every file. No file skipped.
- Graph per window: Pearson correlation of the 23 filtered signals, edge if |r| > 0.70, undirected, binary, no stored self-loops.
- Edges per graph: mean 11.6, min 2, max 173 (of 253 possible). No graph without edges. Note: the two T8-P8 copies are identical signals (r = 1), so every graph has at least that edge; that is why the minimum is never 0.

## 4. Filtering and windowing

- Zero-phase FIR band-pass 0.5-40 Hz, built exactly like MNE's default (Hamming firwin, 1,691 taps). The first version did not match MNE (MNE builds the band-pass as the difference of two low-pass filters of different lengths); fixed, and now identical to MNE.
- Each file is filtered as a whole. The filter reaches 3.30 s into the past and future; the guard band at chronological boundaries is therefore one 4 s window, dropped on each side.
- Windows: 4 s, no overlap. 36,496 windows in total; 7,178 excluded (ictal, horizon, within 1 h of a seizure but not pre-ictal); 29,318 labelled, of which 3 were invalid, leaving 29,315.

| | windows | hours |
|---|---|---|
| Pre-ictal (7 seizures) | 3,064 | 3.4 |
| Inter-ictal (>= 1 h from any seizure) | 26,251 | 29.2 |
| Invalid (flat channel / NaN / Inf), removed | 3 (chb01_42) | |

## 5. Features

- Welch PSD (Hann, 512-sample segments, 50 % overlap), trapezoid integration over 12 equal-third sub-bands, log10. Array: 29,315 x 23 x 12, all finite.
- Data-quality note: 11 inter-ictal windows (chb01_40, chb01_42) have extremely low power on all channels (log10 power down to -10.8, against a median of 1.4). They passed the flat-channel check (std < 0.001 µV), which is too permissive for these recordings. Not removed; see decision D-2.

## 6. Model architecture (checks only, no M_Global trained yet)

- `GlobalGAT`: GATConv(12->64, 4 heads) -> ELU -> GATConv(256->64, 1 head) -> ELU -> mean pool -> 64-32-2 head; dropout 0.6; 22,562 parameters. `StudentGCN` (S2) is smaller.
- Tests: output shapes; gradients reach every parameter; S1 changes only the head; S3/S4 change GAT layers and head; S2 teacher frozen; **the teacher model is unchanged after every strategy** (fixes the original bug where the "fine-tuned" model was the teacher); S3 salience from layer-2 attention, top-5 nodes, induced 5-node sub-graph.

## 7. Preliminary pilot (within chb01; not the paper's protocol)

**Label: Preliminary.** A fresh GlobalGAT trained on earlier chb01 data and tested on later chb01 data. Not LOPO, no M_Global, not S1-S4. Not comparable with any published number. Purpose: check the pipeline end to end.

- Data: all 3,064 pre-ictal windows and every 9th inter-ictal window (2,917), because the full file is too large to copy off your computer. So the test set does not have the natural class ratio; F1 depends on that ratio, specificity and AUC do not.
- Split: seizures 1-4 adaptation, seizures 5-7 test (split at 16.1 h), guard bands applied, no time overlap (asserted).
- Training as spec §9: Adam 1e-3, batch 64, balanced epochs, best validation F1, stop after 10 epochs without validation-loss improvement. 3 seeds.

| Test part (seizures 5-7) | mean ± sd over 3 seeds |
|---|---|
| F1 (pre-ictal) | 0.727 ± 0.002 |
| Sensitivity | 0.752 ± 0.004 |
| Specificity | 0.779 ± 0.004 |
| AUC | 0.798 ± 0.005 |

Reading: the model learns a signal that carries over to later, unseen seizures of the same person. Validation F1 was 0.99, much higher than test, because validation windows sit right next to training windows in time; validation is optimistic within one subject (see D-3). Training took 3-5 s per seed on CPU.

## 8. Errors found and fixed during Stage A

1. **Filter did not match MNE** (coefficients and output). Fixed; verified identical.
2. **Pre-ictal windows overlapped an earlier seizure.** Pre-ictal (35 min before onset incl. horizon) is longer than the 30 min leading-seizure gap, so seizure 2's pre-ictal reached back into seizure 1 (10 windows were ictal). Fixed: any window overlapping a seizure is now excluded; unit test added.
3. **Background job stopped** when the remote call ended. Fixed with per-file caching and a time budget; the build resumes where it stopped.

## 4a. Rev 2: chb01 rebuilt with D-1 and D-3

- Usable leading seizures: **5 of 7** (seizures 1, 3, 5, 6, 7 in time order). Seizure 2 keeps 1 % of its pre-ictal period and seizure 4 keeps 41 % after the 30 min post-ictal exclusion; both fall below the 50 % rule and are dropped.
- Windows: 28,431 kept: **2,180 pre-ictal** (2.4 h) and 26,251 inter-ictal (unchanged). 3 invalid windows removed (unchanged). Edges per graph: mean 11.6, min 2, max 173; none empty.
- D-3 split (counts from the build manifest):

| Part | Windows | Pre-ictal | Inter-ictal | Seizures |
|---|---|---|---|---|
| Adaptation-train | 10,710 | 898 | 9,812 | 1, 3 |
| Adaptation-validation | 614 | 448 | **166** | 5 |
| Test (never used before testing) | 17,107 | 834 | 16,273 | 6, 7 |
| Dropped at boundaries | 0 | | | |

  Both boundaries fall inside excluded ictal/post-ictal time, so the boundary gap removed no windows; no window lies within 7.3 s (one window plus filter reach) of a boundary on the other side.
- **Limitation (documented, test data not borrowed):** the validation block has only 166 inter-ictal windows (11 min), all from one stretch between 1 h after seizure 4 and 1 h before seizure 5.

## 5a. Rev 2: D-2 evidence, the 11 low-power windows

Criterion: any feature below log10 power -3 (median of all features 1.4). All 11 are inter-ictal, in chb01_40 (1) and chb01_42 (10). Full numbers: `results/stage_a/chb01_low_power_windows.json`.

| File, start (s) | Channels with a low feature | Lowest feature | Raw std, lowest channel (µV) | Raw std, median channel (µV) | Distinct raw values, lowest channel | Reading |
|---|---|---|---|---|---|---|
| chb01_40, 1120 | 4 | -3.4 | 8.4 | 27.8 | 74 | normal amplitude; one weak sub-band. Looks like valid EEG |
| chb01_42, 2304 | 1 | -3.1 | 5.9 | 11.2 | 66 | as above, valid |
| chb01_42, 2392 | 16 | -9.9 | 0 | 0 | 1 | 16 channels exactly constant: signal dropout |
| chb01_42, 2396 | 23 | -9.3 | 0 | 0 | 1 | 21 channels exactly constant: dropout |
| chb01_42, 2460 | 1 | -6.4 | 0 | 24.5 | 1 | one channel exactly constant, others normal |
| chb01_42, 2468 | 1 | -8.5 | 0 | 21.5 | 1 | one channel exactly constant |
| chb01_42, 2616 | 23 | -8.9 | 0 | 0 | 1 | all 23 channels constant (peak-to-peak 0 µV): full dropout |
| chb01_42, 2628 | 3 | -8.6 | 0 | 30.0 | 1 | 3 channels exactly constant |
| chb01_42, 2648 | 1 | -10.8 | 0 | 43.2 | 1 | one channel exactly constant |
| chb01_42, 2660 | 1 | -5.5 | 2.2 | 32.6 | 42 | very low amplitude but varying; could be valid |
| chb01_42, 2912 | 1 | -3.8 | 26.3 | 59.0 | 176 | normal amplitude; valid |

What this shows:
- 7 of the 11 contain channels whose **raw** samples are exactly constant (one repeated value for the whole 4 s). That is recording dropout, not low-amplitude EEG. The other 4 vary normally and should stay.
- The current flat check missed them because it is applied to the **filtered** signal. The filter spreads up to 3.3 s of neighbouring signal into a flat stretch (filtered std up to 11 µV on a channel that is constant in the raw file), so those windows carry filter artefacts, not EEG.
- So the evidence does **not** support raising the threshold to 1 µV (that could also hit window 2660). It supports a different check: mark a window invalid when any channel is exactly constant in the raw data. In chb01 this would remove exactly these 7 windows (all inter-ictal) and nothing else (rebuild diagnostic `raw_constant_channels`). Nothing has been removed; your decision is needed.

## 7a. Rev 2: preliminary pilot with D-1 labels and D-3 validation

**Label: Preliminary.** Same design as §7 (within chb01, fresh GAT, 3 seeds), but now on **all** windows, so the test part has its natural ratio (834 pre-ictal of 17,107, 4.9 %). Features were copied as float16 (max error 0.004 in log10 power). Result: `results/preliminary/chb01_pilot_r2.json`.

| Test part (seizures 6, 7) | mean over 3 seeds |
|---|---|
| F1 (pre-ictal) | 0.167 |
| Sensitivity | 0.917 |
| Specificity | 0.535 |
| AUC | 0.771 |

What happened, plainly:
- On validation, the model ranked the 166 inter-ictal windows **above** the pre-ictal ones (validation AUC about 0.00 in every epoch, specificity 0). Validation loss rose from the first epoch, training stopped at epoch 11, and the best-F1 checkpoint was epoch 2 in all seeds, chosen because predicting almost everything as pre-ictal scores well on a validation set that is 73 % pre-ictal.
- The selected models are therefore barely trained and biased towards "pre-ictal", which explains high sensitivity, low specificity and low F1 at the natural class ratio. AUC 0.77 shows some ranking ability remains.
- The first pilot's F1 0.73 is **not** comparable: it used 1 in 9 inter-ictal windows and a validation set adjacent to training data.
- Conclusion for the method, not the model: in chb01 the D-3 validation block is too small and unrepresentative for model selection. This is the limitation D-3 asked me to document; no test data were used to work around it.

## 5b. Rev 3: raw-constant check (D-2, approved)

- Rule: a window is invalid if at least one raw (unfiltered) EEG channel has the same value in all 1,024 samples. No amplitude threshold. The earlier filtered-signal check is kept. Code: `src/epigraph/data/validity.py`; unit test checks that tiny-but-varying and almost-constant channels are kept.
- chb01 rebuilt (`data_processed/r3_d2/`): **10 windows invalid**, all in chb01_42 and all inter-ictal: the same 3 as before plus the 7 dropout windows from §5a. The 4 low-amplitude but varying windows are kept. No pre-ictal window affected.
- Totals now: 28,424 windows (2,180 pre-ictal, 26,244 inter-ictal). Edge maximum fell from 173 to 97 (the 173-edge graph was a dropout window). Train/validation counts unchanged; test part 17,100 windows (834 pre-ictal).

## 7b. Rev 4: pilot with the approved validation strategy

**Label: Preliminary.** Within chb01 only; fresh GAT; not LOPO, no M_Global, not S1-S4; not comparable with any published number. Data: `data_processed/r3_d2` (D-1, D-2 applied). Script `scripts/pilot_within_subject_v3.py`; result `results/preliminary/chb01_pilot_v3.json`. Earlier pilot results are kept unchanged.

Split (option 2, `split.assign_parts_v3`):

| Part | Pre-ictal | Inter-ictal | Notes |
|---|---|---|---|
| Train | 898 (seizures 1, 3) | 7,980 | |
| Validation | 448 (seizure 5) | 1,994 | 3 train/validation boundaries; 4 windows dropped by gaps; 448 training windows lie after the first validation window (disclosed) |
| Test | 834 (seizures 6, 7) | 16,266 | evaluated once per seed, after selection |

Selection: every epoch run was eligible (validation AUC 0.81-0.91, balanced F1 above the 0.667 baseline); selected epochs 7, 10, 7. No seed was flagged "validation uninformative".

| Test part (natural ratio, 4.9 % pre-ictal) | mean ± sd, 3 seeds |
|---|---|
| F1 (plain) | 0.195 ± 0.003 |
| F1 (class-balanced) | 0.782 ± 0.004 |
| Sensitivity | 0.877 ± 0.016 |
| Specificity | 0.635 ± 0.014 |
| AUC | 0.772 ± 0.004 |

Reading:
- Selection now picks trained checkpoints with sensible validation behaviour.
- On later seizures the model catches most pre-ictal windows but raises many false alarms (specificity 0.64). Plain F1 is low mainly because pre-ictal windows are rare (4.9 %).
- Test AUC (0.77) is well below validation AUC (0.90). This fits the disclosed risk of option 2, that its validation data lie earlier than some training data, and the possible state confound in §9.2.

Observation needing a later decision (no change made):
- **Early stopping (spec §9: validation loss, patience 10) ended every seed at epoch 11.** Plain validation loss was lowest at epoch 1, because validation is 82 % inter-ictal and the model is trained on balanced batches.
- Selection still happened within epochs 1-11, but the cap may stop training early.
- A class-balanced validation loss for early stopping would match the selection rule. That is your call before Stage B.

## 7c. Rev 5: pilot with class-balanced early stopping

**Label: Preliminary** (same scope as §7b). Script `scripts/pilot_within_subject_v4.py`; result `results/preliminary/chb01_pilot_v4.json`; earlier results unchanged.

- Early stopping: class-balanced validation loss, patience 10, min improvement 1e-4. Selection: best class-balanced validation F1 among eligible epochs (AUC > 0.5, above the 0.667 baseline). Test data used only for the final evaluation of the selected checkpoint.
- Saved checkpoints (not for Git): `checkpoints/stage_a/chb01_pilot_v4_seed0_epoch7.pt`, `..._seed1_epoch10.pt`, `..._seed2_epoch12.pt`.
- Training stopped at epochs 12, 11, 12. The class-balanced validation loss was also lowest at epoch 1-2 (0.53-0.56) and then rose, while validation balanced F1 kept improving (0.77-0.83 at epoch 1 to 0.90-0.92 at epochs 7-12) and AUC stayed at 0.89-0.90.
- So in chb01 the switch changed little: the loss rises because the model becomes over-confident on the windows it gets wrong, even while its ranking and decisions improve. Selected epochs: 7, 10, 12 (v3: 7, 10, 7).

| Test part (natural ratio, 4.9 % pre-ictal) | mean ± sd, 3 seeds |
|---|---|
| F1 (plain) | 0.196 ± 0.004 |
| F1 (class-balanced) | 0.781 ± 0.004 |
| Sensitivity | 0.873 ± 0.018 |
| Specificity | 0.639 ± 0.018 |
| AUC | 0.772 ± 0.004 |

Seeds 0 and 1 are identical to v3, because their selected epochs were reached before either stopping rule fired; seed 2 trained one epoch longer and selected epoch 12.

## 9. Validation strategy (rev 3): options and investigation (decided: option 2 + balanced F1 + checks)

All numbers in this section come from the adaptation part only (seizures 1, 3, 5; 0-18.4 h). The test part (seizures 6, 7) was dropped when the data were loaded and was not looked at. Script: `analysis/validation_study.py`; output: `results/stage_a/chb01_validation_study.json`. Curves: fresh GAT, 60 epochs, no early stopping, 3 seeds per option. Label: diagnostic, Preliminary.

### 9.1 The three options

| | Option 1: current block | Option 2: last 20 % of inter-ictal | Option 3: change the selection metric |
|---|---|---|---|
| What validation holds | One contiguous block at the end of adaptation: pre-ictal of seizure 5 and the inter-ictal data since seizure 4 | Pre-ictal of seizure 5, plus the chronologically last 20 % of adaptation inter-ictal windows, with a gap at every boundary | Either option's data; select the checkpoint by F1 with class-balanced weights (or AUC / balanced accuracy) instead of plain F1 |
| Train, pre-ictal / inter-ictal | 898 / 9,812 | 896 / 7,980 | as chosen option |
| Validation, pre-ictal / inter-ictal | 448 / **166** (11 min) | 448 / **1,992** (2.2 h, in 2 runs: 11.5-13.5 h and 16.3-16.5 h) | as chosen option |
| Windows dropped by boundary gaps | 0 | 8 | - |
| Strict time order (all training before validation) | yes | **no**: 446 training windows (seizure 3's pre-ictal, 13.9-14.4 h) lie after the first validation run | as chosen option |
| Validation AUC during training | about 0.00 at every epoch (inverted) | 0.80-0.90 | unchanged by the metric |
| Epoch chosen by plain F1 (3 seeds) | 2, 2, 2 | 12, 9, 8 | balanced F1 also gives 2, 2, 2 with option 1 |
| Advantages | Strictly chronological; simple; no interleaving | Validation is large and varied enough to rank checkpoints; selection behaves sensibly | Removes the class-mix bias (option 1's validation is 73 % pre-ictal, so "everything pre-ictal" already scores F1 0.84) |
| Disadvantages | Too small and unrepresentative in chb01; selection picks an untrained model | Not strictly chronological; validation inter-ictal sits earlier than some training data, so validation may be easier than the future test period | Does not fix an unrepresentative validation set; the paper names "best validation F1" (p. 591), so the metric change is a documented deviation |
| Leakage risk | None found (boundaries inside excluded seizure time) | No overlapping or adjacent windows (gaps enforced, 1,500 s between the nearest validation and training windows around seizure 3), but training uses data recorded after some validation data: a mild "future-to-past" risk within adaptation only. Test separation unaffected | None |

A fourth design was also checked: rolling-origin (forward-chaining) validation inside the adaptation part (train on block 1, validate on block 2; then train on blocks 1-2, validate on block 3). Fold 2 is option 1 and fails the same way. Fold 1 is saturated (AUC 1.00 from epoch 1), so it cannot rank epochs either. Not recommended for chb01.

### 9.2 Why the small validation set selected a barely trained model

1. **The validation inter-ictal windows look more "pre-ictal" than the validation pre-ictal windows** to anything trained on seizures 1 and 3. The AUC is about 0.00 at every epoch, and a plain logistic regression on node-averaged band powers gives the same result (AUC 0.004). So this is a property of the data, not of the GAT.
2. **What the training data teach.** Training pre-ictal windows have high delta/theta/alpha power (about +1.2 to +1.7 SD) and low upper-beta power (about -2 SD) compared with training inter-ictal.
   - The 166 validation inter-ictal windows (04:00-04:12 at night, 1.0-1.1 h from both seizure 4 and seizure 5) show that pattern even more strongly: +1.4 to +2.4 SD slow-wave power, about -2.3 SD beta.
   - Seizure 5's own pre-ictal windows (04:38-05:08) do not show it.
   - A likely explanation is that the model learns a brain-state difference, most plausibly sleep depth or time of day, rather than a pre-ictal signature. That is a hypothesis: no sleep staging is available to confirm it.
3. **Training longer makes validation worse.** The more the model learns that pattern, the worse it does on this block. Validation loss rises from epoch 1, every metric peaks at epoch 1-2, and early stopping fires at epoch 11.
4. **The class mix then rewards the untrained model.** With 73 % pre-ictal windows in validation, predicting nearly everything as pre-ictal gives F1 0.84, so plain F1 picks the barely trained checkpoint.

The selection rule worked as written. The validation block simply gave the wrong signal, and the paper's "best validation F1" rule is sensitive to the class mix.

### 9.3 Proposed solution (no test data used)

1. **Validation data: option 2.** Pre-ictal from the last adaptation seizure; inter-ictal from the chronologically last 20 % of adaptation inter-ictal windows; boundary gaps of one window plus the filter reach. The non-chronological part is disclosed per subject (number of training windows later than validation).
2. **Selection: still "best validation F1" as in the paper, computed with class-balanced weights** so the class mix of the validation set cannot favour "always pre-ictal". Plain F1 is still reported.
3. **Eligibility check.** A checkpoint can be selected only if its validation AUC is above 0.5 and its F1 beats the trivial "always pre-ictal" F1. If no epoch qualifies, the subject is flagged "validation uninformative". Training then uses a fixed epoch count taken from M_Global's own validation on the training subjects (no target data), and the flag is reported.
4. **State confound.** Record time of day for every window and report per-seizure results, so a sleep/time-of-day effect can be detected across subjects. This is not a change to the method.

These are proposals. Nothing has been adopted or tested on the test part.

## 9-r1. Decisions from revision 1 (answered: D-1 30 min; D-2 raw-constant check; D-3 open)


- **D-1 Post-ictal exclusion for pre-ictal windows.** Spec §5 excludes "post-ictal" windows but gives no length, and the current build only removes ictal windows. In chb01, seizure 2's pre-ictal period is almost all within 30 min after seizure 1, and seizure 4's starts 12.5 min after seizure 3. Effect on chb01 usable seizures: 0 min (current) 7; 10 min 7; 30 min 5 (seizure 2 at 1 %, seizure 4 at 41 % coverage, both dropped); 60 min 5. Recommendation: 30 min, the same as the leading-seizure gap.
- **D-2 Stricter flat-signal check.** Raise the invalid-window threshold from std < 0.001 µV to std < 1 µV on any channel (would remove the 11 near-flat windows). Recommendation: yes; it is a validity check, not a method parameter.
- **D-3 Validation rule (§10.2).** The spec's rule (last 20 % of the adaptation part by time) gives a validation set with **no inter-ictal windows** for chb01 (574 windows, all pre-ictal). The pilot used the last 20 % of each class instead. Recommendation: adopt "last 20 % of each class within the adaptation part", with guard bands.
- **O-8 (still open).** ACAS selects using the validation part and reports test F1 of the chosen strategy. Note D-3: within-subject validation is optimistic, which affects ACAS selection too.

## 12. O-8 (open, for your decision): which data ACAS uses to choose a strategy

### What O-8 concerns
ACAS (Algorithm 1, p. 589) computes the zero-shot F1 of the global model (P_initial), runs S1-S4, measures each strategy's F1 (P_final) and time, scores CAPS = (P_final - P_initial) / time for strategies with P_final >= 0.88, and picks S* = the highest CAPS. The F1 under ACAS is then reported per subject and averaged (paper: mean 0.90, no patient below 0.88; allocation S1 62 %, S3 24 %, S2 9 %, S4 5 %).

The paper does not say on **which windows** P_initial and P_final are computed when choosing S*, nor whether the reported F1 of S* comes from the same windows. What it says:
- "PInitial = Evaluate(MGlobal, X new)" and "Estimate the potential performance gain ΔPi = (PFinal,i - PInitial)" (p. 589). X_new, the new patient's data, is not split further.
- "ACAS detected this per patient at deployment, before any knowledge of which group a patient was a member" (p. 593-594). This is a deployment framing: at deployment, future data and labels are not available.
- "The early stopping criterion on the validation F1 was applied equally to all patients" (p. 591). Validation data exist during adaptation, but their role in ACAS is not stated.
- The original code does not resolve it: its F1 values for ACAS are hard-coded constants (Phase 1 audit).

O-8 also has a sub-question, **O-8b: which F1 goes into ACAS and the 0.88 gate.** The paper uses plain F1, and plain F1 depends heavily on the class mix. In the chb01 pilot, plain F1 was 0.70-0.75 on validation (18 % pre-ictal) but 0.19-0.20 on test (4.9 % pre-ictal), while class-balanced F1 was 0.90-0.92 on validation and 0.78 on test. Whether a strategy passes 0.88 therefore depends on both the data and the F1 variant.

### Options and their consequences

| Option | How it works | Consequences |
|---|---|---|
| **A. Select on validation, report on test** | P_initial, P_final and CAPS computed on the target's validation part (§10.2, option 2); S* chosen there; reported ACAS F1 = test F1 of S*. Test-set values of all four strategies also reported, so the selection can be compared with an oracle. | Test stays untouched by any choice, so the reported F1 is an honest estimate. It matches the paper's deployment framing. The validation part is small and, under option 2, optimistic (chb01: validation AUC 0.90 vs test 0.77), so a strategy may pass 0.88 on validation and fail on test; that is reported, not hidden. Allocation percentages and the 68 % time reduction are outputs and may differ from the paper. |
| **B. Select and report on test** (literal reading of "Evaluate(·, X_new)" with X_new = test) | All four strategies scored on the test part; S* chosen there; its test F1 reported. | Selection and reporting use the same data, so the reported F1 is the maximum of four noisy test scores per subject and biased upwards. It cannot be called an independent estimate, and it conflicts with your rule that test data are never used for selection. Closest to how the paper's numbers could have been produced, so useful only as a labelled comparison. |
| **C. Separate selection subset** | Split the target's data three ways: adaptation-train, validation (early stopping and checkpoint), a separate selection set (ACAS), then test. | Cleanest separation, but needs at least 3-4 usable seizures per subject. chb01 has 5 (2 in test); many CHB-MIT subjects have 2-3 after the D-1 rule, so most subjects would lose ACAS or test. Not feasible for most of the cohort. |
| **D. A as primary, B as secondary** | Run A; also report B, clearly labelled "test-selected, optimistic, for comparison with the paper only". | Same as A for the main result, plus a transparent measure of how much test-based selection inflates F1 (the gap B minus A). No extra training: the four strategies are trained once and evaluated on both parts. |

For O-8b there are two choices: (i) plain F1 for the 0.88 gate, as the paper states, computed on whichever part option A or D uses; or (ii) class-balanced F1, consistent with your D-3 selection rule but a deviation from the paper's gate. Plain F1 on validation would follow the validation class mix (option 2: about 18 % pre-ictal), which differs from the test mix.

### Recommendation and evidence
I recommend **D** (A as primary, B as a labelled secondary result), with **O-8b to be decided by you**: I lean towards keeping plain F1 for the 0.88 gate, as the paper defines it, and reporting class-balanced F1 next to it.

Reasons:
1. **Test separation.** Only A and D keep the test part out of every choice, as you required for early stopping and checkpoint selection. Choosing a strategy is the same kind of choice.
2. **Fits the paper.** The paper's own description ("at deployment, before any knowledge...") fits selection on data available before testing.
3. **Feasibility.** C is not feasible for most subjects; the D-1 rule leaves several with only 2-3 usable seizures.
4. **Size of the bias.** The chb01 pilot shows how far validation and test can differ (validation AUC 0.90 vs test 0.77; plain F1 0.70-0.75 vs 0.19-0.20), so the bias of B is likely to be material. Reporting B next to A measures it instead of hiding it.

Limits of this evidence: it comes from one subject and from a within-subject pilot without M_Global or S1-S4, so it shows the direction of the risk, not its size in the paper's protocol.

This decision is yours. Nothing has been implemented for ACAS.

## 10. Limitations

- The pilot used a subsample (all pre-ictal, 1/9 of inter-ictal); F1 is not at the natural ratio.
- MNE comparison ran in the container, not on your computer (same code, same numpy).
- Nothing about the paper's results is tested yet: that needs M_Global trained with LOPO (Stage B onward).

## 11. Next step (after your review)

Apply your answers to the D-2 and D-3 follow-ups, rebuild chb01 once more if needed, and wait for your approval before processing chb02-chb23.
