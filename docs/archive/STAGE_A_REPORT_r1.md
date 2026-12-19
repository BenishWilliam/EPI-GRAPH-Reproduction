# Stage A report: chb01 only (spec v0.3)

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

## 9. Decisions needed from you

- **D-1 Post-ictal exclusion for pre-ictal windows.** Spec §5 excludes "post-ictal" windows but gives no length, and the current build only removes ictal windows. In chb01, seizure 2's pre-ictal period is almost all within 30 min after seizure 1, and seizure 4's starts 12.5 min after seizure 3. Effect on chb01 usable seizures: 0 min (current) 7; 10 min 7; 30 min 5 (seizure 2 at 1 %, seizure 4 at 41 % coverage, both dropped); 60 min 5. Recommendation: 30 min, the same as the leading-seizure gap.
- **D-2 Stricter flat-signal check.** Raise the invalid-window threshold from std < 0.001 µV to std < 1 µV on any channel (would remove the 11 near-flat windows). Recommendation: yes; it is a validity check, not a method parameter.
- **D-3 Validation rule (§10.2).** The spec's rule (last 20 % of the adaptation part by time) gives a validation set with **no inter-ictal windows** for chb01 (574 windows, all pre-ictal). The pilot used the last 20 % of each class instead. Recommendation: adopt "last 20 % of each class within the adaptation part", with guard bands.
- **O-8 (still open).** ACAS selects using the validation part and reports test F1 of the chosen strategy. Note D-3: within-subject validation is optimistic, which affects ACAS selection too.

## 10. Limitations

- The pilot used a subsample (all pre-ictal, 1/9 of inter-ictal); F1 is not at the natural ratio.
- MNE comparison ran in the container, not on your computer (same code, same numpy).
- Nothing about the paper's results is tested yet: that needs M_Global trained with LOPO (Stage B onward).

## 11. Next step (after your review)

Apply your answers to D-1 to D-3, rebuild chb01, then process the other 22 cases (chb02-chb23) with the same script and report counts per case before any training.
