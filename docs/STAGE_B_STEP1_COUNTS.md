# Stage B step 1: per-case build counts (no training)

Date: 2026-12-15. Status: **build only. No model was trained, and M_Global was not started.**
Pipeline: spec v0.4 as approved (Stage A plus B-5): 0.5-40 Hz zero-phase FIR, 4 s windows with no overlap, 12 Welch log sub-band features, |r| > 0.70 graphs, 30 min pre-ictal with 5 min SPH, 30 min post-ictal exclusion, inter-ictal at least 1 h from any seizure, D-2 raw-constant check, and the option 2 split with ceil(n/2) adaptation seizures.
Outputs (on your computer only, not for Git): `data_processed/stage_b/<case>_windows.npz` and `<case>_manifest.json`. Logs: `logs/stage_b/`. Counts: `results/stage_b/step1_counts.json` (from `analysis/stage_b_counts.py`).

## 1. Checks

- **Checksums.** All 664 EDF files of chb01-chb23 matched the PhysioNet SHA256 list. No mismatches, and no file was missing from the list.
- **chb01 consistency.** The chb01 rebuild has identical X, adjacency, start times, labels, seizure ids and raw-constant counts to the approved Stage A build (`r3_d2`). Its split equals the approved option 2 counts: train 898 / 7,980, validation 448 / 1,994, test 834 / 16,266. The `part` array stored in r3_d2 is the older D-3 block version; option 2 was applied at pilot time.
- **Code changes during the build.** These change memory use and speed only, and the processing is the same:
  - `build_subject.py` filters channel by channel and computes features in chunks of 450 windows.
  - `build_subject.py` caches skipped files and checksums, so a resume does not re-read them.
  - `edf.py` converts signal by signal. Its output was checked bitwise identical to the previous reader, NaN dummy channels included, on chb13_02, chb01_03, chb12_27 and chb04_05. The previous reader is kept as `analysis/_edf_previous_for_equivalence.py`.
  - Because the code changed, the cache key changed. chb04's finished per-file outputs were copied, with the original kept, into the new cache folder; a note there records why. All other cases were built with a single code version each.
- **Unit tests.** The pipeline unit tests pass on your computer (18 tests; the MNE and torch tests run only in the cloud container).
- **Labels.** The manifests still carry the label `spec_version: 0.3` from the build config. The content follows v0.4, which made no preprocessing changes after v0.3. This is cosmetic, and I will fix the label before any training.

## 2. Per-case counts

Counts are windows of 4 s. "Usable seizures (summary rule)" applies the approved 50 % pre-ictal coverage rule to the summary-file timeline. "With pre-ictal windows saved" counts those seizures that actually have windows after montage skips and validity checks. The test part's inter-ictal hours are the denominator for false alarms per hour.

| Case | Files ok / skipped | Usable seizures (summary rule) | With pre-ictal windows saved | Adapt / test seizures | Pre-ictal | Inter-ictal | Excluded (labelling) | Invalid removed | Edges/graph mean (max) | Train pre / inter | Val pre / inter | Test pre / inter (inter h) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| chb01 | 42 / 0 | 5 | 5 | 3 / 2 | 2,180 | 26,244 | 8,062 | 10 | 11.6 (97) | 898 / 7,980 | 448 / 1,994 | 834 / 16,266 (18.1) |
| chb02 | 36 / 0 | 3 | 3 | 2 / 1 | 1,347 | 27,173 | 3,218 | 1 | 12.0 (79) | 449 / 10,285 | 449 / 2,570 | 449 / 14,309 (15.9) |
| chb03 | 38 / 0 | 6 | 6 | 3 / 3 | 2,407 | 27,349 | 4,445 | 0 | 16.3 (137) | 732 / 13,957 | 449 / 3,488 | 1,226 / 9,900 (11.0) |
| chb04 | 42 / 0 | 3 | 3 | 2 / 1 | 1,242 | 134,759 | 4,418 | 34 | 15.4 (142) | 449 / 43,230 | 449 / 10,806 | 344 / 80,714 (89.7) |
| chb05 | 39 / 0 | 5 | 5 | 3 / 2 | 2,179 | 26,863 | 6,060 | 0 | 8.1 (59) | 895 / 7,622 | 449 / 1,905 | 835 / 17,332 (19.3) |
| chb06 | 18 / 0 | 10 | 10 | 5 / 5 | 4,393 | 44,372 | 11,290 | 5 | 12.9 (90) | 1,701 / 11,346 | 449 / 2,835 | 2,243 / 30,182 (33.5) |
| chb07 | 19 / 0 | 3 | 3 | 2 / 1 | 1,349 | 55,614 | 3,370 | 12 | 18.6 (148) | 450 / 36,644 | 449 / 9,160 | 450 / 9,801 (10.9) |
| chb08 | 20 / 0 | 5 | 5 | 3 / 2 | 2,245 | 9,952 | 5,808 | 0 | 9.1 (47) | 899 / 1,320 | 450 / 329 | 896 / 8,299 (9.2) |
| chb09 | 19 / 0 | 4 | 4 | 2 / 2 | 1,795 | 54,878 | 4,391 | 15 | 8.2 (150) | 449 / 17,306 | 449 / 4,326 | 897 / 33,242 (36.9) |
| chb10 | 25 / 0 | 7 | 7 | 4 / 3 | 3,138 | 33,688 | 8,194 | 0 | 8.3 (57) | 1,348 / 26,166 | 449 / 6,541 | 1,341 / 977 (1.1) |
| chb11 | 35 / 0 | 2 | 2 | 1 / 1 | 737 | 28,799 | 1,777 | 0 | 8.3 (126) | 449 / 28,799 | 0 / 0 | 288 / 0 (0.0) |
| chb12 | 21 / 3 | 10 | 9 | 5 / 4 | 3,605 | 5,088 | 9,923 | 1 | 6.5 (111) | 1,495 / 2,184 | 324 / 545 | 1,786 / 2,355 (2.6) |
| chb13 | 11 / 22 | 4 | 3 | 1 / 2 | 1,342 | 2,738 | 5,820 | 0 | 7.4 (52) | 444 / 1,958 | 0 / 488 | 898 / 288 (0.3) |
| chb14 | 26 / 0 | 5 | 5 | 3 / 2 | 2,131 | 15,207 | 6,062 | 0 | 21.0 (111) | 849 / 2,818 | 384 / 703 | 898 / 11,678 (13.0) |
| chb15 | 39 / 1 | 9 | 9 | 5 / 4 | 4,028 | 15,377 | 15,703 | 0 | 12.1 (105) | 1,791 / 6,210 | 447 / 1,551 | 1,790 / 7,612 (8.5) |
| chb16 | 17 / 2 | 3 | 3 | 2 / 1 | 1,343 | 8,858 | 5,099 | 0 | 13.8 (102) | 449 / 7,084 | 447 / 1,770 | 447 / 0 (0.0) |
| chb17 | 20 / 1 | 3 | 3 | 2 / 1 | 1,348 | 13,981 | 2,142 | 535 | 18.0 (184) | 449 / 2,241 | 449 / 559 | 450 / 11,173 (12.4) |
| chb18 | 35 / 1 | 3 | 3 | 2 / 1 | 1,297 | 26,071 | 3,800 | 0 | 24.4 (130) | 449 / 19,414 | 446 / 4,853 | 402 / 1,800 (2.0) |
| chb19 | 29 / 1 | 2 | 2 | 1 / 1 | 899 | 23,399 | 1,737 | 1 | 22.9 (140) | 450 / 23,399 | 0 / 0 | 449 / 0 (0.0) |
| chb20 | 29 / 0 | 5 | 5 | 3 / 2 | 1,853 | 18,361 | 4,625 | 0 | 6.5 (100) | 897 / 5,778 | 234 / 1,444 | 722 / 11,135 (12.4) |
| chb21 | 33 / 0 | 4 | 4 | 2 / 2 | 1,771 | 25,522 | 2,253 | 0 | 16.1 (95) | 448 / 12,495 | 449 / 3,123 | 874 / 9,900 (11.0) |
| chb22 | 31 / 0 | 3 | 3 | 2 / 1 | 1,138 | 23,370 | 3,390 | 4 | 12.2 (63) | 449 / 16,534 | 449 / 4,132 | 240 / 2,700 (3.0) |
| chb23 | 9 / 0 | 5 | 5 | 3 / 2 | 2,214 | 15,727 | 5,959 | 0 | 10.4 (80) | 866 / 70 | 450 / 16 | 898 / 15,637 (17.4) |
| **Total** | 633 / 31 | 109 | 107 | | 45,981 | 663,390 | 127,546 | 618 | | | | |

chb13's adaptation count is 1 because its second adaptation seizure (index 2) has no saved windows (see §3.1).

Invalid windows by reason (D-2):

| Case | Windows | Reason |
|---|---|---|
| chb17 | 535 | 533 also filtered-flat (a channel dropout; 533 windows is about 36 min) |
| chb04 | 34 | |
| chb09 | 15 | |
| chb07 | 12 | |
| chb01 | 10 | |
| chb06 | 5 | |
| chb22 | 4 | |
| chb02, chb12, chb19 | 1 each | |

All invalid windows had at least one raw-constant channel. No window was non-finite, and no graph was left without edges.

Skipped files: 31, all because required channels are missing (a different montage). No file was skipped for its sampling rate.

| Case | Skipped files |
|---|---|
| chb13 | 22 of 33 |
| chb12 | 3: chb12_27, 28 and 29, which together hold 13 seizures |
| chb16 | 2: chb16_18, which holds 2 seizures, and chb16_19 |
| chb15, chb17, chb18, chb19 | 1 each, with no seizures |

## 3. Problems found (need your decision; nothing changed)

### 3.1 Montage-skipped files leave two "usable" seizures with no data (chb12, chb13)

The coverage rule was applied to the summary timeline, which includes files that are later skipped for a missing montage.

- chb12 seizure index 21 and chb13 seizure index 2 count as usable but have 0 saved pre-ictal windows.
- For chb13, this takes away the validation seizure, so its validation part has no pre-ictal windows (488 inter-ictal only).
- **Proposal:** apply the 50 % rule to the windows actually saved. That gives chb12 9 usable seizures (5 adaptation / 4 test) and chb13 3 (2 / 1, which would make chb13 a single-test-seizure subject). The total becomes 107.

### 3.2 Test parts with no or few inter-ictal windows

- chb11, chb16 and chb19 have **0** inter-ictal test windows. Their last seizures come near the end of the recordings.
- chb13 has 288 (0.3 h) and chb10 977 (1.1 h).
- With no inter-ictal test data:
  - specificity and false alarms per hour cannot be computed;
  - plain F1 is not comparable, because every positive prediction is correct by construction.
- **Proposal:** keep the chronological split and do not borrow data. Report recall only for these subjects, mark specificity, false alarms per hour and F1 "not computable", and leave them out of the plain-F1 average for the 0.88 gate, listed separately. The alternatives would change the approved split rule.

### 3.3 Very little adaptation inter-ictal data in some subjects

| Case | Train inter-ictal | Validation inter-ictal |
|---|---|---|
| chb23 | 70 (4.7 min) | 16 (1 min) |
| chb08 | | 329 |
| chb12 | | 545 |
| chb17 | | 559 |
| chb14 | | 703 |

chb23's validation metrics, and its AUC eligibility check, rest on 16 negative windows. **Proposal:** keep the approved rule, flag chb23 (and chb08) as low-reliability validation in the run records, and rely on the approved fallback when the checks fail.

### 3.4 How chb01 and chb21 form one target subject

The spec says that chb01 and chb21 always go together. It does not say how their seizures are split when they are the target. They were built separately.

**Proposal:** treat them as one timeline in recording order, chb01 then chb21, which is 9 usable seizures. ceil(9/2) = 5, so adaptation would be all 5 chb01 seizures and test would be the 4 chb21 seizures, recorded 1.5 years later.

- Adaptation inter-ictal would be chb01's, with its last 20 % as validation.
- The alternative is to split each case separately and pool the parts.

### 3.5 Class imbalance (information only)

Inter-ictal windows outnumber pre-ictal windows by about 14 to 1 overall, and up to 108 to 1 in chb04 (134,759 vs 1,242). The approved class-balanced loss and selection already address this. Nothing to decide.

## 4. Next

Stopped here as approved. No training until you have reviewed these counts and decided 3.1-3.4.
