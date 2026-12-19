# Stage B data accounting and subject-level evaluation plan

Date: 2026-12-15. Applies the owner decisions on issues 3.1-3.4 of `STAGE_B_STEP1_COUNTS.md`. **No model has been trained. Stage B stays on hold until the remaining decisions (§7) are approved.**
Script: `analysis/stage_b_revised_split.py`. Output: `results/stage_b/step1_revised_counts.json`. Revised part arrays: `data_processed/stage_b/revised_3x/<case>_parts.npz`. The step 1 builds and their original part arrays are unchanged.

## 1. Owner decisions (2026-12-15)

| Issue | Decision |
|---|---|
| 3.1 Skipped files | A seizure is usable only when its EEG windows were saved and passed the required checks: at least 50 % of its 30 min pre-ictal windows (225 of 450) saved after montage skips and validity checks. Initial and final counts are both kept. |
| 3.2 No inter-ictal test data | Recall only where computable. Precision, specificity, F1 and false alarms per hour are marked "not computable" when a test class is absent. These subjects are excluded from the 0.88 average, and the number of contributing subjects is stated. Recall-only results are never treated as equivalent to full results. |
| 3.3 chb23 | Kept, and flagged as a serious reliability limitation (16 inter-ictal validation windows). Unstable validation metrics are not relied on for checkpoint or ACAS selection. Only an already approved fallback may be used; how it works for chb23 must be explained before training (§6). |
| 3.4 chb01 + chb21 | One patient. chb01 is used for adaptation and chb21 for final testing. No windows are mixed between them. chb21 is never used for model, checkpoint, threshold or ACAS selection. Reported as cross-session testing on a later recording from the same patient. |

## 2. Seizures excluded under 3.1 (109 → 107)

| Patient | Seizure (index in case) | Onset (s from case start) | File | Exact reason |
|---|---|---|---|---|
| chb12 | 21 | 69,872 | chb12_29.edf | The file was skipped because none of the 23 required bipolar channels is present under the expected labels (it uses a different montage), so 0 of 450 pre-ictal windows were saved. The summary-file coverage rule had counted it as usable. |
| chb13 | 2 | 135,418 | chb13_40.edf | The file was skipped because 5 required channels are missing (P7-T7, T7-FT9, FT9-FT10, FT10-T8, T8-P8), so 0 of 450 pre-ictal windows were saved. |

No other usable seizure has fewer than 225 saved windows. The lowest are chb20 with 234 and chb22 with 240.

## 3. Revised counts per subject (22 subjects)

Windows are 4 s. "Test inter h" is the denominator for false alarms per hour.

| Subject | Usable seizures initial → final | Adapt / test seizures | Train pre / inter | Val pre / inter | Test pre / inter (inter h) | In 0.88 average | Flags |
|---|---|---|---|---|---|---|---|
| chb01+chb21 | 9 → 9 | 5 / 4 | 1,733 / 20,993 | 447 / 5,247 | 1,771 / 25,522 (28.36) | yes | cross-session test (chb21, ~1.5 years later) |
| chb02 | 3 → 3 | 2 / 1 | 449 / 10,285 | 449 / 2,570 | 449 / 14,309 (15.9) | yes | single test seizure |
| chb03 | 6 → 6 | 3 / 3 | 732 / 13,957 | 449 / 3,488 | 1,226 / 9,900 (11.0) | yes |  |
| chb04 | 3 → 3 | 2 / 1 | 449 / 43,230 | 449 / 10,806 | 344 / 80,714 (89.68) | yes | single test seizure |
| chb05 | 5 → 5 | 3 / 2 | 895 / 7,622 | 449 / 1,905 | 835 / 17,332 (19.26) | yes |  |
| chb06 | 10 → 10 | 5 / 5 | 1,701 / 11,346 | 449 / 2,835 | 2,243 / 30,182 (33.54) | yes |  |
| chb07 | 3 → 3 | 2 / 1 | 450 / 36,644 | 449 / 9,160 | 450 / 9,801 (10.89) | yes | single test seizure |
| chb08 | 5 → 5 | 3 / 2 | 899 / 1,320 | 450 / 329 | 896 / 8,299 (9.22) | yes | small validation (329 inter-ictal) |
| chb09 | 4 → 4 | 2 / 2 | 449 / 17,306 | 449 / 4,326 | 897 / 33,242 (36.94) | yes |  |
| chb10 | 7 → 7 | 4 / 3 | 1,348 / 26,166 | 449 / 6,541 | 1,341 / 977 (1.09) | yes |  |
| chb11 | 2 → 2 | 1 / 1 | 449 / 28,799 | 0 / 0 | 288 / 0 (0.0) | no | single test seizure; no validation; no inter-ictal test data: recall only; 2 usable seizures, low reliability |
| chb12 | 10 → 9 | 5 / 4 | 1,495 / 2,184 | 324 / 545 | 1,786 / 2,355 (2.62) | yes | 1 seizure excluded (3.1) |
| chb13 | 4 → 3 | 2 / 1 | 444 / 2,188 | 449 / 546 | 449 / 0 (0.0) | no | single test seizure; no inter-ictal test data: recall only; 1 seizure excluded (3.1) |
| chb14 | 5 → 5 | 3 / 2 | 849 / 2,818 | 384 / 703 | 898 / 11,678 (12.98) | yes |  |
| chb15 | 9 → 9 | 5 / 4 | 1,791 / 6,210 | 447 / 1,551 | 1,790 / 7,612 (8.46) | yes |  |
| chb16 | 3 → 3 | 2 / 1 | 449 / 7,084 | 447 / 1,770 | 447 / 0 (0.0) | no | single test seizure; no inter-ictal test data: recall only |
| chb17 | 3 → 3 | 2 / 1 | 449 / 2,241 | 449 / 559 | 450 / 11,173 (12.41) | yes | single test seizure |
| chb18 | 3 → 3 | 2 / 1 | 449 / 19,414 | 446 / 4,853 | 402 / 1,800 (2.0) | yes | single test seizure |
| chb19 | 2 → 2 | 1 / 1 | 450 / 23,399 | 0 / 0 | 449 / 0 (0.0) | no | single test seizure; no validation; no inter-ictal test data: recall only; 2 usable seizures, low reliability |
| chb20 | 5 → 5 | 3 / 2 | 897 / 5,778 | 234 / 1,444 | 722 / 11,135 (12.37) | yes |  |
| chb22 | 3 → 3 | 2 / 1 | 449 / 16,534 | 449 / 4,132 | 240 / 2,700 (3.0) | yes | single test seizure |
| chb23 | 5 → 5 | 3 / 2 | 866 / 70 | 450 / 16 | 898 / 15,637 (17.37) | yes | 16 inter-ictal validation windows: serious limitation |
| **Total** | 109 → 107 | | | | | 18 of 22 | |

Changes from step 1:

- **chb12.** The split is unchanged: 5 adaptation and 4 test seizures. Seizure 21 had been a test seizure with no windows.
- **chb13.** It now has 3 usable seizures: 2 adaptation (0 and 6) and 1 test (7).
  - Its validation now has both classes (449 / 546).
  - But its test part has **0 inter-ictal windows**. After the split time, the only saved windows are seizure 7's pre-ictal windows.
  - See §4.
- **chb01+chb21.** The adaptation is all 5 chb01 seizures, using the same option 2 validation rule within chb01. The test is all 4 chb21 seizures and all chb21 inter-ictal windows (28.4 h).
- **Single-test-seizure subjects:** 10 (chb02, 04, 07, 11, 13, 16, 17, 18, 19, 22).

## 4. New consequence of 3.1: chb13 joins the recall-only group

After the exclusion, chb13's test part has pre-ictal windows only. The approved rule for absent test classes therefore applies to it in the same way as to chb11, chb16 and chb19: recall only, with the other metrics not computable, and outside the 0.88 average.

**This brings the subjects contributing to the 0.88 average to 18, not 19.** I applied the rule as written, and ask you to confirm it for chb13.

## 5. How the 0.88 average is calculated

1. **Per subject and seed.** Plain F1 is computed on the subject's untouched test windows, with the pre-ictal class positive, for the deployed model. The deployed model is the ACAS choice, or M_Global if no adaptation is chosen; the ACAS choice itself is made on validation only. This is done for seeds 0, 1 and 2.
2. **Per subject.** The mean of the 3 seed values. Each subject counts once. chb01+chb21 is one subject, scored on chb21's test windows.
3. **Overall.** The unweighted mean of the per-subject values over the **18 subjects** whose test part has both classes. That is all subjects except chb11, chb13, chb16 and chb19. It is reported as "mean plain F1 (n = 18 subjects)", next to the published 0.90, which is labelled Published. Alongside it:
   - the number of the 18 subjects whose plain F1 is at least 0.88;
   - mean class-balanced F1 over the same 18 subjects, labelled as such and never used for the gate;
   - between-seed spread.
4. **The other 4 subjects.** Reported separately, as "recall only, test part has no inter-ictal windows". They are not averaged with the 18 and not counted above or below 0.88.

The per-subject ACAS gate (P_initial and P_final at least 0.88) is a different quantity. It is computed on each subject's validation part, as already approved (O-8 option A).

## 6. How the approved fallback works for chb23, and why it is not enough on its own

**The approved fallback, unchanged (spec §9, D-3):**

1. Train on the adaptation-train part (866 pre-ictal / 70 inter-ictal).
2. After each epoch, compute validation metrics on 450 pre-ictal / 16 inter-ictal windows. Early stopping uses the class-balanced validation loss (patience 10).
3. An epoch is eligible if validation AUC > 0.5 and class-balanced F1 > 2/3. The checkpoint is the eligible epoch with the best class-balanced F1.
4. **The fallback starts only if no epoch is eligible.** In that case the subject is flagged "validation uninformative" and trained for a fixed number of epochs, taken from M_Global's validation on the training subjects (no target data).

**What this means for chb23:**

- With 16 inter-ictal windows, an epoch can pass AUC > 0.5 and balanced F1 > 2/3 by chance.
- Each inter-ictal window then carries about 3 % of the class-balanced weight, so a single window changes the metrics noticeably.
- In most runs the fallback would therefore **not** start, and the checkpoint and stopping epoch would be chosen on these 16 windows.
- ACAS would also compute P_initial and P_final on them. No approved fallback exists for ACAS at all.

This conflicts with your condition not to rely on unstable validation metrics. Meeting that condition needs one more rule, which I have not introduced (§7, R-1).

## 7. Decisions still open before training

- **R-1. Minimum validation size.** **APPROVED 2026-12-15** after the §8 analysis. N_min = max(97, 123) = **123 inter-ictal validation windows**, applied with the same three bands to all 22 subjects:
  - **below 123:** fixed-epoch fallback, the validation set is not used for checkpoint selection, and the subject is flagged. This is chb23, and chb11 and chb19, which have no validation;
  - **123 to 384:** validation-based selection is kept, flagged as lower reliability. This is chb08;
  - **385 or more:** the recommended size is met. This is all other subjects.

  These sample-size figures are lower bounds, because consecutive EEG windows are correlated. Final test data stay untouched. The exact fixed epoch count still had to be specified (§9).
- **R-2. How ACAS treats subjects without usable validation.** This covers chb11 and chb19, and chb23 if R-1 is approved. The paper's gate cannot be computed on validation for them. B-5 left this to be "reported per subject" but did not fix the rule. I will present it after R-1.
- **R-3. chb13 in the recall-only group.** **Confirmed by the owner 2026-12-15**, together with the revised accounting and the 18-subject 0.88 average (§5). The two excluded seizures (§2) stay documented.

### R-1 in 6 points

1. **What the paper specifies.**
   - Model selection on a held-out validation subset, and "validation-loss convergence" (p. 591).
   - It does not say what to do when the target's validation data are too small.
2. **What the original code implements.**
   - Nothing that applies: the adaptation scripts run on random tensors and return hard-coded scores.
   - So they are not evidence.
3. **Proposal [ASSUMPTION].**
   - A target subject's validation is "insufficient" if it has fewer than 100 windows of either class (6.7 min). With the current data this catches chb23 only (16 inter-ictal). The next smallest are chb20 with 234 pre-ictal and chb08 with 329 inter-ictal.
   - For an insufficient subject, the **existing** fallback path is used directly: a fixed number of epochs from M_Global's validation, with no early stopping, checkpoint selection or eligibility check on its validation. The validation windows are left unused rather than merged into training.
   - The subject is flagged "validation insufficient (16 inter-ictal windows)". ACAS follows whatever R-2 decides.
4. **Why a decision is needed.**
   - The approved fallback starts only when no epoch passes the checks.
   - For chb23 it would usually not start, so selection would rest on 16 windows.
5. **Effects.**
   - *Reproducibility:* a fixed, pre-registered rule set before any training. It does not depend on results.
   - *Fairness:* chb23 gets no target-specific selection, like chb11 and chb19. Its result is flagged and still reported.
   - *Compute:* none, or slightly less.
6. **Alternatives.**
   - (a) Keep the existing rules unchanged and only flag chb23. Selection then rests on 16 windows, which conflicts with your condition.
   - (b) A higher threshold, for example 400, would also catch chb08 (329).
   - (c) Report chb23 as zero-shot only. This conflicts with keeping it in the evaluation.

### R-2 in 6 points: ACAS for subjects without usable validation (chb11, chb19, chb23)

**R-2 APPROVED 2026-12-15: S4 by Algorithm 1 default.** The gate is marked "not evaluable". S4 is trained with the calibrated fixed-epoch count (F-1) and flagged. chb23 stays in the 0.88 average (n = 18); chb11 and chb19 stay recall-only. The time saving is reported conservatively.

1. **What the paper specifies.** Algorithm 1 (p. 589):
   - compute P_initial;
   - if P_initial >= 0.88, deploy M_Global;
   - otherwise compute P_final and CAPS for S1-S4 and take the best;
   - if no strategy reaches 0.88, use S4.

   It assumes P_initial and P_final can be measured. It says nothing about subjects where they cannot be.
2. **What the original code implements.** The selector uses hard-coded F1 and cost constants on random data, so it is not evidence.
3. **Proposal [ASSUMPTION].**
   - When the target's validation is absent or insufficient, the ACAS gate is "not evaluable". The subject receives Algorithm 1's own default branch, **S4**, trained with the fixed-epoch fallback.
   - It is flagged "ACAS not evaluable; S4 by Algorithm 1 default".
   - The test results of all four strategies are still reported for it, as already approved, and are never used to choose.
   - In ACAS summaries it counts with S4's cost and S4's test result:
     - chb23 is in the 0.88 average (n = 18);
     - chb11 and chb19 stay recall-only.
4. **Why a decision is needed.** Without a rule, these three subjects would have no ACAS result, or one chosen afterwards, which risks selection by outcome.
5. **Effects.**
   - *Reproducibility:* a fixed rule taken from the paper's own algorithm, set before training.
   - *Fairness:* these subjects cannot benefit from cheaper strategies. This makes the reported ACAS time saving conservative, a little lower than if they could. Their F1 comes from the most expensive strategy and is flagged.
   - *Compute:* none.
6. **Alternatives.**
   - (a) Leave these subjects out of the ACAS summaries (mean F1, time saving, allocation) and report strategies separately. The ACAS average would then be over 17 subjects.
   - (b) Deploy M_Global without adaptation. This is not supported by Algorithm 1, because P_initial is unknown.

## 8. Validation size: analysis requested by the owner (2026-12-15; nothing decided)

**Correction to §6.** A simulation of a model whose scores are pure chance found that it passes both checks (AUC > 0.5 and class-balanced F1 > 2/3) in only 0.2 % of trials with chb23's validation (450 / 16). So "passing by chance" overstated the risk. The real problems with 16 inter-ictal windows are the two below.

**(i) Noise in the selection metric.**
- For a model with true class-balanced F1 0.75, the standard deviation of the measured class-balanced F1 is 0.042 with 16 inter-ictal windows. It is 0.019 with 97 and 0.012 with 385.
- With 16 windows, the best checkpoint is therefore largely decided by noise.

**(ii) The ACAS gate becomes trivial.**
- ACAS uses **plain** F1 on validation, as approved (O-8b), and plain F1 depends on the class ratio.
- On chb23's validation, a model that calls every window pre-ictal scores plain F1 = 2·450/(2·450+16) = **0.983**. That passes the 0.88 gate without detecting anything.

### 8.1 Validation counts for every subject, by class

The specificity half-width assumes independent windows (see 8.2).

| Subject | Val pre-ictal (seizures) | Val inter-ictal (minutes) | Specificity 95 % CI half-width | Always-pre-ictal plain F1 on validation | Below minimum (max(97, trivial-gate bound)) | Below recommended 385 |
|---|---|---|---|---|---|---|
| chb11 | 0 (0) | 0 (0.0) | n/a | n/a | no validation (min 97) | yes |
| chb19 | 0 (0) | 0 (0.0) | n/a | n/a | no validation (min 97) | yes |
| chb23 | 450 (1) | 16 (1.1) | ±0.245 | 0.983 | yes (min 123) | yes |
| chb08 | 450 (1) | 329 (21.9) | ±0.054 | 0.732 | no (min 123) | yes |
| chb12 | 324 (1) | 545 (36.3) | ±0.042 | 0.543 | no (min 97) | no |
| chb13 | 449 (1) | 546 (36.4) | ±0.042 | 0.622 | no (min 123) | no |
| chb17 | 449 (1) | 559 (37.3) | ±0.041 | 0.616 | no (min 123) | no |
| chb14 | 384 (1) | 703 (46.9) | ±0.037 | 0.522 | no (min 105) | no |
| chb20 | 234 (1) | 1444 (96.3) | ±0.026 | 0.245 | no (min 97) | no |
| chb15 | 447 (1) | 1551 (103.4) | ±0.025 | 0.366 | no (min 122) | no |
| chb16 | 447 (1) | 1770 (118.0) | ±0.023 | 0.336 | no (min 122) | no |
| chb05 | 449 (1) | 1905 (127.0) | ±0.022 | 0.320 | no (min 123) | no |
| chb02 | 449 (1) | 2570 (171.3) | ±0.019 | 0.259 | no (min 123) | no |
| chb06 | 449 (1) | 2835 (189.0) | ±0.018 | 0.241 | no (min 123) | no |
| chb03 | 449 (1) | 3488 (232.5) | ±0.017 | 0.205 | no (min 123) | no |
| chb22 | 449 (1) | 4132 (275.5) | ±0.015 | 0.179 | no (min 123) | no |
| chb09 | 449 (1) | 4326 (288.4) | ±0.015 | 0.172 | no (min 123) | no |
| chb18 | 446 (1) | 4853 (323.5) | ±0.014 | 0.155 | no (min 122) | no |
| chb01+chb21 | 447 (1) | 5247 (349.8) | ±0.014 | 0.146 | no (min 122) | no |
| chb10 | 449 (1) | 6541 (436.1) | ±0.012 | 0.121 | no (min 123) | no |
| chb07 | 449 (1) | 9160 (610.7) | ±0.010 | 0.089 | no (min 123) | no |
| chb04 | 449 (1) | 10806 (720.4) | ±0.009 | 0.077 | no (min 123) | no |

### 8.2 Minimum and recommended size, with justification (for the inter-ictal class)

**Why only the inter-ictal class.** By the approved design, the pre-ictal validation class is always one whole seizure's pre-ictal period (option 2). Rule 3.1 already guarantees it has at least 225 of 450 windows. Its windows come from one event, so a window-count rule would suggest more evidence than exists. I propose disclosing this, as now, rather than adding a pre-ictal count rule.

**Proposed minimum: the larger of two bounds, computed per subject before training.**

- **(a) Estimation bound: 97 windows (6.5 min).**
  - This is the smallest n for which the 95 % confidence interval of specificity is at most ±0.10 in the worst case (p = 0.5): n = (1.96 / 0.10)² × 0.25.
  - Below this, a specificity of 0.5 cannot be told apart from 0.3 or 0.7.
- **(b) Gate bound: more than 0.2727 × the validation pre-ictal count.**
  - At this size, a model that predicts pre-ictal for every window scores plain F1 below 0.88: 2p/(2p+n) < 0.88 exactly when n > 0.2727p.
  - Below it, the paper's 0.88 gate on validation can be passed without any discrimination. For 450 pre-ictal windows, the bound is 123.
- The minimum is the larger of (a) and (b). With the current data that is 123 for most subjects. Only chb23 (16) falls below it; chb11 and chb19 have no validation at all.

**Recommended size: 385 windows (25.7 min).**
- This gives a specificity half-width of ±0.05.
- chb08 (329, ±0.054) is the only subject between the minimum and the recommended size. I propose it keeps target-based selection, flagged "validation below recommended size", because it is close to the recommendation and clears both bounds.

**Honest limitation.** Consecutive 4 s windows of the same EEG are correlated, and the inter-ictal validation windows are contiguous blocks. The effective number of independent samples is therefore smaller than the window count, so both numbers are lower bounds, not guarantees. A rule counted in windows (or minutes) is still the most transparent option available before training. Any stricter correction, for example for autocorrelation, would need model outputs, which means training.

### 8.3 What happens below the minimum

This is the existing approved fallback, applied directly instead of waiting for the eligibility check to fail:
1. Train on the adaptation-train part for a fixed number of epochs, taken from M_Global's validation on the training subjects (no target data).
2. No early stopping, checkpoint choice or eligibility check uses the subject's validation windows. They stay unused and are not moved into training.
3. Flag "validation insufficient: n inter-ictal windows (minimum m)".
4. Test windows and test metrics are unchanged.

### 8.4 Effect on checkpoint and ACAS selection

- **Checkpoint selection.** Below the minimum, the checkpoint is the fixed-epoch model. At or above it, the approved rule applies unchanged: class-balanced validation loss for stopping, and class-balanced F1 with the AUC check for the checkpoint.
- **ACAS.** Below the minimum, P_initial and P_final cannot be computed meaningfully. For chb23 the gate would be trivially passed, as shown above. These subjects therefore join chb11 and chb19 in the "ACAS not evaluable" group. What ACAS deploys for that group is **R-2, still open, for your review**.

### 8.5 Consistency and the test data

- The rule uses only validation counts, which are fixed by the approved split and known before any training. It uses no model output and no test data.
- It is applied with the same formula to all 22 subjects.
- It does not move, relabel or remove any window. Test parts stay as in §3 (checked: the rule only reads the validation counts).
- With the current data it changes the selection path for chb23 only (chb11 and chb19 already have no validation).

## 9. The fallback's fixed epoch count (specified on request; nothing new introduced)

**What was approved (D-3, B-5).** The approved text is "a fixed epoch count taken from M_Global's validation on the training subjects (no target data)".

**The exact number cannot be stated before training.** It is defined as coming out of M_Global's training. So it exists only after M_Global has been trained for the relevant fold and seed.
- Stage A was within-subject and had no M_Global, so no value has ever been measured.
- No number was approved, and I will not pick one.

**The approved text also does not say how the count is read off M_Global's validation.** Two readings are possible, and they give different numbers:

- **Reading A (literal): E_global.** This is the epoch at which M_Global's own checkpoint was selected, in the same fold and seed, on its 3 held-out validation subjects (B-4).
  - It is fully defined by already-approved rules and needs no extra runs.
  - But it counts epochs of training a new model from scratch on 18 subjects, often over 100,000 windows per epoch. An adaptation epoch covers a few thousand windows of one subject, starting from M_Global (S1, S3, S4) or from scratch (S2).
  - The same number therefore means a very different amount of training for each strategy. There is no evidence it suits any of them.
- **Reading B (pseudo-target calibration).** Each strategy's adaptation is run, with the approved stopping and checkpoint rules, on M_Global's 3 held-out validation subjects. Each is treated as a stand-in target, using its own approved option 2 split and the 123-window rule.
  - The fallback count for strategy S in that fold and seed is the median of their selected epochs.
  - It uses no target data and is strategy-specific, but it is a derivation procedure that has not been approved.
  - Compute: about 12 extra adaptation runs per fold and seed, which is small next to M_Global.

**Consistency with the approved training rules (both readings):**
- The count is at most the 100-epoch cap (B-3).
- Training on the adaptation-train part runs for exactly that count. There is no early stopping and no checkpoint selection, and the final epoch's model is used.
- B-3 logging records the stop cause as "fixed-epoch fallback (N, source)".
- The KD settings (B-2), seeds (B-7) and splits are unchanged.
- The count is fixed and logged for each fold, seed and strategy before the target's adaptation starts, and target or test data never influence it.

**Who uses it.** chb23 (fewer than 123 inter-ictal validation windows), and chb11 and chb19 (no validation). Also any subject in any run where no epoch passes the eligibility checks, as already approved.

**F-1 APPROVED 2026-12-15: reading B (calibrate per strategy).** Open implementation point, to be reported before training: a pseudo-target with fewer than 123 inter-ictal validation windows, or with no validation, is left out of the median. If all 3 are left out in some fold, I will report that case rather than choose a substitute. (Recommendation given at the time: B.) It keeps "taken from M_Global's validation, no target data", and it gives each strategy a count measured for that kind of training rather than borrowed from a different one.
