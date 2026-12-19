# Stage B decision M-1: global model with no eligible epoch

Status: APPROVED 2026-12-16, option A (lowest class-balanced validation loss epoch, M_Global only, flagged). Runs restarted from scratch; the 3 earlier runs stay in runs/stage_b/_superseded_M1_last_epoch/ and are not used.

## What happened

The first three real runs (folds 0-2, seed 0, GAT, threshold graph) all trained M_Global on 18 subjects and
early-stopped on the class-balanced loss of the 3 held-out validation subjects (B-3, B-4). In all three, **no epoch
passed the approved eligibility check** (AUC > 0.5 and class-balanced F1 above the always-pre-ictal value of 2/3).

| Fold (target) | Validation subjects | Epochs run | Best balanced val loss at | Val AUC range | Val balanced F1 range |
|---|---|---|---|---|---|
| 0 (chb01+chb21) | chb14, chb12, chb18 | 11 | epoch 1 | 0.50-0.69 | 0.51-0.64 |
| 1 (chb02) | chb12, chb10, chb17 | 11 | epoch 1 | 0.44-0.64 | 0.53-0.66 |
| 2 (chb03) | chb07, chb04, chb17 | 18 | epoch 8 | 0.39-0.56 | 0.36-0.55 |

No approved rule covers this case. The code kept the **last** epoch and flagged it "REVIEW", which is an
unapproved choice. Those three runs are therefore not used and will be rerun once M-1 is decided.

## 1. Paper
The paper trains M_Global and adapts from it. It gives no checkpoint rule for the global model.

## 2. Original code
Trains on random/mock data. It is not evidence for this point.

## 3. Proposal (recommended): option A
If no epoch is eligible, use the epoch with the **lowest class-balanced validation loss**, which is the early-stopping
criterion approved in B-3. Flag the fold "M_Global: no eligible epoch; best-validation-loss checkpoint". Report
these folds' counts and validation metrics.

## 4. Why
- It uses only the validation subjects, never the target or test data.
- It reuses a criterion that is already approved (no new number, no new data).
- The last epoch (current behaviour) is by construction 10 epochs past the best validation loss, so it is the
  epoch early stopping judged worse.

## 5. Effects
- Reproducibility: deterministic, fully logged.
- Fairness: the same rule in every fold.
- Compute: none extra.

## 6. Alternatives
- B: keep the last epoch (current code). Simple, but contradicts the early-stopping criterion.
- C: best balanced F1 ignoring eligibility. Uses the selection metric but drops the approved eligibility guard.
- D: halt each such fold for the owner. Given 3 of 3 folds so far, this would likely halt nearly all 22 folds.

## Observation (not a proposal)
On target validation sets the same eligibility check also fails often, even for models that rank well. Example:
fold 1 (chb02) S4 reached validation AUC 0.97 but balanced F1 only 0.34 at the fixed 0.5 threshold, so it is
ineligible and the run used the F-1 fallback. Fold 0 S1 halted under E-4 (no usable stand-in). This follows the
approved rules and is not changed here. It is reported so the owner can judge whether to revisit it.
