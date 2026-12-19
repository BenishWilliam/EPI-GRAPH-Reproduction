# Decision log

Every methodological decision taken by the project owner during the reconstruction, in the order it was made. Each entry says what was decided and where it is written up in detail. Nothing here is new: it consolidates decisions already recorded in the specification, the stage reports and the decision documents. No decision was changed after approval.

Source priority throughout: **paper (primary) > thesis (support) > original code (evidence only)**. Values that the paper does not give were proposed with a justification and are labelled `[ASSUMPTION-ACCEPTED]` or "code-derived assumption"; they are never presented as the original method.

## 2026-12-14: Specification (v0.2, v0.3)

| ID | Decision | Detail |
|---|---|---|
| Scope | Faithful, honest reconstruction in a separate working copy; originals untouched | `METHODOLOGY_SPECIFICATION.md` §1 |
| Primary source | Paper methodology is primary; never substitute thesis methods | spec §1 |
| Protocol | Leave-one-patient-out (LOPO) | spec §3 |
| Filter | 0.5-40 Hz band-pass | spec §4 |
| Features | Paper's 12 Welch sub-band PSD features; 2-class cross-entropy; S4 as in the paper | spec §4-§7 |
| O-1 | 23 nodes, including the duplicated T8-P8 channel | spec, `METHODOLOGY_DISCREPANCIES.md` |
| O-2 | 4 s windows, no overlap | spec §4 |
| O-3 | Sub-bands = equal thirds of delta, theta, alpha, beta | spec §4 |
| O-4 | Chronological split of each target's data | spec §6 |
| O-5 | S3 = fine-tune on the induced subgraph of the top-5 salient nodes | spec §7 |
| O-6 | S4 = fine-tune all parameters from M_Global | spec §7 |
| O-7 | CAPS ablation = uniform S1..S4 variants; 22 subjects (chb01 and chb21 are the same patient; chb24 excluded) | spec §3, §8 |
| Defaults | Pre-ictal 30 min, SPH 5 min, inter-ictal >= 1 h, Welch settings, normalisation etc. accepted as `[ASSUMPTION-ACCEPTED]` | spec, items marked `[ASSUMPTION-ACCEPTED]` |

## 2026-12-15: Stage A (chb01 only)

| ID | Decision | Detail |
|---|---|---|
| D-1 | 30 min post-ictal exclusion | `STAGE_A_REPORT.md` |
| D-2 | Window rejected only if a raw channel is exactly constant for the full 4 s; no µV threshold | `STAGE_A_REPORT.md` |
| D-3 | Option 2: validation = last adaptation seizure's pre-ictal windows + last 20 % of adaptation inter-ictal windows, with gaps; selection on class-balanced F1 with AUC > 0.5 and better-than-always-pre-ictal eligibility; fixed-epoch fallback. Disclosed per subject as not strictly chronological | `STAGE_A_REPORT.md` §9, archive r3-r4 |
| ES | Early stopping on class-balanced validation loss, patience 10, best checkpoint saved | `STAGE_A_REPORT.md` |
| O-8 | Option A: select on validation, report on untouched test data. Test data never used for selection (option B rejected) | `STAGE_A_REPORT.md` §12 |
| O-8b | The 0.88 gate uses plain F1; balanced F1 reported alongside and kept distinct | spec v0.4 |
| Stage A | Approved as a **preliminary** chb01 milestone (not confirmation of the paper) | `STAGE_A_REPORT.md` |

## 2026-12-15: Stage B design

| ID | Decision | Detail |
|---|---|---|
| B-1 | Paper's teacher GAT (dropout 0.6) + code-derived 64-32-2 head and small GCN student; labelled assumption | `STAGE_B_OPEN_DECISIONS.md` |
| B-2 | KD: T = 3, loss 0.5·T²·KL + 0.5·CE, frozen teacher, random-init student, labelled adaptation windows only; no T sensitivity runs | same |
| B-3 | 100-epoch cap for all models, patience 10; log stop epoch, cause, best epoch, convergence; flag non-converged cap hits | same |
| B-4 | 3 whole subjects held out for validation per fold, drawn with seed = fold number | same |
| B-5 | Adaptation gets ceil(n/2) of each patient's usable seizures, test gets the rest; chb11/chb19 kept with fallback and flagged; 9 single-test-seizure subjects kept with stated limit; per-subject seizure counts, precision, recall, F1, specificity, false alarms/h | same |
| B-6 | Paper's Shapiro-Wilk and paired t-test, plus Wilcoxon, Holm and 95 % CI as labelled additions | same |
| B-7 | Seeds 0, 1, 2; splits fixed; deterministic mode | same |
| Step 1 | Build chb02-chb23 on the owner's computer, report counts before any training | `STAGE_B_STEP1_COUNTS.md` |
| 3.1 | Usable seizure = >= 225 of 450 pre-ictal windows saved: 107 of 109 usable; excluded chb12 #21 (chb12_29) and chb13 #2 (chb13_40) named | `STAGE_B_DATA_ACCOUNTING.md` |
| 3.2 | Subjects without inter-ictal test data are recall-only, excluded from the 0.88 average, n stated | same |
| 3.3 | Keep chb23 with a serious reliability flag; existing fallback only | same |
| 3.4 | chb01 = adaptation, chb21 = test only ("cross-session testing on a later recording of the same patient"); chb21 never used for selection | same |
| R-3 | chb13 recall-only; gate average uses n = 18 | same §8 |
| R-1 | N_min = 123 inter-ictal validation windows; < 123 fixed-epoch fallback + flag (chb23); 123-384 flagged (chb08); >= 385 target met; counts are lower bounds | same §8 |
| F-1 | Fallback epochs calibrated per strategy on M_Global's 3 validation subjects as pseudo-targets (median best epoch); no target data | `STAGE_B_REMAINING_DECISIONS.md` |
| R-2 | chb11, chb19, chb23: ACAS gate "not evaluable", S4 (Algorithm 1 default) with F-1 fixed epochs, flagged; chb23 stays in n = 18 | `STAGE_B_DATA_ACCOUNTING.md` |
| E-1 | Attribution normalised per window, averaged equally over seizure, subject, seed; compared with the paper's Fp1/Fp2/F7 claim; foci alignment untestable (no foci in CHB-MIT) | `STAGE_B_REMAINING_DECISIONS.md` |
| E-2 | Ablation GCN shape-matched 12-256-64 (21,922 params); zero-shot, S1, S2, S4 | same |
| E-3 | Adaptation time from model creation to early-stop epoch incl. patience; sequential runs; noise check; CPU minutes labelled not comparable to the paper's GPU minutes | same |
| E-4 | Calibration = median of usable stand-ins (one usable is flagged); none usable -> run halts for the owner, nothing substituted | same |
| Go | Stage B training authorised under the settled specification | — |

## 2026-12-16 / 2026-12-17: during and after Stage B

| ID | Decision | Detail |
|---|---|---|
| M-1 | Option A: when M_Global has no eligible epoch, use the lowest class-balanced validation-loss epoch, flagged; all runs restarted. The 3 runs made under the earlier unapproved "last epoch" behaviour are kept in `runs/stage_b/_superseded_M1_last_epoch/` and not used | `STAGE_B_DECISION_M1.md` |
| Full graph | Full-graph ablation run in the cloud container | `STAGE_B_REPORT.md` §4b |
| H-1 | Option C: headline plain F1 0.231 (n = 17, completed seeds only, chb07 excluded because all 3 ACAS runs halted); sensitivity 0.184 (n = 18, all 7 halted runs = 0), labelled and not equivalent; halts are methodological (E-4), not computational; partial results and halt logs kept; no subject reached 0.88 | `STAGE_B_REPORT.md` §2 |
| Report | Stage B report and aggregation approved, chb08/chb12/chb14 kept in the headline with completed seeds and a reduced-precision flag | `STAGE_B_REPORT.md` |
| Packaging | Freeze reports, preserve records, audit code, verify traceability, build a clean repository, privacy check; no change to results or methods; describe as an independent reproduction in which 0.88 was not reached; no publishing without approval | this file, `CODE_AUDIT_FINAL.md`, `TRACEABILITY.md` |
