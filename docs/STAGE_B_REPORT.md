# Stage B report: LOPO evaluation of the reconstructed EPI_GRAPH method

Date: 2026-12-16, updated 2026-12-17. **Status: FINAL. Approved by the owner on 2026-12-17 (report and aggregation method) and frozen for packaging. Revision 1 (2026-12-17, at the owner's request): adds two halted-run disclosures in §2.4, §2.5 and §7 (chb13 and the full-graph ablation). Revision 2 (2026-12-17, approved by the owner): states the 0.88 denominators as 0 of 17 (headline) and 0 of 18 (sensitivity) in §2, §2.5, §2.6 and §4b; wording only. No experimental value was changed.** All runs are complete and all decisions, including H-1 (2026-12-17), are applied.

**Label: REPRODUCED.** Every number here comes from this reconstruction: 22 subjects, LOPO, seeds 0-2, CPU. None of them is a published value. Where this report quotes the paper, the value is marked *Published*.

Spec: METHODOLOGY_SPECIFICATION.md v0.5 plus the owner decisions to E-4 (2026-12-15) and M-1 (2026-12-16). No approved decision was changed. No original file was modified.

## 1. What was run

| Set | Runs | Output |
|---|---|---|
| Main: GAT, threshold graph, S1-S4 + ACAS | 22 folds x 3 seeds = 66 | `runs/stage_b/gat_threshold/` |
| Ablation E-2: shape-matched GCN, zero-shot + S1, S2, S4 | 66 | `runs/stage_b/gcn_threshold/` |
| CAPS ablation: each strategy applied to every subject (U1-U4) | from the main runs | `results/stage_b/main_gat_threshold.json` |
| E-3 timing noise check: fold chb02, seed 0, 3 repeats | 3 | `runs/stage_b/noise_check/` |
| Attribution E-1 | from the main checkpoints | `results/stage_b/attribution_gat_threshold.json` |
| Ablation: fully connected graph (GAT, all 253 pairs) | 66 | `runs/stage_b/gat_full/` |

There were 3 earlier runs made under an unapproved checkpoint rule. They are kept in `runs/stage_b/_superseded_M1_last_epoch/` and are not used.

Environment: Python 3.13, torch and PyG on CPU (4 threads, deterministic mode), 15 GB RAM, no GPU. Each run JSON logs its own environment.

## 2. Main result: the 0.88 gate (plain F1, test data, ACAS choice)

- *Published:* ACAS reaches the 0.88 F1 target, and the CAPS ablation gives 0.87 overall F1.
- **No subject reached 0.88 under either calculation below: 0 of 17 (headline) and 0 of 18 (sensitivity).** The best subjects are chb10 at 0.75 and chb12 at 0.64.

### 2.1 Headline (decision H-1, option A, owner 2026-12-17)

**Mean plain F1 = 0.231, n = 17 of the 18 gate subjects.**

- Each subject's value is the mean over its completed ACAS runs.
- chb07 is excluded because its ACAS run halted in all 3 seeds (§2.3).
- The other subjects with partial seeds are chb08 (2 of 3), chb12 (1 of 3) and chb14 (2 of 3).
- The denominator is 47 completed ACAS runs: 18 gate subjects x 3 seeds = 54, minus 7 halted runs.
- Mean class-balanced F1, reported separately and not the gate metric: 0.525.

### 2.2 Sensitivity analysis (option B, labelled; not equivalent to the headline)

**Mean plain F1 = 0.184, n = 18.**

- All 7 halted ACAS runs of gate subjects are set to plain F1 = 0 *for this calculation only* (owner, 2026-12-17): chb07 seeds 0-2, chb08 seed 2, chb12 seeds 1-2 and chb14 seed 2.
- A halted run produced no model and so has no test score. The value 0 is a worst-case convention, not a measured result.
- This figure is therefore **not directly comparable** with the headline. It shows how far the headline depends on leaving the halted runs out.

### 2.3 Why runs halted (all 7 are the same mechanism)

- **The failure is methodological, not computational.** No crash, timeout or numerical error occurred; every process exited normally. The halt is the approved E-4 rule taking effect.
- The sequence, in every case:
  1. ACAS found no strategy at 0.88 on validation, so Algorithm 1's default chose S4.
  2. S4 trained on the target's adaptation data, but **no epoch passed the approved eligibility check**: validation AUC > 0.5 and balanced F1 above the always-pre-ictal value (D-3). The first attempts ran 11-15 epochs and had 0 eligible epochs.
  3. The F-1 fallback then tried to calibrate a fixed epoch count on the fold's 3 validation subjects used as stand-in targets. None of them gave an eligible epoch.
     - chb07 uses stand-ins chb10, chb23 and chb12. chb23's validation is too small (R-1), and chb10 and chb12 gave no eligible S4 epoch.
  4. With 0 usable stand-ins, E-4 requires a halt with no substitute value.
- **Partial results retained** (nothing was discarded):
  - each halted run's first-attempt training curve and calibration record, in its run JSON;
  - the fold's M_Global checkpoint and zero-shot test metrics;
  - test metrics of the other strategies that completed in the same run.
- For chb07, those are:
  - zero-shot plain F1: 0.093, 0.058 and 0.109 (seeds 0-2);
  - S2: 0.186 and 0.187 (seeds 0 and 2);
  - S3: 0.098, 0.096 and 0.100;
  - S1 and S4 halted in all seeds.
- These are not used as the ACAS value.

### 2.6 Aggregation procedure and subject-level values (for independent checking)

Steps:
1. **Run level.** Each completed ACAS run (one subject, one seed) gives one test plain F1. A halted run produces no model and no test F1. Its record, including the first-attempt training curve, the calibration attempt and the halt reason, is kept in the run JSON.
2. **Headline, subject level.** A subject's value is the unweighted mean plain F1 over its *completed* seeds only. Halted seeds are left out of both the numerator and that subject's seed count. No value is imputed.
3. **Headline, chb07.** chb07 is excluded because it has **no completed seed**: all 3 of its ACAS runs halted. With 0 completed seeds there is no value to average, and imputing one would contradict the "report, don't substitute" rule (F-1, E-4). chb07 stays listed in every table with its halt records.
4. **Headline, chb08, chb12, chb14.** These subjects each have at least one completed seed, so they **stay in the headline**. Their value is the mean of the completed seeds: chb08 seeds 0-1, chb12 seed 0 only, chb14 seeds 0-1. A subject therefore counts once in the group mean however many of its seeds completed. Values based on fewer seeds are less precise, and this is flagged in the table.
5. **Headline, group.** The headline is the unweighted mean over the 17 subjects with at least one completed seed.
6. **Sensitivity (option B).** All 7 halted runs (chb07 x3, chb08 x1, chb12 x2, chb14 x1) are set to plain F1 = 0 for this calculation only. Each subject's value is the mean over all 3 seeds, and the group value is the unweighted mean over all 18 gate subjects. The 0 is a worst-case convention, not a measured result, so this figure is not equivalent to the headline.

All 7 halts have the same cause: **no epoch passed the approved eligibility check** (D-3) on the target, and none of the stand-in subjects could calibrate a fixed epoch count (F-1, E-4). The halts are **not due to computational failure**. Every process exited normally (driver log rc = 0).

| Subject | Seed 0 | Seed 1 | Seed 2 | Completed seeds | Headline subject value | Sensitivity subject value |
|---|---|---|---|---|---|---|
| chb01+chb21 | 0.014 | 0.007 | 0.015 | 3 of 3 | 0.012 | 0.012 |
| chb02 | 0.097 | 0.096 | 0.094 | 3 of 3 | 0.096 | 0.096 |
| chb03 | 0.175 | 0.201 | 0.227 | 3 of 3 | 0.201 | 0.201 |
| chb04 | 0.001 | 0.000 | 0.002 | 3 of 3 | 0.001 | 0.001 |
| chb05 | 0.082 | 0.030 | 0.134 | 3 of 3 | 0.082 | 0.082 |
| chb06 | 0.202 | 0.189 | 0.210 | 3 of 3 | 0.200 | 0.200 |
| chb07 | halted | halted | halted | 0 of 3 | excluded | 0.000 |
| chb08 | 0.448 | 0.448 | halted | 2 of 3 | 0.448 | 0.299 |
| chb09 | 0.043 | 0.045 | 0.045 | 3 of 3 | 0.044 | 0.044 |
| chb10 | 0.760 | 0.746 | 0.757 | 3 of 3 | 0.754 | 0.754 |
| chb12 | 0.640 | halted | halted | 1 of 3 | 0.640 | 0.213 |
| chb14 | 0.128 | 0.119 | halted | 2 of 3 | 0.123 | 0.082 |
| chb15 | 0.357 | 0.368 | 0.342 | 3 of 3 | 0.356 | 0.356 |
| chb17 | 0.178 | 0.153 | 0.176 | 3 of 3 | 0.169 | 0.169 |
| chb18 | 0.007 | 0.041 | 0.000 | 3 of 3 | 0.016 | 0.016 |
| chb20 | 0.248 | 0.298 | 0.271 | 3 of 3 | 0.272 | 0.272 |
| chb22 | 0.341 | 0.346 | 0.399 | 3 of 3 | 0.362 | 0.362 |
| chb23 | 0.150 | 0.150 | 0.145 | 3 of 3 | 0.148 | 0.148 |
| **Mean** | | | | 47 of 54 runs | **0.231** (n = 17) | **0.184** (n = 18) |

**No subject reached 0.88 under either method: 0 of 17 (headline), 0 of 18 (sensitivity).** The source data is `runs/stage_b/gat_threshold/fold*_seed*.json` (field `acas.test.f1`) and the script is `analysis/stage_b_aggregate.py`.

### 2.4 Recall-only subjects (decision 3.2, not in the gate)

These subjects have no inter-ictal test windows, so only recall is reported. F1, precision and specificity are not computable for them.

| Subject | Seed 0 | Seed 1 | Seed 2 | Completed seeds | Test recall of the ACAS choice (mean of completed seeds) |
|---|---|---|---|---|---|
| chb11 | 0.903 | 0.712 | 0.747 | 3 of 3 | 0.79 |
| chb13 | 0.924 | halted | halted | **1 of 3** | **0.92 (seed 0 only)** |
| chb16 | 0.796 | 0.754 | 0.922 | 3 of 3 | 0.82 |
| chb19 | 0.960 | 0.869 | 0.822 | 3 of 3 | 0.88 |

**Disclosure (revision 1).** chb13 also has **2 halted ACAS runs** (seeds 1 and 2), by the same E-4 mechanism as §2.3: S4 had no eligible epoch on chb13's validation and none of the fold's stand-in subjects could calibrate a fixed epoch count. Its recall of 0.92 therefore comes from **seed 0 alone** and is less precise than the other three values. The halt records are kept in `runs/stage_b/gat_threshold/fold12_seed1.json` and `fold12_seed2.json`. Counting chb13, the main GAT experiment has **9 halted ACAS runs in total**: 7 among gate subjects (§2.2-2.3) and 2 for chb13. chb13 is outside the 0.88 gate, so neither average changes.

### 2.5 Same rules applied to the fully connected graph ablation

- Headline: 0.236 (n = 17).
- Sensitivity: 0.208 (n = 18, the 5 halted runs set to 0 for this calculation only).
- 0 of 17 (headline) and 0 of 18 (sensitivity) at or above 0.88.

**Disclosure (revision 1).** The full-graph ablation has **5 halted ACAS runs**, all by the E-4 mechanism (no usable stand-in for calibration, so no substitute value). None was a computational failure.

| Subject | Seed 0 | Seed 1 | Seed 2 | Completed seeds | Halt detail |
|---|---|---|---|---|---|
| chb07 | halted | halted | halted | 0 of 3 | S4 had no eligible epoch; calibration had 0 usable stand-ins. Excluded from the headline, as in the main experiment |
| chb12 | 0.648 | 0.630 | halted | 2 of 3 | Seed 2: S4 had no eligible epoch; calibration had 0 usable stand-ins |
| chb23 | 0.142 | 0.151 | halted | 2 of 3 | Seed 2: validation insufficient (R-1), so a fixed-epoch fallback was needed; calibration had 0 usable stand-ins |

chb12 and chb23 stay in the headline with their completed seeds (reduced precision, flagged), as in §2.6. The other gate subjects completed all 3 seeds. The recall-only subjects had no halted runs in this ablation.

The per-subject table, with seed counts, is in `results/stage_b/MAIN_RESULTS_INTERIM.md`.

## 3. Strategies, ACAS and CAPS ablation (gate subjects, plain F1)

| Arm | Subjects with a value | Mean plain F1 |
|---|---|---|
| Zero-shot M_Global | 18 | 0.180 |
| U1 = S1 for every subject | 16 (chb07, chb17 halted) | 0.226 |
| U2 = S2 | 18 | 0.223 |
| U3 = S3 | 16 (chb08, chb15 halted) | 0.195 |
| U4 = S4 | 17 (chb07 halted) | 0.232 |
| ACAS | 17 (chb07) | 0.231 |

- **ACAS behaviour.** On validation, strategies reached 0.88 only for chb20. There ACAS chose S3 by CAPS in all seeds, but test plain F1 was 0.27. Every other subject got S4, by the Algorithm 1 default or by R-2.
- **Statistics (B-6).** ACAS was compared paired with zero-shot, S1, S2, S3 and S4. Mean differences run from -0.002 to +0.045, and every 95% CI includes 0. No paired t-test and no Wilcoxon test is significant after Holm correction; the smallest Holm-adjusted p is 0.44.
- **Fallback use** across the 66 main runs:

| Strategy | Validation-selected | Fixed-epoch fallback (F-1) | Halted (E-4) |
|---|---|---|---|
| S1 | 18 | 37 | 11 |
| S2 | 26 | 36 | 4 |
| S3 | 23 | 29 | 14 |
| S4 | 21 | 36 | 9 |

- **M_Global checkpoint.** In most folds no epoch passed the eligibility check on the 3 validation subjects. The M-1 rule (lowest class-balanced validation loss) chose the checkpoint, usually epoch 1. M_Global's validation AUC on the held-out subjects was about 0.4-0.7.

## 4. Ablation: GAT vs shape-matched GCN (E-2)

GCN gate means: zero-shot 0.186, S1 0.216 (n = 13), S2 0.194, S4 0.237 (n = 17). S3 and ACAS do not apply to the GCN.

Paired GAT minus GCN differences:

| Arm | n | Mean difference | Paired t p | Wilcoxon p |
|---|---|---|---|---|
| Zero-shot | 18 | -0.006 | 0.75 | 0.58 |
| S1 | 13 | -0.034 | 0.17 | 0.59 |
| S2 | 18 | +0.029 | 0.064 | 0.067 |
| S4 | 17 | -0.005 | 0.62 | 0.75 |

No architecture difference is detected.

## 4b. Ablation: threshold graph (|r| > 0.70) vs fully connected graph

Fully connected gate means:
- ACAS 0.236 (n = 17, chb07 missing), with 0 of 17 subjects at or above 0.88 (0 of 18 in the sensitivity calculation). Balanced F1 is 0.549. This uses completed seeds only; 5 ACAS runs halted (chb07 x3, chb12 seed 2, chb23 seed 2; see §2.5).
- Zero-shot 0.184, S1 0.217, S2 0.213, S3 0.240, S4 0.238 (n = 18, except S4 at n = 17).

Paired threshold minus full differences:

| Arm | n | Mean difference | Paired t p | Wilcoxon p |
|---|---|---|---|---|
| Zero-shot | 18 | -0.004 | 0.79 | 0.20 |
| S1 | 16 | -0.004 | 0.74 | 0.94 |
| S2 | 18 | +0.010 | 0.51 | 0.18 |
| S3 | 16 | -0.020 | 0.10 | 0.18 |
| S4 | 17 | -0.006 | 0.43 | 0.85 |
| ACAS | 17 | -0.005 | 0.48 | 0.89 |

The thresholded graph shows no detectable benefit over the fully connected graph. The fully connected global model took a median of 10.8 CPU minutes to train, against 1.65 for the thresholded graph.

## 5. Adaptation cost (E-3)

- Median CPU seconds per final strategy run: S1 0.9, S2 1.3, S3 1.9, S4 1.4. Median M_Global training time was 1.65 min.
- For fallback runs, the recorded cost is the fixed-epoch run only. The calibration runs on pseudo-targets are logged separately and not added in.
- Noise check (fold chb02, seed 0, 4 executions): all predictions and metrics were identical (deterministic). Wall-clock time varied by about 10-20% (S4: 6.0-7.4 s; M_Global: 93-110 s).
- CPU seconds are **not comparable** to the paper's GPU minutes (*Published* costs 10/20/40/120).

## 6. Attribution (E-1)

- Published claim: "Fp1, Fp2, and F7 had the highest scores in most patients".
- Reproduced, deployed models (21 subjects; chb07 has no deployed model):
  - Fp1 is in the top 3 electrodes for 1 subject, Fp2 for 2 and F7 for 2. All three appear together for 1 subject.
  - The group map is led by midline Pz, Cz and Fz.
- Zero-shot M_Global, all 22 subjects:
  - Fp1 is in the top 3 for 2 subjects, Fp2 for 3 and F7 for 2. All three together appear for 2 subjects.
- Stability: mean Spearman rank agreement across seeds is 0.72 (deployed) and 0.75 (zero-shot). Between subjects it is only 0.09-0.11.
- **The paper's attribution claim is not reproduced.**
- Alignment with seizure foci is **not testable**, because CHB-MIT has no per-patient foci.
- An electrode score is the mean of the bipolar derivations that contain it, so it cannot be attributed uniquely to one electrode.

## 7. Observations and limitations

1. **Cross-subject generalisation is weak.** M_Global's validation AUC on held-out subjects is about 0.4-0.7, and several subjects have test AUC below 0.5 after adaptation: chb01+chb21, chb04, chb05, chb09, chb14 and chb18.
2. **The eligibility rule rejects many models that rank well.** The rule is: AUC > 0.5 and balanced F1 above always-pre-ictal, with a fixed 0.5 threshold. For example, chb02 S4 reached validation AUC 0.97 but balanced F1 0.34. As a result, fallbacks and E-4 halts are frequent. This follows the approved rules, which are reported here, not changed.
3. **Validation and test disagree.** For chb20, validation plain F1 above 0.94 dropped to 0.27 on test.
4. **Small test sets.** There are 9 single-test-seizure subjects (B-5). Window-level samples are correlated, so CIs are optimistic.
5. **Halted runs (revision 1).** Under the approved E-4 rule, runs halt instead of receiving a substitute value. Halted ACAS runs: main GAT 9 (7 among gate subjects, 2 for the recall-only subject chb13), full-graph ablation 5. Subject values based on fewer than 3 seeds (chb08, chb12, chb13, chb14 in the main experiment; chb12 and chb23 in the full-graph ablation) are less precise. chb07 has no completed seed in either experiment.
6. **Differences from the paper's setting.** This is a CPU run with code-derived sizes for the head and student (B-1) and assumed preprocessing defaults ([ASSUMPTION-ACCEPTED]). Any of these may contribute to the gap to the published values. This reconstruction cannot say which.

## 8. Open items

- Manifests still carry the cosmetic label `spec_version 0.3`.
