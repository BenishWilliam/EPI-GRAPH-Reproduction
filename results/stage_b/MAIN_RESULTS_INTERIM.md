# Stage B main runs (GAT, threshold graph): per-subject summary. Final values; first written as an interim summary on 2026-12-16.

Label: **REPRODUCED** (this reconstruction, 22 LOPO folds x seeds 0-2, 66 runs, CPU). Not the published values. H-1 decided 2026-12-17 (option C): headline = halted runs dropped, n stated (below); sensitivity with halted runs set to 0 = 0.184, n = 18 (see STAGE_B_REPORT.md §2). The two are not equivalent.

Published (paper): ACAS reaches the 0.88 F1 target; the CAPS ablation value is 0.87 overall F1.

## 0.88 gate (plain F1, test, ACAS choice)
- Gate subjects: 18 (chb11, chb13, chb16, chb19 are recall-only, decision 3.2). With a value: 17; missing: chb07 (S4, the ACAS default, halted under E-4 in all 3 seeds).
- Mean plain F1: **0.231**. Subjects at or above 0.88: **0 of 17** (headline); 0 of 18 in the sensitivity calculation.
- Mean class-balanced F1 (reported separately, not the gate metric): 0.525.

## Per subject (test, mean over available seeds)

| Subject | Zero-shot F1 | S1 | S2 | S3 | S4 | ACAS F1 | ACAS balanced F1 | ACAS AUC | ACAS recall | ACAS choice | Seeds with ACAS value | Halted strategy runs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| chb01+chb21 | 0.183 | 0.033 | 0.007 | 0.035 | 0.012 | 0.012 | 0.057 | 0.278 | 0.042 | S4 | 3 of 3 | 0 |
| chb02 | 0.063 | 0.096 | 0.089 | 0.090 | 0.096 | 0.096 | 0.461 | 0.743 | 0.358 | S4 | 3 of 3 | 0 |
| chb03 | 0.115 | 0.137 | 0.129 | 0.165 | 0.201 | 0.201 | 0.572 | 0.571 | 0.639 | S4 | 3 of 3 | 0 |
| chb04 | 0.003 | 0.003 | 0.002 | 0.001 | 0.001 | 0.001 | 0.014 | 0.395 | 0.008 | S4 | 3 of 3 | 0 |
| chb05 | 0.073 | 0.070 | 0.105 | 0.059 | 0.082 | 0.082 | 0.251 | 0.483 | 0.171 | S4 | 3 of 3 | 0 |
| chb06 | 0.154 | 0.157 | 0.142 | 0.086 | 0.200 | 0.200 | 0.498 | 0.644 | 0.395 | S4 | 3 of 3 | 0 |
| chb07 | 0.086 | n/c | 0.187 | 0.098 | n/c | n/c | n/c | n/c | n/c | S4 | 0 of 3 | 7 |
| chb08 | 0.213 | 0.384 | 0.431 | n/c | 0.448 | 0.448 | 0.883 | 0.846 | 1.000 | S4 | 2 of 3 | 6 |
| chb09 | 0.054 | 0.043 | 0.048 | 0.043 | 0.044 | 0.044 | 0.509 | 0.412 | 0.561 | S4 | 3 of 3 | 1 |
| chb10 | 0.747 | 0.747 | 0.733 | 0.755 | 0.754 | 0.754 | 0.720 | 0.723 | 0.765 | S4 | 3 of 3 | 0 |
| chb11 (recall-only) | n/c | n/c | n/c | n/c | n/c | n/c | n/c | n/c | 0.787 | S4 | n/c (recall: 3 of 3) | 0 |
| chb12 | 0.585 | 0.650 | 0.647 | 0.633 | 0.640 | 0.640 | 0.687 | 0.724 | 0.810 | S4 | 1 of 3 | 3 |
| chb13 (recall-only) | n/c | n/c | n/c | n/c | n/c | n/c | n/c | n/c | 0.924 | S4 | n/c (recall: 1 of 3; 2 halted) | 4 |
| chb14 | 0.158 | 0.125 | 0.122 | 0.031 | 0.123 | 0.123 | 0.553 | 0.494 | 0.646 | S4 | 2 of 3 | 1 |
| chb15 | 0.192 | 0.337 | 0.231 | n/c | 0.356 | 0.356 | 0.652 | 0.587 | 0.780 | S4 | 3 of 3 | 3 |
| chb16 (recall-only) | n/c | n/c | n/c | n/c | n/c | n/c | n/c | n/c | 0.824 | S4 | n/c (recall: 3 of 3) | 4 |
| chb17 | 0.114 | n/c | 0.172 | 0.189 | 0.169 | 0.169 | 0.797 | 0.811 | 0.898 | S4 | 3 of 3 | 6 |
| chb18 | 0.194 | 0.025 | 0.162 | 0.113 | 0.016 | 0.016 | 0.035 | 0.161 | 0.031 | S4 | 3 of 3 | 0 |
| chb19 (recall-only) | n/c | n/c | n/c | n/c | n/c | n/c | n/c | n/c | 0.883 | S4 | n/c (recall: 3 of 3) | 1 |
| chb20 | 0.121 | 0.298 | 0.385 | 0.272 | 0.298 | 0.272 | 0.633 | 0.848 | 0.536 | S3 | 3 of 3 | 0 |
| chb22 | 0.087 | 0.354 | 0.281 | 0.406 | 0.362 | 0.362 | 0.855 | 0.893 | 0.975 | S4 | 3 of 3 | 0 |
| chb23 | 0.098 | 0.150 | 0.135 | 0.143 | 0.148 | 0.148 | 0.743 | 0.664 | 0.967 | S4 | 3 of 3 | 2 |

n/c = not computable (class absent in test, decision 3.2) or no model (halted run).

## ACAS vs fixed strategies (paired over gate subjects, plain F1)

| Comparison | n | Mean difference | 95% CI | Shapiro-Wilk p | Paired t p (Holm) | Wilcoxon p (Holm) |
|---|---|---|---|---|---|---|
| ACAS vs zero shot | 17 | +0.045 | [-0.016, +0.107] | 0.370 | 0.137 (0.683) | 0.089 (0.443) |
| ACAS vs S1 | 16 | +0.009 | [-0.005, +0.023] | 0.021 | 0.186 (0.744) | 0.528 (1.000) |
| ACAS vs S2 | 17 | +0.006 | [-0.027, +0.039] | 0.054 | 0.700 (1.000) | 0.404 (1.000) |
| ACAS vs S3 | 15 | +0.007 | [-0.021, +0.034] | 0.115 | 0.615 (1.000) | 0.470 (1.000) |
| ACAS vs S4 | 17 | -0.002 | [-0.005, +0.002] | 0.000 | 0.332 (0.997) | 0.317 (1.000) |

Paired t-test and Shapiro-Wilk as in the paper; Wilcoxon, Holm and CI are additions (B-6). No comparison is significant after Holm correction.

## Notes
- On validation, strategies reached 0.88 only for chb20 (all four, all seeds; ACAS chose S3 by CAPS). In the other 18 evaluable subjects none did, so ACAS chose S4 by the Algorithm 1 default; chb11, chb19 and chb23 got S4 by the R-2 default (not evaluable). Validation plain F1 above 0.88 for chb20 did not carry over to test (test plain F1 0.27).
- M_Global: no eligible epoch in most folds; checkpoint by decision M-1 (lowest class-balanced validation loss).
- Several subjects' test AUC is below 0.5 (chb01+chb21, chb04, chb09, chb14, chb18, chb05), i.e. the ranking reverses between validation and test.
- All ablations, the noise check and attribution are complete; see STAGE_B_REPORT.md.
