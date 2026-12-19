# Traceability of reported numbers

Date: 2026-12-17. Script: `analysis/verify_traceability.py`. Output: `results/TRACEABILITY.json`.

The script reads the per-run JSON records in `runs/stage_b/` and the Stage A pilot record in `results/preliminary/chb01_pilot_v4.json`, recomputes the headline numbers **independently of `analysis/stage_b_aggregate.py`**, and compares each with the value printed in the frozen reports.

**Result: all 33 checked values match** (rounded to the precision printed in the reports).

What was checked:
- Stage B main GAT: headline plain F1 0.231 (n = 17), sensitivity 0.184 (n = 18), 0 of 17 (headline) and 0 of 18 (sensitivity) subjects >= 0.88, balanced F1 0.525, 47 of 54 ACAS runs completed, uniform arms zero-shot 0.180, S1 0.226 (n = 16), S2 0.223 (n = 18), S3 0.195 (n = 16), S4 0.232 (n = 17), median M_Global time 1.65 min.
- Halted ACAS runs among the 18 gate subjects, recovered from the records: chb07 seeds 0-2, chb08 seed 2, chb12 seeds 1-2, chb14 seed 2 (7 runs). Recall-only subjects (no inter-ictal test windows): chb11, chb13, chb16, chb19.
- GCN ablation: zero-shot 0.186, S1 0.216 (n = 13), S2 0.194, S4 0.237 (n = 17).
- Fully connected graph: ACAS 0.236 (n = 17), sensitivity 0.208, balanced F1 0.549, median M_Global time 10.8 min.
- Stage A pilot v4 (Preliminary): plain F1 0.196, balanced F1 0.781, sensitivity 0.873, AUC 0.772 (mean of seeds 0-2).

Not recomputed here: the statistical tests (computed by `analysis/stage_b_aggregate.py` into `results/stage_b/*.json`) and the attribution maps (`analysis/stage_b_attribution.py` -> `results/stage_b/attribution_gat_threshold.json`), which need the model checkpoints and feature data. Both scripts are published and can be re-run.

Rule used for the gate average (H-1, approved 2026-12-17): per subject, mean of the completed seeds; headline over subjects with at least one completed seed; sensitivity over all 18 gate subjects with every halted run counted as 0.

## Disclosures found during this check

These were added to `STAGE_B_REPORT.md` as revision 1 (§2.4, §2.5, §4b, §7) at the owner's request on 2026-12-17.

1. **chb13 (recall-only, outside the gate) also has 2 halted ACAS runs** (seeds 1 and 2), for the same E-4 reason. Its recall of 0.92 in report §2.4 comes from seed 0 only. Main GAT runs therefore halted in 9 ACAS runs in total: 7 among gate subjects (used in the sensitivity line) and 2 for chb13.
2. **Fully connected graph ablation, halted ACAS runs:** chb07 seeds 0-2, chb12 seed 2, chb23 seed 2 (5 runs). Report §2.5 gives the resulting means (0.236 headline, 0.208 sensitivity, both verified above) but does not list these runs.

Neither point changes any reported number.
