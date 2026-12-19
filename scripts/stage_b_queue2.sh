#!/bin/bash
# E-3 noise check (fold 1 = chb02, seed 0, x3), then E-1 attribution, then resume full-graph ablation. One job at a time.
# Environment as in stage_b_driver.sh. Packaging note: paths made portable on 2026-12-17; logic unchanged.
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; S=$ROOT/scripts; A=$ROOT/analysis
DATA="${DATA_DIR:-$ROOT/data_processed/stage_b}"; OUT="${OUT_DIR:-$ROOT/runs/stage_b}"; PY="${PYTHON:-python}"; LOG=$OUT/logs
mkdir -p "$LOG"
for rep in 1 2 3; do
  [ -f "$OUT/noise_check/rep$rep/gat_threshold/fold01_seed0.json" ] && continue
  "$PY" "$S/stage_b_run.py" --data "$DATA" --out "$OUT/noise_check/rep$rep" --fold 1 --seed 0 > "$LOG/noise_rep$rep.log" 2>&1
done
[ -f "$ROOT/results/stage_b/attribution_gat_threshold.json" ] || \
  "$PY" "$A/stage_b_attribution.py" "$DATA" "$OUT/gat_threshold" "$ROOT/results/stage_b/attribution_gat_threshold.json" > "$LOG/attribution.log" 2>&1
echo "$(date -u +%FT%TZ) noise+attribution done" >> "$LOG/queue.log"
bash "$S/stage_b_driver.sh" gat full
echo "$(date -u +%FT%TZ) QUEUE2 DONE" >> "$LOG/queue.log"
