#!/bin/bash
# After the main GAT runs: E-2 GCN ablation, fully connected graph ablation, then the E-3 timing noise check
# (fold 1 = chb02, seed 0, run 3 times; only timing may differ since runs are deterministic). One run at a time.
# Environment as in stage_b_driver.sh. Packaging note: paths made portable on 2026-12-17; logic unchanged.
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; S=$ROOT/scripts
DATA="${DATA_DIR:-$ROOT/data_processed/stage_b}"; OUT="${OUT_DIR:-$ROOT/runs/stage_b}"; PY="${PYTHON:-python}"; LOG=$OUT/logs
mkdir -p "$LOG"
while pgrep -f "stage_b_driver.sh gat threshold" > /dev/null; do sleep 30; done
bash "$S/stage_b_driver.sh" gcn threshold
bash "$S/stage_b_driver.sh" gat full
for rep in 1 2 3; do
  [ -f "$OUT/noise_check/rep$rep/gat_threshold/fold01_seed0.json" ] && continue
  "$PY" "$S/stage_b_run.py" --data "$DATA" --out "$OUT/noise_check/rep$rep" --fold 1 --seed 0 \
     > "$LOG/noise_rep$rep.log" 2>&1
done
echo "$(date -u +%FT%TZ) QUEUE DONE" >> "$LOG/queue.log"
