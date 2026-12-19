#!/bin/bash
# Stage B main runs: one at a time (E-3), seed-major, resumable (runner skips finished fold/seed JSONs).
# usage: bash scripts/stage_b_driver.sh <arch> <graph>
# Environment (optional): DATA_DIR (processed features, default data_processed/stage_b),
#                         OUT_DIR (default runs/stage_b), PYTHON (default python).
# Packaging note: paths made portable on 2026-12-17; the logic is unchanged from the script used for the runs.
ARCH=${1:-gat}; GRAPH=${2:-threshold}
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DATA="${DATA_DIR:-$ROOT/data_processed/stage_b}"; OUT="${OUT_DIR:-$ROOT/runs/stage_b}"; PY="${PYTHON:-python}"
LOG=$OUT/logs; mkdir -p "$LOG"
for seed in 0 1 2; do for fold in $(seq 0 21); do
  f=$(printf "%s/%s_%s/fold%02d_seed%d.json" "$OUT" $ARCH $GRAPH $fold $seed)
  [ -f "$f" ] && continue
  echo "$(date -u +%FT%TZ) start $ARCH $GRAPH fold $fold seed $seed" >> "$LOG/driver_${ARCH}_${GRAPH}.log"
  "$PY" "$ROOT/scripts/stage_b_run.py" --data "$DATA" --out "$OUT" \
     --fold $fold --seed $seed --arch $ARCH --graph $GRAPH > "$(printf "%s/%s_%s_fold%02d_seed%d.log" "$LOG" $ARCH $GRAPH $fold $seed)" 2>&1
  echo "$(date -u +%FT%TZ) end rc=$? fold $fold seed $seed" >> "$LOG/driver_${ARCH}_${GRAPH}.log"
done; done
echo "$(date -u +%FT%TZ) ALL DONE" >> "$LOG/driver_${ARCH}_${GRAPH}.log"
