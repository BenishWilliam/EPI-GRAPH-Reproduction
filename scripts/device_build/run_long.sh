#!/bin/bash
# Usage: bash scripts/device_build/run_long.sh <case>...
# Builds the first listed case without a manifest, alone (4 h files need ~3.7 GB RAM). Environment: RAW_DIR, PYTHON.
# Packaging note: paths made portable on 2026-12-17; logic unchanged.
cd "$(dirname "$0")/../.."
RAW="${RAW_DIR:-data/raw}"; PY="${PYTHON:-python}"; mkdir -p logs/stage_b
for c in "$@"; do
  [ -f data_processed/stage_b/${c}_manifest.json ] && continue
  "$PY" scripts/build_subject.py --raw "$RAW" --case $c --out data_processed/stage_b --max-seconds 115 >> logs/stage_b/build_$c.log 2>&1
  echo "$c exit=$?"; tail -n 1 logs/stage_b/build_$c.log; exit 0
done
echo "all done"
