#!/bin/bash
# Usage: bash scripts/device_build/run_builds.sh <parallel> <case>...
# Runs build_subject.py with a 140 s budget per case (resumable). Environment (optional): RAW_DIR (default data/raw), PYTHON.
# Packaging note: paths made portable on 2026-12-17; logic unchanged.
P=$1; shift
cd "$(dirname "$0")/../.."
export RAW="${RAW_DIR:-data/raw}" PY="${PYTHON:-python}"
mkdir -p logs/stage_b
printf '%s\n' "$@" | xargs -P "$P" -I{} sh -c '"$PY" scripts/build_subject.py --raw "$RAW" --case {} --out data_processed/stage_b --max-seconds 140 >> logs/stage_b/build_{}.log 2>&1; echo "{} exit=$?"'
