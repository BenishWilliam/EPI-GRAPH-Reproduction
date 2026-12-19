#!/bin/bash
# Usage: bash scripts/device_build/run_queue.sh <parallel> <case>...  Builds the listed cases that have no manifest yet (resumable).
# Packaging note: paths made portable on 2026-12-17; logic unchanged.
P=$1; shift
cd "$(dirname "$0")/../.."
todo=(); for c in "$@"; do [ -f data_processed/stage_b/${c}_manifest.json ] || todo+=("$c"); done
[ ${#todo[@]} -eq 0 ] && { echo "all done"; exit 0; }
bash scripts/device_build/run_builds.sh "$P" "${todo[@]:0:$P}"
