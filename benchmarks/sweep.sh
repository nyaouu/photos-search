#!/usr/bin/env bash
# Usage: benchmarks/sweep.sh <cooldown_s> <runs> <dataset> <label> [-- extra run_bench args per variant...]
# Each variant is one quoted string of run_bench args; prints one markdown row per variant.
set -euo pipefail
cd "$(dirname "$0")/.."
cool=$1; runs=$2; data=$3; label=$4; shift 4
for variant in "$@"; do
  echo "## $label $variant"
  # shellcheck disable=SC2086
  uv run python benchmarks/run_bench.py "$data" --runs "$runs" --cooldown "$cool" --label "$label" \
    --skip-10k --jsonl benchmarks/results.jsonl $variant 2>&1 | grep -E "^run|^\| $label"
done
