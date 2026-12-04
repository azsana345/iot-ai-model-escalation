#!/usr/bin/env bash
# Repeated native run from the raw captures into separate folders (data_run2/, results_run2/), never touching the reported results.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
NAME="${1:-run2}"
export EXT_DATA_OUT="$ROOT/data_$NAME" EXT_RESULTS="$ROOT/results_$NAME"
[ -e "$EXT_RESULTS" ] && { echo "$EXT_RESULTS exists"; exit 1; }
for c in preprocess validate experiments figures report; do
  echo "== $c"
  bash "$ROOT/scripts/reproduce_extension.sh" "$c" 2>&1 | grep -vE "FutureWarning|warnings.warn|ConvergenceWarning" || true
  [ "${PIPESTATUS[0]}" = 0 ] || { echo "FAILED at $c"; exit 1; }
done
echo "REPEAT DONE"
