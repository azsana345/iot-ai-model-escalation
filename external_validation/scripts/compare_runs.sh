#!/usr/bin/env bash
# Compare a second run with the reported run, experiment by experiment, and the regenerated external data tables.
#   bash scripts/compare_runs.sh <label> <results dir of run B> <data dir of run B>
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LABEL="$1"; RB="$2"; DB="$3"
OUT="$ROOT/results/reproducibility/$LABEL"; mkdir -p "$OUT"
rc=0
for e in validation original_to_external external_within_dataset combined_training domain_generalization open_set feature_ablation robustness tables figures; do
  [ -d "$RB/$e" ] || { echo "missing in B: $e"; rc=1; continue; }
  bash "$ROOT/scripts/reproduce_extension.sh" compare "$ROOT/results/$e" "$RB/$e" --out "$OUT/$e.json" | grep "\[compare\]" | sed "s/^/$e: /" || rc=1
done
for d in harmonized processed splits; do
  bash "$ROOT/scripts/reproduce_extension.sh" compare "$ROOT/datasets/external/AI-Traffic-Analysis/$d" "$DB/$d" --out "$OUT/data_$d.json" | grep "\[compare\]" | sed "s/^/data $d: /" || rc=1
done
exit $rc
