#!/usr/bin/env bash
# Regenerate a dataset release from its profile and the master seed, end to end, with one command:
#   bash scripts/build_dataset.sh pilot      -> runs ds-pilot,  release datasets/releases/pilot
#   bash scripts/build_dataset.sh v1         -> runs ds-v1 (+ ds-v1-egress), release datasets/releases/v1
#   bash scripts/build_dataset.sh v2         -> runs ds-v2 (+ ds-v2-egress), release datasets/releases/v2
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
which=${1:?usage: build_dataset.sh pilot|v1|v2}
sfx=${RUN_SUFFIX:-}
case "$which" in
  pilot) profile=configs/datasets/pilot.yaml;      variants="default";                 base=ds-pilot ;;
  v1)    profile=configs/datasets/dataset_v1.yaml; variants="default egress_filtered"; base=ds-v1 ;;
  v2)    profile=configs/datasets/dataset_v2.yaml; variants="default egress_filtered"; base=ds-v2 ;;
  *) echo "unknown dataset $which" >&2; exit 2 ;;
esac
release="${which}${sfx}"
runs=()
bash scripts/testbed.sh prepare >/dev/null
bash scripts/testbed.sh build >/dev/null
for v in $variants; do
  run="$base$sfx"; [ "$v" = egress_filtered ] && run="$base-egress$sfx"
  runs+=("$run")
  export TESTBED_VARIANT=$v
  echo "== [$v] $run: up + isolation =="
  bash scripts/testbed.sh up >/dev/null 2>&1 || { bash scripts/testbed.sh up; exit 1; }
  bash scripts/testbed.sh isolation | tail -1
  [ -f "experiments/scenarios/$run/plan.jsonl" ] || $PY -m iotesc.scenarios.plan --run-name "$run" --profile "$profile" --network-variant "$v"
  echo "== [$v] $run: run =="
  bash scripts/testbed.sh run iotesc.orchestrator.scenarios --run-name "$run"
  sleep 3
  dir=$(bash scripts/testbed.sh pcaps | sed -n 's/.*pcaps copied to \([^ ]*\).*/\1/p')
  $PY -m iotesc.scenarios.validate --run-name "$run" --pcap-dir "$dir"
  bash scripts/testbed.sh down >/dev/null 2>&1
done
echo "== export $release =="
$PY -m iotesc.dataset.export --release "$release" --runs "${runs[@]}"
$PY -m iotesc.dataset.validate_release "datasets/releases/$release"
