#!/usr/bin/env bash
# Dataset with policy v0.3 enforced live (release v3), or its smoke test.
#   bash scripts/build_dataset_live.sh smoke     -> one short run, validated, not exported
#   bash scripts/build_dataset_live.sh v3        -> ds-v3 (+ ds-v3-egress), release datasets/releases/v3
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
export TESTBED_PROFILE=v3 IOTESC_APP_TAG=${IOTESC_APP_TAG:-live}
sfx=${RUN_SUFFIX:-}
case "${1:?usage: build_dataset_live.sh smoke|v3}" in
  smoke) profile=configs/datasets/live_smoke.yaml; variants="default";                 base=ds-v3-smoke; release="" ;;
  v3)    profile=configs/datasets/dataset_v3.yaml; variants="default egress_filtered"; base=ds-v3;       release="v3$sfx" ;;
  *) echo "unknown dataset $1" >&2; exit 2 ;;
esac
[ -z "$release" ] || [ ! -e "datasets/releases/$release" ] || { echo "release $release exists" >&2; exit 1; }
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
  echo "== [$v] $run: waiting for one look-back window of live evidence =="
  sleep 75
  echo "== [$v] $run: run =="
  bash scripts/testbed.sh run iotesc.orchestrator.scenarios --run-name "$run"
  sleep 3
  dir=$(bash scripts/testbed.sh pcaps | sed -n 's/.*pcaps copied to \([^ ]*\).*/\1/p')
  $PY -m iotesc.scenarios.validate --run-name "$run" --pcap-dir "$dir"
  bash scripts/testbed.sh down >/dev/null 2>&1
done
if [ -n "$release" ]; then
  echo "== export $release =="
  $PY -m iotesc.dataset.export --release "$release" --runs "${runs[@]}"
  $PY -m iotesc.dataset.validate_release "datasets/releases/$release"
fi
