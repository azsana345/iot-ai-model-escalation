#!/usr/bin/env bash
# One run set of the official dataset.
#   bash scripts/build_dataset_official.sh <name> <profile> <seed> <env> [env ...]
#   bash scripts/build_dataset_official.sh final1 official_final 20270101 http https egress
set -euo pipefail
cd "$(dirname "$0")/.."
name=${1:?name} profile=${2:?profile} seed=${3:?seed}; shift 3
PY=.venv/bin/python
export IOTESC_APP_TAG=${IOTESC_APP_TAG:-official} UP_TIMEOUT=600
export LIVE_DETECTOR=${LIVE_DETECTOR:-configs/live/detector_v2_gb.json} LIVE_POLICY=${LIVE_POLICY:-configs/policy/policy_v1_0.yaml}
ALPINE=$($PY -c "import json;print(json.load(open('docker/images.lock.json'))['alpine']['ref'])")
kernel_mem() { docker run --rm --network none "$ALPINE" free -m | sed -n '2,3p'; }
bash scripts/testbed.sh prepare >/dev/null
bash scripts/testbed.sh build >/dev/null
for e in "$@"; do
  run="off-$name-$e"
  case $e in
    http)   export TESTBED_PROFILE=official_http  TESTBED_VARIANT=default GW_PORT=8000 SVC_PORT=8080; proto=http ;;
    https)  export TESTBED_PROFILE=official_https TESTBED_VARIANT=default GW_PORT=8443 SVC_PORT=8443; proto=https ;;
    egress) export TESTBED_PROFILE=official_http  TESTBED_VARIANT=egress_filtered GW_PORT=8000 SVC_PORT=8080; proto=http ;;
    *) echo "unknown environment $e" >&2; exit 2 ;;
  esac
  export EXT1_IP=10.77.3.61 PCAP_VOLUME="iotesc-pcaps-$run"
  [ ! -e "experiments/scenarios/$run/executions.jsonl" ] || { echo "$run was already started; run names are single-use" >&2; exit 1; }
  echo "== $run: up + isolation ($(date -u +%H:%M:%S))"
  bash scripts/testbed.sh up >/tmp/up.log 2>&1 || { tail -20 /tmp/up.log; exit 1; }
  bash scripts/testbed.sh isolation | tail -1
  [ -f "experiments/scenarios/$run/plan.jsonl" ] || $PY -m iotesc.scenarios.plan --run-name "$run" --profile "configs/datasets/$profile.yaml" \
      --network-variant "$TESTBED_VARIANT" --seed "$seed" --protocol $proto --pair-key "${PAIR_KEY:-off-$name}"
  $PY - "$run" "$LIVE_DETECTOR" <<'PYEOF'
import json, sys, hashlib, pathlib
p = pathlib.Path("experiments/scenarios") / sys.argv[1] / "deployment.json"
p.write_text(json.dumps({"detector": sys.argv[2], "detector_sha256": hashlib.sha256(pathlib.Path(sys.argv[2]).read_bytes()).hexdigest()}, indent=2) + "\n")
PYEOF
  sleep 75
  kernel_mem
  # load and memory of the Linux kernel every 10 s, for the computational-cost tables
  docker rm -f iotesc-resmon >/dev/null 2>&1 || true            # a monitor left over from an interrupted run
  docker run -d --name iotesc-resmon --network none "$ALPINE" sh -c 'while sleep 10; do echo "$(date -u +%Y-%m-%dT%H:%M:%SZ),$(cut -d" " -f1 /proc/loadavg),$(awk "/MemAvailable/{a=\$2}/SwapFree/{s=\$2}END{print a\",\"s}" /proc/meminfo),$(awk "NR==1{print \$2+\$3+\$4+\$6+\$7+\$8\",\"\$5}" /proc/stat)"; done' >/dev/null
  set +e
  bash scripts/testbed.sh run iotesc.orchestrator.scenarios --run-name "$run" | grep -vE '^\[scen\] [0-9]+/'
  st=("${PIPESTATUS[@]}")
  set -e
  docker logs iotesc-resmon > "/tmp/res-$run.csv" 2>/dev/null; docker rm -f iotesc-resmon >/dev/null
  if [ "${st[0]}" -ne 0 ]; then echo "$run: the orchestrator failed (exit ${st[0]}); the run is not valid" >&2; bash scripts/testbed.sh down >/dev/null 2>&1; exit 1; fi
  docker stats --no-stream --format '{{.Name}},{{.CPUPerc}},{{.MemUsage}}' > "/tmp/stats-$run.csv"
  sleep 3
  kernel_mem
  docker ps -a --filter name=iotesc --format '{{.Names}} {{.Status}}' | grep -v healthy || true     # only a listing; no match is fine
  f=docker/compose.$TESTBED_PROFILE.yml
  if [ "$TESTBED_VARIANT" = egress_filtered ]; then f=docker/compose.$TESTBED_PROFILE.egress_filtered.yml; fi
  DC=(docker compose -f "$f")
  export HOST_UID=$(id -u) HOST_GID=$(id -g)
  "${DC[@]}" stop -t 20 network-observer >/dev/null 2>&1
  dir=$(bash scripts/testbed.sh pcaps | sed -n 's/.*pcaps copied to \([^ ]*\).*/\1/p')
  [ -n "$dir" ] || { echo "$run: no captures were copied" >&2; exit 1; }
  cp "/tmp/res-$run.csv" "$dir/host_resources.csv"; cp "/tmp/stats-$run.csv" "$dir/container_stats.csv"
  "${DC[@]}" logs --no-color network-observer > "$dir/tcpdump.log" 2>&1
  for s in ext-ai-07 ext-ai-10; do "${DC[@]}" logs --no-color -t "$s" > "$dir/server-$s.log" 2>&1 || true; done   # optional server logs
  $PY -m iotesc.scenarios.validate --run-name "$run" --pcap-dir "$dir"
  bash scripts/testbed.sh down >/dev/null 2>&1
done
