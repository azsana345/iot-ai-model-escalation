#!/usr/bin/env bash
# Testbed lifecycle (run from Ubuntu/WSL):
#   bash scripts/testbed.sh prepare    topology, test keys, compose file, locked requirements, data dirs
#   bash scripts/testbed.sh build      build the app and network-observer images
#   bash scripts/testbed.sh up         start all services and wait until healthy
#   bash scripts/testbed.sh smoke      run the Phase 1 smoke test (real inference)
#   bash scripts/testbed.sh run MOD .. run an orchestrator module, for example iotesc.orchestrator.collaboration --run-name X
#   bash scripts/testbed.sh isolation  verify the enforcement boundary from inside containers
#   bash scripts/testbed.sh pcaps      copy captured pcaps out of the capture volume
#   bash scripts/testbed.sh down       stop everything (evidence logs and volumes are kept)
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
export HOST_UID=$(id -u) HOST_GID=$(id -g) IOTESC_APP_TAG=${IOTESC_APP_TAG:-dev}
TESTBED_VARIANT=${TESTBED_VARIANT:-default}
case "$TESTBED_VARIANT" in
  default) COMPOSE=docker/compose.yml ;;
  egress_filtered) COMPOSE=docker/compose.egress_filtered.yml ;;
  *) echo "unknown TESTBED_VARIANT=$TESTBED_VARIANT" >&2; exit 2 ;;
esac
if [ -n "${TESTBED_PROFILE:-}" ]; then          # extra profile, for example v3 (live sensor, more services)
  COMPOSE=docker/compose.$TESTBED_PROFILE.yml
  [ "$TESTBED_VARIANT" = egress_filtered ] && COMPOSE=docker/compose.$TESTBED_PROFILE.egress_filtered.yml
fi
export TESTBED_VARIANT
DC=(docker compose -f "$COMPOSE")
lockref() { $PY -c "import json;print(json.load(open('docker/images.lock.json'))['$1']['ref'])"; }
case "$(uname -m)" in
  arm64|aarch64) export LLAMA_CPP_IMAGE=$($PY -c "import json;print(json.load(open('docker/images_platforms.lock.json'))['llama_cpp']['linux/arm64'])") ;;
esac
UV=$(command -v uv || echo "$HOME/.local/bin/uv")

case "${1:-}" in
  prepare)
    $PY -m iotesc.devices.topology
    $PY scripts/gen_keys.py
    $PY scripts/gen_certs.py
    $PY scripts/gen_compose.py
    "$UV" export --frozen --no-dev --no-emit-project --no-header --quiet -o docker/requirements.lock.txt
    mkdir -p datasets/raw/live/{gateway,integrity,simulator,host-approved,host-unauthorized} experiments/pilot
    mkdir -p datasets/raw/live/sensor
    for e in $($PY -c "import yaml,glob;[print(e['endpoint_id']) for f in sorted(glob.glob('configs/scenarios/external_endpoints*.yaml')) for e in yaml.safe_load(open(f))['endpoints']]"); do
      mkdir -p "datasets/raw/live/external/$e"
    done
    for b in $($PY -c "import yaml,glob;[print(b['service_id']) for f in sorted(glob.glob('configs/scenarios/benign_services*.yaml')) for b in yaml.safe_load(open(f))['services']]"); do
      mkdir -p "datasets/raw/live/benign/$b"
    done
    for a in $($PY -c "import json;[print(a['agent_id']) for a in json.load(open('datasets/generated/topology/topology.json'))['agents']]"); do
      mkdir -p "datasets/raw/live/agents/$a"
    done
    echo "[testbed] prepared" ;;
  build)
    docker build -q -f docker/Dockerfile.app --build-arg PYTHON_IMAGE="$(lockref python)" -t "iotesc-app:$IOTESC_APP_TAG" .
    docker build -q -f docker/Dockerfile.netobs --build-arg ALPINE_IMAGE="$(lockref alpine)" -t "iotesc-netobs:$IOTESC_APP_TAG" .
    docker image inspect --format '{{.RepoTags}} {{.Id}}' "iotesc-app:$IOTESC_APP_TAG" "iotesc-netobs:$IOTESC_APP_TAG" ;;
  up)
    "${DC[@]}" up -d --wait --wait-timeout ${UP_TIMEOUT:-300}
    "${DC[@]}" ps --format 'table {{.Service}}\t{{.Status}}' ;;
  smoke)
    "${DC[@]}" run --rm orchestrator ;;
  run)   # run any orchestrator module:  testbed.sh run iotesc.orchestrator.collaboration --run-name X
    shift; "${DC[@]}" run --rm -T orchestrator python -m "$@" ;;
  isolation)
    bash scripts/check_isolation.sh ;;
  pcaps)
    dest="datasets/raw/pcap/$(date -u +%Y%m%dT%H%M%SZ)"; mkdir -p "$dest"
    docker run --rm --network none -v "${PCAP_VOLUME:-iotesc-pcaps}:/in:ro" "$(lockref alpine)" tar -C /in -cf - . | tar -xf - -C "$dest"
    ls -la "$dest"
    echo "[testbed] pcaps copied to $dest (files still being written are copied up to the last flushed packet)" ;;
  down)
    "${DC[@]}" --profile harness down ;;
  *)
    sed -n '2,10p' "$0"; exit 2 ;;
esac
