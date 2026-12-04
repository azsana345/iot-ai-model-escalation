#!/usr/bin/env bash
# Full extension reproduction inside the container: feature regeneration from the raw captures, validation, every experiment and the figures.
# The workspace is mounted read-only and the network is disabled; results go to results_docker/<run name>/ only.
#   bash docker/run_analysis.sh [run name]
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
NAME="${1:-run1}"
OUT="$ROOT/results_docker/$NAME"
[ -e "$OUT" ] && { echo "$OUT exists; choose another run name"; exit 1; }
mkdir -p "$OUT"; chmod 777 "$OUT"
STATS="$OUT/container_resources.csv"; echo "time,cpu_percent,mem_usage" > "$STATS"
CID_FILE="$(mktemp)"; rm -f "$CID_FILE"
start=$(date +%s)
docker run --rm --network none --cidfile "$CID_FILE" --memory 6g --shm-size 1g --read-only --tmpfs /tmp:rw,size=1g \
  -v "$ROOT:/work:ro" -v "$OUT:/output" iotesc-extension:1.0 \
  bash -c "set -e; python -m extval.extract; python -m extval.prepare; python -m extval.experiments all 2>&1 | grep -vE 'FutureWarning|warnings.warn|ConvergenceWarning'; python -m extval.figures" \
  > "$OUT/container_log.txt" 2>&1 &
pid=$!
while kill -0 $pid 2>/dev/null; do
  [ -s "$CID_FILE" ] && docker stats --no-stream --format "$(date +%s),{{.CPUPerc}},{{.MemUsage}}" "$(cat "$CID_FILE")" >> "$STATS" 2>/dev/null
  sleep 30
done
wait $pid; rc=$?
echo "{\"run\": \"$NAME\", \"exit\": $rc, \"seconds\": $(( $(date +%s) - start )), \"image_id\": \"$(docker image inspect iotesc-extension:1.0 --format '{{.Id}}')\"}" > "$OUT/docker_run.json"
cat "$OUT/docker_run.json"; tail -5 "$OUT/container_log.txt"
exit $rc
