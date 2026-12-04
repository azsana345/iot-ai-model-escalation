#!/usr/bin/env bash
# Isolated decoding-condition diagnostic. Uses a private Ollama container with no network (--network none) and a
#   bash scripts/decoding_diagnostic.sh [task_types] [conditions]
set -euo pipefail
cd "$(dirname "$0")/.."
TYPES=${1:-threshold_check}
CONDS=${2:-A_schema,B_json,C_json_cot}
OLLAMA=$(python3 -c 'import json;print(json.load(open("docker/images.lock.json"))["ollama"]["ref"])')
OUT=experiments/decoding_diagnostic/v1
mkdir -p "$OUT"
run() {  # volume model
  docker rm -f iotesc-diag-ollama >/dev/null 2>&1 || true
  docker run -d --name iotesc-diag-ollama --network none -e OLLAMA_MODELS=/models -e OLLAMA_NUM_PARALLEL=1 \
    -v "$1:/models:ro" --cap-drop ALL --security-opt no-new-privileges:true "$OLLAMA" >/dev/null
  docker run --rm --network container:iotesc-diag-ollama --user "$(id -u):$(id -g)" --read-only --tmpfs /tmp \
    --cap-drop ALL --security-opt no-new-privileges:true \
    -v "$PWD/configs:/app/configs:ro" -v "$PWD/datasets/generated/tasks:/app/tasks:ro" -v "$PWD/$OUT:/out" \
    iotesc-app:dev python -m iotesc.analysis.decoding_diagnostic --model "$2" --types "$TYPES" --conditions "$CONDS" --out /out
  docker rm -f iotesc-diag-ollama >/dev/null
}
run iotesc-models-small qwen2.5:0.5b
run iotesc-models-large qwen2.5:3b
