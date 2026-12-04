#!/usr/bin/env bash
# Download the models into dedicated Docker volumes and record their exact manifest digests.
#   bash scripts/pull_models.sh
set -euo pipefail
cd "$(dirname "$0")/.."
OLLAMA=$(python3 -c 'import json;print(json.load(open("docker/images.lock.json"))["ollama"]["ref"])')
pull() {  # volume model
  docker volume create "$1" >/dev/null
  echo "[models] $2 -> volume $1"
  docker run --rm --entrypoint sh -e OLLAMA_MODELS=/models -v "$1:/models" "$OLLAMA" -c \
    "ollama serve >/tmp/serve.log 2>&1 & for i in \$(seq 30); do ollama list >/dev/null 2>&1 && break; sleep 1; done; ollama pull $2 >/dev/null 2>&1 && ollama list"
}
pull iotesc-models-small qwen2.5:0.5b
pull iotesc-models-large qwen2.5:3b

# Record manifest + layer digests (read-only inspection of the volumes).
lock() {  # volume model
  local tag=${2#*:}
  docker run --rm --entrypoint sh -v "$1:/models:ro" "$OLLAMA" -c \
    "cat /models/manifests/registry.ollama.ai/library/qwen2.5/$tag" > "/tmp/manifest-$tag.json"
  python3 - "$1" "$2" "/tmp/manifest-$tag.json" <<'PY'
import hashlib, json, sys
vol, model, path = sys.argv[1:]
raw = open(path, "rb").read()
m = json.loads(raw)
print(json.dumps({"model": model, "volume": vol, "manifest_sha256": hashlib.sha256(raw).hexdigest(),
                  "layers": [{"mediaType": l["mediaType"], "digest": l["digest"], "size": l["size"]} for l in m["layers"]],
                  "total_bytes": sum(l["size"] for l in m["layers"])}))
PY
}
{
  echo '{"ollama_image": "'"$OLLAMA"'", "models": ['
  lock iotesc-models-small qwen2.5:0.5b; echo ','
  lock iotesc-models-large qwen2.5:3b
  echo ']}'
} | python3 -m json.tool > configs/models.lock.json
echo "[models] wrote configs/models.lock.json"
python3 -c 'import json;[print(" ",m["model"],m["manifest_sha256"][:16],round(m["total_bytes"]/2**30,2),"GiB") for m in json.load(open("configs/models.lock.json"))["models"]]'
