#!/usr/bin/env bash
# Download the extra model families and the llama.cpp server for the final dataset and record their digests.
#   bash scripts/pull_models_extra.sh
set -euo pipefail
cd "$(dirname "$0")/.."
OLLAMA=$(.venv/bin/python -c 'import json;print(json.load(open("docker/images.lock.json"))["ollama"]["ref"])')
LLAMACPP=ghcr.io/ggml-org/llama.cpp@sha256:9222db8bf58b508a36df219e16c9c9d6e2e15c6e0b80df03896bba09a14b8ccf   # linux/amd64 manifest, as recorded
case "$(uname -m)" in arm64|aarch64) docker pull -q "$(.venv/bin/python -c 'import json;print(json.load(open("docker/images_platforms.lock.json"))["llama_cpp"]["linux/arm64"])')" ;; esac
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT

pull() {  # volume model
  docker volume create "$1" >/dev/null
  echo "[models] $2 -> volume $1"
  docker run --rm --entrypoint sh -e OLLAMA_MODELS=/models -v "$1:/models" "$OLLAMA" -c \
    "ollama serve >/tmp/serve.log 2>&1 & for i in \$(seq 30); do ollama list >/dev/null 2>&1 && break; sleep 1; done; ollama pull $2 >/dev/null 2>&1 && ollama list"
}
pull iotesc-models-extra smollm2:135m
pull iotesc-models-extra tinyllama:1.1b
pull iotesc-models-heldout granite4:350m
docker pull -q "$LLAMACPP"

for vm in iotesc-models-extra/smollm2:135m iotesc-models-extra/tinyllama:1.1b iotesc-models-heldout/granite4:350m; do
  v=${vm%%/*}; m=${vm#*/}
  docker run --rm --entrypoint cat -v "$v:/models:ro" "$OLLAMA" \
    "/models/manifests/registry.ollama.ai/library/${m%%:*}/${m#*:}" > "$T/${m/:/_}.$v.json"
  # every blob is hashed again after the download
  python3 -c 'import json,sys
for l in json.load(open(sys.argv[1]))["layers"]: print(l["digest"].split(":")[1]+"  /models/blobs/"+l["digest"].replace(":","-"))' "$T/${m/:/_}.$v.json" > "$T/sums"
  docker run --rm -i --entrypoint sha256sum -v "$v:/models:ro" "$OLLAMA" -c --quiet - < "$T/sums"
done
python3 - "$T" "$OLLAMA" "$LLAMACPP" <<'PY'
import hashlib, json, sys
from pathlib import Path
t, ollama, llamacpp = sys.argv[1:]
models = []
for p in sorted(Path(t).glob("*.json")):
    name, vol, _ = p.name.split(".json")[0].rsplit(".", 1) + [""]
    raw = p.read_bytes()
    m = json.loads(raw)
    models.append({"model": name.replace("_", ":"), "volume": vol, "manifest_sha256": hashlib.sha256(raw).hexdigest(),
                   "layers": [{k: x[k] for k in ("mediaType", "digest", "size")} for x in m["layers"]],
                   "total_bytes": sum(x["size"] for x in m["layers"])})
Path("configs/models_extra.lock.json").write_text(json.dumps(
    {"ollama_image": ollama, "llama_cpp_image": llamacpp, "models": models}, indent=4) + "\n")
for m in models:
    print(" ", m["model"], m["volume"], m["manifest_sha256"][:16], round(m["total_bytes"] / 1e6), "MB")
PY
