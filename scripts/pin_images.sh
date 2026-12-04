#!/usr/bin/env bash
# Pull the base images and pin them by digest in docker/images.lock.json.
#   bash scripts/pin_images.sh          (only needed when deliberately upgrading base images)
set -euo pipefail
cd "$(dirname "$0")/.."
declare -A IMAGES=([ollama]="ollama/ollama:0.40.16" [python]="python:3.12-slim-trixie" [alpine]="alpine:3.24.4")
out="{"
sep=""
for key in ollama python alpine; do
  tag=${IMAGES[$key]}
  echo "[pin] pulling $tag" >&2
  docker pull -q "$tag" >/dev/null
  digest=$(docker image inspect --format '{{index .RepoDigests 0}}' "$tag")
  size=$(docker image inspect --format '{{.Size}}' "$tag")
  echo "[pin] $tag -> $digest ($((size / 1024 / 1024)) MiB)" >&2
  out+="$sep\"$key\": {\"tag\": \"$tag\", \"ref\": \"$tag@${digest#*@}\", \"size_bytes\": $size}"
  sep=", "
done
out+="}"
printf '%s\n' "$out" | python3 -m json.tool > docker/images.lock.json
cat docker/images.lock.json
