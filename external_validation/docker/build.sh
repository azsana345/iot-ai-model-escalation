#!/usr/bin/env bash
# Build the extension analysis image from documented inputs only (see .dockerignore). Records the image id.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
[ -f "$ROOT/extension/env/uv.lock" ] || { echo "run 'bash scripts/reproduce_extension.sh setup' first (it copies the original lock into extension/env)"; exit 1; }
cd "$ROOT"
DOCKER_BUILDKIT=1 docker build --pull=false -f docker/Dockerfile.extension -t iotesc-extension:1.0 .
mkdir -p "$ROOT/results/reproducibility"
docker image inspect iotesc-extension:1.0 --format '{"image": "iotesc-extension:1.0", "id": "{{.Id}}", "created": "{{.Created}}", "architecture": "{{.Architecture}}", "size": {{.Size}}}' \
  > "$ROOT/results/reproducibility/docker_image.json"
cat "$ROOT/results/reproducibility/docker_image.json"
docker run --rm --network none iotesc-extension:1.0 python -c "import sklearn, numpy, pandas, scipy, dpkt; print('image ready: sklearn', sklearn.__version__, 'numpy', numpy.__version__)"
