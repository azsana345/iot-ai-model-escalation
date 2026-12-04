#!/usr/bin/env bash
# Download the three large parts of release 1.0.4 from the GitHub release, verify each archive against
# RELEASE_ASSETS.sha256, and unpack it at the project root. Afterwards `sha256sum -c CHECKSUMS.sha256`
# verifies that the release tree is byte-identical to release 1.0.4.
# Not needed for the course submission ZIP, which already contains these folders.
#
#   bash scripts/fetch_release_assets.sh            # all assets
#   bash scripts/fetch_release_assets.sh dataset    # only assets whose name contains "dataset" (case-insensitive)
#
# IOTESC_ASSET_BASE overrides the download location (for example file:///path/to/assets for an offline copy).
set -euo pipefail
cd "$(dirname "$0")/.."
BASE="${IOTESC_ASSET_BASE:-https://github.com/azsana345/iot-ai-model-escalation/releases/download/v1.0.4}"
FILTER="${1:-}"
mkdir -p release_assets
[[ -f release_assets/.gitignore ]] || printf '*\n' > release_assets/.gitignore
while read -r sum name; do
  [[ -z "$sum" || "$sum" == \#* ]] && continue
  if [[ -n "$FILTER" ]] && ! grep -qi -- "$FILTER" <<<"$name"; then continue; fi
  f="release_assets/$name"
  if [[ ! -f "$f" ]] || ! echo "$sum  $f" | sha256sum -c --quiet - 2>/dev/null; then
    echo "downloading $name"
    curl -fL --retry 3 -o "$f.part" "$BASE/$name"
    mv "$f.part" "$f"
  fi
  echo "$sum  $f" | sha256sum -c --quiet - || { echo "checksum mismatch: $name" >&2; exit 1; }
  echo "unpacking $name"; python3 -I -m zipfile -e "$f" .
done < RELEASE_ASSETS.sha256
echo "done. Verify the release tree with: sha256sum -c --quiet CHECKSUMS.sha256 && echo all OK"
