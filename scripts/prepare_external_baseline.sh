#!/usr/bin/env bash
# Prepare the external validation (external_validation/) to run inside this project folder.
#
# The external validation package reads the original release 1.0.4 from
#   external_validation/original_baseline/IOT project for Reproducing-Sana Azizi/
# and its `setup` command makes that folder read-only. This script places a verified COPY of the
# release files there (exactly the 2,004 files listed in external_validation/original_baseline/before_all_files.sha256),
# so that the release files at the project root are never made read-only or written to.
# Needs about 1 GB of extra disk space. The copy is ignored by git.
#
#   bash scripts/prepare_external_baseline.sh
#   cd external_validation && bash scripts/reproduce_extension.sh check
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LIST="$ROOT/external_validation/original_baseline/before_all_files.sha256"
DEST="$ROOT/external_validation/original_baseline/IOT project for Reproducing-Sana Azizi"
[[ -f "$LIST" ]] || { echo "missing $LIST" >&2; exit 1; }
if [[ -e "$DEST" ]]; then
  echo "already present: $DEST"
  (cd "$DEST" && sha256sum -c --quiet "$LIST") && echo "copy verified against before_all_files.sha256 ($(wc -l < "$LIST") files)"
  exit $?
fi
# the release at the project root must be complete and unchanged (run scripts/fetch_release_assets.sh first after a git clone)
(cd "$ROOT" && sha256sum -c --quiet CHECKSUMS.sha256) || { echo "release files at the project root do not match CHECKSUMS.sha256; after a git clone run: bash scripts/fetch_release_assets.sh" >&2; exit 1; }
mkdir -p "$DEST"
sed -E 's/^[0-9a-f]{64}  //' "$LIST" | tr '\n' '\0' | (cd "$ROOT" && xargs -0 cp --parents -p -t "$DEST" --)
(cd "$DEST" && sha256sum -c --quiet "$LIST") || { echo "copy does not match before_all_files.sha256" >&2; exit 1; }
echo "copied and verified $(wc -l < "$LIST") release files into: $DEST"
echo "next: cd external_validation && bash scripts/reproduce_extension.sh check"
