#!/usr/bin/env bash
# Run lint + unit tests (offline; no Docker or models needed):  bash scripts/test.sh
set -euo pipefail
cd "$(dirname "$0")/.."
.venv/bin/ruff check src tests scripts
.venv/bin/python -m pytest "$@"
