#!/usr/bin/env bash
# Copy of the project for reproduction, without the Python environment, keys, caches and the testbed working data.
#   bash scripts/package_reproduction.sh "<target folder>"
set -euo pipefail
cd "$(dirname "$0")/.."
T=${1:?target folder}
[ ! -e "$T" ] || { echo "$T exists" >&2; exit 1; }
mkdir -p "$T"
tar -c --exclude='./.git' --exclude='./.venv' --exclude='./.vscode' --exclude='./secrets/*' \
    --exclude='./datasets/raw/*' --exclude='./datasets/external/*' --exclude='./datasets/staging' --exclude='./datasets/reproduction' \
    --exclude='./results/official_repro' --exclude='./results/reproduced' --exclude='./reproduced' --exclude='./experiments/scenarios' --exclude='./dist' \
    --exclude='__pycache__' --exclude='.pytest_cache' --exclude='.ruff_cache' --exclude='*.pyc' --exclude='*~' --exclude='*.bak' \
    --exclude='.DS_Store' --exclude='._*' --exclude='__MACOSX' --exclude='*.tmp' --exclude='*.swp' --exclude='./.env' --exclude='.ipynb_checkpoints' . | tar -x -C "$T"
mkdir -p "$T/secrets" "$T/datasets/raw" "$T/datasets/external"
touch "$T/secrets/.gitkeep" "$T/datasets/raw/.gitkeep" "$T/datasets/external/.gitkeep"

fail() { echo "package check failed: $*" >&2; exit 1; }
grep -rIl -e 'BEGIN .*PRIVATE KEY' -e '@gmail\.com' "$T" --exclude=package_reproduction.sh --exclude=validate.py && fail "private material"
find "$T" \( -iname '*.docx' -o -iname '*.pptx' -o -iname '*.doc' -o -iname '*.pdf' \) | grep . && fail "documents or PDFs"
[ "$(cd "$T" && find . -name '*.md' | sort | tr '\n' ' ')" = "./README.md ./REPRODUCE.md " ] || fail "Markdown files other than README.md and REPRODUCE.md"
find "$T" \( -iname 'LICENSE*' -o -iname 'NOTICE*' -o -iname 'CITATION*' \) | grep . && fail "licence or citation files"
grep -rIlE -e '/home/[a-z]+/' -e '/Users/[A-Za-z]' -e 'C:\\Users\\[A-Za-z]' "$T" --include=*.py --include=*.sh --include=*.md --include=*.yaml --include=*.toml --exclude-dir=datasets --exclude-dir=reproduction_inputs | grep . && fail "machine-specific paths"
find "$T" -type l | grep . && fail "symbolic links"
find "$T" \( -name .venv -o -name __MACOSX -o -name .DS_Store -o -name '._*' -o -name __pycache__ -o -name .pytest_cache -o -name '*.tmp' \
    -o -name .env -o -name '*.pem' -o -name '*.key' \) | grep . && fail "environment, macOS metadata, caches, temporary files or credentials"
[ -z "$(find "$T/secrets" -type f ! -name .gitkeep)" ] || fail "keys in secrets/"
du -sh "$T"
