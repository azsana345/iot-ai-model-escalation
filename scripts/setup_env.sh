#!/usr/bin/env bash
# Install the Python environment from uv.lock. No sudo needed.
#   bash scripts/setup_env.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$PATH"
UV_VERSION=0.13.7

os=$(uname -s) arch=$(uname -m)
case "$os/$arch" in
  Linux/x86_64)               ASSET=uv-x86_64-unknown-linux-gnu;  SUM=c5221ff41b7892bfc223543883600125f6a47fe845093e0f5bdff4f359196d83 ;;
  Linux/aarch64|Linux/arm64)  ASSET=uv-aarch64-unknown-linux-gnu; SUM=71279f8d3c67241e807b9d8db872d1bf541579fb9f08b7d1eb1682196d1e57dc ;;
  Darwin/arm64)               ASSET=uv-aarch64-apple-darwin;      SUM=81b811b57e4624df7ed3aac148e0359100d9962f3d9dce00aec533dc2e086731 ;;
  Darwin/x86_64)              ASSET=uv-x86_64-apple-darwin;       SUM=20c47e4c1f630b8abaff8c291fa9b9aa300fef92c4fbff95adf198b55287cda7 ;;
  *) echo "[setup] unsupported system $os/$arch; on Windows run this inside WSL2" >&2; exit 2 ;;
esac
if grep -qi microsoft /proc/version 2>/dev/null; then echo "[setup] WSL2 detected"; fi
sha256() { if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | cut -d' ' -f1; else shasum -a 256 "$1" | cut -d' ' -f1; fi; }   # macOS has only shasum

if [ "$(uv --version 2>/dev/null | cut -d' ' -f2)" != "$UV_VERSION" ]; then
  echo "[setup] installing uv $UV_VERSION for $os/$arch"
  WORK=$(mktemp -d); trap 'rm -rf "$WORK"' EXIT
  curl -fsSL -o "$WORK/$ASSET.tar.gz" "https://github.com/astral-sh/uv/releases/download/$UV_VERSION/$ASSET.tar.gz"
  [ "$(sha256 "$WORK/$ASSET.tar.gz")" = "$SUM" ] || { echo "[setup] uv download does not match its SHA-256; stopped" >&2; exit 1; }
  tar -xzf "$WORK/$ASSET.tar.gz" -C "$WORK"
  mkdir -p "$HOME/.local/bin"
  cp "$WORK/$ASSET/uv" "$WORK/$ASSET/uvx" "$HOME/.local/bin/" && chmod 0755 "$HOME/.local/bin/uv" "$HOME/.local/bin/uvx"
fi
echo "[setup] $(uv --version) on $os/$arch"

uv python install 3.12
uv sync --locked
echo "[setup] environment ready: $(.venv/bin/python --version)"
