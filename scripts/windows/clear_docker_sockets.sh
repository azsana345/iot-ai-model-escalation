#!/usr/bin/env bash
# Docker Desktop leaves AF_UNIX socket files behind when it stops; Windows tools cannot delete them
#   bash scripts/windows/clear_docker_sockets.sh
set -euo pipefail

if ! command -v cmd.exe >/dev/null 2>&1; then
  echo "WSL interop unavailable; run this inside WSL on the Windows host." >&2; exit 1
fi
# Capture first: piping into `grep -q` under pipefail misreports a match as failure (SIGPIPE).
PROCS=$(tasklist.exe /FI "IMAGENAME eq com.docker.backend.exe" /NH 2>/dev/null | tr -d '\r') || {
  echo "Could not list Windows processes; refusing to delete anything." >&2; exit 1; }
if printf '%s\n' "$PROCS" | grep -qi 'com.docker.backend'; then
  echo "Docker Desktop is running. Quit it first (tray icon -> Quit), then re-run." >&2; exit 1
fi

LOCALAPPDATA_WIN=$(cmd.exe /c 'echo %LOCALAPPDATA%' 2>/dev/null | tr -d '\r')
L=$(wslpath "$LOCALAPPDATA_WIN")
n=0
for f in "$L"/Docker/run/* "$L"/docker-secrets-engine/*.sock; do
  [ -e "$f" ] || [ -L "$f" ] || continue
  # Only remove sockets / zero-length reparse stubs; never regular files with content.
  if [ -S "$f" ] || [ ! -s "$f" ]; then rm -f -- "$f"; echo "removed $f"; n=$((n+1))
  else echo "skipped (not a socket): $f"; fi
done
echo "done: $n stale socket file(s) removed. You can now start Docker Desktop."
