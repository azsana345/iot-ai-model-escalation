#!/usr/bin/env bash
# Entry point of the external-validation extension. Run from anywhere:
#   bash scripts/reproduce_extension.sh <command>
# Commands: check setup download verify-data preprocess validate smoke baseline experiments figures report tests verify
#           docker-build docker-analysis compare package all
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export EXT_ROOT="$ROOT"
export EXT_BASELINE="${EXT_BASELINE:-$ROOT/original_baseline/IOT project for Reproducing-Sana Azizi}"
export IOTESC_ROOT="$EXT_BASELINE"      # the original package resolves its project folder from this; it is only read
export PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
ENV="$ROOT/extension/env"
PY="$ENV/.venv/bin/python"
LOGS="$ROOT/logs"; mkdir -p "$LOGS"
EXT="$ROOT/datasets/external/AI-Traffic-Analysis"
log() { echo "[extension $(date +%H:%M:%S)] $*"; }
die() { echo "[extension] ERROR: $*" >&2; exit 1; }
need_env() { [ -x "$PY" ] || die "run first: bash scripts/reproduce_extension.sh setup"; }
pyrun() { need_env; PYTHONPATH="$ROOT/extension/src" "$PY" -m "$@"; }
cmd="${1:-help}"; shift || true
logfile="$LOGS/${cmd}_$(date +%Y%m%dT%H%M%S).log"

case "$cmd" in
check)
  ok=1
  [ -d "$EXT_BASELINE" ] || { echo "missing original baseline: $EXT_BASELINE (extract the original reproduction ZIP into original_baseline/)"; ok=0; }
  for t in python3 curl sha256sum; do command -v $t >/dev/null || { echo "missing tool: $t"; ok=0; }; done
  command -v docker >/dev/null && echo "docker: $(docker version --format '{{.Server.Version}}' 2>/dev/null || echo 'not running')" || echo "docker: not installed (needed only for docker-*)"
  echo "free disk: $(df -h "$ROOT" | awk 'NR==2{print $4}') (needs about 4 GB: 1.7 GB downloads + environment + results)"
  echo "memory: $(free -g | awk '/Mem/{print $2}') GB (4 GB is enough)"
  [ $ok = 1 ] && echo "check: ok" || exit 1 ;;
setup)
  [ -d "$EXT_BASELINE" ] || die "original baseline missing"
  # the original release must be exactly release 1.0.4 and is then made read-only, so nothing can write into it
  (cd "$EXT_BASELINE" && sha256sum -c --quiet CHECKSUMS.sha256) || die "the original baseline does not match its CHECKSUMS.sha256"
  chmod -R a-w "$EXT_BASELINE" && echo "original baseline verified (2,001 files) and made read-only"
  mkdir -p "$ENV"
  for f in pyproject.toml uv.lock README.md; do cp -f "$EXT_BASELINE/$f" "$ENV/$f"; done
  rm -rf "$ENV/src"; cp -r "$EXT_BASELINE/src" "$ENV/src"; chmod -R u+w "$ENV"
  (cd "$EXT_BASELINE" && sha256sum pyproject.toml uv.lock) | (cd "$ENV" && sha256sum -c --quiet) || die "environment files differ from the baseline"
  command -v uv >/dev/null || { [ -x "$HOME/.local/bin/uv" ] && export PATH="$HOME/.local/bin:$PATH"; } || true
  command -v uv >/dev/null || (cd "$EXT_BASELINE" && bash scripts/setup_env.sh --uv-only 2>/dev/null) || die "uv 0.13.7 is needed (the original scripts/setup_env.sh installs it)"
  (cd "$ENV" && uv python install 3.12 && uv sync --locked --no-editable) 2>&1 | tee "$logfile" || die "uv sync failed"
  "$PY" -c "import iotesc, sklearn, dpkt; print('environment ready:', sklearn.__version__)" ;;
download)
  pyrun extval.download 2>&1 | tee "$logfile"; exit "${PIPESTATUS[0]}" ;;
verify-data)
  pyrun extval.download --verify-only 2>&1 | tee "$logfile"; exit "${PIPESTATUS[0]}" ;;
preprocess)
  pyrun extval.extract "$@" 2>&1 | tee "$logfile"; exit "${PIPESTATUS[0]}" ;;
validate)
  pyrun extval.prepare 2>&1 | tee "$logfile"; exit "${PIPESTATUS[0]}" ;;
smoke)
  # whole pipeline on 600 captures per archive (one sample of every model and prompt in the main set), written to results_smoke/;
  # quick mode (one seed, 100 bootstrap resamples); never reported as a result
  pyrun extval.extract --smoke 600 2>&1 | tee "$logfile"; [ "${PIPESTATUS[0]}" = 0 ] || exit 1
  EXT_RESULTS="$ROOT/results_smoke" EXT_SMOKE=600 EXT_OVERWRITE=1 PYTHONPATH="$ROOT/extension/src" "$PY" -m extval.prepare 2>&1 | tee -a "$logfile"
  [ "${PIPESTATUS[0]}" = 0 ] || exit 1
  EXT_RESULTS="$ROOT/results_smoke" EXT_SMOKE=600 EXT_OVERWRITE=1 PYTHONPATH="$ROOT/extension/src" "$PY" -m extval.experiments all --quick 2>&1 | tee -a "$logfile"
  exit "${PIPESTATUS[0]}" ;;
baseline)
  pyrun extval.baseline "$@" 2>&1 | tee "$logfile"; exit "${PIPESTATUS[0]}" ;;
experiments)
  pyrun extval.experiments "${@:-all}" 2>&1 | tee "$logfile"; exit "${PIPESTATUS[0]}" ;;
figures)
  pyrun extval.figures 2>&1 | tee "$logfile"; exit "${PIPESTATUS[0]}" ;;
report)
  pyrun extval.tables 2>&1 | tee "$logfile"; exit "${PIPESTATUS[0]}" ;;
tests)
  need_env; (cd "$ROOT" && PYTHONPATH="$ROOT/extension/src" "$ENV/.venv/bin/python" -m pytest -q tests -p no:cacheprovider) 2>&1 | tee "$logfile"; exit "${PIPESTATUS[0]}" ;;
verify)
  pyrun extval.preserve 2>&1 | tee "$logfile"; exit "${PIPESTATUS[0]}" ;;
docker-build)
  bash "$ROOT/docker/build.sh" 2>&1 | tee "$logfile"; exit "${PIPESTATUS[0]}" ;;
docker-analysis)
  bash "$ROOT/docker/run_analysis.sh" "$@" 2>&1 | tee "$logfile"; exit "${PIPESTATUS[0]}" ;;
compare)
  pyrun extval.compare "$@" 2>&1 | tee "$logfile"; exit "${PIPESTATUS[0]}" ;;
package)
  pyrun extval.package 2>&1 | tee "$logfile"; exit "${PIPESTATUS[0]}" ;;
all)
  for c in check setup verify-data preprocess validate baseline experiments figures report tests verify; do
    log "== $c"; bash "$0" "$c" || die "$c failed"
  done ;;
*)
  sed -n '2,6p' "$0"; exit 2 ;;
esac
