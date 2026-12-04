#!/usr/bin/env bash
# Reproduce every reported result from the released dataset, in a new directory, and compare with results/official.
#   bash scripts/reproduce_official.sh            everything
#   bash scripts/reproduce_official.sh --smoke    checksums and validation only (about 1 minute)
set -euo pipefail
cd "$(dirname "$0")/.."
PY=".venv/bin/python -W ignore"
DS=datasets/IoT-AI-Escalation-Dataset-v1.0
OUT=${IOTESC_OUT:-reproduced/analysis/$(date -u +%Y%m%dT%H%M%SZ)}     # a new folder for every run
echo "== 1 checksums"
.venv/bin/python -m iotesc.official.checksums $DS/manifests/checksums.sha256      # Python only: works on Linux, WSL2 and macOS
echo "== 2 validation (the stored report is not touched)"
$PY -m iotesc.official.validate --dataset $DS --audit experiments/audit/independent/official_v1 --check | grep -E "PASS|FAIL|all pass"
[ "${1:-}" = --smoke ] && exit 0
mkdir -p $OUT/metrics
echo "== 3 authorization";  $PY -m iotesc.official.eval_auth --dataset $DS --out $OUT > /dev/null
echo "== 4 detection, open set, calibration, learning curves, leakage";  $PY -m iotesc.official.eval_ml --dataset $DS --out $OUT
echo "== 5 attack lab"; $PY -m iotesc.official.adversarial --out $OUT | grep expected
echo "== 6 tables and figures"
$PY -m iotesc.official.tables --dataset $DS --results $OUT > /dev/null
$PY -m iotesc.official.figures --dataset $DS --results $OUT
echo "== 7 comparison with results/official"
. scripts/compare_status.sh
rc=0; $PY -m iotesc.official.compare_results results/official $OUT || rc=$?   # reproducibility.json is listed as not reproduced here, never as a match
compared reference $rc "with results/official"
