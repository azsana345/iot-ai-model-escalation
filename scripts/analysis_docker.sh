#!/usr/bin/env bash
# The analysis in a container: the same Python, packages and thread settings on every machine.
#   bash scripts/analysis_docker.sh build            build iotesc-analysis:1.0-<arch> for this machine's own architecture
#   bash scripts/analysis_docker.sh verify           Python, uv, packages, threads, config discovery, read-only dataset
#   bash scripts/analysis_docker.sh analysis         authorization, ML and attack-lab results, compared with results/official
#   bash scripts/analysis_docker.sh repeat           the analysis twice, the second compared with the first
set -euo pipefail
cd "$(dirname "$0")/.."
. scripts/compare_status.sh
DS=datasets/IoT-AI-Escalation-Dataset-v1.0
docker info >/dev/null 2>&1 || { echo "Docker is not running (start Docker Desktop, or the docker service)" >&2; exit 2; }

case "$(docker info --format '{{.Architecture}}')" in
  x86_64|amd64) NATIVE=amd64 ;;
  aarch64|arm64) NATIVE=arm64 ;;
  *) echo "unsupported Docker architecture $(docker info --format '{{.Architecture}}')" >&2; exit 2 ;;
esac
ARCH=${IOTESC_PLATFORM:-$NATIVE}
if [ "$ARCH" != "$NATIVE" ]; then
  echo "warning: building/running linux/$ARCH on a linux/$NATIVE Docker engine means emulation." >&2
  echo "         On Apple Silicon, linux/amd64 stalled while importing scipy.stats; use the native image." >&2
fi
IMAGE=iotesc-analysis:1.0-$ARCH

run() {   # <output dir or -> <command...>: one container, read-only everywhere except the output folder
  local out=$1; shift
  local mounts=(-v "$PWD/$DS:/app/$DS:ro" -v "$PWD/results/official:/app/results/official:ro")
  [ "$out" != - ] && mounts+=(-v "$PWD/$out:/output")
  docker run --rm --platform "linux/$ARCH" --network none --read-only --tmpfs /tmp:rw,size=512m \
    --cap-drop ALL --security-opt no-new-privileges --user "$(id -u):$(id -g)" \
    -e IOTESC_IMAGE="$IMAGE" -e IOTESC_IMAGE_ID="$(docker image inspect -f '{{.Id}}' "$IMAGE")" \
    "${mounts[@]}" "$IMAGE" "$@"
}

need_image() { docker image inspect "$IMAGE" >/dev/null 2>&1 || { echo "build the image first: bash scripts/reproduce.sh docker-build" >&2; exit 2; }; }

new_dir() {   # reproduced/docker-analysis/<UTC time>[-n]; never reuses a folder
  local base d n=1; base=reproduced/docker-analysis/$(date -u +%Y%m%dT%H%M%SZ); d=$base
  while [ -e "$d" ]; do n=$((n + 1)); d=$base-$n; done
  mkdir -p "$d"; echo "$d"
}

one_analysis() {   # <dir>: the three evaluations, then the comparison with results/official, all inside the container
  local d=$1 cfg=/app/configs/evaluation/official_v1.yaml
  run "$d" python -m iotesc.official.run_record start --out /output --command "analysis_docker.sh analysis ($IMAGE)" --reference results/official
  set +e
  run "$d" python -W ignore -m iotesc.official.eval_auth --dataset "/app/$DS" --config $cfg --out /output > "$d/eval_auth.txt" &&
  run "$d" python -W ignore -m iotesc.official.eval_ml --dataset "/app/$DS" --config $cfg --out /output > "$d/eval_ml.txt" &&
  run "$d" python -W ignore -m iotesc.official.adversarial --out /output > "$d/adversarial.txt"
  local rc=$?
  set -e
  if [ $rc -ne 0 ]; then
    run "$d" python -m iotesc.official.run_record finish --out /output --exit $rc
    echo "the analysis failed (exit $rc); see the .txt files in $d" >&2; exit $rc
  fi
  local c=0 v=0
  run "$d" python -W ignore -m iotesc.official.compare_results /app/results/official /output --label official || c=$?
  compared reference $c "of $d with results/official" || v=$?
  # the record gets the comparison result as well, and the exit status the command really ends with
  run "$d" python -m iotesc.official.run_record finish --out /output --exit $v
  [ $v -eq 0 ] || exit $v
}

case "${1:-}" in
  build)
    echo "building $IMAGE (linux/$ARCH)"
    DOCKER_BUILDKIT=1 docker build --platform "linux/$ARCH" -f docker/analysis/Dockerfile -t "$IMAGE" .
    echo "image $IMAGE $(docker image inspect -f '{{.Id}}' "$IMAGE")" ;;
  verify)
    need_image
    run - sh -c 'python --version && uv --version'
    run - python -c "
import json, os, subprocess, sys
from importlib import metadata
from iotesc.common.paths import ROOT, project_path
from iotesc.official import run_record
ok = True
def check(name, cond, detail=''):
    global ok
    ok &= bool(cond)
    print(('PASS' if cond else 'FAIL'), name, detail)
check('python 3.12.16', sys.version.split()[0] == '3.12.16', sys.version.split()[0])
check('installed as a normal package', 'site-packages' in __import__('iotesc').__file__, __import__('iotesc').__file__)
check('project folder found', str(ROOT) == '/app', str(ROOT))
check('default config found without --config', project_path('configs/evaluation/official_v1.yaml').is_file())
env = run_record.environment()
blas, omp = env['blas_lapack'] or [], env['openmp'] or []
check('BLAS/LAPACK seen at runtime', len(blas) > 0, env['numeric_runtime']['status'])
check('OpenMP seen at runtime', len(omp) > 0, str(len(omp)) + ' library')
check('one thread for every BLAS and OpenMP library', bool(blas) and bool(omp) and all(x['num_threads'] == 1 for x in blas + omp),
      json.dumps([(x['internal_api'], x['num_threads']) for x in blas + omp]))
want = {'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'NUMEXPR_NUM_THREADS': '1', 'BLIS_NUM_THREADS': '1',
        'LOKY_MAX_CPU_COUNT': '1', 'PYTHONHASHSEED': '0'}
check('thread settings of the image', all(env['threads'].get(k) == v for k, v in want.items()), json.dumps(env['threads']))
check('build configuration read', env['numeric_build']['status'] == 'read', env['blas']['library'])
check('locked package versions', env['packages']['numpy'] == '2.5.4' and env['packages']['scikit-learn'] == '1.9.1', json.dumps(env['packages']))
try:
    open('/app/datasets/IoT-AI-Escalation-Dataset-v1.0/manifests/checksums.sha256', 'a').close(); check('dataset read-only', False)
except OSError:
    check('dataset read-only', True)
r = subprocess.run([sys.executable, '-m', 'iotesc.official.checksums', '/app/datasets/IoT-AI-Escalation-Dataset-v1.0/manifests/checksums.sha256'], capture_output=True, text=True)
check('dataset checksums', r.returncode == 0, r.stdout.strip().splitlines()[-1] if r.stdout else r.stderr[-200:])
print('all pass:', ok); sys.exit(0 if ok else 1)
" ;;
  analysis)
    need_image; d=$(new_dir); echo "output: $d"; one_analysis "$d"; echo "done: $d" ;;
  repeat)
    need_image; d=$(new_dir); mkdir -p "$d/run1" "$d/run2"; echo "output: $d"
    one_analysis "$d/run1"; one_analysis "$d/run2"
    c=0; run "$d" python -W ignore -m iotesc.official.compare_results /output/run1 /output/run2 --label run1 --out-dir /output || c=$?
    compared repeat $c "of run2 with run1 in $d"
    echo "done: $d (repeatability check passed)" ;;
  *)
    sed -n '2,/^set -euo/p' "$0" | sed '$d'; exit 2 ;;
esac
