#!/usr/bin/env bash
# Checks and reproduces the research; every run writes to its own folder under reproduced/<command>/.
#   bash scripts/reproduce.sh check            what this machine can run
#   bash scripts/reproduce.sh setup            Python environment from uv.lock
#   bash scripts/reproduce.sh smoke            checksums, dataset validation, tests                             (~2 min)
#   bash scripts/reproduce.sh analysis         every metric, prediction, table and figure from the dataset      (~6 min)
#   bash scripts/reproduce.sh evidence         features, flows, availability, outcomes from the raw pcaps/logs (~1 min)
#   bash scripts/reproduce.sh supplementary    held-out templates, sensor revision, fresh run set               (~1 min)
#   bash scripts/reproduce.sh repro-comparison final1 against its re-execution, recomputed                      (~4 min)
#   bash scripts/reproduce.sh pilot            Docker: short HTTP run of every variant, its dataset, evaluation  (~25 min)
#   bash scripts/reproduce.sh full             Docker: one complete run set (HTTP, HTTPS, egress), evaluation    (~2.5 h)
#   bash scripts/reproduce.sh full-dataset     Docker: all five run sets, new detector, new dataset, evaluation (~9 h)
#   bash scripts/reproduce.sh stop             stop every testbed container (data is kept)
#   bash scripts/reproduce.sh environment      record this machine: OS, processor, Python, packages, BLAS/OpenMP, threads
#   bash scripts/reproduce.sh compare <reference> <reproduced> [--only f.json ...] [--label x] [--out-dir d]
#   bash scripts/reproduce.sh cross-platform   every Dell/MacBook comparison again from results/cross_platform     (~2 min)
#   bash scripts/reproduce.sh docker-build     analysis container for this machine's architecture (no models, no GPU)
#   bash scripts/reproduce.sh docker-verify    checks the container: Python, packages, threads, config, read-only dataset
#   bash scripts/reproduce.sh docker-analysis  authorization, ML and attack-lab results in the container, compared   (~15 min)
#   bash scripts/reproduce.sh docker-repeat    the container analysis twice, the second compared with the first     (~30 min)
#   bash scripts/reproduce.sh assemble <kind> <name> <env...>   build and evaluate runs that already exist
set -euo pipefail
cd "$(dirname "$0")/.."
. scripts/compare_status.sh
PY=".venv/bin/python -W ignore"
DS=datasets/IoT-AI-Escalation-Dataset-v1.0
RI=reproduction_inputs
need_venv() { [ -x .venv/bin/python ] || { echo "run first: bash scripts/reproduce.sh setup" >&2; exit 2; }; }
need_docker() { docker info >/dev/null 2>&1 || { echo "Docker is not running (start Docker Desktop, or the docker service)" >&2; exit 2; }; }
stamp() { date -u +%Y%m%d%H%M; }

new_out() {   # reproduced/<command>/<UTC time>[-n]: a new folder for every run; LATEST names the newest one
  local base d n=1; base=reproduced/$1/$(date -u +%Y%m%dT%H%M%SZ); d=$base
  while [ -e "$d" ]; do n=$((n + 1)); d=$base-$n; done
  mkdir -p "$d"; basename "$d" > "reproduced/$1/LATEST"; echo "$d"
}

record() {   # <dir> <reference>: run_record.json now, completion time and exit status when the command ends (also on errors)
  $PY -m iotesc.official.run_record start --out "$1" --command "reproduce.sh $CMDLINE" --reference "$2"
  trap "rc=\$?; $PY -m iotesc.official.run_record finish --out '$1' --exit \$rc" EXIT
  echo "output: $1"
}
CMDLINE="$*"

official_unchanged() {   # the release, the lock files and the official results are checked after every experiment
  $PY -m iotesc.official.checksums $DS/manifests/checksums.sha256 >/dev/null || { echo "the official dataset changed; stop and investigate" >&2; exit 1; }
  $PY -m iotesc.official.checksums $RI/locked_files.sha256 --root . >/dev/null || { echo "a model lock file or official result changed; stop and investigate" >&2; exit 1; }
  $PY -m iotesc.official.checksums results/cross_platform/CHECKSUMS.sha256 >/dev/null || { echo "the cross-platform evidence changed; stop and investigate" >&2; exit 1; }
  $PY -m iotesc.official.checksums results/cross_platform/macbook_release_1.0.2/CHECKSUMS.sha256 >/dev/null || { echo "the release 1.0.2 MacBook evidence changed; stop and investigate" >&2; exit 1; }
  echo "official dataset, lock files and official results unchanged"
}

pull_models() {   # the pull scripts rewrite the lock files; keep the originals and put them back whatever happens
  local keep; keep=$(mktemp -d)
  cp configs/models.lock.json configs/models_extra.lock.json "$keep/"
  trap "cp '$keep/models.lock.json' '$keep/models_extra.lock.json' configs/ && rm -rf '$keep'" EXIT INT TERM
  bash scripts/pull_models.sh && bash scripts/pull_models_extra.sh
  for f in models.lock.json models_extra.lock.json; do
    $PY -c "import json,sys;k=lambda p:sorted(json.dumps(m,sort_keys=True) for m in json.load(open(p))['models']);sys.exit(k(sys.argv[1])!=k(sys.argv[2]))" "$keep/$f" "configs/$f" \
      || { echo "the downloaded models differ from configs/$f; stopped (the lock file is restored)" >&2; exit 1; }
  done
  cp "$keep/models.lock.json" "$keep/models_extra.lock.json" configs/ && rm -rf "$keep" && trap - EXIT INT TERM
}

spec() {   # <spec file> <dataset dir> <experiment=runs ...>; roles come from $ROLES
  local f=$1 out=$2; shift 2
  {
    echo "# Written by scripts/reproduce.sh for a reproduction; never part of the official dataset."
    echo "version: reproduction-$(basename "$(dirname "$out")")"
    echo "out: $out"
    echo "external_endpoints: configs/scenarios/external_endpoints_official.yaml"
    echo "experiments:"
    for x in "$@"; do echo "  ${x%%=*}: [${x#*=}]"; done
    echo "split_roles: {$ROLES}"
    echo "heldout_agents: [agent-04, agent-08]"
    echo "heldout: {model_family: [granite4, llama], api_flavor: [ollama_stream], serving: [ollama]}"
    echo "config_files: [configs/scenarios/scenarios_v2.yaml, configs/policy/policy_v1_0.yaml]"
  } > "$f"
}

runs_of() { local n=$1; shift; for e in "$@"; do printf 'off-%s-%s, ' "$n" "$e"; done | sed 's/, $//'; }

evaluate() {   # <kind> <base dir>: validate the new dataset, evaluate it, compare with the official results
  local kind=$1 B=$2 IN
  $PY -m iotesc.official.validate --dataset "$B/dataset" --check > "$B/validation.txt"
  grep -q "all pass: True" "$B/validation.txt" || { echo "the reproduction dataset did not pass validation (see $B/validation.txt)" >&2; exit 1; }
  if [ "$kind" = full-dataset ]; then IN=$B/dataset; else
    # pilot and full add new test runs only: train and thresholds come from the released dev1 and dev2
    $PY -m iotesc.official.combine --official $DS --new "$B/dataset" --out "$B/evaluation_input"; IN=$B/evaluation_input
  fi
  $PY -m iotesc.official.eval_auth --dataset "$IN" --out "$B/results" > "$B/eval_auth.txt"
  $PY -m iotesc.official.eval_ml --dataset "$IN" --out "$B/results"
  $PY -m iotesc.official.compare_repro --new "$B/results" --out "$B" --kind "$kind"
}

case "${1:-}" in
  check)
    echo "system   $(uname -s) $(uname -m)$(grep -qi microsoft /proc/version 2>/dev/null && echo ' (WSL2)' || true)"
    for t in curl tar python3 docker; do printf '%-8s %s\n' "$t" "$(command -v $t >/dev/null && echo yes || echo MISSING)"; done
    if [ -x .venv/bin/python ]; then echo "python   $(.venv/bin/python --version)"; else echo "python   not set up yet (bash scripts/reproduce.sh setup)"; fi
    if docker info >/dev/null 2>&1; then
      echo "docker   $(docker version --format '{{.Server.Version}}') on $(docker info --format '{{.OSType}}/{{.Architecture}}'), $(( $(docker info --format '{{.MemTotal}}') / 1024 / 1024 )) MB for containers"
    else echo "docker   not running: smoke, analysis, evidence, supplementary and repro-comparison still work"; fi
    df -k . | awk 'NR==2 {printf "disk     %.0f GB free here\n", $4/1024/1024}'
    echo "needs    4 GB memory and 3 GB disk without Docker; pilot, full and full-dataset need Docker with 8 GB memory and 30 GB disk" ;;
  setup)
    bash scripts/setup_env.sh ;;
  smoke)
    need_venv
    bash scripts/reproduce_official.sh --smoke
    $PY -m iotesc.official.checksums $RI/locked_files.sha256 --root .
    $PY -m iotesc.official.checksums results/cross_platform/CHECKSUMS.sha256
    $PY -m iotesc.official.checksums results/cross_platform/macbook_release_1.0.2/CHECKSUMS.sha256
    .venv/bin/python -m pytest -p no:warnings ;;     # pyproject already adds -q; a second -q would hide the summary
  analysis)
    need_venv; O=$(new_out analysis); record "$O" results/official
    IOTESC_OUT=$O bash scripts/reproduce_official.sh ;;
  evidence)
    need_venv; O=$(new_out evidence); record "$O" "the released raw evidence"
    $PY -m iotesc.official.evidence --dataset $DS --out "$O"
    $PY -c "import json,sys;sys.exit(not json.load(open(sys.argv[1]))['all_pass'])" "$O/evidence_verification.json" || { echo "evidence verification failed" >&2; exit 1; } ;;
  supplementary)
    need_venv; O=$(new_out supplementary); record "$O" results/supplementary
    for w in templates sensor fresh; do echo "== $w"; $PY -m iotesc.official.supplementary $w --out $O --dataset $RI/fresh_gen1 > /dev/null; done
    rc=0; $PY -m iotesc.official.compare_results results/supplementary $O || rc=$?
    compared reference $rc "with results/supplementary" ;;
  repro-comparison)
    need_venv; O=$(new_out repro-comparison); record "$O" results/official/metrics/reproducibility.json
    echo "== evaluate the re-executed run set ($RI/repro1)"; $PY -m iotesc.official.eval_ml --dataset $RI/repro1 --out $O/repro1_results > /dev/null
    $PY -m iotesc.official.reproducibility --dataset $DS --repro $RI/repro1 --repro-results $O/repro1_results --out $O
    rc=0; $PY -m iotesc.official.compare_results results/official $O --only reproducibility.json || rc=$?
    compared reference $rc "with results/official/metrics/reproducibility.json" ;;
  pilot|full)
    need_venv; need_docker; pull_models
    name="r$(stamp)"; B=reproduced/$1/$name
    [ ! -e "$B" ] || { echo "$B exists already; wait a minute and start again" >&2; exit 1; }
    mkdir -p "$B"; record "$B" results/official
    if [ "$1" = pilot ]; then envs=(http); LIVE_DETECTOR=configs/live/detector_official_gb.json bash scripts/build_dataset_official.sh "$name" official_pilot 20279999 http
    else envs=(http https egress); LIVE_DETECTOR=configs/live/detector_official_gb.json PAIR_KEY=off-final1 bash scripts/build_dataset_official.sh "$name" official_final 20270101 http https egress; fi
    bash "$0" assemble "$1" "$name" "${envs[@]}" ;;
  assemble)
    need_venv
    kind=${2:?pilot or full} name=${3:?run set name}; shift 3; envs=("$@"); B=reproduced/$kind/$name; mkdir -p "$B"
    [ ${#envs[@]} -gt 0 ] || { echo "name the environments (http https egress)" >&2; exit 2; }
    for e in "${envs[@]}"; do
      $PY -c "import json,sys;sys.exit(not json.load(open('experiments/scenarios/off-$name-$e/validation_summary.json'))['all_valid'])" \
        || { echo "run off-$name-$e is missing or not valid" >&2; exit 1; }
    done
    ROLES="$name: test" spec "$B/spec.yaml" "$B/dataset" "$name=$(runs_of "$name" "${envs[@]}")"
    $PY -m iotesc.official.build --spec "$B/spec.yaml" > "$B/build.txt"
    evaluate "$kind" "$B"
    if [ "$kind" = full ]; then $PY -m iotesc.official.reproducibility --dataset $DS --repro "$B/dataset" --again "off-$name" --repro-results "$B/results" --out "$B"; fi
    official_unchanged
    echo "done: $B/REPRODUCTION_REPORT.md" ;;
  full-dataset)
    need_venv; need_docker; pull_models
    name="d$(stamp)"; B=reproduced/full-dataset/$name
    [ ! -e "$B" ] || { echo "$B exists already; wait a minute and start again" >&2; exit 1; }
    mkdir -p "$B"; record "$B" results/official
    for s in dev1:20270011 dev2:20270012; do LIVE_DETECTOR=configs/live/detector_v2_gb.json bash scripts/build_dataset_official.sh "$name${s%%:*}" official_dev "${s#*:}" http https egress; done
    ROLES="dev1: train, dev2: validation" spec "$B/dev_spec.yaml" "$B/dev_dataset" "dev1=$(runs_of "${name}dev1" http https egress)" "dev2=$(runs_of "${name}dev2" http https egress)"
    $PY -m iotesc.official.build --spec "$B/dev_spec.yaml" --no-raw
    $PY -m iotesc.official.train_detector --dataset "$B/dev_dataset" --out "$B/detector.json"
    for s in final1:20270101 final2:20270102 final3:20270103; do
      LIVE_DETECTOR=$B/detector.json PAIR_KEY="off-$name${s%%:*}" bash scripts/build_dataset_official.sh "$name${s%%:*}" official_final "${s#*:}" http https egress; done
    ROLES="dev1: train, dev2: validation, final1: test, final2: test, final3: test" spec "$B/spec.yaml" "$B/dataset" \
      "dev1=$(runs_of "${name}dev1" http https egress)" "dev2=$(runs_of "${name}dev2" http https egress)" \
      "final1=$(runs_of "${name}final1" http https egress)" "final2=$(runs_of "${name}final2" http https egress)" "final3=$(runs_of "${name}final3" http https egress)"
    $PY -m iotesc.official.build --spec "$B/spec.yaml"
    evaluate full-dataset "$B"
    official_unchanged
    echo "done: $B/REPRODUCTION_REPORT.md" ;;
  stop)
    for f in docker/compose.official_http.yml docker/compose.official_http.egress_filtered.yml docker/compose.official_https.yml docker/compose.official_https.egress_filtered.yml; do
      [ -f "$f" ] || continue
      HOST_UID=$(id -u) HOST_GID=$(id -g) docker compose -f "$f" --profile harness down >/dev/null 2>&1 || true   # nothing running is fine
    done
    docker rm -f iotesc-resmon >/dev/null 2>&1 || true
    echo "stopped; $(docker ps -q --filter name=iotesc | wc -l | tr -d ' ') testbed containers still running; captures and logs are kept" ;;
  environment)
    need_venv; $PY -m iotesc.official.run_record show --out "reproduced/environment/$(date -u +%Y%m%dT%H%M%SZ).json" ;;
  compare)
    need_venv; shift; [ $# -ge 2 ] || { echo "usage: reproduce.sh compare <reference> <reproduced> [options]" >&2; exit 2; }
    rc=0; $PY -m iotesc.official.compare_results "$@" || rc=$?
    compared reference $rc "of $2 with $1" || true
    exit $rc ;;     # the comparator's own status (0 same, 3 different, 4 invalid, 2 setup), for scripts that call this
  cross-platform)
    need_venv; $PY -m iotesc.official.cross_platform ;;
  docker-build|docker-verify|docker-analysis|docker-repeat)
    bash scripts/analysis_docker.sh "${1#docker-}" ;;
  *)
    sed -n '2,/^set -euo/p' "$0" | sed '$d'; exit 2 ;;
esac
