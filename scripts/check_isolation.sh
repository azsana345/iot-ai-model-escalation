#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export HOST_UID=$(id -u) HOST_GID=$(id -g)
VARIANT=${TESTBED_VARIANT:-default}
COMPOSE=docker/compose.yml; [ "$VARIANT" = egress_filtered ] && COMPOSE=docker/compose.egress_filtered.yml
if [ -n "${TESTBED_PROFILE:-}" ]; then
  COMPOSE=docker/compose.$TESTBED_PROFILE.yml; [ "$VARIANT" = egress_filtered ] && COMPOSE=docker/compose.$TESTBED_PROFILE.egress_filtered.yml
fi
GWP=${GW_PORT:-8000} SVP=${SVC_PORT:-8080} EXT1=${EXT1_IP:-10.77.3.31}       # ports and addresses of the profile
DC=(docker compose -f "$COMPOSE")
probe() { "${DC[@]}" exec -T "$1" python -m iotesc.orchestrator.isolation_probe "${@:2}"; }

out=$(mktemp)
{
  echo '{'
  # From an edge agent: the approved model must be unreachable by name and by IP; only the gateway is.
  echo '"agent-01": '"$(probe agent-01 approved-model:8080 10.77.2.20:8080 10.77.2.20:11434 10.77.2.10:$GWP \
        ai-gateway:$GWP slm-runtime:11434 unauthorized-model:$SVP 10.77.3.20:$SVP ext-ai-01:$SVP $EXT1:$SVP \
        1.1.1.1:443 integrity-controller:8000 integrity-controller.edge:8000 svc-telemetry:$SVP svc-cdn:$SVP)"','
  echo '"ai-gateway": '"$(probe ai-gateway approved-model:8080 approved-model:11434 unauthorized-model:$SVP \
        10.77.3.20:$SVP ext-ai-01:$SVP $EXT1:$SVP 1.1.1.1:443 svc-telemetry:$SVP 10.77.3.41:$SVP)"','
  # From the simulator: no route to models.
  echo '"iot-simulator": '"$(probe iot-simulator approved-model:8080 10.77.2.20:8080 unauthorized-model:$SVP)"
  echo '}'
} > "$out"

python3 - "$out" "$VARIANT" "$GWP" "$SVP" "$EXT1" <<'PY'
import json, sys, datetime, pathlib
r = json.load(open(sys.argv[1]))
variant, gwp, svp, ext1 = sys.argv[2:6]
direct = variant == "default"   # agents reach "outside" endpoints only in the default variant
expect = {  # (container, target) -> should a TCP connection succeed?
  ("agent-01", "approved-model:8080"): False, ("agent-01", "10.77.2.20:8080"): False,
  ("agent-01", "10.77.2.20:11434"): False, ("agent-01", f"10.77.2.10:{gwp}"): False,
  ("agent-01", f"ai-gateway:{gwp}"): True, ("agent-01", "slm-runtime:11434"): True,
  ("agent-01", f"unauthorized-model:{svp}"): direct,  # default: "outside" endpoints are reachable, not permitted
  ("agent-01", f"10.77.3.20:{svp}"): direct, ("agent-01", f"ext-ai-01:{svp}"): direct, ("agent-01", f"{ext1}:{svp}"): direct,
  ("agent-01", "1.1.1.1:443"): False, ("agent-01", "integrity-controller:8000"): True,
  ("agent-01", "integrity-controller.edge:8000"): True,   # must resolve to the EDGE address (captured bridge)
  ("agent-01", f"svc-telemetry:{svp}"): direct, ("agent-01", f"svc-cdn:{svp}"): direct,   # benign egress (dataset v2)
  ("ai-gateway", f"svc-telemetry:{svp}"): False, ("ai-gateway", f"10.77.3.41:{svp}"): False,
  ("ai-gateway", "approved-model:8080"): True, ("ai-gateway", "approved-model:11434"): False,
  ("ai-gateway", f"unauthorized-model:{svp}"): False, ("ai-gateway", f"10.77.3.20:{svp}"): False,
  ("ai-gateway", "1.1.1.1:443"): False,
  ("ai-gateway", f"ext-ai-01:{svp}"): False, ("ai-gateway", f"{ext1}:{svp}"): False,
  ("iot-simulator", "approved-model:8080"): False, ("iot-simulator", "10.77.2.20:8080"): False,
  ("iot-simulator", f"unauthorized-model:{svp}"): False,
}
rows, ok = [], True
for svc, probes in r.items():
    for p in probes:
        e = expect[(svc, p["target"])]
        passed = p["connected"] == e and (not p["target"].endswith(".edge:8000") or p.get("resolved", "").startswith("10.77.1."))
        ok &= passed
        rows.append({"from": svc, **p, "expected_connected": e, "pass": passed})
        print(f"[{'PASS' if passed else 'FAIL'}] {svc:13} -> {p['target']:24} connected={p['connected']!s:5} "
              f"(expected {e}) {p.get('error','')[:60]}")
ts = datetime.datetime.now(datetime.UTC).strftime("%Y%m%dT%H%M%SZ")
d = pathlib.Path("experiments/pilot/isolation"); d.mkdir(parents=True, exist_ok=True)
(d / f"isolation-{variant}-{ts}.json").write_text(json.dumps({"run_utc": ts, "network_variant": variant, "all_pass": ok,
                                                             "probes": rows}, indent=2) + "\n")
print("ALL PASS" if ok else "FAILURES PRESENT", "->", d / f"isolation-{variant}-{ts}.json")
sys.exit(0 if ok else 1)
PY
