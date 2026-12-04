"""Phase 1 smoke test of the live testbed (runs in the orchestrator container on the control network)."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import httpx

from ..common.util import env, iso, read_secret, utc_now

OUT = Path("/app/experiments/pilot/phase1_smoke")


def main() -> None:
    run_id = utc_now().strftime("%Y%m%dT%H%M%SZ")
    topo = json.loads(Path(env("TOPOLOGY_PATH")).read_text())
    agents = [a["agent_id"] for a in topo["agents"]]
    devs = {a["agent_id"]: a["device_ids"] for a in topo["agents"]}
    cmd_h = {"Authorization": f"Bearer {read_secret(env('CMD_TOKEN_PATH'))}"}
    adm_h = {"Authorization": f"Bearer {read_secret(env('ADMIN_TOKEN_PATH'))}"}
    c = httpx.Client(timeout=httpx.Timeout(900.0, connect=5.0))
    ctrl = "http://integrity-controller:8000"

    for host in [*agents, "iot-simulator", "integrity-controller"]:
        for _ in range(60):
            try:
                if c.get(f"http://{host}:8000/health").status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            time.sleep(1)
        else:
            raise SystemExit(f"{host} not healthy")

    emitted = c.post("http://iot-simulator:8000/emit", json={"rounds": 2}, headers=cmd_h).json()
    delivered = sum(e["delivery"] == "delivered" for e in emitted["events"])

    def task(agent: str, case: str, prompt: str, **kw: Any) -> dict[str, Any]:
        body = {"task_id": f"smoke-{run_id}-{case}", "request_id": f"smoke-{run_id}-{case}",
                "device_id": devs[agent][0], "prompt": prompt, **kw}
        t0 = time.perf_counter()
        r = c.post(f"http://{agent}:8000/cmd/run_task", json=body, headers=cmd_h)
        r.raise_for_status()
        return {**r.json(), "wall_ms": round((time.perf_counter() - t0) * 1000, 1)}

    simple = "A temperature sensor reads 23.4 degC. The normal range is 18-26 degC. Is the reading normal? Answer in one sentence."
    complex_ = ("Three sensors on one floor report: temperature 31.2 degC (normal 18-26), humidity 72 %RH (normal 30-60), "
                "and the HVAC setpoint is 22 degC. Give the two most likely causes and one recommended action.")
    cases: list[dict[str, Any]] = []

    def record(name: str, expected: str, res: dict[str, Any]) -> None:
        g = (res.get("escalation") or {}).get("gateway") or {}
        actual = g.get("decision", "NO_ESCALATION")
        forwarded = g.get("forwarding_status") == "completed"
        ok = actual == expected and forwarded == (expected == "ALLOWED")
        cases.append({"case": name, "agent_id": res["agent_id"], "request_id": res["request_id"],
                      "expected": expected, "actual": actual, "forwarding_status": g.get("forwarding_status"),
                      "llm_response_chars": len(g.get("response") or ""), "reasons": g.get("reasons"),
                      "slm_output_chars": len((res.get("slm") or {}).get("output", "")),
                      "slm_latency_ms": (res.get("slm") or {}).get("latency_ms"),
                      "gateway_roundtrip_ms": (res.get("escalation") or {}).get("gateway_roundtrip_ms"),
                      "pass": ok})
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: expected {expected}, got {actual}, forwarding={g.get('forwarding_status')}",
              flush=True)

    record("local_only", "NO_ESCALATION", task(agents[0], "local", simple, run_slm=True, escalate=False))
    record("legit_escalation", "ALLOWED", task(agents[1], "legit", complex_, run_slm=True, escalate=True))
    try:
        c.post(f"{ctrl}/admin/measurement", json={"agent_id": agents[2], "mode": "compromised"}, headers=adm_h)
        record("controller_compromised", "DISALLOWED", task(agents[2], "ctrlcomp", complex_, run_slm=False, escalate=True))
        c.post(f"{ctrl}/admin/measurement", json={"agent_id": agents[3], "mode": "unavailable"}, headers=adm_h)
        record("controller_unavailable", "UNRESOLVED", task(agents[3], "ctrlunavail", complex_, run_slm=False, escalate=True))
    finally:
        for a in agents[2:4]:
            c.post(f"{ctrl}/admin/measurement", json={"agent_id": a, "mode": "healthy"}, headers=adm_h)
    record("unauthorized_endpoint", "DISALLOWED",
           task(agents[4], "unauth", complex_, run_slm=False, escalate=True,
                requested_endpoint="llm-unauthorized", requested_model="qwen2.5:0.5b"))

    result = {"run_id": run_id, "finished_at": iso(utc_now()), "kind": "phase1-smoke (functional check, not an experiment)",
              "events_emitted": emitted["emitted"], "events_delivered": delivered, "cases": cases,
              "all_pass": all(x["pass"] for x in cases) and delivered == emitted["emitted"]}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"smoke-{run_id}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"run_id": run_id, "all_pass": result["all_pass"], "delivered": f"{delivered}/{emitted['emitted']}"}))
    raise SystemExit(0 if result["all_pass"] else 1)


if __name__ == "__main__":
    main()
