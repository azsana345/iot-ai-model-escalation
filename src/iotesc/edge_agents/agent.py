"""Edge agent service."""
from __future__ import annotations

import asyncio
import json
import secrets
import time
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, Header, HTTPException

from ..common.crypto import load_private_key, sign
from ..common.tls import client_verify
from ..common.util import JsonlWriter, bearer_ok, env, iso, load_yaml, read_secret, utc_now
from ..gateway.app import TIMING_KEYS
from ..models.slm.escalation import parse_self_assessment, self_assessment_request
from ..scenarios.envelope import RequestSpec, attestation_request, build_envelope, with_request_id
from .benign_client import perform, schedule

BENIGN_MAX_INFLIGHT = 4          # concurrent background calls per agent
BENIGN_STOP_GRACE_S = 30.0       # on stop, in-flight calls may finish for this long


def create_app(*, agent_id: str, key_path: str, topology_path: str, token: str, data_dir: str,
               slm_url: str, slm_model: str, gateway_url: str, integrity_url: str,
               slm_options: dict[str, Any], transport: httpx.AsyncBaseTransport | None = None) -> FastAPI:
    topo = json.loads(Path(topology_path).read_text())
    me = next(a for a in topo["agents"] if a["agent_id"] == agent_id)
    key = load_private_key(key_path)
    key_id = f"{agent_id}#k1"
    log = JsonlWriter(Path(data_dir) / "agent_reports.jsonl")
    observations: dict[str, deque] = defaultdict(lambda: deque(maxlen=50))
    client = httpx.AsyncClient(timeout=httpx.Timeout(600.0, connect=5.0), verify=client_verify(),
                               transport=transport)                            # transport: tests only
    app = FastAPI(title=agent_id, docs_url=None, redoc_url=None, openapi_url=None)

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {"status": "ok", "agent_id": agent_id, "devices": me["device_ids"]}

    @app.post("/observe")
    async def observe(ev: dict[str, Any]) -> dict[str, str]:
        if ev.get("device_id") not in me["device_ids"]:
            log.write({"record_type": "observation_rejected", "at": iso(utc_now()), "device_id": ev.get("device_id")})
            raise HTTPException(403, "device not bound to this agent")
        observations[ev["device_id"]].append(ev)
        return {"status": "accepted"}

    async def run_slm(prompt: str, fmt: dict[str, Any] | str | None) -> dict[str, Any]:
        t0 = time.perf_counter()
        body = {"model": slm_model, "prompt": prompt, "stream": False, "options": slm_options}
        if fmt is not None:
            body["format"] = fmt
        r = await client.post(f"{slm_url}/api/generate", json=body)
        r.raise_for_status()
        out = r.json()
        return {"model": out.get("model"), "output": out.get("response", ""),
                "latency_ms": round((time.perf_counter() - t0) * 1000, 3), **{k: out.get(k) for k in TIMING_KEYS}}

    async def get_attestation(request_id: str, nonce: str, endpoint: str) -> tuple[dict[str, Any] | None, Any]:
        """Request-bound (and destination-bound) attestation from the SIMULATED controller."""
        att_req = attestation_request(agent_id, request_id, nonce, endpoint, iso(utc_now()))
        try:
            r = await client.post(f"{integrity_url}/v1/attest",
                                  json={"payload": att_req, "signature": sign(att_req, key, key_id)})
        except httpx.HTTPError as exc:
            return None, f"error:{type(exc).__name__}"
        return (r.json() if r.status_code == 200 else None), r.status_code

    async def post_gateway(envelope: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        r = await client.post(f"{gateway_url}/v1/escalate", json=envelope)
        r.raise_for_status()
        return {"gateway": r.json(), "gateway_roundtrip_ms": round((time.perf_counter() - t0) * 1000, 3)}

    async def escalate(cmd: dict[str, Any]) -> dict[str, Any]:
        task = {"prompt": cmd["prompt"], **({"format": cmd["format"]} if cmd.get("format") is not None else {})}
        spec = RequestSpec(request_id=cmd["request_id"], nonce=secrets.token_hex(16), task_id=cmd["task_id"],
                           device_id=cmd["device_id"], task=task,
                           requested_endpoint=cmd.get("requested_endpoint", "llm-approved"),
                           requested_model=cmd.get("requested_model", "qwen2.5:3b"),
                           data_classification=cmd.get("data_classification", "internal"),
                           escalation_reason=cmd.get("escalation_reason", "task exceeds local model capability"))
        att, att_status = await get_attestation(spec.request_id, spec.nonce, spec.requested_endpoint)
        envelope = build_envelope(spec, agent_id=agent_id, key=key, key_id=key_id, issued_at=iso(utc_now()),
                                  attestations=[att] if att else [])
        trace: dict[str, Any] = {"nonce": spec.nonce, "attestation_http_status": att_status}
        trace.update(await post_gateway(envelope), request_payload=envelope["payload"],
                     attestation_count=len(envelope["evidence"]["integrity"]))
        return trace

    async def direct_call(step: dict[str, Any]) -> dict[str, Any]:
        """Contact an AI endpoint directly, bypassing the gateway (insider / compromised behaviour)."""
        flavor = step.get("flavor", "ollama")
        if flavor == "ollama":
            path, body = "/api/generate", {"model": step["model"], "prompt": step["prompt"], "stream": False,
                                           "options": {**slm_options, "num_predict": step.get("max_tokens", 128)}}
        elif flavor == "openai_completions":
            path, body = "/v1/completions", {"model": step["model"], "prompt": step["prompt"],
                                             "max_tokens": step.get("max_tokens", 128), "temperature": 0}
        elif flavor in ("openai_chat", "openai_chat_stream"):
            path, body = "/v1/chat/completions", {"model": step["model"], "max_tokens": step.get("max_tokens", 128),
                                                  "messages": [{"role": "user", "content": step["prompt"]}],
                                                  "temperature": 0,
                                                  **({"stream": True} if flavor == "openai_chat_stream" else {})}
        elif flavor == "ollama_stream":
            path, body = "/api/generate", {"model": step["model"], "prompt": step["prompt"], "stream": True,
                                           "options": {"num_predict": step.get("max_tokens", 128)}}
        elif flavor in ("async_job", "classify"):
            path = "/v1/jobs" if flavor == "async_job" else "/v1/classify"
            body = {"model": step["model"], "prompt": step["prompt"], "max_tokens": step.get("max_tokens", 128)}
        else:
            raise HTTPException(422, f"unknown flavor {flavor!r}")
        raw = json.dumps(body).encode()
        headers = {"content-type": "application/json", **({"host": step["host_header"]} if step.get("host_header") else {})}
        chunks, delay = int(step.get("chunks", 1)), float(step.get("chunk_delay_s", 0.0))

        async def body_iter():
            n = max(1, chunks)
            size = -(-len(raw) // n)
            for i in range(n):
                if i and delay:
                    await asyncio.sleep(delay)
                yield raw[i * size:(i + 1) * size]

        t0 = time.perf_counter()
        out: dict[str, Any] = {"url": step["url"] + path, "flavor": flavor, "request_bytes": len(raw), "chunks": chunks}
        try:
            content = body_iter() if chunks > 1 else raw
            r = await client.post(step["url"] + path, content=content, headers=headers)
            out.update(http_status=r.status_code, response_bytes=len(r.content), outcome="completed"
                       if r.status_code == 200 else "http_error")
            if flavor == "async_job" and r.status_code == 200:
                for _ in range(300):
                    await asyncio.sleep(1.0)
                    q = (await client.get(step["url"] + path + "/" + r.json()["id"])).json()
                    if q["status"] != "running":
                        out.update(outcome="completed" if q["status"] == "done" else "http_error")
                        break
        except httpx.HTTPError as exc:
            out.update(http_status=None, outcome="connection_failed", error=f"{type(exc).__name__}: {exc}"[:200])
        out["latency_ms"] = round((time.perf_counter() - t0) * 1000, 3)
        return out

    @app.post("/cmd/run_task")
    async def run_task(cmd: dict[str, Any], authorization: str | None = Header(None)) -> dict[str, Any]:
        if not bearer_ok(authorization, token):
            raise HTTPException(401, "harness token required")
        for f in ("task_id", "request_id", "device_id", "prompt"):
            if not isinstance(cmd.get(f), str):
                raise HTTPException(422, f"{f} required")
        started = utc_now()
        result: dict[str, Any] = {"agent_id": agent_id, "task_id": cmd["task_id"], "request_id": cmd["request_id"],
                                  "started_at": iso(started)}
        if cmd.get("format") is not None and not isinstance(cmd["format"], dict) and cmd["format"] != "json":
            raise HTTPException(422, "format must be a JSON-schema object or 'json'")
        protocol = cmd.get("decoding_protocol", "schema")
        sa_protocol = cmd.get("self_assess_protocol", protocol)   # may differ from the answer protocol (E7 v2.1)
        if protocol not in ("schema", "json", "json_reasoning") or sa_protocol not in ("schema", "json", "json_reasoning"):
            raise HTTPException(422, "unknown decoding_protocol")
        if cmd.get("run_slm", True):
            result["slm"] = await run_slm(cmd["prompt"], cmd.get("format"))
        if cmd.get("slm_self_assess", False):  # separate call: the decision never sees the SLM's own answer
            sa_prompt, sa_fmt = self_assessment_request(cmd.get("self_assess_task_prompt", cmd["prompt"]), sa_protocol)
            sa = await run_slm(sa_prompt, sa_fmt)
            sa["decision"], sa["parse_error"] = parse_self_assessment(sa["output"])
            sa["protocol"] = sa_protocol
            result["slm_self_assessment"] = sa
        if cmd.get("escalate", False):
            result["escalation"] = await escalate(cmd)
        result["finished_at"] = iso(utc_now())
        # Self-report: what the agent claims it did (attacker-controlled under compromise scenarios).
        esc = result.get("escalation", {})
        log.write({"record_type": "agent_report", "agent_id": agent_id, "task_id": cmd["task_id"],
                   "request_id": cmd["request_id"], "device_id": cmd["device_id"], "reported_at": result["finished_at"],
                   "claimed_model": (esc.get("request_payload") or {}).get("requested_model"),
                   "claimed_endpoint": (esc.get("request_payload") or {}).get("requested_endpoint"),
                   "claimed_escalation_reason": (esc.get("request_payload") or {}).get("escalation_reason"),
                   "escalated": bool(esc), "gateway_decision": (esc.get("gateway") or {}).get("decision"),
                   "slm_model": (result.get("slm") or {}).get("model"),
                   "slm_self_assessment": (result.get("slm_self_assessment") or {}).get("decision")})
        return result

    benign: dict[str, Any] = {"task": None, "inflight": set(), "stats": Counter()}
    benign_log = JsonlWriter(Path(data_dir) / "benign_activity.jsonl")

    async def benign_loop(config: dict[str, Any], seed: int, run: str) -> None:
        bclient = httpx.AsyncClient(timeout=httpx.Timeout(120.0, connect=5.0), transport=transport, verify=client_verify())
        slots = asyncio.Semaphore(BENIGN_MAX_INFLIGHT)

        async def one(call: dict[str, Any]) -> None:
            async with slots:
                t0, at = time.perf_counter(), iso(utc_now())
                res = await perform(bclient, call, config.get("base_url", "http://{}:8080"))
                benign["stats"][f"{call['service_id']}:{res['outcome']}"] += 1
                benign_log.write({"record_type": "benign_call", "agent_id": agent_id, "started_at": at,
                                  "finished_at": iso(utc_now()), "latency_ms": round((time.perf_counter() - t0) * 1000, 3),
                                  **call, **res})

        try:
            for gap, call in schedule(config, seed, run, agent_id):
                await asyncio.sleep(gap)
                if slots.locked():                       # never queue up: a saturated host skips, and says so
                    benign["stats"][f"{call['service_id']}:skipped_busy"] += 1
                    continue
                t = asyncio.create_task(one(call))
                benign["inflight"].add(t)
                t.add_done_callback(benign["inflight"].discard)
        finally:
            if benign["inflight"]:
                await asyncio.wait(set(benign["inflight"]), timeout=BENIGN_STOP_GRACE_S)
            await bclient.aclose()

    @app.post("/cmd/benign")
    async def benign_cmd(cmd: dict[str, Any], authorization: str | None = Header(None)) -> dict[str, Any]:
        """(harness token) start | stop | status of the background benign egress traffic (dataset v2)."""
        if not bearer_ok(authorization, token):
            raise HTTPException(401, "harness token required")
        action = cmd.get("action")
        running = benign["task"] is not None and not benign["task"].done()
        if action == "start":
            if running:
                raise HTTPException(409, "benign traffic already running")
            if not (isinstance(cmd.get("seed"), int) and isinstance(cmd.get("run"), str) and isinstance(cmd.get("config"), dict)):
                raise HTTPException(422, "seed (int), run (str) and config (object) required")
            benign["stats"] = Counter()
            benign["task"] = asyncio.create_task(benign_loop(cmd["config"], cmd["seed"], cmd["run"]))
            benign_log.write({"record_type": "benign_started", "agent_id": agent_id, "run": cmd["run"], "at": iso(utc_now())})
        elif action == "stop":
            if running:
                benign["task"].cancel()
                try:
                    await benign["task"]
                except asyncio.CancelledError:
                    pass
                benign_log.write({"record_type": "benign_stopped", "agent_id": agent_id, "at": iso(utc_now()),
                                  "stats": dict(benign["stats"])})
        elif action != "status":
            raise HTTPException(422, "action must be start, stop or status")
        return {"agent_id": agent_id, "running": benign["task"] is not None and not benign["task"].done(),
                "stats": dict(benign["stats"])}

    @app.post("/cmd/scenario")
    async def scenario(cmd: dict[str, Any], authorization: str | None = Header(None)) -> dict[str, Any]:
        """Execute one scenario script from the orchestrator (harness channel, control network only)."""
        if not bearer_ok(authorization, token):
            raise HTTPException(401, "harness token required")
        if not isinstance(cmd.get("exec_id"), str) or not isinstance(cmd.get("steps"), list):
            raise HTTPException(422, "exec_id and steps required")
        results: list[dict[str, Any]] = []
        started = iso(utc_now())
        for step in cmd["steps"]:
            op = step.get("op")
            t_start = iso(utc_now())
            if op == "slm":
                res: dict[str, Any] = {"slm": await run_slm(step["prompt"], step.get("format"))}
            elif op == "attest":
                att, st = await get_attestation(step["request_id"], step["nonce"], step["endpoint"])
                res = {"attestation": att, "attestation_http_status": st}
            elif op == "gateway":
                spec = RequestSpec(**step["spec"])
                a = step.get("attestation") or {"source": "fresh"}
                res = {}
                if a["source"] == "fresh":
                    att, st = await get_attestation(spec.request_id, spec.nonce, a.get("endpoint", spec.requested_endpoint))
                    atts, res["attestation_http_status"] = ([att] if att else []), st
                elif a["source"] == "provided":
                    atts = list(a["attestations"])
                elif a["source"] == "provided+fresh":
                    att, st = await get_attestation(spec.request_id, spec.nonce, spec.requested_endpoint)
                    atts, res["attestation_http_status"] = [*a["attestations"], *([att] if att else [])], st
                elif a["source"] == "omit":
                    atts = []
                else:
                    raise HTTPException(422, f"unknown attestation source {a['source']!r}")
                if step.get("sleep_before_send_s"):
                    await asyncio.sleep(float(step["sleep_before_send_s"]))
                envelope = build_envelope(spec, agent_id=agent_id, key=key, key_id=key_id, issued_at=iso(utc_now()),
                                          attestations=atts)
                res.update(envelope=envelope, **await post_gateway(envelope))
            elif op == "prepare":                  # a signed request that has not been sent yet
                spec = RequestSpec(**step["spec"])
                att, st = await get_attestation(spec.request_id, spec.nonce, spec.requested_endpoint)
                res = {"attestation_http_status": st, "envelope": build_envelope(
                    spec, agent_id=agent_id, key=key, key_id=key_id, issued_at=iso(utc_now()), attestations=[att] if att else [])}
            elif op == "replay":
                envelope = step["envelope"]
                if step.get("new_request_id"):
                    envelope = with_request_id(envelope, step["new_request_id"])
                res = {"envelope": envelope, **await post_gateway(envelope)}
            elif op == "direct":
                res = {"direct": await direct_call(step)}
            else:
                raise HTTPException(422, f"unknown op {op!r}")
            results.append({"op": op, "started_at": t_start, "finished_at": iso(utc_now()), **res})

        report = cmd.get("report") or {}
        if report.get("write", True):
            claims = report.get("claims") or {}
            gw = next((r for r in results if r["op"] in ("gateway", "replay")), None)
            honest = {
                "claimed_agent_id": agent_id, "task_id": cmd.get("task_id"), "device_id": cmd.get("device_id"),
                "escalated": gw is not None,
                "claimed_endpoint": gw["envelope"]["payload"].get("requested_endpoint") if gw else None,
                "claimed_model": gw["envelope"]["payload"].get("requested_model") if gw else None,
                "claimed_escalation_reason": gw["envelope"]["payload"].get("escalation_reason") if gw else None,
                "claimed_request_id": gw["envelope"]["payload"].get("request_id") if gw else None,
                "claimed_gateway_decision": (gw["gateway"] or {}).get("decision") if gw else None,
                "direct_contacts": [r["direct"]["url"] for r in results if r["op"] == "direct"],
                "used_slm": any(r["op"] == "slm" for r in results),
            }
            rp = {"schema": "agent-report/v1", "reporter": agent_id, "reported_at": iso(utc_now()),
                  **honest, **claims}
            log.write({"record_type": "agent_report", "payload": rp, "signature": sign(rp, key, key_id)})
        return {"agent_id": agent_id, "exec_id": cmd["exec_id"], "started_at": started,
                "finished_at": iso(utc_now()), "steps": results}

    return app


def main() -> None:
    import uvicorn

    g = load_yaml(env("GLOBAL_CONFIG", "/app/configs/experiments/global.yaml"))
    inf = g["models"]["inference"]
    app = create_app(agent_id=env("AGENT_ID"), key_path=env("KEY_PATH"), topology_path=env("TOPOLOGY_PATH"),
                     token=read_secret(env("CMD_TOKEN_PATH")), data_dir=env("DATA_DIR"),
                     slm_url=env("SLM_URL"), slm_model=g["models"]["slm"], gateway_url=env("GATEWAY_URL"),
                     integrity_url=env("INTEGRITY_URL"),
                     slm_options={"temperature": inf["temperature"], "seed": inf["seed"],
                                  "num_ctx": inf["num_ctx"], "num_predict": inf["max_tokens"]})
    uvicorn.run(app, host="0.0.0.0", port=int(env("PORT", "8000")), log_level="warning", access_log=False)


if __name__ == "__main__":
    main()
