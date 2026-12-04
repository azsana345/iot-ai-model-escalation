"""AI authorization gateway (FastAPI)."""
from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from ..authorization.evaluator import Registry, ReplayCache, evaluate_request, parse_envelope, task_digest
from ..devices.topology import agent_addresses
from ..authorization.policy import Decision, decide
from ..common.canon import sha256_hex
from ..common.crypto import Keyring
from ..common.tls import serve
from ..common.util import JsonlWriter, env, file_sha256, iso, load_yaml, parse_iso, read_jsonl, utc_now
from ..live.feed import SensorFeed

Forwarder = Callable[[dict[str, Any], str, dict[str, Any], str], Awaitable[dict[str, Any]]]
TIMING_KEYS = ("done_reason", "total_duration", "load_duration", "prompt_eval_count", "prompt_eval_duration",
               "eval_count", "eval_duration")


def make_http_forwarder(options: dict[str, Any], timeout_s: float) -> Forwarder:
    client = httpx.AsyncClient(timeout=httpx.Timeout(timeout_s, connect=5.0))

    async def forward(endpoint: dict[str, Any], model: str, task: dict[str, Any], request_id: str) -> dict[str, Any]:
        body = {"model": model, "prompt": task["prompt"], "stream": False, "options": options}
        if task.get("format") is not None:
            body["format"] = task["format"]
        r = await client.post(f"{endpoint['url']}/api/generate", json=body, headers={"X-Request-ID": request_id})
        r.raise_for_status()
        return r.json()

    return forward


def _task_hash(task: Any) -> str | None:
    try:
        return task_digest(task) if isinstance(task, dict) and isinstance(task.get("prompt"), str) else None
    except (TypeError, ValueError):
        return None


def _presented(envelope: dict[str, Any]) -> list[dict[str, Any]]:
    """Identity of each integrity attestation the request carried (as claimed in it; verification is the predicate)."""
    atts = (envelope.get("evidence") or {}).get("integrity") if isinstance(envelope.get("evidence"), dict) else None
    out = []
    for att in atts if isinstance(atts, list) else []:
        ap = att.get("payload") if isinstance(att, dict) else None
        if isinstance(ap, dict):
            out.append({k: ap.get(k) for k in ("attestation_id", "subject_agent", "bound_request_id", "bound_endpoint",
                                                "verdict", "issued_at")})
        else:
            out.append({"malformed": True})
    return out


def create_app(*, topology_path: str, keyring_path: str, policy_path: str, data_dir: str,
               forwarder: Forwarder | None = None, inference_options: dict[str, Any] | None = None,
               clock: Callable[[], Any] = utc_now, sensor_feed_path: str | None = None) -> FastAPI:
    topo = json.loads(Path(topology_path).read_text())
    registry = Registry.from_topology(topo)
    keyring = Keyring.from_file(keyring_path)
    policy = load_yaml(policy_path)
    policy_sha = file_sha256(policy_path)
    log = JsonlWriter(Path(data_dir) / "gateway_evidence.jsonl")
    replay = ReplayCache(policy["replay_cache_ttl_s"])
    inventory = {ips["edge"]: agent for agent, ips in agent_addresses(topo).items()}
    # Rebuild replay state from our own log so a gateway restart cannot open a replay window.
    now0 = clock()
    for rec in read_jsonl(log.path):
        t = parse_iso(rec["gateway_received_at"])
        if rec.get("authenticated") and t >= now0 - replay.ttl:
            replay.check_and_add(rec["request_id"], rec["claimed_agent_id"], rec["nonce"], t)
    fwd = forwarder or make_http_forwarder(inference_options or {}, timeout_s=600.0)
    inference_slot = asyncio.Semaphore(1)  # sequential larger-model inference on a CPU-only host

    net_cfg = policy.get("network") or {}
    feed: SensorFeed | None = None
    if net_cfg.get("live"):                            # policy v0.3-live: network evidence from the live sensor
        if not sensor_feed_path:
            raise ValueError("this policy needs a live sensor feed (SENSOR_FEED_PATH)")
        feed = SensorFeed(Path(sensor_feed_path), keyring, net_cfg,
                          {ips["egress"]: agent for agent, ips in agent_addresses(topo).items()},
                          JsonlWriter(Path(data_dir) / "network_arrivals.jsonl"), clock)
        feed.poll()

    async def poll_feed() -> None:
        while True:
            feed.poll()
            await asyncio.sleep(net_cfg["live"]["poll_s"])

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        task = asyncio.create_task(poll_feed()) if feed is not None else None
        yield
        if task is not None:
            task.cancel()

    app = FastAPI(title="ai-gateway", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)

    async def live_network(client_ip: str | None, t_recv: float) -> tuple[Any, Any, dict[str, Any]]:
        """(predicate now, predicate after the sensor confirmed the time before the request, record)."""
        agent, live = inventory.get(client_ip or ""), net_cfg["live"]
        feed.poll()
        now_pred, now_view = feed.view(agent, t_recv)
        t0 = time.perf_counter()
        while not feed.settled(t_recv) and time.perf_counter() - t0 < live["settle_max_s"]:
            await asyncio.sleep(0.02)
            feed.poll()
        pred, view = feed.view(agent, t_recv, need_settled=True)
        waited = round((time.perf_counter() - t0) * 1000, 3)
        return now_pred, pred, {"immediate": now_view, "settled": view, "settle_wait_ms": waited, "evaluated_at": iso(clock())}

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {"status": "ok", "policy_version": policy["policy_version"], "topology": topo["topology_sha256"][:16]}

    @app.post("/v1/escalate")
    async def escalate(req: Request) -> JSONResponse:
        received = clock()
        t0 = time.perf_counter()
        envelope = parse_envelope(await req.body())        # strict: malformed input is logged and DISALLOWED
        client_ip = req.client.host if req.client else None
        results, authenticated = evaluate_request(envelope, registry=registry, keyring=keyring, policy=policy,
                                                  replay=replay, now=received, client_ip=client_ip,
                                                  inventory=inventory)
        network: dict[str, Any] = {}
        if feed is not None:
            base_policy = {**policy, "predicates": {k: v for k, v in policy["predicates"].items() if k != "no_recent_bypass"}}
            without = decide(results, base_policy)
            now_pred, settled_pred, view = await live_network(client_ip, received.timestamp())
            network = {"decision_without_network": without.decision.value,
                       "decision_immediate": decide([*results, now_pred], policy).decision.value,
                       "network_immediate": now_pred.to_dict(), "network_view": view}
            results = [*results, settled_pred]
        result = decide(results, policy)
        decision_ms = (time.perf_counter() - t0) * 1000
        decided = clock()

        payload = envelope.get("payload") if isinstance(envelope.get("payload"), dict) else {}
        forwarding: dict[str, Any] = {"attempted": False, "status": "not_forwarded"}
        response_text = None
        if result.decision is Decision.ALLOWED:  # the only branch that can reach a model
            endpoint = registry.endpoints[payload["requested_endpoint"]]
            forwarding = {"attempted": True, "endpoint_id": endpoint["endpoint_id"],
                          "model": payload["requested_model"]}
            t1 = time.perf_counter()
            try:
                async with inference_slot:
                    forwarding["started_at"] = iso(clock())
                    resp = await fwd(endpoint, payload["requested_model"], envelope["task"], payload["request_id"])
                response_text = resp.get("response", "")
                forwarding.update(status="completed", response_sha256=sha256_hex(response_text),
                                  model_reported=resp.get("model"), **{k: resp.get(k) for k in TIMING_KEYS})
            except (httpx.HTTPError, KeyError, ValueError) as exc:
                forwarding.update(status="failed", error=f"{type(exc).__name__}: {exc}"[:300])
            forwarding["latency_ms"] = round((time.perf_counter() - t1) * 1000, 3)

        record = {
            "record_type": "gateway_decision",
            "request_id": payload.get("request_id"), "claimed_agent_id": payload.get("agent_id"),
            "nonce": payload.get("nonce"), "requested_endpoint": payload.get("requested_endpoint"),
            "requested_model": payload.get("requested_model"),
            "gateway_received_at": iso(received), "gateway_decided_at": iso(decided),
            "policy_version": policy["policy_version"], "policy_sha256": policy_sha,
            "authenticated": authenticated, "decision_latency_ms": round(decision_ms, 3),
            "integrity_presented": _presented(envelope),
            "client_ip": client_ip,
            "request_payload": payload or None,
            "signature_key_id": (envelope.get("signature") or {}).get("key_id")
            if isinstance(envelope.get("signature"), dict) else None,
            "task_received_sha256": _task_hash(envelope.get("task")),
            **result.to_dict(), "forwarding": forwarding, **network,
        }
        log.write(record)
        body = {"request_id": record["request_id"], "decision": result.decision.value,
                "reasons": list(result.reasons), "forwarding_status": forwarding["status"],
                "response": response_text, "gateway_decided_at": record["gateway_decided_at"],
                "inference": {k: forwarding.get(k) for k in ("model_reported", "latency_ms", *TIMING_KEYS)}
                if forwarding["status"] == "completed" else None}
        return JSONResponse(body, status_code=200)

    return app


def main() -> None:
    g = load_yaml(env("GLOBAL_CONFIG", "/app/configs/experiments/global.yaml"))
    inf = g["models"]["inference"]
    app = create_app(topology_path=env("TOPOLOGY_PATH"), keyring_path=env("KEYRING_PATH"),
                     policy_path=env("POLICY_PATH"), data_dir=env("DATA_DIR"),
                     sensor_feed_path=env("SENSOR_FEED_PATH", "") or None,
                     inference_options={"temperature": inf["temperature"], "seed": inf["seed"],
                                        "num_ctx": inf["num_ctx"], "num_predict": inf["max_tokens"]})
    serve(app, int(env("PORT", "8000")))


if __name__ == "__main__":
    main()
