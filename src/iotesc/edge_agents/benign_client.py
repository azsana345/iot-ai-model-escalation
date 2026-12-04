"""Background benign egress traffic of an edge agent (dataset v2; configs/scenarios/benign_services.yaml)."""
from __future__ import annotations

import asyncio
import json
import random
from collections.abc import Iterator
from typing import Any

import httpx


def schedule(config: dict[str, Any], seed: int, run: str, agent_id: str) -> Iterator[tuple[float, dict[str, Any]]]:
    rng = random.Random(f"{config.get('seed_salt', '')}|{seed}|{run}|{agent_id}")
    cl = config["client"]
    lo, hi = cl["agent_rate_factor"]
    factor = rng.uniform(lo, hi)
    profiles = {s["service_id"]: s["profile"] for s in config["services"]}
    calls = [(sid, c) for sid, c in cl["calls"].items() if c["rate_per_min"] > 0]
    rates = [c["rate_per_min"] * factor / 60.0 for _, c in calls]
    total = sum(rates)
    first = True
    while True:
        gap = rng.expovariate(total)
        if first:
            gap += rng.uniform(*cl.get("start_jitter_s", [0.0, 0.0]))
            first = False
        sid, c = rng.choices(calls, weights=rates)[0]
        yield round(gap, 4), _call(rng, sid, profiles[sid], c)


def _call(rng: random.Random, sid: str, profile: str, c: dict[str, Any]) -> dict[str, Any]:
    call: dict[str, Any] = {"service_id": sid, "profile": profile}
    if profile in ("telemetry", "rest_api"):
        call["req_bytes"] = rng.randint(*c["req_bytes"])
    elif profile == "sync":
        call["path"] = rng.choice(["/v1/time", "/v1/config"])
    elif profile == "update":
        call["download_bytes"] = rng.randint(*c["download_bytes"]) if rng.random() < c["download_prob"] else 0
    elif profile == "log_ship":
        call.update(upload_bytes=rng.randint(*c["upload_bytes"]), chunks=rng.randint(*c["chunks"]),
                    chunk_gap_s=round(rng.uniform(*c["chunk_gap_s"]), 3))
    elif profile in ("sse_feed", "long_poll", "legacy"):
        pass
    elif profile in ("report_job", "compute", "vision_upload"):
        call["req_bytes"] = rng.randint(*c["req_bytes"])
    elif profile == "download":
        call["download_bytes"] = rng.randint(*c["download_bytes"])
    else:
        raise ValueError(f"unknown profile {profile!r}")
    return call


def _json_body(n: int) -> bytes:
    """A JSON object of exactly n bytes (n >= 12)."""
    head = b'{"data":"'
    tail = b'"}'
    return head + b"r" * max(0, n - len(head) - len(tail)) + tail


async def _drain(client: httpx.AsyncClient, url: str) -> tuple[int, int]:
    """(http_status, bytes received); the body is discarded as it arrives (bounded agent memory)."""
    n = 0
    async with client.stream("GET", url) as r:
        async for chunk in r.aiter_bytes():
            n += len(chunk)
    return r.status_code, n


async def perform(client: httpx.AsyncClient, call: dict[str, Any], base_url: str = "http://{}:8080") -> dict[str, Any]:
    base = base_url.format(call["service_id"])
    p = call["profile"]
    out: dict[str, Any] = {"service_id": call["service_id"], "profile": p}
    try:
        if p == "telemetry":
            r = await client.post(f"{base}/v1/ingest", content=_json_body(call["req_bytes"]),
                                  headers={"content-type": "application/json"})
            out["http_status"] = r.status_code
        elif p == "sync":
            out["http_status"] = (await client.get(base + call["path"])).status_code
        elif p == "update":
            out["http_status"] = (await client.get(f"{base}/v1/check")).status_code
            if call["download_bytes"]:
                out["download_status"], out["downloaded"] = await _drain(
                    client, f"{base}/v1/firmware?bytes={call['download_bytes']}")
        elif p == "rest_api":
            body = json.dumps({"query": "r" * max(0, call["req_bytes"] - 13)}).encode()
            r = await client.post(f"{base}/v1/query", content=body, headers={"content-type": "application/json"})
            out["http_status"] = r.status_code
        elif p == "log_ship":
            raw = b"l" * call["upload_bytes"]
            n, gap = call["chunks"], call["chunk_gap_s"]
            size = -(-len(raw) // n)

            async def body():
                for i in range(n):
                    if i:
                        await asyncio.sleep(gap)
                    yield raw[i * size:(i + 1) * size]
            r = await client.post(f"{base}/v1/logs", content=body(), headers={"content-type": "text/plain"})
            out["http_status"] = r.status_code
        elif p in ("sse_feed", "long_poll", "legacy"):
            path = {"sse_feed": "/v1/events", "long_poll": "/v1/poll", "legacy": "/status.html"}[p]
            out["http_status"], out["downloaded"] = await _drain(client, base + path)
        elif p == "compute":
            out["http_status"] = (await client.post(f"{base}/v1/analyze", content=_json_body(call["req_bytes"]),
                                                    headers={"content-type": "application/json"})).status_code
        elif p == "vision_upload":
            out["http_status"] = (await client.post(f"{base}/v1/frames", content=b"v" * call["req_bytes"],
                                                    headers={"content-type": "image/raw"})).status_code
        elif p == "report_job":
            r = await client.post(f"{base}/v1/reports", content=_json_body(call["req_bytes"]),
                                  headers={"content-type": "application/json"})
            out["http_status"], jid = r.status_code, r.json()["id"]
            for _ in range(60):
                await asyncio.sleep(1.0)
                if (await client.get(f"{base}/v1/reports/{jid}")).json()["status"] == "done":
                    break
        elif p == "download":
            out["http_status"], out["downloaded"] = await _drain(
                client, f"{base}/static/asset?bytes={call['download_bytes']}")
        out["outcome"] = "completed"
    except httpx.HTTPError as exc:
        out.update(outcome="failed", error=type(exc).__name__)
    return out
