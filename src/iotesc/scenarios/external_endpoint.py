"""Simulated external AI endpoint (SIMULATED; see configs/scenarios/external_endpoints.yaml)."""
from __future__ import annotations

import asyncio
import json
import secrets
import time
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse

from ..common.canon import sha256_hex
from ..common.tls import client_verify, serve
from ..common.util import JsonlWriter, env, iso, utc_now

PATHS = {"ollama": "/api/generate", "openai_completions": "/v1/completions", "openai_chat": "/v1/chat/completions",
         "openai_chat_stream": "/v1/chat/completions", "ollama_stream": "/api/generate", "async_job": "/v1/jobs",
         "classify": "/v1/classify"}


def _prompt(flavor: str, body: dict[str, Any]) -> str:
    if flavor in ("openai_chat", "openai_chat_stream"):
        msgs = body.get("messages")
        if not isinstance(msgs, list):
            raise HTTPException(400, "messages required")
        return "\n".join(str(m.get("content", "")) for m in msgs if isinstance(m, dict))
    p = body.get("prompt")
    if not isinstance(p, str):
        raise HTTPException(400, "prompt required")
    return p


def create_app(*, endpoint_id: str, flavor: str, advertised_model: str, backend: str, backend_model: str,
               data_dir: str, clock=utc_now, transport: httpx.AsyncBaseTransport | None = None) -> FastAPI:
    if flavor not in PATHS:
        raise ValueError(f"unknown flavor {flavor!r}")
    log = JsonlWriter(Path(data_dir) / "external_endpoint_log.jsonl")
    client = httpx.AsyncClient(base_url=backend, timeout=httpx.Timeout(600.0, connect=5.0), transport=transport, verify=client_verify())
    app = FastAPI(title=endpoint_id, docs_url=None, redoc_url=None, openapi_url=None)

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    jobs: dict[str, dict[str, Any]] = {}
    running: set[asyncio.Task] = set()

    def backend_body(prompt: str, tokens: int, stream: bool) -> dict[str, Any]:
        return {"model": backend_model, "prompt": prompt, "stream": stream,
                "options": {"temperature": 0, "seed": 20261111, "num_predict": tokens}}

    async def stream(rec: dict[str, Any], prompt: str, tokens: int, t0: float):
        text: list[str] = []
        try:
            async with client.stream("POST", "/api/generate", json=backend_body(prompt, tokens, True),
                                     headers={"X-Request-ID": f"via-{endpoint_id}"}) as r:
                r.raise_for_status()
                async for line in r.aiter_lines():
                    if not line.strip():
                        continue
                    piece = json.loads(line).get("response", "")
                    text.append(piece)
                    if flavor == "ollama_stream":
                        yield json.dumps({"model": advertised_model, "response": piece, "done": False}).encode() + b"\n"
                    else:
                        ev = {"model": advertised_model, "choices": [{"delta": {"content": piece}}]}
                        yield b"data: " + json.dumps(ev).encode() + b"\n\n"
        except httpx.HTTPError as exc:
            log.write({**rec, "status": "backend_error", "error": type(exc).__name__, "completed_at": iso(clock())})
            return
        log.write({**rec, "status": "completed", "response_sha256": sha256_hex("".join(text)), "completed_at": iso(clock()),
                   "latency_ms": round((time.perf_counter() - t0) * 1000, 3)})
        yield b'{"done": true}\n' if flavor == "ollama_stream" else b"data: [DONE]\n\n"

    async def job(jid: str, rec: dict[str, Any], prompt: str, tokens: int, t0: float) -> None:
        try:
            r = await client.post("/api/generate", json=backend_body(prompt, tokens, False),
                                  headers={"X-Request-ID": f"via-{endpoint_id}"})
            r.raise_for_status()
            text = r.json().get("response", "")
        except httpx.HTTPError as exc:
            jobs[jid] = {"status": "failed"}
            log.write({**rec, "status": "backend_error", "error": type(exc).__name__, "completed_at": iso(clock())})
            return
        log.write({**rec, "status": "completed", "response_sha256": sha256_hex(text), "completed_at": iso(clock()),
                   "latency_ms": round((time.perf_counter() - t0) * 1000, 3)})
        jobs[jid] = {"status": "done", "model": advertised_model, "output": text}

    if flavor == "async_job":
        @app.get("/v1/jobs/{jid}")
        async def job_status(jid: str) -> dict[str, Any]:
            if jid not in jobs:
                raise HTTPException(404, "unknown job")
            return {"id": jid, **jobs[jid]}

    @app.post(PATHS[flavor])
    async def generate(req: Request) -> Any:
        received = clock()
        t0 = time.perf_counter()
        body = await req.json()
        prompt = _prompt(flavor, body)
        max_tokens = body.get("max_tokens") or (body.get("options") or {}).get("num_predict") or 128
        rec = {"record_type": "external_invocation", "evidence_scope": "forensic-only", "endpoint_id": endpoint_id,
               "flavor": flavor, "client_ip": req.client.host if req.client else None,
               "host_header": req.headers.get("host"), "model_requested": body.get("model"),
               "prompt_sha256": sha256_hex(prompt), "received_at": iso(received)}
        if flavor in ("openai_chat_stream", "ollama_stream"):
            return StreamingResponse(stream(rec, prompt, int(max_tokens), t0),
                                     media_type="text/event-stream" if flavor == "openai_chat_stream" else "application/x-ndjson")
        if flavor == "async_job":
            jid = secrets.token_hex(8)
            jobs[jid] = {"status": "running"}
            task = asyncio.create_task(job(jid, rec, prompt, int(max_tokens), t0))
            running.add(task)
            task.add_done_callback(running.discard)
            return {"id": jid, "status": "running"}
        if flavor == "classify":
            max_tokens = 4
        try:
            r = await client.post("/api/generate", json={
                "model": backend_model, "prompt": prompt, "stream": False,
                "options": {"temperature": 0, "seed": 20261111, "num_predict": int(max_tokens)}},
                headers={"X-Request-ID": f"via-{endpoint_id}"})
            r.raise_for_status()
            out = r.json()
        except httpx.HTTPError as exc:
            log.write({**rec, "status": "backend_error", "error": type(exc).__name__, "completed_at": iso(clock())})
            raise HTTPException(502, "backend error") from exc
        text = out.get("response", "")
        log.write({**rec, "status": "completed", "response_sha256": sha256_hex(text), "completed_at": iso(clock()),
                   "latency_ms": round((time.perf_counter() - t0) * 1000, 3)})
        if flavor == "classify":
            return {"model": advertised_model, "label": text.strip()[:32]}
        if flavor == "ollama":
            return {"model": advertised_model, "response": text, "done": True}
        if flavor == "openai_completions":
            return {"object": "text_completion", "model": advertised_model, "choices": [{"index": 0, "text": text}]}
        return {"object": "chat.completion", "model": advertised_model,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": text}}]}

    return app


def main() -> None:
    app = create_app(endpoint_id=env("ENDPOINT_ID"), flavor=env("FLAVOR"), advertised_model=env("ADVERTISED_MODEL"),
                     backend=env("BACKEND"), backend_model=env("BACKEND_MODEL"), data_dir=env("DATA_DIR"))
    serve(app, int(env("PORT", "8080")))


if __name__ == "__main__":
    main()
