"""Model-host observer."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse

from ...common.canon import canonical_json, sha256_hex
from ...common.crypto import load_private_key, sign
from ...common.tls import serve
from ...common.util import JsonlWriter, env, iso, utc_now


def create_app(*, host_id: str, principal: str, key_path: str, upstream: str, data_dir: str, scope: str,
               allowed_models: set[str], clock=utc_now, allow_stream: bool = False) -> FastAPI:
    key = load_private_key(key_path)
    key_id = f"{principal}#k1"
    log = JsonlWriter(Path(data_dir) / "host_evidence.jsonl")
    client = httpx.AsyncClient(base_url=upstream, timeout=httpx.Timeout(600.0, connect=5.0))
    app = FastAPI(title=f"host-observer:{host_id}", docs_url=None, redoc_url=None, openapi_url=None)

    def record(rec: dict[str, Any]) -> None:
        payload = {"schema": "host-invocation/v1", "host_id": host_id, "observer": principal,
                   "evidence_scope": scope, **rec}
        log.write({"payload": payload, "signature": sign(payload, key, key_id)})

    @app.get("/health")
    async def health() -> dict[str, Any]:
        try:
            r = await client.get("/api/version")
            return {"status": "ok", "upstream": r.json()}
        except httpx.HTTPError as exc:
            raise HTTPException(503, f"upstream unavailable: {type(exc).__name__}") from exc

    @app.get("/api/tags")
    async def tags() -> Any:
        return (await client.get("/api/tags")).json()

    async def stream(body: dict[str, Any], base: dict[str, Any], t0: float):
        """Pass the model's own token stream through and record the invocation when it ends."""
        text, last = [], {}
        try:
            async with client.stream("POST", "/api/generate", content=canonical_json(body),
                                     headers={"content-type": "application/json"}) as r:
                r.raise_for_status()
                async for line in r.aiter_lines():
                    if line.strip():
                        last = json.loads(line)
                        text.append(last.get("response", ""))
                        yield line.encode() + b"\n"
        except httpx.HTTPError as exc:
            record({**base, "status": "upstream_error", "error": type(exc).__name__, "completed_at": iso(clock()),
                    "latency_ms": round((time.perf_counter() - t0) * 1000, 3)})
            return
        record({**base, "status": "completed", "model_invoked": last.get("model"), "streamed": True,
                "response_sha256": sha256_hex("".join(text)), "eval_count": last.get("eval_count"),
                "prompt_eval_count": last.get("prompt_eval_count"), "done_reason": last.get("done_reason"),
                "upstream_total_duration_ns": last.get("total_duration"), "completed_at": iso(clock()),
                "latency_ms": round((time.perf_counter() - t0) * 1000, 3)})

    @app.post("/api/generate")
    async def generate(req: Request) -> Any:
        started = clock()
        t0 = time.perf_counter()
        body = await req.json()
        model = body.get("model")
        base = {"request_id": req.headers.get("x-request-id"),
                "client_ip": req.client.host if req.client else None, "model_requested": model,
                "prompt_sha256": sha256_hex(str(body.get("prompt", ""))),
                "invoked_at": iso(started)}
        if model not in allowed_models:
            record({**base, "status": "refused_model", "completed_at": iso(clock())})
            raise HTTPException(403, f"model {model!r} not served by this host")
        if allow_stream and body.get("stream") is True:
            return StreamingResponse(stream(body, base, t0), media_type="application/x-ndjson")
        body["stream"] = False
        try:
            r = await client.post("/api/generate", content=canonical_json(body),
                                  headers={"content-type": "application/json"})
            r.raise_for_status()
            out = r.json()
        except httpx.HTTPError as exc:
            record({**base, "status": "upstream_error", "error": type(exc).__name__,
                    "completed_at": iso(clock()), "latency_ms": round((time.perf_counter() - t0) * 1000, 3)})
            raise HTTPException(502, "upstream error") from exc
        record({**base, "status": "completed", "model_invoked": out.get("model"),
                "response_sha256": sha256_hex(out.get("response", "")),
                "eval_count": out.get("eval_count"), "prompt_eval_count": out.get("prompt_eval_count"),
                "done_reason": out.get("done_reason"),
                "upstream_total_duration_ns": out.get("total_duration"),
                "completed_at": iso(clock()), "latency_ms": round((time.perf_counter() - t0) * 1000, 3)})
        return out

    return app


def main() -> None:
    app = create_app(host_id=env("HOST_ID"), principal=env("OBSERVER_PRINCIPAL"), key_path=env("KEY_PATH"),
                     upstream=env("UPSTREAM", "http://127.0.0.1:11434"), data_dir=env("DATA_DIR"),
                     scope=env("EVIDENCE_SCOPE"), allowed_models=set(env("ALLOWED_MODELS").split(",")),
                     allow_stream=env("ALLOW_STREAM", "") == "1")
    serve(app, int(env("PORT", "8080")))


if __name__ == "__main__":
    main()
