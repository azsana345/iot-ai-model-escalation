"""Simulated benign (non-AI) egress service (SIMULATED; see configs/scenarios/benign_services.yaml)."""
from __future__ import annotations

import asyncio
import gzip
import hashlib
import math
import random
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from ..common.tls import serve, server_context
from ..common.util import JsonlWriter, env, iso, utc_now

PROFILES = {"telemetry", "sync", "update", "rest_api", "log_ship", "download",
            "sse_feed", "long_poll", "report_job", "compute", "vision_upload", "legacy"}
MAX_STREAM_BYTES = 8_000_000          # hard cap on any transfer (resource safety)
BLOCK = 65536


def _filler(n: int) -> str:
    return ("x" * n)[:max(0, n)]


def create_app(*, service_id: str, profile: str, salt: str, data_dir: str, params: dict[str, Any] | None = None,
               clock=utc_now, sleep=asyncio.sleep) -> FastAPI:
    if profile not in PROFILES:
        raise ValueError(f"unknown profile {profile!r}")
    p = params or {}
    log = JsonlWriter(Path(data_dir) / "benign_service_log.jsonl")
    block = random.Random(f"{salt}|{service_id}|block").randbytes(BLOCK)
    state = {"n": 0}
    app = FastAPI(title=service_id, docs_url=None, redoc_url=None, openapi_url=None)

    def rng() -> random.Random:
        state["n"] += 1
        return random.Random(f"{salt}|{service_id}|{state['n']}")

    def record(req: Request, received, t0: float, req_bytes: int, resp_bytes: int, status: int = 200) -> None:
        log.write({"record_type": "benign_request", "evidence_scope": "forensic-only", "service_id": service_id,
                   "profile": profile, "client_ip": req.client.host if req.client else None, "method": req.method,
                   "path": req.url.path, "req_bytes": req_bytes, "resp_bytes": resp_bytes, "http_status": status,
                   "received_at": iso(received), "completed_at": iso(clock()),
                   "latency_ms": round((time.perf_counter() - t0) * 1000, 3)})

    def stream(n: int):
        async def gen():
            left = n
            while left > 0:
                k = min(BLOCK, left)
                yield block[:k]
                left -= k
        return gen()

    def size_arg(req: Request) -> int:
        try:
            n = int(req.query_params.get("bytes", "0"))
        except ValueError as exc:
            raise HTTPException(400, "bytes must be an integer") from exc
        if not 0 < n <= MAX_STREAM_BYTES:
            raise HTTPException(400, f"bytes must be in 1..{MAX_STREAM_BYTES}")
        return n

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    if profile == "telemetry":
        @app.post("/v1/ingest")
        async def ingest(req: Request) -> Any:
            received, t0 = clock(), time.perf_counter()
            body = await req.body()
            await sleep(rng().uniform(0.005, 0.04))
            out = {"accepted": True, "bytes": len(body)}
            record(req, received, t0, len(body), len(str(out)))
            return out

    if profile == "sync":
        @app.get("/v1/time")
        async def get_time(req: Request) -> Any:
            received, t0 = clock(), time.perf_counter()
            rng()
            out = {"server_time": iso(received)}
            record(req, received, t0, 0, len(str(out)))
            return out

        @app.get("/v1/config")
        async def get_config(req: Request) -> Any:
            received, t0 = clock(), time.perf_counter()
            out = {"version": 1, "settings": _filler(rng().randint(400, 1200))}
            record(req, received, t0, 0, len(str(out)))
            return out

    if profile == "update":
        @app.get("/v1/check")
        async def check(req: Request) -> Any:
            received, t0 = clock(), time.perf_counter()
            r = rng()
            await sleep(r.uniform(0.01, 0.08))
            out = {"update_available": r.random() < 0.5, "notes": _filler(r.randint(150, 350))}
            record(req, received, t0, 0, len(str(out)))
            return out

        @app.get("/v1/firmware")
        async def firmware(req: Request) -> Any:
            received, t0 = clock(), time.perf_counter()
            n = size_arg(req)
            rng()
            record(req, received, t0, 0, n)
            return StreamingResponse(stream(n), media_type="application/octet-stream")

    if profile == "rest_api":
        med, sig = float(p.get("delay_median_s", 1.0)), float(p.get("delay_sigma", 0.8))
        lo, hi = p.get("resp_bytes", [200, 4000])

        @app.post("/v1/query")
        async def query(req: Request) -> Any:
            received, t0 = clock(), time.perf_counter()
            body = await req.body()
            r = rng()
            await sleep(min(15.0, math.exp(math.log(med) + sig * r.gauss(0.0, 1.0))))
            out = {"result": _filler(r.randint(int(lo), int(hi))), "status": "ok"}
            record(req, received, t0, len(body), len(str(out)))
            return JSONResponse(out)

    if profile == "log_ship":
        @app.post("/v1/logs")
        async def logs(req: Request) -> Any:
            received, t0 = clock(), time.perf_counter()
            n = 0
            async for chunk in req.stream():
                n += len(chunk)
                if n > MAX_STREAM_BYTES:
                    raise HTTPException(413, "upload too large")
            rng()
            out = {"stored": n}
            record(req, received, t0, n, len(str(out)))
            return out

    if profile == "sse_feed":
        @app.get("/v1/events")
        async def events(req: Request) -> Any:
            received, t0 = clock(), time.perf_counter()
            r = rng()
            sizes = [r.randint(20, 160) for _ in range(r.randint(10, 80))]
            gaps = [r.uniform(0.02, 0.18) for _ in sizes]

            async def gen():
                for n, g in zip(sizes, gaps, strict=True):
                    await sleep(g)
                    yield b"data: " + block[:n].hex().encode()[:n] + b"\n\n"
            record(req, received, t0, 0, sum(sizes))
            return StreamingResponse(gen(), media_type="text/event-stream")

    if profile == "long_poll":
        @app.get("/v1/poll")
        async def poll(req: Request) -> Any:
            received, t0 = clock(), time.perf_counter()
            r = rng()
            await sleep(r.uniform(1.0, 12.0))
            out = {"events": _filler(r.randint(0, 300))}
            record(req, received, t0, 0, len(str(out)))
            return out

    if profile == "report_job":
        jobs: dict[str, tuple[float, int]] = {}

        @app.post("/v1/reports")
        async def new_report(req: Request) -> Any:
            received, t0 = clock(), time.perf_counter()
            body = await req.body()
            r = rng()
            jid = f"{r.getrandbits(48):012x}"
            jobs[jid] = (time.monotonic() + r.uniform(2.0, 14.0), r.randint(300, 4000))
            record(req, received, t0, len(body), 40)
            return {"id": jid, "status": "running"}

        @app.get("/v1/reports/{jid}")
        async def get_report(req: Request, jid: str) -> Any:
            received, t0 = clock(), time.perf_counter()
            if jid not in jobs:
                raise HTTPException(404, "unknown report")
            ready, n = jobs[jid]
            out = {"id": jid, "status": "done", "report": _filler(n)} if time.monotonic() >= ready else {"id": jid, "status": "running"}
            record(req, received, t0, 0, len(str(out)))
            return out

    if profile == "compute":
        def work(body: bytes, factor: float) -> str:
            h = hashlib.sha256(body).digest()
            end = time.process_time() + min(6.0, 0.2 + factor * len(body) / 1000)
            while time.process_time() < end:
                h = hashlib.sha256(h * 2048).digest()
            return h.hex()

        @app.post("/v1/analyze")
        async def analyze(req: Request) -> Any:
            received, t0 = clock(), time.perf_counter()
            body = await req.body()
            r = rng()
            digest = await asyncio.to_thread(work, body, r.uniform(0.3, 2.0))
            out = {"digest": digest, "findings": _filler(int(len(body) * r.uniform(0.1, 0.9)))}
            record(req, received, t0, len(body), len(str(out)))
            return out

    if profile == "vision_upload":
        @app.post("/v1/frames")
        async def frames(req: Request) -> Any:
            received, t0 = clock(), time.perf_counter()
            n = 0
            async for chunk in req.stream():
                n += len(chunk)
                if n > MAX_STREAM_BYTES:
                    raise HTTPException(413, "upload too large")
            r = rng()
            await sleep(r.uniform(0.3, 2.5))
            out = {"objects": r.randint(0, 9), "note": _filler(r.randint(20, 400))}
            record(req, received, t0, n, len(str(out)))
            return out

    if profile == "download":
        @app.get("/static/asset")
        async def asset(req: Request) -> Any:
            received, t0 = clock(), time.perf_counter()
            n = size_arg(req)
            rng()
            record(req, received, t0, 0, n)
            return StreamingResponse(stream(n), media_type="application/octet-stream")

    return app


def serve_legacy(service_id: str, salt: str, data_dir: str, port: int) -> None:
    """A different server implementation on purpose: no FastAPI, no uvicorn, no keep-alive."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    log = JsonlWriter(Path(data_dir) / "benign_service_log.jsonl")
    state = {"n": 0}

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"

        def log_message(self, *a: Any) -> None:
            pass

        def do_GET(self) -> None:
            if self.path == "/health":
                self.send_response(200)
                self.end_headers()
                return
            received, t0 = utc_now(), time.perf_counter()
            state["n"] += 1
            r = random.Random(f"{salt}|{service_id}|{state['n']}")
            time.sleep(r.uniform(0.05, 3.0))
            body = gzip.compress(r.randbytes(r.randint(100, 2000)).hex().encode())
            self.send_response(200)
            self.send_header("Content-Encoding", "gzip")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            log.write({"record_type": "benign_request", "evidence_scope": "forensic-only", "service_id": service_id, "profile": "legacy",
                       "client_ip": self.client_address[0], "method": "GET", "path": self.path.split("?")[0], "req_bytes": 0,
                       "resp_bytes": len(body), "http_status": 200, "received_at": iso(received), "completed_at": iso(utc_now()),
                       "latency_ms": round((time.perf_counter() - t0) * 1000, 3)})

    srv = ThreadingHTTPServer(("0.0.0.0", port), H)
    if ctx := server_context():                     # the handshake runs in the request's own thread
        srv.socket = ctx.wrap_socket(srv.socket, server_side=True, do_handshake_on_connect=False)
    srv.serve_forever()


def main() -> None:
    import json

    if env("PROFILE") == "legacy":
        serve_legacy(env("SERVICE_ID"), env("SEED_SALT"), env("DATA_DIR"), int(env("PORT", "8080")))
        return
    app = create_app(service_id=env("SERVICE_ID"), profile=env("PROFILE"), salt=env("SEED_SALT"),
                     data_dir=env("DATA_DIR"), params=json.loads(env("PARAMS", "{}")))
    serve(app, int(env("PORT", "8080")))


if __name__ == "__main__":
    main()
