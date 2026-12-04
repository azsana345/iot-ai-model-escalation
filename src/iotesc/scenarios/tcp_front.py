"""Byte relay in front of a model server that must show its own behaviour on the wire (llama.cpp, Ollama)."""
from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..common.canon import sha256_hex
from ..common.tls import server_context
from ..common.util import JsonlWriter, env, iso, utc_now

Log = Callable[[dict[str, Any]], None]


class Message:
    """One HTTP/1.1 message, fed byte by byte as it passes. `done` once the whole message went by."""

    def __init__(self) -> None:
        self.buf, self.head, self.length, self.done = b"", None, 0, False

    def feed(self, data: bytes) -> bytes:
        """Consume data; returns what belongs to the next message."""
        self.buf += data
        if self.head is None:
            i = self.buf.find(b"\r\n\r\n")
            if i < 0:
                return b""
            self.head, self.buf = self.buf[:i].decode("latin-1"), self.buf[i + 4:]
            h = {k.strip().lower(): v.strip() for k, _, v in (x.partition(":") for x in self.head.split("\r\n")[1:])}
            self.length = -1 if "chunked" in h.get("transfer-encoding", "") else int(h.get("content-length", "0"))
        if self.length >= 0:
            if len(self.buf) >= self.length:
                rest, self.buf, self.done = self.buf[self.length:], self.buf[:self.length], True
                return rest
        else:                                      # chunked: the last chunk is 0\r\n\r\n
            if self.buf.endswith(b"0\r\n\r\n") and (len(self.buf) == 5 or self.buf[-7:-5] == b"\r\n"):
                self.done = True
        return b""


def prompt_of(body: bytes) -> str | None:
    try:
        b = json.loads(body)
    except ValueError:
        return None
    if isinstance(b.get("prompt"), str):
        return b["prompt"]
    if isinstance(b.get("messages"), list):
        return "\n".join(str(m.get("content", "")) for m in b["messages"] if isinstance(m, dict))
    return None


async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter, *, upstream: tuple[str, int], endpoint_id: str,
                 flavor: str, log: Log) -> None:
    ip = (writer.get_extra_info("peername") or (None,))[0]
    try:
        up_r, up_w = await asyncio.open_connection(*upstream)
    except OSError:
        writer.close()
        return
    pending: list[dict[str, Any]] = []

    async def requests() -> None:
        msg, started = Message(), None
        while data := await reader.read(65536):
            started = started or iso(utc_now())
            up_w.write(data)
            rest = msg.feed(data)
            if msg.done:
                line = (msg.head or "").split("\r\n")[0].split(" ")
                p = prompt_of(msg.buf)
                host = next((x[5:].strip() for x in (msg.head or "").split("\r\n")[1:] if x.lower().startswith("host:")), None)
                model = json.loads(msg.buf).get("model") if p is not None else None
                pending.append({"record_type": "external_invocation", "evidence_scope": "forensic-only", "endpoint_id": endpoint_id,
                                "flavor": flavor, "client_ip": ip, "host_header": host, "model_requested": model, "path": line[1],
                                "prompt_sha256": sha256_hex(p) if p is not None else None, "received_at": started,
                                "_t": time.perf_counter()})
                msg, started = Message(), None
                if rest:
                    msg.feed(rest)
            await up_w.drain()
        up_w.write_eof() if up_w.can_write_eof() else None

    async def responses() -> None:
        msg = Message()
        while data := await up_r.read(65536):
            writer.write(data)
            rest = msg.feed(data)
            if msg.done:
                status = int((msg.head or "x 0").split(" ")[1])
                if pending:
                    r = pending.pop(0)
                    t0 = r.pop("_t")
                    if r["prompt_sha256"] is not None:
                        log({**r, "status": "completed" if status == 200 else "backend_error", "http_status": status,
                             "response_bytes_sha256": sha256_hex(msg.buf), "completed_at": iso(utc_now()),
                             "latency_ms": round((time.perf_counter() - t0) * 1000, 3)})
                msg = Message()
                if rest:
                    msg.feed(rest)
            await writer.drain()

    tasks = [asyncio.create_task(requests()), asyncio.create_task(responses())]
    try:
        await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        # a client that goes away in the middle of a generation is still an invocation: keep it in the log
        for r in pending:
            r.pop("_t", None)
            if r["prompt_sha256"] is not None:
                log({**r, "status": "client_gone", "completed_at": iso(utc_now())})
    finally:
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        for w in (up_w, writer):
            w.close()


async def amain() -> None:
    log = JsonlWriter(Path(env("DATA_DIR")) / "external_endpoint_log.jsonl")
    host, port = env("UPSTREAM").rsplit(":", 1)
    kw = {"upstream": (host, int(port)), "endpoint_id": env("ENDPOINT_ID"), "flavor": env("FLAVOR"), "log": log.write}
    srv = await asyncio.start_server(lambda r, w: handle(r, w, **kw), "0.0.0.0", int(env("PORT", "8080")), ssl=server_context())
    async with srv:
        await srv.serve_forever()


def main() -> None:
    asyncio.run(amain())


if __name__ == "__main__":
    main()
