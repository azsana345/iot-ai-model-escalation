"""TLS for the HTTPS environment."""
from __future__ import annotations

import os
import ssl
from typing import Any


def client_verify() -> Any:
    ca = os.environ.get("CA_CERT")
    return ssl.create_default_context(cafile=ca) if ca else True


def server_context() -> ssl.SSLContext | None:
    cert = os.environ.get("TLS_CERT")
    if not cert:
        return None
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_3
    ctx.load_cert_chain(cert)
    ctx.num_tickets = 0
    return ctx


def serve(app: Any, port: int) -> None:
    import uvicorn

    cert = os.environ.get("TLS_CERT") or None
    cfg = uvicorn.Config(app, host="0.0.0.0", port=port, log_level="warning", access_log=False, ssl_certfile=cert)
    cfg.load()
    if cert:
        cfg.ssl = server_context()
    uvicorn.Server(cfg).run()
