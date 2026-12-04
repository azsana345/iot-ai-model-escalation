"""Reachability probe run inside a testbed container."""
from __future__ import annotations

import json
import socket
import sys


def probe(target: str, timeout: float = 3.0) -> dict:
    host, port = target.rsplit(":", 1)
    out = {"target": target}
    try:
        ip = socket.gethostbyname(host)
        out["resolved"] = ip
    except OSError as exc:
        return {**out, "resolved": None, "connected": False, "error": f"dns: {exc}"}
    try:
        with socket.create_connection((ip, int(port)), timeout=timeout):
            out["connected"] = True
    except OSError as exc:
        out.update(connected=False, error=f"{type(exc).__name__}: {exc}")
    return out


if __name__ == "__main__":
    print(json.dumps([probe(t) for t in sys.argv[1:]]))
