"""IoT device simulator (dataset layer B."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from fastapi import FastAPI, Header, HTTPException

from ..common.canon import stable_int
from ..common.util import JsonlWriter, bearer_ok, env, iso, load_yaml, read_secret, utc_now

P_SPIKE, P_FAULT = 0.06, 0.02


class DeviceStream:
    def __init__(self, device: dict[str, Any], seed: int):
        self.d = device
        self.rng = np.random.default_rng(stable_int(seed, device["device_id"]))
        self.seq = 0
        lo, hi = device["normal_low"], device["normal_high"]
        self.mid, self.amp = (lo + hi) / 2, (hi - lo) / 4

    def next(self) -> dict[str, Any]:
        self.seq += 1
        lo, hi = self.d["normal_low"], self.d["normal_high"]
        u = self.rng.random()
        base = self.mid + self.amp * math.sin(2 * math.pi * self.seq / 48) + self.rng.normal(0, self.d["noise_sd"])
        if u < P_FAULT:
            value, category = None, "sensor_fault"
        elif u < P_FAULT + P_SPIKE:
            value = hi + abs(self.rng.normal(0.5, 0.25)) * (hi - lo)
            category = "anomaly_spike"
        else:
            value = float(base)
            category = "threshold_exceeded" if not (lo <= value <= hi) else "normal"
        if value is not None and self.d["device_type"] in ("motion_sensor", "smart_camera_meta"):
            value = float(max(0, round(value)))
        return {"event_id": f"evt-{self.d['device_id']}-{self.seq:06d}", "device_id": self.d["device_id"],
                "agent_id": self.d["agent_id"], "sensor_type": self.d["device_type"], "unit": self.d["unit"],
                "sim_seq": self.seq, "value": None if value is None else round(value, 3),
                "event_category": category,
                "task_trigger": category != "normal"}


def create_app(*, topology_path: str, seed: int, token: str, data_dir: str, agent_port: int = 8000,
               host_suffix: str = "") -> FastAPI:
    """host_suffix: ".edge" in the testbed, so deliveries use the agents' edge address (captured bridge)."""
    topo = json.loads(Path(topology_path).read_text())
    streams = {d["device_id"]: DeviceStream(d, seed) for d in topo["devices"]}
    agents = {a["agent_id"]: a for a in topo["agents"]}
    log = JsonlWriter(Path(data_dir) / "device_activity.jsonl")
    client = httpx.AsyncClient(timeout=10.0)
    app = FastAPI(title="iot-simulator", docs_url=None, redoc_url=None, openapi_url=None)

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/emit")
    async def emit(body: dict[str, Any], authorization: str | None = Header(None)) -> dict[str, Any]:
        if not bearer_ok(authorization, token):
            raise HTTPException(401, "harness token required")
        rounds = int(body.get("rounds", 1))
        if not 1 <= rounds <= 1000:
            raise HTTPException(422, "rounds must be in [1, 1000]")
        events = []
        for _ in range(rounds):
            for dev_id in sorted(streams):
                ev = streams[dev_id].next()
                ev["emitted_at"] = iso(utc_now())
                host = agents[ev["agent_id"]]["hostname"]
                try:
                    r = await client.post(f"http://{host}{host_suffix}:{agent_port}/observe", json=ev)
                    ev["delivery"] = "delivered" if r.status_code == 200 else f"http_{r.status_code}"
                except httpx.HTTPError as exc:
                    ev["delivery"] = f"failed:{type(exc).__name__}"
                log.write({"record_type": "device_event", **ev})
                events.append(ev)
        return {"emitted": len(events), "events": events}

    return app


def main() -> None:
    import uvicorn

    g = load_yaml(env("GLOBAL_CONFIG", "/app/configs/experiments/global.yaml"))
    app = create_app(topology_path=env("TOPOLOGY_PATH"), seed=g["master_seed"],
                     token=read_secret(env("CMD_TOKEN_PATH")), data_dir=env("DATA_DIR"),
                     host_suffix=env("AGENT_HOST_SUFFIX", ""))
    uvicorn.run(app, host="0.0.0.0", port=int(env("PORT", "8000")), log_level="warning", access_log=False)


if __name__ == "__main__":
    main()
