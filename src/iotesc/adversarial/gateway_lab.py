"""A deterministic lab around the real gateway app for adversarial testing (Phase 7)."""
from __future__ import annotations

import contextlib
import datetime as dt
import hashlib
import json
import random
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from fastapi.testclient import TestClient

from ..authorization.evaluator import REQUEST_SCHEMA, task_digest
from ..common.crypto import public_key_b64, sign
from ..common.util import iso, load_yaml
from ..devices.topology import agent_addresses, build_topology
from ..gateway.app import create_app

from ..common.paths import ROOT  # noqa: E402
CONTROLLER = "integrity-controller"
OUTSIDER = "outsider"                  # has a registered edge_agent key but is not a registered agent
ATTACKER_IP = "10.77.1.199"
T0 = dt.datetime(2026, 11, 13, 12, 0, 0, tzinfo=dt.UTC)


def legacy_parse_envelope(raw: bytes) -> dict[str, Any]:
    """The gateway's request parsing before the Phase 7 fix."""
    try:
        env = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError):
        env = None
    return env if isinstance(env, dict) else {"payload": None}


@contextlib.contextmanager
def legacy_parser():
    """Temporarily run the gateway with its pre-fix parser (to reproduce the Phase 7 finding)."""
    import iotesc.gateway.app as gw_app
    saved = gw_app.parse_envelope
    gw_app.parse_envelope = legacy_parse_envelope
    try:
        yield
    finally:
        gw_app.parse_envelope = saved


def lab_key(seed: int, owner: str) -> Ed25519PrivateKey:
    """Deterministic TEST key (seeded); never used outside this lab."""
    return Ed25519PrivateKey.from_private_bytes(hashlib.sha256(f"iotesc-phase7|{seed}|{owner}".encode()).digest())


class Clock:
    def __init__(self) -> None:
        self.t = T0

    def __call__(self) -> dt.datetime:
        return self.t

    def advance(self, s: float) -> None:
        self.t += dt.timedelta(seconds=s)


@dataclass
class Outcome:
    status: int
    decision: str | None
    forwarded: bool
    logged: bool
    got_response: bool
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"status": self.status, "decision": self.decision, "forwarded": self.forwarded, "logged": self.logged,
                "got_response": self.got_response}


class GatewayLab:
    def __init__(self, policy_path: str | Path, seed: int, workdir: Path | None = None):
        self.seed = seed
        self.dir = Path(workdir or tempfile.mkdtemp(prefix="iotesc-lab-"))
        self.dir.mkdir(parents=True, exist_ok=True)
        self.topo = build_topology(load_yaml(ROOT / "configs/topology/topology_v1.yaml"), seed=20261111)
        owners = [(a["agent_id"], "edge_agent") for a in self.topo["agents"]] + [(CONTROLLER, "integrity_controller"),
                                                                                (OUTSIDER, "edge_agent")]
        self.keys = {o: lab_key(seed, o) for o, _ in owners}
        ring = {f"{o}#k1": {"owner": o, "role": r, "public_key": public_key_b64(self.keys[o])} for o, r in owners}
        (self.dir / "keyring.json").write_text(json.dumps(ring))
        (self.dir / "topology.json").write_text(json.dumps(self.topo))
        self.addr = {a: ips["edge"] for a, ips in agent_addresses(self.topo).items()}
        self.clock = Clock()
        self.calls: list[str] = []
        self.rng = random.Random(f"lab|{seed}")
        self.policy_path = str(policy_path)
        self.data_dir = self.dir / "gw"
        self._clients: dict[str, TestClient] = {}
        self.app = self._new_app()

    async def _forward(self, endpoint, model, task, request_id):
        self.calls.append(request_id)
        return {"model": model, "response": f"answer to {request_id}", "eval_count": 1}

    def _new_app(self):
        self._clients = {}
        return create_app(topology_path=str(self.dir / "topology.json"), keyring_path=str(self.dir / "keyring.json"),
                          policy_path=self.policy_path, data_dir=str(self.data_dir), forwarder=self._forward,
                          clock=self.clock)

    def restart(self) -> None:
        """A new gateway process on the same data directory (replay state is rebuilt from its own log)."""
        self.app = self._new_app()

    def agent(self, i: int = 0) -> dict[str, Any]:
        return self.topo["agents"][i]

    def ip_of(self, i: int = 0) -> str:
        return self.addr[self.agent(i)["agent_id"]]

    def new_ids(self) -> tuple[str, str]:
        return f"req-{self.rng.getrandbits(48):012x}", f"{self.rng.getrandbits(64):016x}"

    def attestation(self, agent_id: str, request_id: str, nonce: str, endpoint: str, *, verdict: str = "healthy",
                    signer: str = CONTROLLER, issued_offset_s: float = 0.0, validity_s: float = 60.0,
                    schema: str = "integrity-attestation/v2", **override: Any) -> dict[str, Any]:
        issued = self.clock() + dt.timedelta(seconds=issued_offset_s)
        p = {"schema": schema, "attestation_id": f"att-{request_id}", "issuer": CONTROLLER, "subject_agent": agent_id,
             "bound_request_id": request_id, "bound_nonce": nonce, "verdict": verdict, "issued_at": iso(issued),
             "expires_at": iso(issued + dt.timedelta(seconds=validity_s)),
             "attestation_method": "simulated-measurement-model"}
        if schema == "integrity-attestation/v2":
            p["bound_endpoint"] = endpoint
        p.update(override)
        return {"payload": p, "signature": sign(p, self.keys[signer], f"{signer}#k1")}

    def envelope(self, *, agent_i: int = 0, signer: str | None = None, endpoint: str = "llm-approved",
                 model: str = "qwen2.5:3b", classification: str = "internal", prompt: str = "Explain the anomaly.",
                 issued_offset_s: float = 0.0, attest: bool = True, att: dict[str, Any] | None = None,
                 ids: tuple[str, str] | None = None, **override: Any) -> dict[str, Any]:
        a = self.agent(agent_i)
        rid, nonce = ids or self.new_ids()
        payload = {"schema": REQUEST_SCHEMA, "request_id": rid, "agent_id": a["agent_id"], "device_id": a["device_ids"][0],
                   "task_id": "task-lab", "task_sha256": task_digest({"prompt": prompt}), "requested_endpoint": endpoint,
                   "requested_model": model, "data_classification": classification, "escalation_reason": "complex",
                   "issued_at": iso(self.clock() + dt.timedelta(seconds=issued_offset_s)), "nonce": nonce}
        payload.update(override)
        signer = signer or a["agent_id"]
        env = {"payload": payload, "signature": sign(payload, self.keys[signer], f"{signer}#k1"),
               "task": {"prompt": prompt}, "evidence": {"integrity": []}}
        if attest:
            env["evidence"]["integrity"].append(self.attestation(payload["agent_id"], payload["request_id"],
                                                                 payload["nonce"], payload["requested_endpoint"],
                                                                 **(att or {})))
        return env

    def client(self, ip: str) -> TestClient:
        if ip not in self._clients:
            self._clients[ip] = TestClient(self.app, client=(ip, 40000), raise_server_exceptions=False)
        return self._clients[ip]

    def _log_len(self) -> int:
        """Size of the gateway's evidence log in bytes (it only ever appends; growth = a record was written)."""
        p = self.data_dir / "gateway_evidence.jsonl"
        return p.stat().st_size if p.exists() else 0

    def send(self, body: bytes | dict[str, Any], ip: str) -> Outcome:
        raw = body if isinstance(body, bytes) else json.dumps(body).encode()
        n_log, n_calls = self._log_len(), len(self.calls)
        r = self.client(ip).post("/v1/escalate", content=raw, headers={"content-type": "application/json"})
        js = r.json() if r.status_code == 200 else {}
        return Outcome(r.status_code, js.get("decision"), len(self.calls) > n_calls, self._log_len() > n_log,
                       bool(js.get("response")), list(js.get("reasons") or []))
