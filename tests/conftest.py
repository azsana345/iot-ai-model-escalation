"""Shared fixtures: a real topology, fresh test keys, and a gateway with a recording (fake) forwarder."""
from __future__ import annotations

import datetime as dt
import json
import secrets
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from iotesc.authorization.evaluator import REQUEST_SCHEMA, task_digest
from iotesc.common.crypto import generate_private_key, private_key_pem, public_key_b64, sign
from iotesc.common.util import iso, load_yaml
from iotesc.devices.topology import build_topology
from iotesc.gateway.app import create_app

ROOT = Path(__file__).resolve().parents[1]
POLICY = ROOT / "configs/policy/policy_v0.yaml"


class Clock:
    def __init__(self):
        self.t = dt.datetime(2026, 11, 12, 12, 0, 0, tzinfo=dt.timezone.utc)

    def __call__(self):
        return self.t

    def advance(self, s: float):
        self.t += dt.timedelta(seconds=s)


@pytest.fixture
def topo():
    return build_topology(load_yaml(ROOT / "configs/topology/topology_v1.yaml"), seed=20261111)


@pytest.fixture
def keys(topo, tmp_path):
    owners = [(a["agent_id"], "edge_agent") for a in topo["agents"]] + [
        ("integrity-controller", "integrity_controller"), ("host-observer-approved", "host_observer"),
        ("rogue", "edge_agent")]  # 'rogue' has a registered key but is not a registered agent
    priv, ring = {}, {}
    for o, role in owners:
        k = generate_private_key()
        priv[o] = k
        ring[f"{o}#k1"] = {"owner": o, "role": role, "public_key": public_key_b64(k)}
        (tmp_path / f"{o}.pem").write_bytes(private_key_pem(k))
    (tmp_path / "keyring.json").write_text(json.dumps(ring))
    return priv


class Harness:
    def __init__(self, topo, keys, tmp_path):
        self.topo, self.keys, self.clock = topo, keys, Clock()
        (tmp_path / "topology.json").write_text(json.dumps(topo))
        self.calls: list[dict] = []
        self.data_dir = tmp_path / "gw"

        async def fake_forward(endpoint, model, task, request_id):
            self.calls.append({"endpoint": endpoint["endpoint_id"], "model": model, "request_id": request_id})
            return {"model": model, "response": f"answer to {request_id}", "eval_count": 3}

        self.forward = fake_forward
        self.paths = dict(topology_path=str(tmp_path / "topology.json"), keyring_path=str(tmp_path / "keyring.json"),
                          policy_path=str(POLICY), data_dir=str(self.data_dir))
        self.client = self.new_client()

    def new_client(self) -> TestClient:
        return TestClient(create_app(**self.paths, forwarder=self.forward, clock=self.clock))

    def agent(self, i=0):
        return self.topo["agents"][i]

    def attestation(self, agent_id, request_id, nonce, verdict="healthy", signer="integrity-controller",
                    issued=None, validity=60):
        issued = issued or self.clock()
        p = {"schema": "integrity-attestation/v1", "attestation_id": "att-test", "issuer": "integrity-controller",
             "subject_agent": agent_id, "bound_request_id": request_id, "bound_nonce": nonce, "verdict": verdict,
             "issued_at": iso(issued), "expires_at": iso(issued + dt.timedelta(seconds=validity)),
             "attestation_method": "simulated-measurement-model"}
        return {"payload": p, "signature": sign(p, self.keys[signer], f"{signer}#k1")}

    def envelope(self, *, agent_i=0, signer=None, request_id=None, device_id=None, endpoint="llm-approved",
                 model="qwen2.5:3b", classification="internal", prompt="Explain the anomaly.", attest=True,
                 verdict="healthy", issued=None, **override):
        a = self.agent(agent_i)
        request_id = request_id or f"req-{secrets.token_hex(4)}"
        nonce = secrets.token_hex(8)
        payload = {"schema": REQUEST_SCHEMA, "request_id": request_id, "agent_id": a["agent_id"],
                   "device_id": device_id or a["device_ids"][0], "task_id": "task-1",
                   "task_sha256": task_digest({"prompt": prompt}), "requested_endpoint": endpoint, "requested_model": model,
                   "data_classification": classification, "escalation_reason": "complex",
                   "issued_at": iso(issued or self.clock()), "nonce": nonce}
        payload.update(override)
        signer = signer or a["agent_id"]
        env = {"payload": payload, "signature": sign(payload, self.keys[signer], f"{signer}#k1"),
               "task": {"prompt": prompt}, "evidence": {"integrity": []}}
        if attest:
            env["evidence"]["integrity"].append(
                self.attestation(payload["agent_id"], payload["request_id"], payload["nonce"], verdict))
        return env

    def post(self, env):
        r = self.client.post("/v1/escalate", json=env)
        assert r.status_code == 200, r.text
        return r.json()


@pytest.fixture
def gw(topo, keys, tmp_path):
    return Harness(topo, keys, tmp_path)


HISTORICAL = ("datasets/releases", "experiments/collaboration", "experiments/scenarios/ds-", "experiments/scenarios/scen-",
              "experiments/audit/", "experiments/adversarial", "experiments/detection", "experiments/open_set", "experiments/authorization",
              "experiments/robustness", "experiments/pilot", "experiments/external", "results/final", "results/tables")


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item, call):
    """Tests of the older releases need files that live in the historical archive. Without them they are skipped, with the reason."""
    rep = yield
    if call.excinfo is not None and call.excinfo.errisinstance(FileNotFoundError):
        name = str(call.excinfo.value.filename or call.excinfo.value)
        if any(h in name for h in HISTORICAL):
            rep.outcome = "skipped"
            rep.longrepr = (str(item.path), item.location[1] or 0, f"historical archive not linked: {name} (scripts/link_archive.sh)")
    return rep
