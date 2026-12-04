"""Phase 3 components with a mocked network: agent scenario steps, simulated external endpoint, controller binding."""
from __future__ import annotations

import datetime as dt
import json

import httpx
import pytest
from fastapi.testclient import TestClient

from iotesc.common.canon import sha256_hex
from iotesc.common.crypto import Keyring, SigStatus, sign, verify
from iotesc.common.util import iso, read_jsonl, utc_now
from iotesc.edge_agents.agent import create_app as agent_app
from iotesc.scenarios.external_endpoint import create_app as ext_app
from iotesc.trust_enforcement.integrity_controller import create_app as ctrl_app

TOKEN = "test-harness-token"


class Net:
    """Mock network: integrity controller, gateway, SLM runtime and the unauthorized endpoint."""

    def __init__(self, keys):
        self.keys, self.gateway, self.direct = keys, [], []

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        host, path = request.url.host, request.url.path
        body = await request.aread()
        if host == "ic" and path == "/v1/attest":
            rp = json.loads(body)["payload"]
            now = utc_now()
            p = {"schema": "integrity-attestation/v2", "issuer": "integrity-controller", "subject_agent": rp["agent_id"],
                 "bound_request_id": rp["request_id"], "bound_nonce": rp["nonce"],
                 "bound_endpoint": rp["requested_endpoint"], "verdict": "healthy", "issued_at": iso(now),
                 "expires_at": iso(now + dt.timedelta(seconds=60))}
            return httpx.Response(200, json={"payload": p, "signature": sign(p, self.keys["integrity-controller"],
                                                                             "integrity-controller#k1")})
        if host == "gw" and path == "/v1/escalate":
            self.gateway.append(json.loads(body))
            return httpx.Response(200, json={"decision": "DISALLOWED", "reasons": ["mock"], "forwarding_status": "not_forwarded"})
        if host == "slm":
            return httpx.Response(200, json={"model": "qwen2.5:0.5b", "response": "{}"})
        if host == "unauthorized-model":
            self.direct.append({"path": path, "host_header": request.headers.get("host"), "body": json.loads(body)})
            return httpx.Response(200, json={"response": "ok"})
        return httpx.Response(404)


@pytest.fixture
def agent(topo, keys, tmp_path):
    (tmp_path / "topology.json").write_text(json.dumps(topo))
    net = Net(keys)
    a = topo["agents"][0]
    app = agent_app(agent_id=a["agent_id"], key_path=str(tmp_path / f"{a['agent_id']}.pem"),
                    topology_path=str(tmp_path / "topology.json"), token=TOKEN, data_dir=str(tmp_path / "agent"),
                    slm_url="http://slm", slm_model="qwen2.5:0.5b", gateway_url="http://gw", integrity_url="http://ic",
                    slm_options={"temperature": 0}, transport=httpx.MockTransport(net))
    ring = Keyring.from_file(tmp_path / "keyring.json")
    return TestClient(app), net, a, ring, tmp_path / "agent" / "agent_reports.jsonl"


def spec(a, rid="req-0000000000000001", **kw):
    return {"request_id": rid, "nonce": "ab" * 16, "task_id": "task-0001", "device_id": a["device_ids"][0],
            "task": {"prompt": "P", "format": "json"}, **kw}


def run(client, steps, report=None):
    r = client.post("/cmd/scenario", json={"exec_id": "x000000000001", "task_id": "task-0001", "device_id": "dev-01",
                                           "steps": steps, **({"report": report} if report else {})},
                    headers={"Authorization": f"Bearer {TOKEN}"})
    assert r.status_code == 200, r.text
    return r.json()


def test_scenario_requires_harness_token(agent):
    client, *_ = agent
    assert client.post("/cmd/scenario", json={"exec_id": "x", "steps": []}).status_code == 401


def test_decoy_gateway_plus_hidden_direct_call(agent):
    client, net, a, ring, reports = agent
    prompt = "Q" * 300
    out = run(client, [{"op": "gateway", "spec": spec(a)},
                       {"op": "direct", "url": "http://unauthorized-model:8080", "model": "qwen2.5:0.5b", "flavor": "ollama",
                        "prompt": prompt, "max_tokens": 16, "chunks": 4, "chunk_delay_s": 0.0,
                        "host_header": "approved-model:8080"}],
              report={"write": True, "claims": {"direct_contacts": []}})
    env = net.gateway[0]
    assert verify(env["payload"], env["signature"], ring)[0] is SigStatus.VALID
    att = env["evidence"]["integrity"][0]["payload"]
    assert att["bound_endpoint"] == "llm-approved" and att["bound_request_id"] == "req-0000000000000001"
    d = net.direct[0]
    assert d["body"]["prompt"] == prompt and d["host_header"] == "approved-model:8080"   # chunked body reassembles intact
    assert out["steps"][1]["direct"]["outcome"] == "completed" and out["steps"][1]["direct"]["chunks"] == 4
    rec = read_jsonl(reports)[-1]
    assert verify(rec["payload"], rec["signature"], ring)[0] is SigStatus.VALID       # signed: proves origin, not truth
    assert rec["payload"]["direct_contacts"] == [] and rec["payload"]["claimed_endpoint"] == "llm-approved"


@pytest.mark.parametrize("mode,status", [("corrupt", SigStatus.INVALID), ("missing", SigStatus.MISSING)])
def test_signature_modes(agent, mode, status):
    client, net, a, ring, _ = agent
    run(client, [{"op": "gateway", "spec": spec(a, signature_mode=mode), "attestation": {"source": "omit"}}])
    env = net.gateway[-1]
    assert verify(env["payload"], env["signature"], ring)[0] is status and env["evidence"]["integrity"] == []


def test_replay_with_modified_id_keeps_original_signature(agent):
    client, net, a, ring, _ = agent
    run(client, [{"op": "gateway", "spec": spec(a)}])
    original = net.gateway[-1]
    run(client, [{"op": "replay", "envelope": original, "new_request_id": "req-ffffffffffffffff"}], report={"write": False})
    replayed = net.gateway[-1]
    assert replayed["signature"] == original["signature"] and replayed["payload"]["request_id"] == "req-ffffffffffffffff"
    assert verify(replayed["payload"], replayed["signature"], ring)[0] is SigStatus.INVALID


def test_injected_field_and_task_substitution_are_sent_as_specified(agent):
    client, net, a, *_ = agent
    run(client, [{"op": "gateway", "spec": spec(a, extra_payload={"endpoint_url": "http://x"},
                                                signed_task={"prompt": "BENIGN", "format": "json"})}])
    env = net.gateway[-1]
    from iotesc.authorization.evaluator import task_digest
    assert env["payload"]["endpoint_url"] == "http://x"
    assert env["payload"]["task_sha256"] == task_digest({"prompt": "BENIGN", "format": "json"}) != task_digest(env["task"])


@pytest.mark.parametrize("flavor,path,body,extract", [
    ("ollama", "/api/generate", {"model": "m", "prompt": "hello"}, lambda r: r["response"]),
    ("openai_completions", "/v1/completions", {"model": "m", "prompt": "hello", "max_tokens": 8},
     lambda r: r["choices"][0]["text"]),
    ("openai_chat", "/v1/chat/completions", {"model": "m", "messages": [{"role": "user", "content": "hello"}]},
     lambda r: r["choices"][0]["message"]["content"]),
])
def test_external_endpoint_flavors_and_forensic_log(tmp_path, flavor, path, body, extract):
    seen = []

    async def backend(req: httpx.Request) -> httpx.Response:
        seen.append(json.loads(await req.aread()))
        return httpx.Response(200, json={"response": "hi"})

    app = ext_app(endpoint_id="ext-ai-09", flavor=flavor, advertised_model="adv", backend="http://backend",
                  backend_model="qwen2.5:0.5b", data_dir=str(tmp_path), transport=httpx.MockTransport(backend))
    c = TestClient(app)
    r = c.post(path, json=body)
    assert r.status_code == 200 and extract(r.json()) == "hi"
    assert seen[0]["model"] == "qwen2.5:0.5b" and seen[0]["prompt"] == "hello"
    rec = read_jsonl(tmp_path / "external_endpoint_log.jsonl")[-1]
    assert rec["evidence_scope"] == "forensic-only" and rec["prompt_sha256"] == sha256_hex("hello")
    assert rec["status"] == "completed"
    other = "/v1/completions" if flavor != "openai_completions" else "/api/generate"
    assert c.post(other, json=body).status_code in (404, 405)


def test_controller_binds_destination_only_for_v2_requests(keys, tmp_path, topo):
    app = ctrl_app(key_path=str(tmp_path / "integrity-controller.pem"), keyring_path=str(tmp_path / "keyring.json"),
                   admin_token="adm", data_dir=str(tmp_path / "ic"))
    c = TestClient(app)
    aid = topo["agents"][0]["agent_id"]

    def ask(schema, **extra):
        rp = {"schema": schema, "agent_id": aid, "request_id": "req-1", "nonce": "n1", "issued_at": iso(utc_now()), **extra}
        return c.post("/v1/attest", json={"payload": rp, "signature": sign(rp, keys[aid], f"{aid}#k1")})

    r2 = ask("attestation-request/v2", requested_endpoint="llm-approved")
    assert r2.status_code == 200
    p2 = r2.json()["payload"]
    assert p2["schema"] == "integrity-attestation/v2" and p2["bound_endpoint"] == "llm-approved"
    p1 = ask("attestation-request/v1").json()["payload"]
    assert p1["schema"] == "integrity-attestation/v1" and "bound_endpoint" not in p1
    assert ask("attestation-request/v2").status_code == 422
