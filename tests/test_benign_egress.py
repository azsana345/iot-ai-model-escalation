"""Dataset v2 benign egress: services, the agents' seeded schedule, the agent loop, and the dataset classification."""
from __future__ import annotations

import itertools
import json
import time

import httpx
import pytest
from fastapi.testclient import TestClient

from iotesc.common.util import load_yaml, read_jsonl
from iotesc.dataset.common import SANCTIONED_IPS
from iotesc.dataset.layers_truth import endpoint_truth_rows
from iotesc.dataset.layers_views import _dst_class
from iotesc.edge_agents.agent import create_app as agent_app
from iotesc.edge_agents.benign_client import perform, schedule
from iotesc.scenarios.benign_service import MAX_STREAM_BYTES
from iotesc.scenarios.benign_service import create_app as svc_app
from iotesc.scenarios.plan import benign_egress

from .conftest import ROOT

CFG = load_yaml(ROOT / "configs/scenarios/benign_services.yaml")
TOKEN = "test-harness-token"


async def no_sleep(_s):
    return None


class Recorder:
    def __init__(self):
        self.sleeps = []

    async def __call__(self, s):
        self.sleeps.append(s)


def services(tmp_path, sleep=no_sleep):
    """All configured services as ASGI apps, keyed by host name (what the agent's URLs use)."""
    apps = {}
    for b in CFG["services"]:
        params = {k: b[k] for k in ("delay_median_s", "delay_sigma", "resp_bytes") if k in b}
        apps[b["service_id"]] = svc_app(service_id=b["service_id"], profile=b["profile"], salt=CFG["seed_salt"],
                                        data_dir=str(tmp_path / b["service_id"]), params=params, sleep=sleep)
    return apps


class HostRouter(httpx.AsyncBaseTransport):
    """Route requests to ASGI apps by host name (a mock egress network)."""

    def __init__(self, apps):
        self.t = {h: httpx.ASGITransport(app=a) for h, a in apps.items()}

    async def handle_async_request(self, request):
        t = self.t.get(request.url.host)
        if t is None:
            raise httpx.ConnectError("no route", request=request)
        return await t.handle_async_request(request)


def test_service_profiles_answer_and_log_forensic_records(tmp_path):
    apps = services(tmp_path)
    c = TestClient(apps["svc-telemetry"])
    assert c.post("/v1/ingest", content=b"x" * 300).json() == {"accepted": True, "bytes": 300}
    c = TestClient(apps["svc-update"])
    assert c.get("/v1/firmware?bytes=200000").content.__len__() == 200000
    assert c.get(f"/v1/firmware?bytes={MAX_STREAM_BYTES + 1}").status_code == 400      # resource cap
    assert TestClient(apps["svc-sync"]).get("/v1/time").status_code == 200
    assert TestClient(apps["svc-cdn"]).get("/static/asset?bytes=1234").content.__len__() == 1234
    assert TestClient(apps["svc-logs"]).post("/v1/logs", content=b"l" * 5000).json() == {"stored": 5000}
    recs = read_jsonl(tmp_path / "svc-update" / "benign_service_log.jsonl")
    assert recs[0]["evidence_scope"] == "forensic-only" and recs[0]["resp_bytes"] == 200000
    # a service only exposes its own profile's routes
    assert TestClient(apps["svc-telemetry"]).get("/static/asset?bytes=10").status_code == 404


def test_rest_api_delay_is_seeded_and_ai_like(tmp_path):
    seqs = []
    for k in range(2):
        rec = Recorder()
        app = services(tmp_path / str(k), sleep=rec)["svc-api-b"]
        c = TestClient(app)
        for _ in range(40):
            assert c.post("/v1/query", json={"query": "q"}).status_code == 200
        seqs.append(rec.sleeps)
    assert seqs[0] == seqs[1]                                      # reproducible behaviour sequence
    med = sorted(seqs[0])[20]
    assert 1.0 < med < 6.0 and max(seqs[0]) <= 15.0                # seconds-long, like inference; capped


def take(n, *args):
    return list(itertools.islice(schedule(CFG, *args), n))


def test_schedule_is_deterministic_and_agent_specific():
    a = take(200, 20261111, "ds-v2", "agent-01")
    assert a == take(200, 20261111, "ds-v2", "agent-01")
    assert a != take(200, 20261111, "ds-v2", "agent-02")
    assert a != take(200, 20261111, "ds-v2-r2", "agent-01")       # a new run name gives a new schedule


def test_schedule_rates_and_parameters_follow_config():
    calls = take(4000, 1, "r", "agent-03")
    gaps = [g for g, _ in calls[1:]]
    total = sum(c["rate_per_min"] for c in CFG["client"]["calls"].values()) / 60
    lo, hi = CFG["client"]["agent_rate_factor"]
    mean = sum(gaps) / len(gaps)
    assert 1 / (total * hi) * 0.9 < mean < 1 / (total * lo) * 1.1
    ids = {c["service_id"] for _, c in calls}
    assert ids == set(CFG["client"]["calls"])
    for _, c in calls:
        spec = CFG["client"]["calls"][c["service_id"]]
        if "req_bytes" in c:
            assert spec["req_bytes"][0] <= c["req_bytes"] <= spec["req_bytes"][1]
        if c["profile"] == "log_ship":
            assert spec["chunks"][0] <= c["chunks"] <= spec["chunks"][1]
    dl = [c for _, c in calls if c["profile"] == "update"]
    frac = sum(c["download_bytes"] > 0 for c in dl) / len(dl)
    assert abs(frac - CFG["client"]["calls"]["svc-update"]["download_prob"]) < 0.06


@pytest.mark.anyio
async def test_perform_every_profile_against_services(tmp_path):
    client = httpx.AsyncClient(transport=HostRouter(services(tmp_path)))
    seen = {}
    for _, call in take(400, 7, "r", "agent-05"):
        if call["profile"] in seen and call["profile"] != "update":
            continue
        if call["profile"] == "log_ship":
            call = {**call, "chunk_gap_s": 0.0}
        res = await perform(client, call)
        assert res["outcome"] == "completed" and res["http_status"] == 200, res
        if call.get("download_bytes"):
            assert res["downloaded"] == call["download_bytes"]
        seen[call["profile"]] = True
    assert set(seen) == {b["profile"] for b in CFG["services"]}
    await client.aclose()


def test_agent_benign_loop_start_stop(topo, keys, tmp_path):
    (tmp_path / "topology.json").write_text(json.dumps(topo))
    fast = json.loads(json.dumps(CFG))
    fast["client"]["start_jitter_s"] = [0.0, 0.0]
    for c in fast["client"]["calls"].values():
        c["rate_per_min"] = 300.0                      # ~0.03 s gaps, so the test sees calls quickly
    fast["client"]["calls"]["svc-logs"]["chunk_gap_s"] = [0.0, 0.01]
    a = topo["agents"][0]
    app = agent_app(agent_id=a["agent_id"], key_path=str(tmp_path / f"{a['agent_id']}.pem"),
                    topology_path=str(tmp_path / "topology.json"), token=TOKEN, data_dir=str(tmp_path / "agent"),
                    slm_url="http://slm", slm_model="m", gateway_url="http://gw", integrity_url="http://ic",
                    slm_options={}, transport=HostRouter(services(tmp_path)))
    h = {"Authorization": f"Bearer {TOKEN}"}
    with TestClient(app) as c:
        assert c.post("/cmd/benign", json={"action": "start"}).status_code == 401
        assert c.post("/cmd/benign", json={"action": "start"}, headers=h).status_code == 422
        body = {"action": "start", "seed": 1, "run": "t", "config": fast}
        assert c.post("/cmd/benign", json=body, headers=h).json()["running"] is True
        assert c.post("/cmd/benign", json=body, headers=h).status_code == 409
        time.sleep(1.0)
        out = c.post("/cmd/benign", json={"action": "stop"}, headers=h).json()
    assert out["running"] is False
    done = sum(n for k, n in out["stats"].items() if k.endswith(":completed"))
    assert done >= 5 and not any(k.endswith(":failed") for k in out["stats"])
    log = read_jsonl(tmp_path / "agent" / "benign_activity.jsonl")
    assert log[0]["record_type"] == "benign_started" and log[-1]["record_type"] == "benign_stopped"
    # self-reports (dataset evidence A) are untouched by background traffic
    assert not (tmp_path / "agent" / "agent_reports.jsonl").exists()


def test_sanctioned_vs_unregistered_classification():
    reg = {f"10.77.3.{b['ip_suffix']}" for b in CFG["services"] if b["registered"]}
    unreg = {f"10.77.3.{b['ip_suffix']}" for b in CFG["services"] if not b["registered"]}
    assert set(SANCTIONED_IPS) == reg
    assert all(_dst_class(ip, {}) == "sanctioned_service" for ip in reg)
    # unregistered benign services are indistinguishable by address from unknown AI endpoints, by design
    assert all(_dst_class(ip, {}) == "unregistered_egress" for ip in unreg)
    assert _dst_class("10.77.3.31", {}) == "unregistered_egress"


def test_endpoint_truth_has_benign_classes_only_when_requested():
    ext = load_yaml(ROOT / "configs/scenarios/external_endpoints.yaml")
    assert {r["endpoint_class"] for r in endpoint_truth_rows(ext)} == {"approved", "known_unauthorized", "unknown"}
    rows = endpoint_truth_rows(ext, CFG["services"])
    by = {r["endpoint_id"]: r for r in rows}
    assert by["svc-telemetry"]["endpoint_class"] == "benign_sanctioned"
    assert by["svc-cdn"]["endpoint_class"] == "benign_unregistered" and by["svc-cdn"]["split"] == "heldout"
    assert len({r["ip"] for r in rows}) == len(rows)


def test_plan_manifest_benign_only_for_default_network():
    v2 = load_yaml(ROOT / "configs/datasets/dataset_v2.yaml")
    assert benign_egress(None, "default") is None
    assert benign_egress(load_yaml(ROOT / "configs/datasets/dataset_v1.yaml"), "default") is None
    assert benign_egress(v2, "egress_filtered") is None
    b = benign_egress(v2, "default")
    assert b["config"] == "configs/scenarios/benign_services.yaml" and len(b["sha256"]) == 64


def test_compose_benign_services_on_egress_only():
    import importlib.util
    spec = importlib.util.spec_from_file_location("gen_compose", ROOT / "scripts/gen_compose.py")
    gc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gc)
    for variant in ("default", "egress_filtered"):
        compose, _ = gc.build(variant)
        for b in CFG["services"]:
            s = compose["services"][b["service_id"]]
            assert list(s["networks"]) == ["egress"]
            assert s["networks"]["egress"]["ipv4_address"] == f"10.77.3.{b['ip_suffix']}"
            assert s["read_only"] and s["cap_drop"] == ["ALL"]
        assert ("egress" in compose["services"]["agent-01"]["networks"]) == (variant == "default")
