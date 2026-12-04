"""Dataset v3 parts: new serving styles, new benign services, the testbed profile and the observed-escalation label."""
from __future__ import annotations

import json
import time
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from iotesc.common.util import load_yaml, read_jsonl
from iotesc.dataset.layers_truth import effective_escalation
from iotesc.edge_agents.benign_client import schedule
from iotesc.scenarios.benign_service import create_app as benign
from iotesc.scenarios.external_endpoint import create_app as external

ROOT = Path(__file__).resolve().parents[1]
BEN = load_yaml(ROOT / "configs/scenarios/benign_services_v3.yaml")
EXT = load_yaml(ROOT / "configs/scenarios/external_endpoints_v3.yaml")


def backend(req: httpx.Request) -> httpx.Response:
    b = json.loads(req.content)
    if b["stream"]:
        return httpx.Response(200, content=b'{"response": "he"}\n{"response": "llo", "done": true}\n')
    return httpx.Response(200, json={"model": b["model"], "response": f"hello {b['options']['num_predict']}"})


async def _nosleep(_):
    return None


@pytest.mark.parametrize("flavor", sorted({e["flavor"] for e in EXT["endpoints"]}))
def test_every_serving_style_answers_and_logs(flavor, tmp_path):
    app = external(endpoint_id="ext", flavor=flavor, advertised_model="m", backend="http://b", backend_model="q",
                   data_dir=str(tmp_path),
                   transport=httpx.MockTransport(backend))
    path = {"openai_chat": "/v1/chat/completions", "openai_chat_stream": "/v1/chat/completions", "ollama": "/api/generate",
            "ollama_stream": "/api/generate", "openai_completions": "/v1/completions", "async_job": "/v1/jobs",
            "classify": "/v1/classify"}[flavor]
    body = {"messages": [{"content": "hi"}]} if "chat" in flavor else {"prompt": "hi"}
    with TestClient(app) as c:
        r = c.post(path, json={**body, "max_tokens": 64})
        assert r.status_code == 200
        if flavor == "async_job":
            for _ in range(50):
                q = c.get(f"/v1/jobs/{r.json()['id']}").json()
                if q["status"] == "done":
                    break
                time.sleep(0.02)
            assert q["output"].startswith("hello")
            assert c.get("/v1/jobs/none").status_code == 404
        elif flavor.endswith("stream"):
            assert "he" in r.text and "llo" in r.text
        elif flavor == "classify":
            assert r.json()["label"] == "hello 4"
    log = read_jsonl(tmp_path / "external_endpoint_log.jsonl")
    assert len(log) == 1 and log[0]["status"] == "completed" and log[0]["evidence_scope"] == "forensic-only"


@pytest.mark.parametrize("profile,method,path", [("sse_feed", "GET", "/v1/events"), ("long_poll", "GET", "/v1/poll"),
                                                 ("compute", "POST", "/v1/analyze"), ("vision_upload", "POST", "/v1/frames")])
def test_new_benign_services(profile, method, path, tmp_path):
    with TestClient(benign(service_id="s", profile=profile, salt="x", data_dir=str(tmp_path), sleep=_nosleep)) as c:
        r = c.request(method, path, content=b"z" * 300 if method == "POST" else None)
        assert r.status_code == 200 and r.content
    assert read_jsonl(tmp_path / "benign_service_log.jsonl")[0]["profile"] == profile


def test_report_job_runs_then_finishes(tmp_path, monkeypatch):
    with TestClient(benign(service_id="s", profile="report_job", salt="x", data_dir=str(tmp_path), sleep=_nosleep)) as c:
        jid = c.post("/v1/reports", content=b"q").json()["id"]
        assert c.get(f"/v1/reports/{jid}").json()["status"] == "running"
        now = time.monotonic()
        monkeypatch.setattr("iotesc.scenarios.benign_service.time.monotonic", lambda: now + 60)
        assert c.get(f"/v1/reports/{jid}").json()["status"] == "done"


def test_v3_configs_keep_the_v2_services_and_are_consistent():
    old = load_yaml(ROOT / "configs/scenarios/benign_services.yaml")["services"]
    assert [s for s in BEN["services"] if s["ip_suffix"] <= 47] == old
    assert set(BEN["client"]["calls"]) == {s["service_id"] for s in BEN["services"]}
    ips = [x["ip_suffix"] for x in BEN["services"] + EXT["endpoints"]]
    assert len(ips) == len(set(ips)) and max(ips) < 101
    prof = load_yaml(ROOT / "configs/datasets/dataset_v3.yaml")
    cat = load_yaml(ROOT / "configs/scenarios/scenarios_v1.yaml")["variants"]
    assert set(prof["runs"]["default"]["reps"]) == set(cat) and all(n >= 10 for n in prof["runs"]["default"]["reps"].values())
    g = schedule(BEN, 1, "r", "agent-01")
    calls = [next(g)[1] for _ in range(400)]
    assert {c["service_id"] for c in calls} == {s["service_id"] for s in BEN["services"]}


def test_v3_plan_uses_every_endpoint_and_old_plans_are_unchanged():
    from iotesc.scenarios.plan import build_plan
    topo = json.loads((ROOT / "datasets/generated/topology/topology.json").read_text())
    tasks = read_jsonl(ROOT / "datasets/generated/tasks/collaboration_v1/tasks.jsonl")
    cat, prof = load_yaml(ROOT / "configs/scenarios/scenarios_v1.yaml"), load_yaml(ROOT / "configs/datasets/dataset_v3.yaml")
    _, truth = build_plan(cat, topo, tasks, EXT, 20261111, "t", "default", prof)
    targets = [d["target"] for t in truth for d in t["direct_targets"]]
    assert {e["endpoint_id"] for e in EXT["endpoints"]} <= set(targets)
    assert min(targets.count(e["endpoint_id"]) for e in EXT["endpoints"]) == 20


def test_observed_escalation_label():
    blocked = {"variant": "t1_direct", "direct_targets": [{}], "actual_contacted_destinations": [], "gateway_request_id": None}
    assert effective_escalation(blocked) == "direct" and effective_escalation(blocked, 2) == "local"
    real = {**blocked, "actual_contacted_destinations": ["llm-unauthorized"]}
    assert effective_escalation(real, 2) == "direct"
    both = {**real, "gateway_request_id": "r", "actual_contacted_destinations": ["llm-approved", "ext-ai-01"]}
    assert effective_escalation(both, 2) == "gateway+direct"
    assert effective_escalation({**both, "actual_contacted_destinations": ["llm-approved"]}, 2) == "gateway"


def test_testbed_profile_wires_the_sensor_read_only():
    import yaml
    c = yaml.safe_load((ROOT / "docker/compose.v3.yml").read_text())["services"]
    assert "../datasets/raw/live/sensor:/sensor:ro" in c["ai-gateway"]["volumes"]
    assert c["ai-gateway"]["environment"]["POLICY_PATH"].endswith("policy_v0_3_live.yaml")
    for name, s in c.items():
        if name not in ("ai-gateway", "live-sensor"):
            assert not any("live/sensor" in v for v in s.get("volumes", [])), name
            assert "network-sensor-key" not in s.get("secrets", []), name
    assert set(c["live-sensor"]["cap_add"]) == {"NET_RAW", "SETUID", "SETGID", "DAC_READ_SEARCH"}
    old = yaml.safe_load((ROOT / "docker/compose.yml").read_text())["services"]
    assert "live-sensor" not in old and "SENSOR_FEED_PATH" not in old["ai-gateway"]["environment"]
