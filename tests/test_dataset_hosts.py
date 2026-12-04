"""Layers F and G: evidence scopes, signature status, and gateway-only report consistency."""
from __future__ import annotations

from pathlib import Path

from iotesc.common.crypto import Keyring, sign
from iotesc.dataset.common import Run, Windows
from iotesc.dataset.layers_hosts import AGENT_COLUMNS, HOST_COLUMNS, agent_rows, host_rows

EX = [{"record_type": "exec_started", "exec_id": "xa", "at": "2026-11-12T00:00:00Z"},
      {"record_type": "exec_finished", "exec_id": "xa", "finished_at": "2026-11-12T00:00:10Z"}]


def run():
    return Run("r1", Path("."), {}, [], EX, Windows.from_executions("r1", EX), Path("."))


def signed(p, keys, who):
    return {"payload": p, "signature": sign(p, keys[who], f"{who}#k1")}


def test_host_rows_scopes_and_signatures(keys, tmp_path):
    ring = Keyring.from_file(tmp_path / "keyring.json")
    ok = {"schema": "host-invocation/v1", "host_id": "approved-model", "evidence_scope": "cooperative-host",
          "invoked_at": "2026-11-12T00:00:01Z", "completed_at": "2026-11-12T00:00:05Z", "request_id": "req-1",
          "client_ip": "10.77.2.10", "status": "completed", "model_invoked": "qwen2.5:3b", "prompt_sha256": "a"}
    tampered = signed({**ok, "invoked_at": "2026-11-12T00:00:02Z"}, keys, "host-observer-approved")
    tampered["payload"]["model_invoked"] = "something-else"                     # changed after signing
    ext = {"ext-ai-01": [{"evidence_scope": "forensic-only", "received_at": "2026-11-12T00:00:03Z", "flavor": "ollama",
                          "prompt_sha256": "b", "status": "completed", "host_header": "x"},
                         {"evidence_scope": "forensic-only", "received_at": "2026-11-12T03:00:00Z", "flavor": "ollama",
                          "prompt_sha256": "c", "status": "completed"}]}           # outside the run
    rows = host_rows(run(), [signed(ok, keys, "host-observer-approved"), tampered], [], ext, ring)
    assert len(rows) == 3 and set(rows[0]) == set(HOST_COLUMNS)
    by = {r["prompt_sha256"] + r["invoked_at"]: r for r in rows}
    assert by["a2026-11-12T00:00:01Z"]["signature_status"] == "valid"
    assert by["a2026-11-12T00:00:02Z"]["signature_status"] == "invalid"
    assert by["b2026-11-12T00:00:03Z"]["evidence_scope"] == "forensic-only"
    assert by["b2026-11-12T00:00:03Z"]["signature_status"] == "unsigned"
    assert all(r["harness_event_id"] == "xa" for r in rows)


def test_report_consistency_uses_gateway_log_only(keys, tmp_path, topo):
    ring = Keyring.from_file(tmp_path / "keyring.json")
    aid = topo["agents"][0]["agent_id"]
    gw = [{"request_id": "req-real", "decision": "DISALLOWED", "requested_endpoint": "llm-approved",
           "gateway_received_at": "2026-11-12T00:00:01Z"}]
    base = {"schema": "agent-report/v1", "reporter": aid, "claimed_agent_id": aid, "escalated": True,
            "claimed_endpoint": "llm-approved", "reported_at": "2026-11-12T00:00:02Z"}
    reports = {aid: [
        signed({**base, "claimed_request_id": "req-real", "claimed_gateway_decision": "DISALLOWED"}, keys, aid),
        signed({**base, "claimed_request_id": "req-real", "claimed_gateway_decision": "ALLOWED",
                "reported_at": "2026-11-12T00:00:03Z"}, keys, aid),               # lies about the decision
        signed({**base, "claimed_request_id": "req-fake", "claimed_gateway_decision": "ALLOWED",
                "reported_at": "2026-11-12T00:00:04Z"}, keys, aid),               # request never reached the gateway
        signed({**base, "escalated": False, "reported_at": "2026-11-12T00:00:05Z"}, keys, aid)]}
    rows = agent_rows(run(), reports, gw, ring)
    assert set(rows[0]) == set(AGENT_COLUMNS)
    assert [r["consistent_with_gateway"] for r in rows] == [True, False, False, None]
    assert all(r["signature_status"] == "valid" for r in rows)                  # valid signature, false claims
