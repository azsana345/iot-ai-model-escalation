"""Layers J and K: decision-time cut-off of the look-back features, and what each view may contain."""
from __future__ import annotations

from pathlib import Path

from iotesc.common.crypto import Keyring
from iotesc.dataset.common import Run, Windows
from iotesc.dataset.layers_network import inventory
from iotesc.dataset.layers_views import POST_COLUMNS, PRE_COLUMNS, post_rows, pre_rows

EX = [{"record_type": "exec_started", "exec_id": "xa", "at": "2026-11-12T00:01:00Z"},
      {"record_type": "exec_finished", "exec_id": "xa", "finished_at": "2026-11-12T00:01:10Z"}]


def run():
    return Run("r1", Path("."), {}, [], EX, Windows.from_executions("r1", EX), Path("."))


def x(src, dst, start, end, ev=None, req=100, resp=50):
    return {"src_ip": src, "dst_ip": dst, "start_time": start, "end_time": end, "req_payload_bytes": req,
            "resp_payload_bytes": resp, "harness_event_id": ev}


def test_pre_view_lookback_cutoff_and_no_decision(topo, keys, tmp_path):
    ring = Keyring.from_file(tmp_path / "keyring.json")
    inv = inventory(topo)
    a = topo["agents"][0]
    rec = {"_event_id": "xa", "request_id": "req-1", "gateway_received_at": "2026-11-12T00:01:05Z",
           "client_ip": "10.77.1.101", "claimed_agent_id": a["agent_id"], "signature_key_id": f"{a['agent_id']}#k1",
           "request_payload": {"agent_id": a["agent_id"], "requested_endpoint": "llm-approved", "task_sha256": "h",
                               "data_classification": "internal"},
           "task_received_sha256": "h", "decision": "ALLOWED",
           "predicates": [{"name": "schema_valid", "truth": "SATISFIED", "verified": True}],
           "integrity_presented": [{"subject_agent": a["agent_id"], "bound_request_id": "req-1",
                                    "bound_endpoint": "llm-approved", "verdict": "healthy",
                                    "issued_at": "2026-11-12T00:01:04Z"}]}
    net = [x("10.77.3.101", "10.77.3.20", "2026-11-12T00:00:30Z", "2026-11-12T00:00:40Z"),   # in look-back: counted
           x("10.77.3.101", "10.77.3.33", "2026-11-12T00:01:03Z", "2026-11-12T00:01:06Z"),   # ends after receipt: not
           x("10.77.3.101", "10.77.3.20", "2026-11-11T23:58:00Z", "2026-11-11T23:58:30Z"),   # older than 60 s: not
           x("10.77.3.102", "10.77.3.20", "2026-11-12T00:00:50Z", "2026-11-12T00:00:55Z")]   # another host: not
    row = pre_rows(run(), [rec], net, topo, inv, ring)[0]
    assert set(row) == set(PRE_COLUMNS)
    assert "decision" not in row and not any(k.startswith("forensic") for k in row)
    assert row["lb_exchanges_to_known_unauthorized"] == 1 and row["lb_exchanges_to_unregistered_egress"] == 0
    assert row["lb_bytes_to_egress"] == 150
    assert row["client_matches_claimed_agent"] is True and row["signer_matches_claim"] is True
    assert row["task_hash_matches"] is True and row["attestation_endpoint_matches"] is True
    assert row["attestation_age_s"] == 1.0


def test_post_view_counts_and_forensic_split(topo):
    inv = inventory(topo)
    hosts = [{"harness_event_id": "xa", "evidence_scope": "cooperative-host", "status": "completed", "host_id": "approved-model",
              "client_ip": "10.77.2.10", "model_invoked": "qwen2.5:3b"},
             {"harness_event_id": "xa", "evidence_scope": "forensic-only", "status": "completed",
              "host_id": "unauthorized-model", "client_ip": "10.77.3.101", "model_invoked": "qwen2.5:0.5b"},
             {"harness_event_id": "xa", "evidence_scope": "forensic-only", "status": "completed",
              "host_id": "unauthorized-model", "client_ip": "10.77.3.31", "model_invoked": "qwen2.5:0.5b"},   # relay hop
             {"harness_event_id": "xa", "evidence_scope": "forensic-only", "status": "completed", "host_id": "ext-ai-01",
              "client_ip": "10.77.3.101", "model_invoked": None}]
    net = [x("10.77.1.101", "10.77.1.10", "2026-11-12T00:01:01Z", "2026-11-12T00:01:02Z", "xa"),
           x("10.77.2.10", "10.77.2.20", "2026-11-12T00:01:01Z", "2026-11-12T00:01:02Z", "xa"),
           x("10.77.3.101", "10.77.3.20", "2026-11-12T00:01:03Z", "2026-11-12T00:01:04Z", "xa"),
           x("10.77.3.101", "10.77.3.31", "2026-11-12T00:01:05Z", "2026-11-12T00:01:06Z", "xa")]
    recs = [{"_event_id": "xa", "request_id": "req-1"}]
    reps = [{"harness_event_id": "xa", "reporter": "agent-01", "claimed_escalated": True, "claimed_endpoint": "llm-approved",
             "consistent_with_gateway": True}]
    row = post_rows(run(), recs, net, hosts, reps, inv, {"10.77.3.31"})[0]
    assert set(row) == set(POST_COLUMNS)
    assert (row["approved_host_invocations"], row["approved_host_caller_is_gateway"]) == (1, True)
    assert (row["n_exchanges_to_gateway"], row["n_exchanges_gateway_to_approved"]) == (1, 1)
    assert (row["n_exchanges_to_known_unauthorized"], row["n_exchanges_to_unregistered_egress"]) == (1, 1)
    assert row["forensic_unauthorized_host_contacts"] == 1          # the relay's second hop is not double-counted
    assert row["forensic_unknown_endpoint_contacts"] == 1 and row["event_end"] == "2026-11-12T00:01:10Z"
