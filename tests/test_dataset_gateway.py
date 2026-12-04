"""Requests / gateway / decisions / integrity rows built from a real in-process gateway's log."""
from __future__ import annotations

from pathlib import Path

from iotesc.common.crypto import Keyring
from iotesc.common.util import iso, read_jsonl
from iotesc.dataset.common import Run, Windows
from iotesc.scenarios.envelope import RequestSpec, build_envelope
from iotesc.dataset.layers_gateway import (DECISION_COLUMNS, GATEWAY_COLUMNS, INTEGRITY_COLUMNS, REQUEST_COLUMNS,
                                           decision_rows, gateway_records, gateway_rows, integrity_rows, request_rows)

from .test_scenarios import POLICY_V02, make_attestation


def test_rows_from_gateway_log(gw, tmp_path):
    gw.paths["policy_path"] = str(POLICY_V02)
    gw.client = gw.new_client()
    a = gw.agent(0)
    aid = a["agent_id"]
    start = iso(gw.clock())
    envs = []
    for i, extra in enumerate(({}, {"endpoint_url": "http://x"})):
        spec = RequestSpec(request_id=f"req-{i:016x}", nonce=f"{i:032x}", task_id="task-1", device_id=a["device_ids"][0],
                           task={"prompt": "P", "format": "json"}, extra_payload=extra)
        att = make_attestation(gw, aid, spec.request_id, spec.nonce, "llm-approved", "healthy")
        envs.append(build_envelope(spec, agent_id=aid, key=gw.keys[aid], key_id=f"{aid}#k1", issued_at=iso(gw.clock()),
                                   attestations=[att]))
        gw.post(envs[-1])
    gw.clock.advance(1)
    ex = [{"record_type": "exec_started", "exec_id": "xa", "at": start},
          {"record_type": "exec_finished", "exec_id": "xa", "finished_at": iso(gw.clock())}]
    run = Run("r1", Path("."), {}, [], ex, Windows.from_executions("r1", ex), Path("."))
    recs = gateway_records(run, read_jsonl(gw.data_dir / "gateway_evidence.jsonl"))
    assert len(recs) == 2

    req = request_rows(run, recs)
    assert set(req[0]) == set(REQUEST_COLUMNS)
    assert req[0]["task_hash_matches"] is True and req[0]["unexpected_payload_fields"] == []
    assert req[1]["unexpected_payload_fields"] == ["endpoint_url"] and req[0]["client_ip"]

    g = gateway_rows(run, recs)
    assert set(g[0]) == set(GATEWAY_COLUMNS)
    assert [x["decision"] for x in g] == ["ALLOWED", "DISALLOWED"] and g[1]["p_schema_valid_truth"] == "VIOLATED"
    assert g[0]["integrity_presented"][0]["bound_endpoint"] == "llm-approved"

    d = decision_rows(run, recs)
    assert set(d[0]) == set(DECISION_COLUMNS) and [x["forwarded"] for x in d] == [True, False]

    ctrl = [{"record_type": "measurement_config", "agent_id": aid, "mode": "compromised", "at": start},
            {"record_type": "attestation_issued", "available_at": start, **envs[0]["evidence"]["integrity"][0]}]
    ring = Keyring.from_file(Path(gw.paths["keyring_path"]))
    integ = integrity_rows(run, ctrl, recs, ring)
    assert len(integ) == 1 and set(integ[0]) == set(INTEGRITY_COLUMNS)       # measurement_config excluded
    assert integ[0]["signature_status"] == "valid" and integ[0]["presented_in_request_ids"] == ["req-0000000000000000"]
