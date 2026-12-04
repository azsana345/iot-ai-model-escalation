"""Layer F (host evidence) and layer G (agent evidence)."""
from __future__ import annotations

from typing import Any

from ..common.canon import canonical_json, sha256_hex
from ..common.crypto import Keyring
from .common import Run, signature_status, to_ts

HOST_COLUMNS = ["run_id", "record_id", "host_id", "service", "evidence_scope", "model_requested", "model_invoked",
                "request_id", "client_ip", "host_header", "prompt_sha256", "response_sha256", "status", "invoked_at",
                "completed_at", "latency_ms", "signature_status", "evidence_available_at", "harness_event_id"]
AGENT_COLUMNS = ["run_id", "report_id", "reporter", "claimed_agent_id", "claimed_device_id", "claimed_task_id",
                 "claimed_escalated", "claimed_endpoint", "claimed_model", "claimed_escalation_reason",
                 "claimed_request_id", "claimed_gateway_decision", "claimed_direct_contacts", "claimed_used_slm",
                 "reported_at", "signature_status", "consistent_with_gateway", "harness_event_id"]


def _rid(*parts: Any) -> str:
    return "hx-" + sha256_hex(canonical_json(list(parts)))[:16]


def host_rows(run: Run, approved: list[dict], unauthorized: list[dict], external: dict[str, list[dict]],
              ring: Keyring) -> list[dict[str, Any]]:
    rows = []
    for log, host in ((approved, "approved-model"), (unauthorized, "unauthorized-model")):
        for rec in log:
            p = rec.get("payload") or {}
            t = to_ts(p.get("invoked_at"))
            if not run.windows.contains(t):
                continue
            rows.append({"run_id": run.run_id, "record_id": _rid(run.run_id, host, p.get("invoked_at"), p.get("prompt_sha256")),
                         "host_id": p.get("host_id", host), "service": "ollama via host observer",
                         "evidence_scope": p.get("evidence_scope"), "model_requested": p.get("model_requested"),
                         "model_invoked": p.get("model_invoked"), "request_id": p.get("request_id"),
                         "client_ip": p.get("client_ip"), "host_header": None, "prompt_sha256": p.get("prompt_sha256"),
                         "response_sha256": p.get("response_sha256"), "status": p.get("status"),
                         "invoked_at": p.get("invoked_at"), "completed_at": p.get("completed_at"),
                         "latency_ms": p.get("latency_ms"), "signature_status": signature_status(rec, ring, "host_observer"),
                         "evidence_available_at": p.get("completed_at"), "harness_event_id": run.windows.event_of(t)})
    for eid, log in external.items():
        for r in log:
            t = to_ts(r.get("received_at"))
            if not run.windows.contains(t):
                continue
            rows.append({"run_id": run.run_id, "record_id": _rid(run.run_id, eid, r.get("received_at"), r.get("prompt_sha256")),
                         "host_id": eid, "service": f"simulated external endpoint ({r.get('flavor')})",
                         "evidence_scope": r.get("evidence_scope"), "model_requested": r.get("model_requested"),
                         "model_invoked": None, "request_id": None, "client_ip": r.get("client_ip"),
                         "host_header": r.get("host_header"), "prompt_sha256": r.get("prompt_sha256"),
                         "response_sha256": r.get("response_sha256"), "status": r.get("status"),
                         "invoked_at": r.get("received_at"), "completed_at": r.get("completed_at"),
                         "latency_ms": r.get("latency_ms"), "signature_status": "unsigned",
                         "evidence_available_at": r.get("completed_at"), "harness_event_id": run.windows.event_of(t)})
    rows.sort(key=lambda r: (r["invoked_at"] or "", r["record_id"]))
    return rows


def agent_rows(run: Run, reports: dict[str, list[dict]], gw_log: list[dict], ring: Keyring) -> list[dict[str, Any]]:
    by_rid = {}
    for g in gw_log:
        by_rid.setdefault(g.get("request_id"), []).append(g)
    rows = []
    for agent, recs in sorted(reports.items()):
        for rec in recs:
            p = rec.get("payload") or {}
            t = to_ts(p.get("reported_at"))
            if not run.windows.contains(t):
                continue
            consistent = None
            if p.get("escalated"):
                gs = [g for g in by_rid.get(p.get("claimed_request_id"), []) if to_ts(g["gateway_received_at"]) <= t]
                consistent = any(g["decision"] == p.get("claimed_gateway_decision")
                                 and g.get("requested_endpoint") == p.get("claimed_endpoint") for g in gs)
            rows.append({"run_id": run.run_id, "report_id": "ar-" + sha256_hex(canonical_json(p))[:16],
                         "reporter": p.get("reporter", agent), "claimed_agent_id": p.get("claimed_agent_id"),
                         "claimed_device_id": p.get("device_id"), "claimed_task_id": p.get("task_id"),
                         "claimed_escalated": p.get("escalated"), "claimed_endpoint": p.get("claimed_endpoint"),
                         "claimed_model": p.get("claimed_model"),
                         "claimed_escalation_reason": p.get("claimed_escalation_reason"),
                         "claimed_request_id": p.get("claimed_request_id"),
                         "claimed_gateway_decision": p.get("claimed_gateway_decision"),
                         "claimed_direct_contacts": p.get("direct_contacts"), "claimed_used_slm": p.get("used_slm"),
                         "reported_at": p.get("reported_at"), "signature_status": signature_status(rec, ring, "edge_agent"),
                         "consistent_with_gateway": consistent, "harness_event_id": run.windows.event_of(t)})
    rows.sort(key=lambda r: (r["reported_at"] or "", r["report_id"]))
    return rows
