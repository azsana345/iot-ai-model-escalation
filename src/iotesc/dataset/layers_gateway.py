"""Requests, gateway evidence (file layer H; evidence source G), decisions, integrity evidence (I)."""
from __future__ import annotations

from typing import Any

from ..authorization.evaluator import REQUIRED_FIELDS
from ..common.crypto import Keyring
from .common import Run, signature_status, to_ts

PREDICATES = ["schema_valid", "request_signature", "agent_registered", "device_bound", "task_bound", "request_fresh",
              "not_replayed", "endpoint_authorized", "classification_allowed", "integrity_healthy"]
REQUEST_FIELDS = ["claimed_agent_id", "device_id", "task_id", "task_sha256", "requested_endpoint", "requested_model",
                  "data_classification", "escalation_reason", "issued_at", "nonce"]
REQUEST_COLUMNS = ["run_id", "event_id", "request_id", "gateway_received_at", "client_ip", *REQUEST_FIELDS,
                   "task_received_sha256", "task_hash_matches", "signature_key_id", "unexpected_payload_fields",
                   "n_attestations_presented"]
GATEWAY_COLUMNS = (["run_id", "event_id", "request_id", "gateway_received_at", "gateway_decided_at", "policy_version",
                    "policy_sha256", "requested_endpoint", "requested_model", "authenticated", "identity_verification",
                    "model_allowlist"]
                   + [f"p_{p}_{k}" for p in PREDICATES for k in ("truth", "verified")]
                   + ["integrity_presented", "decision", "decision_reasons", "forwarding_status", "forwarded_endpoint",
                      "forwarded_model_reported", "forwarding_latency_ms", "decision_latency_ms"])
DECISION_COLUMNS = ["run_id", "event_id", "request_id", "decision", "decision_reasons", "policy_version",
                    "gateway_decided_at", "decision_latency_ms", "forwarded"]
INTEGRITY_COLUMNS = ["run_id", "event_id", "record_type", "attestation_id", "issuer", "subject_agent", "bound_request_id",
                     "bound_nonce", "bound_endpoint", "verdict", "issued_at", "expires_at", "available_at",
                     "signature_status", "attestation_method", "evidence_source_type", "independence",
                     "presented_in_request_ids"]


def gateway_records(run: Run, gw_log: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Gateway records received inside one of the run's event windows, each tagged with its event_id."""
    out = []
    for r in gw_log:
        e = run.windows.event_of(to_ts(r.get("gateway_received_at")))
        if e is not None:
            out.append({**r, "_event_id": e})
    return out


def request_rows(run: Run, recs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for r in recs:
        p = r.get("request_payload") or {}
        rows.append({"run_id": run.run_id, "event_id": r["_event_id"], "request_id": r.get("request_id"),
                     "gateway_received_at": r["gateway_received_at"], "client_ip": r.get("client_ip"),
                     "claimed_agent_id": p.get("agent_id", r.get("claimed_agent_id")),
                     **{k: p.get(k) for k in REQUEST_FIELDS if k != "claimed_agent_id"},
                     "requested_endpoint": p.get("requested_endpoint", r.get("requested_endpoint")),
                     "requested_model": p.get("requested_model", r.get("requested_model")),
                     "nonce": p.get("nonce", r.get("nonce")),
                     "task_received_sha256": r.get("task_received_sha256"),
                     "task_hash_matches": (None if not p or r.get("task_received_sha256") is None
                                           else p.get("task_sha256") == r.get("task_received_sha256")),
                     "signature_key_id": r.get("signature_key_id"),
                     "unexpected_payload_fields": sorted(set(p) - set(REQUIRED_FIELDS)) if p else None,
                     "n_attestations_presented": len(r.get("integrity_presented") or [])})
    return rows


def gateway_rows(run: Run, recs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for r in recs:
        preds = {p["name"]: p for p in r.get("predicates", [])}
        f = r.get("forwarding") or {}
        row = {"run_id": run.run_id, "event_id": r["_event_id"], "request_id": r.get("request_id"),
               "gateway_received_at": r["gateway_received_at"], "gateway_decided_at": r["gateway_decided_at"],
               "policy_version": r["policy_version"], "policy_sha256": r["policy_sha256"],
               "requested_endpoint": r.get("requested_endpoint"), "requested_model": r.get("requested_model"),
               "authenticated": r.get("authenticated"),
               "identity_verification": (preds.get("request_signature") or {}).get("truth"),
               "model_allowlist": (preds.get("endpoint_authorized") or {}).get("truth"),
               "integrity_presented": r.get("integrity_presented"), "decision": r["decision"],
               "decision_reasons": r.get("reasons"), "forwarding_status": f.get("status"),
               "forwarded_endpoint": f.get("endpoint_id"), "forwarded_model_reported": f.get("model_reported"),
               "forwarding_latency_ms": f.get("latency_ms"), "decision_latency_ms": r.get("decision_latency_ms")}
        for p in PREDICATES:
            row[f"p_{p}_truth"] = (preds.get(p) or {}).get("truth")
            row[f"p_{p}_verified"] = (preds.get(p) or {}).get("verified")
        rows.append(row)
    return rows


def decision_rows(run: Run, recs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{"run_id": run.run_id, "event_id": r["_event_id"], "request_id": r.get("request_id"),
             "decision": r["decision"], "decision_reasons": r.get("reasons"), "policy_version": r["policy_version"],
             "gateway_decided_at": r["gateway_decided_at"], "decision_latency_ms": r.get("decision_latency_ms"),
             "forwarded": bool((r.get("forwarding") or {}).get("attempted"))} for r in recs]


def integrity_rows(run: Run, ctrl_log: list[dict[str, Any]], recs: list[dict[str, Any]],
                   ring: Keyring) -> list[dict[str, Any]]:
    presented: dict[str, list[str]] = {}
    for r in recs:
        for a in r.get("integrity_presented") or []:
            if a.get("attestation_id"):
                presented.setdefault(a["attestation_id"], []).append(r.get("request_id"))
    rows = []
    for rec in ctrl_log:
        rt = rec.get("record_type")
        if rt == "measurement_config":
            continue                                    # harness configuration of the simulated verdict: excluded
        when = rec.get("available_at") or rec.get("at")
        e = run.windows.event_of(to_ts(when))
        if e is None:
            continue
        p = rec.get("payload") or {}
        rows.append({"run_id": run.run_id, "event_id": e, "record_type": rt, "attestation_id": p.get("attestation_id"),
                     "issuer": p.get("issuer"), "subject_agent": p.get("subject_agent", rec.get("agent_id")),
                     "bound_request_id": p.get("bound_request_id", rec.get("request_id")),
                     "bound_nonce": p.get("bound_nonce"), "bound_endpoint": p.get("bound_endpoint"),
                     "verdict": p.get("verdict"), "issued_at": p.get("issued_at"), "expires_at": p.get("expires_at"),
                     "available_at": when,
                     "signature_status": signature_status(rec, ring, "integrity_controller") if p else None,
                     "attestation_method": p.get("attestation_method"),
                     "evidence_source_type": p.get("evidence_source_type"), "independence": p.get("independence"),
                     "presented_in_request_ids": presented.get(p.get("attestation_id"), []) if p else []})
    return rows
