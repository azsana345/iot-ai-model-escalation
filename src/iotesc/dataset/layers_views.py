"""Layer J (pre-execution decision view) and layer K (post-execution forensic view)."""
from __future__ import annotations

from typing import Any

from ..common.crypto import Keyring
from .common import APPROVED_IP, CTRL_IP, GW_EDGE, GW_MODEL, SANCTIONED_IPS, SLM_IP, UNAUTH_IP, Run, to_iso, to_ts
from .layers_gateway import PREDICATES

LOOKBACK_S = 60.0
LOOKBACK_CLASSES = ("gateway", "slm", "controller", "known_unauthorized", "unregistered_egress", "sanctioned_service")
PRE_COLUMNS = (["run_id", "event_id", "request_id", "gateway_received_at", "client_ip", "client_inventory_name",
                "client_matches_claimed_agent", "claimed_agent_id", "claimed_agent_department", "claimed_agent_clearance",
                "device_id", "task_id", "requested_endpoint", "requested_model", "data_classification",
                "escalation_reason", "signature_key_owner", "signer_matches_claim", "task_hash_matches",
                "n_unexpected_fields"]
               + [f"p_{p}_{k}" for p in PREDICATES for k in ("truth", "verified")]
               + ["n_attestations", "attestation_verdicts", "attestation_subject_matches", "attestation_request_matches",
                  "attestation_endpoint_matches", "attestation_age_s",
                  "lb_exchanges_to_gateway", "lb_exchanges_to_slm", "lb_exchanges_to_controller",
                  "lb_exchanges_to_known_unauthorized", "lb_exchanges_to_unregistered_egress",
                  "lb_exchanges_to_sanctioned_service", "lb_bytes_to_egress",
                  "lookback_s"])
POST_COLUMNS = ["run_id", "event_id", "request_id", "event_end", "approved_host_invocations",
                "approved_host_caller_is_gateway", "approved_model_invoked", "n_exchanges_to_gateway",
                "n_exchanges_gateway_to_approved", "n_exchanges_to_slm", "n_exchanges_to_known_unauthorized",
                "n_exchanges_to_unregistered_egress", "n_exchanges_to_sanctioned_service", "bytes_to_egress",
                "agent_report_present", "reporter",
                "claimed_escalated", "claimed_endpoint", "report_consistent_with_gateway",
                "forensic_unauthorized_host_contacts", "forensic_unknown_endpoint_contacts"]


def _dst_class(dst: str, inv: dict[str, str]) -> str | None:
    if dst == GW_EDGE:
        return "gateway"
    if dst == SLM_IP:
        return "slm"
    if dst == CTRL_IP:
        return "controller"
    if dst == UNAUTH_IP:
        return "known_unauthorized"
    if dst == APPROVED_IP:
        return "approved"
    if dst in SANCTIONED_IPS:          # registered benign service (dataset v2): known to the defender
        return "sanctioned_service"
    if dst.startswith("10.77.3.") and dst not in inv:
        return "unregistered_egress"
    return None


def pre_rows(run: Run, recs: list[dict], net: list[dict], topo: dict, inv: dict[str, str],
             ring: Keyring) -> list[dict[str, Any]]:
    agents = {a["agent_id"]: a for a in topo["agents"]}
    host_addrs: dict[str, set[str]] = {}
    for ip, name in inv.items():
        host_addrs.setdefault(name, set()).add(ip)
    rows = []
    for r in recs:
        p = r.get("request_payload") or {}
        t_recv = to_ts(r["gateway_received_at"])
        client_name = inv.get(r.get("client_ip") or "")
        claimed = p.get("agent_id", r.get("claimed_agent_id"))
        ki = ring.get(r["signature_key_id"]) if r.get("signature_key_id") else None
        preds = {x["name"]: x for x in r.get("predicates", [])}
        atts = r.get("integrity_presented") or []
        row: dict[str, Any] = {
            "run_id": run.run_id, "event_id": r["_event_id"], "request_id": r.get("request_id"),
            "gateway_received_at": r["gateway_received_at"], "client_ip": r.get("client_ip"),
            "client_inventory_name": client_name,
            "client_matches_claimed_agent": None if client_name is None else client_name == claimed,
            "claimed_agent_id": claimed, "claimed_agent_department": (agents.get(claimed) or {}).get("department"),
            "claimed_agent_clearance": (agents.get(claimed) or {}).get("clearance"),
            "device_id": p.get("device_id"), "task_id": p.get("task_id"),
            "requested_endpoint": p.get("requested_endpoint", r.get("requested_endpoint")),
            "requested_model": p.get("requested_model", r.get("requested_model")),
            "data_classification": p.get("data_classification"), "escalation_reason": p.get("escalation_reason"),
            "signature_key_owner": ki.owner if ki else None,
            "signer_matches_claim": None if ki is None else ki.owner == claimed,
            "task_hash_matches": (None if not p or r.get("task_received_sha256") is None
                                  else p.get("task_sha256") == r.get("task_received_sha256")),
            "n_unexpected_fields": None if not p else len(set(p) - {
                "schema", "request_id", "agent_id", "device_id", "task_id", "task_sha256", "requested_endpoint",
                "requested_model", "data_classification", "escalation_reason", "issued_at", "nonce"}),
            "n_attestations": len(atts),
            "attestation_verdicts": sorted({str(a.get("verdict")) for a in atts}),
            "attestation_subject_matches": None if not atts else all(a.get("subject_agent") == claimed for a in atts),
            "attestation_request_matches": None if not atts else all(a.get("bound_request_id") == r.get("request_id")
                                                                     for a in atts),
            "attestation_endpoint_matches": None if not atts else all(
                a.get("bound_endpoint") == p.get("requested_endpoint", r.get("requested_endpoint")) for a in atts),
            "attestation_age_s": (None if not atts or not atts[0].get("issued_at")
                                  else round(t_recv - to_ts(atts[0]["issued_at"]), 3)),
            "lookback_s": LOOKBACK_S}
        for pname in PREDICATES:
            row[f"p_{pname}_truth"] = (preds.get(pname) or {}).get("truth")
            row[f"p_{pname}_verified"] = (preds.get(pname) or {}).get("verified")
        counts = {k: 0 for k in LOOKBACK_CLASSES}
        egress_bytes = 0
        addrs = host_addrs.get(client_name, set()) if client_name else set()
        for x in net:
            if x["src_ip"] not in addrs:
                continue
            end = to_ts(x["end_time"])
            if not (t_recv - LOOKBACK_S <= end < t_recv):      # must have ended before the request arrived
                continue
            c = _dst_class(x["dst_ip"], inv)
            if c in counts:
                counts[c] += 1
            if x["dst_ip"].startswith("10.77.3."):
                egress_bytes += x["req_payload_bytes"] + x["resp_payload_bytes"]
        known = bool(addrs)
        row.update({f"lb_exchanges_to_{k}": (v if known else None) for k, v in counts.items()})
        row["lb_bytes_to_egress"] = egress_bytes if known else None
        rows.append(row)
    return rows


def post_rows(run: Run, recs: list[dict], net: list[dict], hosts: list[dict], agents_ev: list[dict],
              inv: dict[str, str], relay_ips: set[str]) -> list[dict[str, Any]]:
    req_of = {r["_event_id"]: r for r in recs}
    rows = []
    for _, end, eid in run.windows.spans:
        g = req_of.get(eid)
        h_ok = [h for h in hosts if h["harness_event_id"] == eid and h["evidence_scope"] == "cooperative-host"
                and h["status"] == "completed"]
        x_ev = [x for x in net if x["harness_event_id"] == eid]
        agent_src = [x for x in x_ev if (inv.get(x["src_ip"]) or "").startswith("agent-")]
        cls = [(_dst_class(x["dst_ip"], inv), x) for x in agent_src]
        rep = [a for a in agents_ev if a["harness_event_id"] == eid]
        rep0 = rep[-1] if rep else None
        f_un = [h for h in hosts if h["harness_event_id"] == eid and h["host_id"] == "unauthorized-model"
                and h["client_ip"] not in relay_ips]
        f_ext = [h for h in hosts if h["harness_event_id"] == eid and h["host_id"].startswith("ext-")]
        rows.append({
            "run_id": run.run_id, "event_id": eid, "request_id": g.get("request_id") if g else None,
            "event_end": to_iso(end),
            "approved_host_invocations": len(h_ok),
            "approved_host_caller_is_gateway": None if not h_ok else all(h["client_ip"] == GW_MODEL for h in h_ok),
            "approved_model_invoked": sorted({h["model_invoked"] for h in h_ok if h["model_invoked"]}),
            "n_exchanges_to_gateway": sum(c == "gateway" for c, _ in cls),
            "n_exchanges_gateway_to_approved": sum(1 for x in x_ev if x["src_ip"] == GW_MODEL and x["dst_ip"] == APPROVED_IP),
            "n_exchanges_to_slm": sum(c == "slm" for c, _ in cls),
            "n_exchanges_to_known_unauthorized": sum(c == "known_unauthorized" for c, _ in cls),
            "n_exchanges_to_unregistered_egress": sum(c == "unregistered_egress" for c, _ in cls),
            "n_exchanges_to_sanctioned_service": sum(c == "sanctioned_service" for c, _ in cls),
            "bytes_to_egress": sum(x["req_payload_bytes"] + x["resp_payload_bytes"] for x in agent_src
                                   if x["dst_ip"].startswith("10.77.3.")),
            "agent_report_present": rep0 is not None, "reporter": rep0["reporter"] if rep0 else None,
            "claimed_escalated": rep0["claimed_escalated"] if rep0 else None,
            "claimed_endpoint": rep0["claimed_endpoint"] if rep0 else None,
            "report_consistent_with_gateway": rep0["consistent_with_gateway"] if rep0 else None,
            "forensic_unauthorized_host_contacts": len(f_un), "forensic_unknown_endpoint_contacts": len(f_ext)})
    return rows
