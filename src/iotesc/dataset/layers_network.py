"""Layer E."""
from __future__ import annotations

from typing import Any

from ..common.canon import sha256_hex
from .common import (APPROVED_IP, CTRL_IP, GW_EDGE, GW_MODEL, SANCTIONED_IPS, SIM_IP, SLM_IP, UNAUTH_IP, Run, host_ips,
                     to_iso)
from .netflow import Pkt, exchanges

NETWORK_COLUMNS = ["run_id", "exchange_id", "bridge", "src_ip", "src_port", "dst_ip", "dst_port", "protocol",
                   "src_inventory_name", "dst_inventory_name", "start_time", "end_time", "duration_s",
                   "time_to_first_response_s", "req_packets", "req_payload_bytes", "resp_packets", "resp_payload_bytes",
                   "ip_bytes_total", "new_connection", "outcome", "tcp_flags_seen", "tls_observed",
                   "collection_method", "evidence_available_at", "harness_event_id"]


def inventory(topo: dict[str, Any]) -> dict[str, str]:
    """Addresses the organization knows. The unauthorized model is a known unauthorized endpoint (in the registry)."""
    inv = {GW_EDGE: "ai-gateway", GW_MODEL: "ai-gateway", APPROVED_IP: "approved-model", SLM_IP: "slm-runtime",
           CTRL_IP: "integrity-controller", SIM_IP: "iot-simulator", UNAUTH_IP: "llm-unauthorized (registry)"}
    for agent, ips in host_ips(topo).items():
        inv[ips["edge"]] = agent
        inv[ips["egress"]] = agent
    inv.update({ip: f"{sid} (sanctioned)" for ip, sid in SANCTIONED_IPS.items()})
    return inv


def network_rows(run: Run, pkts: list[Pkt], topo: dict[str, Any]) -> list[dict[str, Any]]:
    inv = inventory(topo)
    rows = []
    for x in exchanges(pkts):
        if not run.windows.contains(x["start_ts"]):
            continue
        key = f"{run.run_id}|{x['src_ip']}|{x['src_port']}|{x['dst_ip']}|{x['dst_port']}|{x['start_ts']:.6f}"
        rows.append({"run_id": run.run_id, "exchange_id": "nx-" + sha256_hex(key)[:16],
                     **{k: x[k] for k in ("bridge", "src_ip", "src_port", "dst_ip", "dst_port", "protocol", "duration_s",
                                          "time_to_first_response_s", "req_packets", "req_payload_bytes", "resp_packets",
                                          "resp_payload_bytes", "ip_bytes_total", "new_connection", "outcome",
                                          "tcp_flags_seen", "tls_observed")},
                     "src_inventory_name": inv.get(x["src_ip"]), "dst_inventory_name": inv.get(x["dst_ip"]),
                     "start_time": to_iso(x["start_ts"]), "end_time": to_iso(x["end_ts"]),
                     "collection_method": f"tcpdump on docker bridge {x['bridge']} (real capture, snaplen 128, headers only)",
                     "evidence_available_at": to_iso(x["end_ts"]),
                     "harness_event_id": run.windows.event_of(x["start_ts"])})
    return rows
