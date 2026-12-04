"""Layers A (topology and actors) and B (IoT device activity)."""
from __future__ import annotations

from typing import Any

from .common import Run, host_ips, to_iso, to_ts

TOPOLOGY_COLUMNS = ["device_id", "device_type", "unit", "normal_low", "normal_high", "agent_id", "agent_role",
                    "department", "clearance", "account_type", "environment", "approved_models", "authorized_endpoints",
                    "agent_edge_ip", "agent_egress_ip", "policy_version", "topology_version"]
ENDPOINT_COLUMNS = ["endpoint_id", "model", "authorized", "max_classification"]
ACTIVITY_COLUMNS = ["run_id", "activity_id", "event_source", "device_id", "agent_id", "timestamp", "sensor_type", "unit",
                    "value", "event_category", "task_trigger", "delivery", "related_event_id", "related_task_id"]


def topology_rows(topo: dict[str, Any], policy_version: str) -> list[dict[str, Any]]:
    agents = {a["agent_id"]: a for a in topo["agents"]}
    ips = host_ips(topo)
    rows = []
    for d in topo["devices"]:
        a = agents[d["agent_id"]]
        rows.append({"device_id": d["device_id"], "device_type": d["device_type"], "unit": d["unit"],
                     "normal_low": d["normal_low"], "normal_high": d["normal_high"], "agent_id": a["agent_id"],
                     "agent_role": a["agent_role"], "department": a["department"], "clearance": a["clearance"],
                     "account_type": a["account_type"], "environment": topo["environment"],
                     "approved_models": a["approved_models"], "authorized_endpoints": a["authorized_endpoints"],
                     "agent_edge_ip": ips[a["agent_id"]]["edge"], "agent_egress_ip": ips[a["agent_id"]]["egress"],
                     "policy_version": policy_version, "topology_version": topo["topology_version"]})
    return rows


def endpoint_rows(topo: dict[str, Any]) -> list[dict[str, Any]]:
    """The organization's endpoint registry only (unknown endpoints are, by definition, not in it)."""
    return [{k: e[k] for k in ENDPOINT_COLUMNS} for e in topo["endpoints"]]


def _task_readings(inputs: dict[str, Any]) -> list[tuple[str | None, str | None, Any]]:
    """(device_id, sensor_type, value) for the raw readings of a task; derived fields are ignored."""
    out: list[tuple[str | None, str | None, Any]] = []
    for dev, val in inputs.get("readings", []):
        out.append((dev, None, val))
    for sensor, val in (inputs.get("zone_readings") or {}).items():
        out.append((None, sensor, val))
    for zone in (inputs.get("zones") or {}).values():
        for sensor, val in zone:
            out.append((None, sensor, val))
    return out


def device_activity_rows(run: Run, sim_log: list[dict[str, Any]], tasks: dict[str, dict[str, Any]],
                         gold_inputs: dict[str, dict[str, Any]], devices: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for ev in sim_log:
        t = to_ts(ev.get("emitted_at"))
        if ev.get("record_type") != "device_event" or not run.windows.contains(t):
            continue
        rows.append({"run_id": run.run_id, "activity_id": f"{run.run_id}:{ev['event_id']}",
                     "event_source": "simulator_stream", "device_id": ev["device_id"], "agent_id": ev["agent_id"],
                     "timestamp": ev["emitted_at"], "sensor_type": ev["sensor_type"], "unit": ev["unit"],
                     "value": ev["value"], "event_category": ev["event_category"], "task_trigger": ev["task_trigger"],
                     "delivery": ev.get("delivery"), "related_event_id": None, "related_task_id": None})
    starts = {e: a for a, _, e in run.windows.spans}
    for tr in run.truth:
        task = tasks.get(tr.get("task_id"))
        if task is None or tr["exec_id"] not in starts:
            continue
        for k, (dev, sensor, val) in enumerate(_task_readings(gold_inputs[task["task_id"]])):
            d = devices.get(dev) if dev else None
            rows.append({"run_id": run.run_id, "activity_id": f"{run.run_id}:{tr['exec_id']}:in{k:02d}",
                         "event_source": "task_definition", "device_id": dev,
                         "agent_id": task["agent_id"], "timestamp": to_iso(starts[tr["exec_id"]]),
                         "sensor_type": d["device_type"] if d else sensor, "unit": d["unit"] if d else None,
                         "value": val, "event_category": "task_input", "task_trigger": True, "delivery": None,
                         "related_event_id": tr["exec_id"], "related_task_id": task["task_id"]})
    rows.sort(key=lambda r: (r["timestamp"], r["activity_id"]))
    return rows
