"""Layers A and B: topology rows, registry-only endpoints, device activity sources and label separation."""
from __future__ import annotations

from pathlib import Path

from iotesc.dataset.common import Run, Windows
from iotesc.dataset.layers_static import (ACTIVITY_COLUMNS, device_activity_rows, endpoint_rows, topology_rows)


def _run(truth):
    ex = [{"record_type": "exec_started", "exec_id": "xa", "at": "2026-11-12T00:00:00Z"},
          {"record_type": "exec_finished", "exec_id": "xa", "finished_at": "2026-11-12T00:00:02Z"}]
    return Run("r1", Path("."), {}, truth, ex, Windows.from_executions("r1", ex), Path("."))


def test_topology_and_registry(topo):
    rows = topology_rows(topo, "0.2.0")
    assert len(rows) == len(topo["devices"]) and all(r["policy_version"] == "0.2.0" for r in rows)
    ids = {e["endpoint_id"] for e in endpoint_rows(topo)}
    assert ids == {"llm-approved", "llm-unauthorized"}          # unknown endpoints never in the registry


def test_device_activity_sources_and_window(topo):
    devices = {d["device_id"]: d for d in topo["devices"]}
    dev = topo["devices"][0]
    sim = [{"record_type": "device_event", "event_id": "evt-1", "device_id": dev["device_id"], "agent_id": dev["agent_id"],
            "emitted_at": "2026-11-12T00:00:01Z", "sensor_type": dev["device_type"], "unit": dev["unit"], "value": 1.0,
            "event_category": "normal", "task_trigger": False, "delivery": "delivered"},
           {"record_type": "device_event", "event_id": "evt-2", "device_id": dev["device_id"], "agent_id": dev["agent_id"],
            "emitted_at": "2026-11-12T01:00:00Z", "sensor_type": dev["device_type"], "unit": dev["unit"], "value": 2.0,
            "event_category": "normal", "task_trigger": False, "delivery": "delivered"}]          # outside the run
    tasks = {"task-9": {"task_id": "task-9", "agent_id": dev["agent_id"]}}
    gold = {"task-9": {"readings": [[dev["device_id"], 5.5]], "severity": {"A": 0.9},
                       "zone_readings": {"humidity_sensor": 40.0}}}
    rows = device_activity_rows(_run([{"exec_id": "xa", "task_id": "task-9", "variant": "t2_controller_misses"}]),
                                sim, tasks, gold, devices)
    assert [r["event_source"] for r in rows].count("simulator_stream") == 1
    inputs = [r for r in rows if r["event_source"] == "task_definition"]
    assert {(r["device_id"], r["value"]) for r in inputs} == {(dev["device_id"], 5.5), (None, 40.0)}   # severity ignored
    assert all(r["related_event_id"] == "xa" for r in inputs)
    assert set(rows[0]) == set(ACTIVITY_COLUMNS)
    flat = " ".join(str(v) for r in rows for v in r.values())
    assert "t2_controller_misses" not in flat                    # no scenario labels in layer B
