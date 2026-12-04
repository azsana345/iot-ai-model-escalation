"""Dataset release helpers: event windows, CSV strictness, run loading guard."""
from __future__ import annotations

import csv
import json

import pytest

from iotesc.dataset.common import Windows, host_ips, load_run, to_iso, to_ts, write_csv


def _ex():
    return [{"record_type": "exec_started", "exec_id": "xa", "at": "2026-11-12T00:00:00.000Z"},
            {"record_type": "exec_finished", "exec_id": "xa", "finished_at": "2026-11-12T00:00:01.000Z"},
            {"record_type": "exec_started", "exec_id": "xb", "at": "2026-11-12T00:00:01.050Z"},
            {"record_type": "exec_finished", "exec_id": "xb", "finished_at": "2026-11-12T00:00:02.000Z"}]


def test_windows_assign_events_without_overlap():
    w = Windows.from_executions("r", _ex())
    t = to_ts("2026-11-12T00:00:00.500Z")
    assert w.event_of(t) == "xa"
    assert w.event_of(to_ts("2026-11-12T00:00:01.020Z")) is None          # gap between events
    assert w.event_of(to_ts("2026-11-12T00:00:01.051Z")) == "xb"
    assert w.contains(t) and not w.contains(to_ts("2026-11-12T00:00:03Z"))
    assert to_iso(to_ts("2026-11-12T00:00:01.050000Z")) == "2026-11-12T00:00:01.050000Z"


def test_windows_require_finished_executions():
    with pytest.raises(ValueError):
        Windows.from_executions("r", _ex()[:1])


def test_write_csv_rejects_unexpected_columns_and_serializes(tmp_path):
    p = tmp_path / "x.csv"
    write_csv(p, [{"a": 1, "b": [1, 2], "c": None}], ["a", "b", "c"])
    row = next(csv.DictReader(open(p)))
    assert row == {"a": "1", "b": "[1, 2]", "c": ""}
    with pytest.raises(ValueError):
        write_csv(p, [{"a": 1, "zzz": 2}], ["a"])


def test_load_run_refuses_unvalidated(tmp_path):
    d = tmp_path / "r1"
    d.mkdir()
    (d / "validation_summary.json").write_text(json.dumps({"all_valid": False}))
    with pytest.raises(SystemExit):
        load_run("r1", base=tmp_path)


def test_host_ips_match_compose_addressing(topo):
    ips = host_ips(topo)
    assert ips["agent-01"] == {"edge": "10.77.1.101", "egress": "10.77.3.101"}
    assert len({v["edge"] for v in ips.values()}) == len(topo["agents"])
