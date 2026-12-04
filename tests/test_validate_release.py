"""Release validator."""
from __future__ import annotations

import csv
import shutil

import pytest

from iotesc.dataset.validate_release import validate

from .conftest import ROOT

DRY = ROOT / "datasets/releases/dryrun-phase3"
pytestmark = pytest.mark.skipif(not (DRY / "schema.json").exists(), reason="dry-run release not exported")


@pytest.fixture
def rel(tmp_path):
    d = tmp_path / "rel"
    shutil.copytree(DRY, d)
    return d


def edit_csv(path, fn):
    rows = list(csv.DictReader(open(path, newline="", encoding="utf-8")))
    cols = list(rows[0].keys())
    rows, cols = fn(rows, cols)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def failing(rep):
    return {k for k, c in rep["checks"].items() if not c["pass"]}


def test_baseline_only_known_capture_gap(rel):
    assert failing(validate(rel)) == {"network_completeness"}


def test_checksum_tamper_detected(rel):
    (rel / "topology.csv").write_text((rel / "topology.csv").read_text().replace("agent-01", "agent-99", 1))
    assert "files_and_checksums" in failing(validate(rel))


def test_label_column_in_feature_file_detected(rel):
    def add(rows, cols):
        for r in rows:
            r["attack_type"] = "x"
        return rows, cols + ["attack_type"]
    edit_csv(rel / "requests.csv", add)
    f = failing(validate(rel, check_checksums=False))
    assert {"ground_truth_separation", "schema_conformance"} <= f


def test_variant_string_leak_detected(rel):
    def leak(rows, cols):
        rows[0]["escalation_reason"] = "t2_controller_misses"
        return rows, cols
    edit_csv(rel / "preexecution_evidence.csv", leak)
    assert "ground_truth_separation" in failing(validate(rel, check_checksums=False))


def test_decision_change_detected(rel):
    def flip(rows, cols):
        r = next(r for r in rows if r["decision"] == "DISALLOWED")
        r["decision"] = "ALLOWED"
        return rows, cols
    edit_csv(rel / "authorization_decisions.csv", flip)
    assert "scenario_consistency" in failing(validate(rel, check_checksums=False))


def test_dangling_event_and_duplicate_detected(rel):
    def dangle(rows, cols):
        rows[0]["harness_event_id"] = "xffffffffffff"
        rows.append(dict(rows[1]))
        return rows, cols
    edit_csv(rel / "host_evidence.csv", dangle)
    assert {"referential_integrity", "unique_ids"} <= failing(validate(rel, check_checksums=False))


def _shift_decided(rel, seconds):
    from iotesc.common.util import iso, parse_iso
    import datetime as dt

    def shift(rows, cols):
        r = rows[0]
        r["gateway_decided_at"] = iso(parse_iso(r["gateway_received_at"]) + dt.timedelta(seconds=seconds))
        return rows, cols
    edit_csv(rel / "gateway_evidence.csv", shift)
    return validate(rel, check_checksums=False)["checks"]["timestamp_consistency"]


def test_small_clock_step_is_warning_not_failure(rel):
    c = _shift_decided(rel, -0.001)                           # ~ the 0.96 ms inversion observed in release v1
    assert c["pass"] and c["n_clock_step_warnings"] == 1


def test_large_clock_inversion_still_fails(rel):
    c = _shift_decided(rel, -0.010)                           # beyond CLOCK_STEP_TOLERANCE_S
    assert not c["pass"] and c["n_clock_step_warnings"] == 0


def test_time_inversion_detected(rel):
    def swap(rows, cols):
        rows[0]["end_time"] = "2000-01-01T00:00:00Z"            # ends before it starts
        return rows, cols
    edit_csv(rel / "network_evidence.csv", swap)
    assert "timestamp_consistency" in failing(validate(rel, check_checksums=False))
