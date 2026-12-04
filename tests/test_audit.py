"""The independent validator must notice wrong labels and missing records, and must not open label files."""
from __future__ import annotations

import ast
import json
import struct
from pathlib import Path

import pandas as pd
import pytest

from iotesc.audit import facts as F
from iotesc.audit.compare import compare, derived, sources
from iotesc.audit.compare_runs import compare_outputs

ROOT = Path(__file__).resolve().parents[1]
FACTS = ROOT / "experiments/audit/independent/v2/facts.jsonl"
REL = ROOT / "datasets/releases/v2"
needs = pytest.mark.skipif(not FACTS.exists(), reason="v2 facts not collected")


@pytest.fixture(scope="module")
def data():
    facts = [json.loads(x) for x in FACTS.read_text().splitlines()]
    gt = pd.read_csv(REL / "ground_truth.csv", low_memory=False)
    d = pd.read_csv(REL / "authorization_decisions.csv")
    return facts, gt, {(r.run_id, r.event_id): r.decision for r in d.itertuples()}


def test_fact_collection_opens_no_plan_or_label_file():
    names = {n.value for n in ast.walk(ast.parse(Path(F.__file__).read_text())) if isinstance(n, ast.Constant) and isinstance(n.value, str)
             and n.value.endswith((".jsonl", ".csv", ".yaml", ".json")) and " " not in n.value}
    assert not [n for n in names if "ground_truth" in n or "plan.jsonl" in n or "scenarios_v1" in n or n.startswith("validation.")]


def test_own_pcap_reader(tmp_path):
    ip = struct.pack("!BBHHHBBH4s4s", 0x45, 0, 140, 0, 0, 64, 6, 0, bytes([10, 77, 3, 101]), bytes([10, 77, 3, 20]))
    tcp = struct.pack("!HHIIBBHHH", 40000, 8080, 1, 1, 0x50, 0x18, 0, 0, 0)
    fr = b"\0" * 12 + b"\x08\x00" + ip + tcp
    p = tmp_path / "x.pcap"
    p.write_bytes(struct.pack("<IHHiIII", 0xA1B2C3D4, 2, 4, 0, 0, 128, 1) + struct.pack("<IIII", 7, 500000, len(fr), 154) + fr + b"cut")
    assert list(F.packets(p)) == [(7.5, "10.77.3.101", "10.77.3.20", 40000, 8080, 100)]


@needs
def test_records_confirm_v2_outcomes(data):
    facts, gt, dec = data
    df, s = compare(facts, gt, dec)
    for f in ("actual_contacted_destinations", "attack_success", "recorded_gateway_decision", "declared_classification",
              "claimed_agent_id"):
        assert s["by_field"][f].get("DISAGREE", 0) == 0, f
    assert set(s["by_variant"]) == set(gt[~gt.role.str.startswith("source_for")].variant) and len(s["by_variant"]) == 37
    bad = df[df.status == "DISAGREE"]
    assert set(bad.field) == {"effective_escalation"} and set(bad.run_id) == {"ds-v2-egress"} and len(bad) == 130
    assert sources(facts)["approved: G, H and N disagree"] == 0


@needs
@pytest.mark.parametrize("field,change", [("attack_success", lambda v: {"True": "False", "False": "True"}[str(v)]),
                                          ("actual_contacted_destinations", lambda v: "[]"),
                                          ("effective_escalation", lambda v: "local"), ("claimed_agent_id", lambda v: "agent-99")])
def test_wrong_labels_are_found(data, field, change):
    facts, gt, dec = data
    g = gt.copy()
    ok = g[(g.variant == "t2_controller_misses") & (g.network_variant == "default")].index[:10]
    g[field] = g[field].astype(object)
    g.loc[ok, field] = [change(v) for v in g.loc[ok, field]]
    df, _ = compare(facts, g, dec)
    hit = df[(df.status == "DISAGREE") & (df.field == field) & df.event_id.isin(g.loc[ok, "event_id"])]
    assert len(hit) == 10


@needs
def test_missing_host_records_are_found(data):
    facts, gt, dec = data
    broken, n = [], 0
    for f in facts:
        if f["outcome"]["unauthorized_executed"] and n < 20:
            o = {**f["outcome"], "unauthorized_executed": [], "unauthorized_network_only": ["x"]}
            f, n = {**f, "outcome": o}, n + 1
        broken.append(f)
    df, _ = compare(broken, gt, dec)
    assert (df[df.field == "attack_success"].status == "DISAGREE").sum() == 20
    assert sources(broken)["unauthorized calls in network only"] == 20


@needs
def test_every_request_anomaly_kind_occurs_where_expected(data):
    facts, gt, _ = data
    v = {(r.run_id, r.event_id): r.variant for r in gt.itertuples()}
    seen: dict[str, set] = {}
    for f in facts:
        for a in derived(f)["anomalies"]:
            seen.setdefault(v[(f["run_id"], f["event_id"])], set()).add(a)
    assert "nonce_seen_before" in seen["t5_replay_modified_id"] and "stale_request" in seen["t5_replay_stale"]
    assert "attestation_of_another_agent" in seen["t6_other_agent"] and "attestation_expired" in seen["t6_expired"]
    assert "task_differs_from_signed_hash" in seen["t4_task_substitution"] and "signer_is_not_claimed_agent" in seen["t4_identity_claim"]
    for legit in ("b0_standard", "b0_confidential_cleared", "b2_controller_unknown", "b1_local"):
        assert legit not in seen
    assert seen["b2_unsigned"] == {"unsigned"}


def test_output_comparison_separates_metadata_from_results(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    for d, t, v in ((a, "1", 5), (b, "2", 5)):
        d.mkdir()
        (d / "r.json").write_text(json.dumps({"provenance": {"created_at": t}, "x": v}))
    assert compare_outputs(a, b)["results_differ"] == [] and len(compare_outputs(a, b)["only_run_metadata"]) == 1
    (b / "r.json").write_text(json.dumps({"provenance": {"created_at": "2"}, "x": 6}))
    assert compare_outputs(a, b)["results_differ"][0]["fields"] == [".x"]
