"""Phase 6 offline policy replay."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from iotesc.authorization import offline as O
from iotesc.authorization.policy import Decision, PredicateResult, Truth, decide
from iotesc.authorization.run_phase6 import _ts, _window_rows, history_strata
from iotesc.common.util import load_yaml

from .conftest import ROOT

BASE = load_yaml(ROOT / "configs/policy/policy_v0_2.yaml")
TA = O.trust_aware_policy(BASE, load_yaml(ROOT / "configs/policy/policy_v0_3.yaml"))


def all_ok_row(**over) -> pd.Series:
    row = {f"p_{n}_truth": "SATISFIED" for n in O.PREDICATES}
    row.update({f"p_{n}_verified": "True" for n in O.PREDICATES})
    row.update({"requested_endpoint": "llm-approved"})
    row.update(over)
    return pd.Series(row)


def lb(ok=True, known=0, ai=0) -> O.Lookback:
    return O.Lookback(ok, known, ai, ai)


def test_trust_aware_policy_extends_v02_without_mutating_it():
    assert "no_recent_bypass" in TA["predicates"] and "no_recent_bypass" not in BASE["predicates"]
    assert set(BASE["predicates"]) < set(TA["predicates"])
    assert TA["policy_version"] == "0.3.0" and TA["network"]["bind_known_contact"] is False


def test_recorded_predicates_skip_unevaluated_and_parse_verified():
    row = all_ok_row(p_integrity_healthy_truth=np.nan, p_integrity_healthy_verified=np.nan,
                     p_request_signature_verified="False")
    ps = {p.name: p for p in O.recorded_predicates(row)}
    assert "integrity_healthy" not in ps and ps["request_signature"].verified is False
    assert decide(list(ps.values()), BASE).decision is Decision.UNRESOLVED


@pytest.mark.parametrize("look,bind,truth,verified,decision", [
    (lb(ok=False), False, Truth.UNKNOWN, False, Decision.UNRESOLVED),      # missing evidence -> abstain
    (lb(known=1), False, Truth.VIOLATED, False, Decision.UNRESOLVED),     # agent-level fact, not request-bound
    (lb(known=1), True, Truth.VIOLATED, True, Decision.DISALLOWED),       # sensitivity: treated as verified violation
    (lb(ai=2), False, Truth.UNKNOWN, False, Decision.UNRESOLVED),         # detector score is never verified
    (lb(ai=2), True, Truth.UNKNOWN, False, Decision.UNRESOLVED),
    (lb(), False, Truth.SATISFIED, True, Decision.ALLOWED),
])
def test_no_recent_bypass_trust_semantics(look, bind, truth, verified, decision):
    p = O.no_recent_bypass(look, bind)
    assert (p.truth, p.verified, p.sources) == (truth, verified, ("N",))
    preds = O.recorded_predicates(all_ok_row())
    assert decide([*preds, p], TA).decision is decision


def test_detector_alone_never_disallows_and_never_allows_a_bad_request():
    bad = O.recorded_predicates(all_ok_row(p_endpoint_authorized_truth="VIOLATED"))
    assert decide([*bad, O.no_recent_bypass(lb(), False)], TA).decision is Decision.DISALLOWED   # G still decides
    good = O.recorded_predicates(all_ok_row())
    assert decide([*good, O.no_recent_bypass(lb(ai=1), False)], TA).decision is not Decision.DISALLOWED


def ex_table():
    return pd.DataFrame({"run_id": ["r", "r", "r", "r", "r2"], "agent": ["agent-01"] * 5,
                         "end_ts": [940.0, 1000.0, 999.5, 990.0, 999.0],
                         "dst_known_unauthorized": [1, 1, 0, 0, 1], "dst_unregistered": [0, 0, 1, 1, 0]})


def test_lookback_window_bounds_delay_loss_outage_and_run_isolation():
    ex = ex_table()
    req = pd.DataFrame({"run_id": ["r"], "client_inventory_name": ["agent-01"], "t_recv": [1000.0]})
    ai = np.array([False, False, True, False, False])
    (a,) = O.lookbacks(req, ex, ai, window_s=60)
    assert (a.sensor_ok, a.known_contacts, a.unregistered, a.ai_like_unregistered) == (True, 1, 2, 1)
    (b,) = O.lookbacks(req, ex, ai, window_s=60, delay_s=1.0)            # 999.5 not yet visible
    assert (b.known_contacts, b.unregistered, b.ai_like_unregistered) == (1, 1, 0)
    (c,) = O.lookbacks(req, ex, ai, window_s=60, keep=np.array([False, True, True, True, True]))
    assert c.known_contacts == 0
    (d,) = O.lookbacks(req, ex, ai, window_s=60, outage=np.array([True]))
    assert d.sensor_ok is False
    (e,) = O.lookbacks(req.assign(client_inventory_name=[None]), ex, ai, window_s=60)
    assert e.sensor_ok is False                                           # unattributable client -> missing evidence
    w = _window_rows(req, ex.assign(y_ai=0), 60)
    assert sorted(w[0]) == [0, 2, 3]


def test_history_strata_separate_own_execution_from_earlier_ones():
    ex = ex_table().assign(y_ai=[1, 1, 0, 1, 1], harness_event_id=["e0", "e1", "e1", "e1", "e9"])
    req = pd.DataFrame({"run_id": ["r", "r"], "client_inventory_name": ["agent-01", "agent-01"],
                        "t_recv": [1000.0, 1000.0], "event_id": ["e1", "e5"]})
    w = _window_rows(req, ex, 60)
    own, hist = history_strata(req, ex, w)
    # window rows 0 (e0, AI), 2 (e1, benign), 3 (e1, AI): request e1 has own + history, e5 only history
    assert own.tolist() == [True, False] and hist.tolist() == [True, True]


def test_ts_is_resolution_independent():
    s = pd.Series(["2026-11-13T01:55:46.211527Z", "2026-11-13T01:56:46.211527Z"])
    a = _ts(s)
    b = _ts(pd.Series(pd.to_datetime(s, utc=True).astype("datetime64[ns, UTC]")))
    assert a[1] - a[0] == pytest.approx(60.0) and np.allclose(a, b)
    assert a[0] == pytest.approx(pd.Timestamp("2026-11-13T01:55:46.211527Z").timestamp())


def run(name, row, n=None, r1=False, comp=False):
    return O.run_policy(name, row, O.recorded_predicates(row), n or O.no_recent_bypass(lb(), False), r1, BASE, TA, comp)


def test_baselines_behave_as_specified():
    ok = all_ok_row()
    unsigned = all_ok_row(p_request_signature_truth="UNKNOWN", p_request_signature_verified="False")
    off_list = all_ok_row(p_endpoint_authorized_truth="VIOLATED")
    assert run("B1_allowlist", unsigned) is Decision.ALLOWED              # ignores authentication entirely
    assert run("B1_allowlist", off_list) is Decision.DISALLOWED
    assert run("B2_destination_only", ok.copy().set_axis(ok.index)) is Decision.ALLOWED
    assert run("B2_destination_only", all_ok_row(requested_endpoint="llm-unauthorized")) is Decision.DISALLOWED
    assert run("B10_signed_provenance", off_list) is Decision.ALLOWED    # authentication says nothing about content
    assert run("B10_signed_provenance", unsigned) is Decision.DISALLOWED
    assert run("B3_rule_detection", ok, r1=True) is Decision.DISALLOWED
    assert run("G_I_deployed", unsigned) is Decision.UNRESOLVED
    n_bad = O.no_recent_bypass(lb(known=1), False)
    assert run("G_I_N_trust_aware", ok, n_bad) is Decision.UNRESOLVED
    assert run("B9_conservative", ok, n_bad) is Decision.DISALLOWED      # fail closed: no abstention
    assert run("B5_network_only", off_list) is Decision.ALLOWED          # N alone ignores G violations


def test_integrity_oracle_uses_truth_and_is_labelled():
    missed = all_ok_row()                                                # controller said healthy
    assert run("B12_integrity_oracle", missed, comp=True) is Decision.DISALLOWED
    no_att = all_ok_row(p_integrity_healthy_truth="UNKNOWN", p_integrity_healthy_verified="False")
    assert run("B12_integrity_oracle", no_att, comp=False) is Decision.ALLOWED
    with pytest.raises(ValueError):
        O.run_policy("B12_integrity_oracle", missed, O.recorded_predicates(missed), None, False, BASE, TA, None)
    p = [x for x in O.recorded_predicates(missed) if x.name != "integrity_healthy"]
    assert all(isinstance(x, PredicateResult) for x in p)


@pytest.mark.skipif(not (ROOT / "datasets/releases/v2/preexecution_evidence.csv").exists(), reason="release v2 not built")
def test_replay_reproduces_every_deployed_decision():
    pre = pd.read_csv(ROOT / "datasets/releases/v2/preexecution_evidence.csv")
    dec = pd.read_csv(ROOT / "datasets/releases/v2/authorization_decisions.csv")
    m = pre.merge(dec[["run_id", "event_id", "decision"]], on=["run_id", "event_id"], validate="one_to_one")
    got = [decide(O.recorded_predicates(r), BASE).decision.value for _, r in m.iterrows()]
    assert got == m["decision"].tolist()
