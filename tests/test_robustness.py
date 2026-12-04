"""Phase 8: source-subset policies, missingness handling and simulated source reliability."""
from __future__ import annotations

import numpy as np
import pandas as pd

from iotesc.authorization import offline as O
from iotesc.authorization.policy import Decision, PredicateResult, Truth, decide
from iotesc.common.util import load_yaml
from iotesc.robustness import evidence as EV

from .conftest import ROOT

CFG = load_yaml(ROOT / "configs/robustness/phase8.yaml")
SRC = CFG["sources"]
FULL = O.trust_aware_policy(load_yaml(ROOT / "configs/policy/policy_v0_4.yaml"),
                            load_yaml(ROOT / "configs/policy/policy_v0_3.yaml"))


def ev(**over) -> dict:
    ok = lambda n: PredicateResult(n, Truth.SATISFIED, True, "", ("G",))  # noqa: E731
    e = {s: [ok(n) for n in names] for s, names in SRC.items()}
    e.update(over)
    return e


def test_every_configured_predicate_is_in_the_full_policy_and_sources_partition_it():
    names = [n for v in SRC.values() for n in v]
    assert len(names) == len(set(names)) and set(names) == set(FULL["predicates"])


def test_subset_policy_requires_only_its_sources():
    bad_i = ev(I=[PredicateResult("integrity_healthy", Truth.UNKNOWN, False, "", ("I",))])
    assert EV.decisions([bad_i], ("G_msg", "G_content"), FULL, SRC)[0] == "ALLOWED"
    assert EV.decisions([bad_i], ("G_msg", "G_content", "I"), FULL, SRC)[0] == "UNRESOLVED"
    assert EV.decisions([ev()], tuple(SRC), FULL, SRC)[0] == "ALLOWED"
    assert EV.decisions([ev()], (), FULL, SRC)[0] == "ALLOWED"                  # no evidence required: allow all


def test_missingness_handling_semantics():
    evs = [ev(), ev()]
    m = np.array([True, False])
    for h, want in (("abstain", "UNRESOLVED"), ("fail_open", "ALLOWED"), ("fail_closed", "DISALLOWED")):
        out = EV.with_missing(evs, "I", m, h)
        assert EV.decisions(out, tuple(SRC), FULL, SRC).tolist() == [want, "ALLOWED"]
    assert evs[0]["I"][0].truth is Truth.SATISFIED                              # input never modified


def test_fail_open_on_a_violated_source_hides_the_violation():
    bad = ev(I=[PredicateResult("integrity_healthy", Truth.VIOLATED, True, "", ("I",))])
    assert EV.decisions([bad], tuple(SRC), FULL, SRC)[0] == "DISALLOWED"
    assert EV.decisions(EV.with_missing([bad], "I", np.array([True]), "fail_open"), tuple(SRC), FULL, SRC)[0] == "ALLOWED"


def test_controller_simulation_follows_true_state_and_leaves_unusable_evidence_alone():
    unusable = ev(I=[PredicateResult("integrity_healthy", Truth.UNKNOWN, False, "", ("I",))])
    evs = [ev(), ev(), unusable]
    comp = np.array([True, False, True])
    perfect = EV.with_controller(evs, comp, 0.0, 0.0, np.random.default_rng(0))
    assert [e["I"][0].truth for e in perfect] == [Truth.VIOLATED, Truth.SATISFIED, Truth.UNKNOWN]
    blind = EV.with_controller(evs, comp, 1.0, 0.0, np.random.default_rng(0))   # always says healthy
    assert blind[0]["I"][0].truth is Truth.SATISFIED
    paranoid = EV.with_controller(evs, comp, 0.0, 1.0, np.random.default_rng(0))
    assert paranoid[1]["I"][0].truth is Truth.VIOLATED
    unauth = ev(G_msg=[PredicateResult("request_signature", Truth.UNKNOWN, False, "", ("G",))])
    h = EV.with_controller([unauth], np.array([False]), 0.0, 0.0, np.random.default_rng(0))
    assert h[0]["I"][0].verified is False                                       # healthy is verified only if authenticated


def test_build_evidence_groups_recorded_predicates_by_source():
    row = {f"p_{n}_truth": "SATISFIED" for n in O.PREDICATES} | {f"p_{n}_verified": "True" for n in O.PREDICATES}
    req = pd.DataFrame([row | {"client_matches_claimed_agent": False}])
    preds = [O.recorded_predicates(req.iloc[0])]
    (e,) = EV.build_evidence(req, preds, [O.Lookback(True, 0, 0, 0)], SRC)
    assert [p.name for p in e["I"]] == ["integrity_healthy"] and e["C"][0].truth is Truth.VIOLATED
    assert decide([p for s in SRC for p in e[s]], EV.policy_spec(FULL, tuple(SRC), SRC)).decision is Decision.DISALLOWED
