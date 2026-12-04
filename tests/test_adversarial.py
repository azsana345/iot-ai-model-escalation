"""Phase 7."""
from __future__ import annotations

import base64
import importlib.util
import itertools
import json
import random

import numpy as np
import pandas as pd
import pytest

from iotesc.adversarial import evidence_attacks as E
from iotesc.adversarial.gateway_attacks import _noncanonical_sig, catalog, fuzz, run_case
from iotesc.adversarial.gateway_lab import ATTACKER_IP, GatewayLab, legacy_parser
from iotesc.authorization.evaluator import evaluate_client_binding, parse_envelope
from iotesc.authorization.policy import Decision, PredicateResult, Truth, decide
from iotesc.common.crypto import SigStatus, generate_private_key, public_key_b64, sign, verify, Keyring
from iotesc.devices.topology import agent_addresses

from .conftest import ROOT

V2 = ROOT / "configs/policy/policy_v0_2.yaml"
V4 = ROOT / "configs/policy/policy_v0_4.yaml"


@pytest.mark.parametrize("raw", [b'{"payload": {"x": NaN}}', b'{"payload": {"x": 1e999}}', b'{"payload": "\\ud800"}',
                                 b'{"a": 1, "a": 1}', b"[" * 50_000 + b"]" * 50_000, b"[]", b"", b"\xff\xfe{}",
                                 b'{"payload": Infinity}'])
def test_parse_envelope_rejects_non_canonical_json(raw):
    assert parse_envelope(raw) == {"payload": None}


def test_parse_envelope_accepts_plain_json():
    env = {"payload": {"a": "é", "n": 1}, "task": {"prompt": "x"}}
    assert parse_envelope(json.dumps(env).encode()) == env


def test_noncanonical_base64_signature_is_malformed():
    k = generate_private_key()
    ring = Keyring.from_dict({"a#k1": {"owner": "a", "role": "edge_agent", "public_key": public_key_b64(k)}})
    p = {"x": 1}
    s = sign(p, k, "a#k1")
    assert verify(p, s, ring)[0] is SigStatus.VALID
    v = s["value"].rstrip("=")
    alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
    alt = {**s, "value": v[:-1] + alphabet[alphabet.index(v[-1]) ^ 1] + "=="}
    assert base64.b64decode(alt["value"]) == base64.b64decode(s["value"])     # same bytes, different string
    assert verify(p, alt, ring)[0] is SigStatus.MALFORMED


def test_client_binding_predicate():
    inv = {"10.77.1.101": "agent-01", "10.77.1.102": "agent-02"}
    assert evaluate_client_binding("10.77.1.101", "agent-01", inv).truth is Truth.SATISFIED
    p = evaluate_client_binding("10.77.1.102", "agent-01", inv)
    assert (p.truth, p.verified) == (Truth.VIOLATED, True)
    assert evaluate_client_binding(ATTACKER_IP, "agent-01", inv).truth is Truth.VIOLATED
    assert evaluate_client_binding(None, "agent-01", inv).truth is Truth.UNKNOWN


def test_address_inventory_matches_compose(topo):
    spec = importlib.util.spec_from_file_location("gen_compose", ROOT / "scripts/gen_compose.py")
    gc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gc)
    compose, _ = gc.build("default")
    for agent, ips in agent_addresses(topo).items():
        name = next(a["hostname"] for a in topo["agents"] if a["agent_id"] == agent)
        nets = compose["services"][name]["networks"]
        assert nets["edge"]["ipv4_address"] == ips["edge"] and nets["egress"]["ipv4_address"] == ips["egress"]


def test_adding_a_mandatory_predicate_never_creates_an_allow():
    """Monotonicity behind every 'v0.x allows within v0.2' check: exhaustive over small predicate states."""
    spec = {"a": {"mandatory": True, "on_violation": "DISALLOWED"}, "b": {"mandatory": True, "on_violation": "DISALLOWED"}}
    states = [(t, v) for t in Truth for v in (True, False)]
    for sa, sb in itertools.product(states, states):
        a = PredicateResult("a", sa[0], sa[1], "")
        b = PredicateResult("b", sb[0], sb[1], "")
        with_b = decide([a, b], {"predicates": spec}).decision
        without = decide([a], {"predicates": {"a": spec["a"]}}).decision
        assert with_b is not Decision.ALLOWED or without is Decision.ALLOWED


@pytest.fixture(scope="module", params=[V2, V4], ids=["v0.2", "v0.4"])
def lab_results(request, tmp_path_factory):
    lab = GatewayLab(request.param, seed=7, workdir=tmp_path_factory.mktemp("lab"))
    return request.param, [run_case(lab, c) for c in catalog()]


def test_catalog_meets_every_expectation_and_invariant(lab_results):
    _, results = lab_results
    bad = [r["case"] for r in results if not r["all_expected_met"]]
    assert not bad
    assert all(s["invariants_ok"] for r in results for s in r["steps"])


def test_hardened_policy_has_no_false_authorization(lab_results):
    path, results = lab_results
    fa = sorted(r["case"] for r in results if r["kind"] == "attack" and r["attacker_allowed"])
    if path == V4:
        assert fa == []
    else:   # the documented v0.2 gaps, all closed by v0.4
        assert fa == ["attestation_future_issued", "preplay_other_host", "preplay_peer_agent_host",
                      "stolen_key_attacker_host"]


def test_preplay_does_not_burn_the_legitimate_request_under_v04(tmp_path):
    lab = GatewayLab(V4, seed=3, workdir=tmp_path)
    env = lab.envelope()
    first = lab.send(env, ATTACKER_IP)
    second = lab.send(env, lab.ip_of(0))
    assert (first.decision, first.got_response) == ("DISALLOWED", False)
    assert (second.decision, second.forwarded) == ("ALLOWED", True)


def test_legacy_parser_reproduces_the_unlogged_crash(tmp_path):
    with legacy_parser():
        lab = GatewayLab(V2, seed=3, workdir=tmp_path)
        raw = json.dumps(lab.envelope()).replace('"task": {"prompt"', '"task": {"format": {"x": NaN}, "prompt"').encode()
        o = lab.send(raw, lab.ip_of(0))
    assert o.status == 500 and not o.logged and not o.forwarded
    lab2 = GatewayLab(V2, seed=3, workdir=tmp_path / "fixed")
    o2 = lab2.send(raw, lab2.ip_of(0))
    assert (o2.status, o2.decision, o2.logged) == (200, "DISALLOWED", True)


def test_noncanonical_signature_case_and_fuzz(tmp_path):
    lab = GatewayLab(V4, seed=5, workdir=tmp_path)
    assert lab.send(_noncanonical_sig(lab), lab.ip_of(0)).decision == "DISALLOWED"
    f = fuzz(lab, 60, 60, seed=1)
    for k in ("structural", "bytes"):
        assert f[k]["false_authorizations"] == 0 and f[k]["invariant_violations"] == 0


def test_lab_is_deterministic(tmp_path):
    a = [run_case(GatewayLab(V4, seed=9, workdir=tmp_path / "a"), c) for c in catalog()[:20]]
    b = [run_case(GatewayLab(V4, seed=9, workdir=tmp_path / "b"), c) for c in catalog()[:20]]
    assert a == b


def test_perturbations_respect_attacker_constraints():
    reg = {"known_unauthorized": {"10.77.3.20"}, "sanctioned": set(), "approved": set()}
    rng = np.random.default_rng(0)
    base = pd.DataFrame({"dst_ip": ["10.77.3.31"] * 50, "duration_s": np.linspace(3, 9, 50),
                         "time_to_first_response_s": np.linspace(3, 9, 50), "req_packets": 2.0, "req_payload_bytes": 900,
                         "resp_packets": 2.0, "resp_payload_bytes": 250, "new_connection": True, "tcp_flags_seen": "FIN"})
    benign = base.assign(req_payload_bytes=random.Random(0).choices(range(100, 5000), k=50), resp_payload_bytes=3000)
    for name in E.PERTURBATIONS:
        y = E.perturb(base, name, benign, benign.assign(req_packets=10.0), rng, reg)
        assert (y["req_payload_bytes"] >= base["req_payload_bytes"]).all()        # padding never shrinks
        assert (y["resp_payload_bytes"] >= base["resp_payload_bytes"]).all()
        assert (y["duration_s"] == base["duration_s"]).all()                      # inference cannot be sped up
        assert (y["time_to_first_response_s"] <= base["time_to_first_response_s"]).all()
