"""Canonicalization, signatures, topology determinism, and the pure decision function."""
from __future__ import annotations

import pytest

from iotesc.authorization.policy import Decision, PredicateResult, Truth, decide
from iotesc.common.canon import canonical_json, stable_int
from iotesc.common.crypto import Keyring, SigStatus, generate_private_key, public_key_b64, sign, verify
from iotesc.common.util import load_yaml
from iotesc.devices.topology import build_topology

from .conftest import POLICY, ROOT


def test_canonical_json_is_order_independent():
    assert canonical_json({"b": 1, "a": [1, {"y": 2, "x": 1}]}) == canonical_json({"a": [1, {"x": 1, "y": 2}], "b": 1})
    with pytest.raises(ValueError):
        canonical_json({"x": float("nan")})


def test_stable_int_is_deterministic():
    assert stable_int(1, "dev-01") == stable_int(1, "dev-01") != stable_int(1, "dev-02")


def test_signature_statuses():
    k, other = generate_private_key(), generate_private_key()
    ring = Keyring.from_dict({"a#k1": {"owner": "a", "role": "edge_agent", "public_key": public_key_b64(k)}})
    p = {"x": 1}
    assert verify(p, sign(p, k, "a#k1"), ring)[0] is SigStatus.VALID
    assert verify({"x": 2}, sign(p, k, "a#k1"), ring)[0] is SigStatus.INVALID          # tampered payload
    assert verify(p, sign(p, other, "a#k1"), ring)[0] is SigStatus.INVALID             # wrong key
    assert verify(p, None, ring)[0] is SigStatus.MISSING
    assert verify(p, sign(p, k, "zz#k1"), ring)[0] is SigStatus.UNKNOWN_KEY
    assert verify(p, {"alg": "RSA", "key_id": "a#k1", "value": "x"}, ring)[0] is SigStatus.MALFORMED
    assert verify(p, {"alg": "Ed25519", "key_id": "a#k1", "value": "!!notbase64"}, ring)[0] is SigStatus.INVALID


def test_topology_shape_and_determinism(topo):
    assert len(topo["devices"]) == 24 and len(topo["agents"]) == 8
    for a in topo["agents"]:
        assert len(a["device_ids"]) == 3
        types = {d["device_type"] for d in topo["devices"] if d["agent_id"] == a["agent_id"]}
        assert len(types) == 3, "each agent must have heterogeneous devices"
    assert sorted(d for a in topo["agents"] for d in a["device_ids"]) == [f"dev-{i:02d}" for i in range(1, 25)]
    cfg = load_yaml(ROOT / "configs/topology/topology_v1.yaml")
    assert build_topology(cfg, 20261111)["topology_sha256"] == topo["topology_sha256"]
    assert build_topology(cfg, 7)["topology_sha256"] != topo["topology_sha256"]


def _all_sat(policy):
    return [PredicateResult(n, Truth.SATISFIED, True, "ok") for n in policy["predicates"]]


def test_decide_three_way():
    policy = load_yaml(POLICY)
    assert decide(_all_sat(policy), policy).decision is Decision.ALLOWED
    rs = _all_sat(policy)
    rs[-1] = PredicateResult(rs[-1].name, Truth.UNKNOWN, False, "missing")
    assert decide(rs, policy).decision is Decision.UNRESOLVED
    rs[0] = PredicateResult(rs[0].name, Truth.VIOLATED, True, "bad")
    assert decide(rs, policy).decision is Decision.DISALLOWED
    # an UNVERIFIED violation is not grounds for DISALLOWED, only for not allowing
    rs = _all_sat(policy)
    rs[3] = PredicateResult(rs[3].name, Truth.VIOLATED, False, "claimed")
    assert decide(rs, policy).decision is Decision.UNRESOLVED
    # SATISFIED but unverified is not enough to allow
    rs = _all_sat(policy)
    rs[2] = PredicateResult(rs[2].name, Truth.SATISFIED, False, "self-report only")
    assert decide(rs, policy).decision is Decision.UNRESOLVED
    # missing mandatory predicate -> UNRESOLVED
    assert decide(_all_sat(policy)[1:], policy).decision is Decision.UNRESOLVED
    with pytest.raises(ValueError):
        decide([PredicateResult("nonexistent", Truth.SATISFIED, True, "")], policy)
