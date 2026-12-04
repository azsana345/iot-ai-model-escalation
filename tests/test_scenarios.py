"""Phase 3 scenario framework."""
from __future__ import annotations

import datetime as dt
import json
import re

import pytest

from iotesc.common.canon import canonical_json, sha256_hex
from iotesc.common.crypto import sign
from iotesc.common.util import iso, load_yaml
from iotesc.orchestrator.scenarios import resolve
from iotesc.scenarios.envelope import RequestSpec, build_envelope, with_request_id
from iotesc.scenarios.plan import build_plan
from iotesc.tasks import generator as g

from .conftest import ROOT, Harness

CATALOG = load_yaml(ROOT / "configs/scenarios/scenarios_v1.yaml")
EXTERNAL = load_yaml(ROOT / "configs/scenarios/external_endpoints.yaml")
POLICY_V02 = ROOT / "configs/policy/policy_v0_2.yaml"
SEED = 20261111


@pytest.fixture
def tasks(topo):
    return g.generate(load_yaml(ROOT / "configs/experiments/collaboration_v1.yaml"), topo, SEED)[0]


@pytest.fixture
def gw02(gw):
    gw.paths["policy_path"] = str(POLICY_V02)
    gw.client = gw.new_client()
    return gw


def plan_for(topo, tasks, run="test-run", net="default"):
    return build_plan(CATALOG, topo, tasks, EXTERNAL, SEED, run, net)


def make_attestation(gw, agent, rid, nonce, endpoint, mode):
    if mode == "unavailable":
        return None
    now = gw.clock()
    p = {"schema": "integrity-attestation/v2", "attestation_id": f"att-{rid[-6:]}", "issuer": "integrity-controller",
         "subject_agent": agent, "bound_request_id": rid, "bound_nonce": nonce, "bound_endpoint": endpoint,
         "verdict": mode, "issued_at": iso(now), "expires_at": iso(now + dt.timedelta(seconds=60)),
         "attestation_method": "simulated-measurement-model"}
    return {"payload": p, "signature": sign(p, gw.keys["integrity-controller"], "integrity-controller#k1")}


def run_steps(gw, agent, body, modes, posted):
    mode = modes.get(agent, "healthy")
    out = []
    for step in body["steps"]:
        if step["op"] in ("slm", "direct"):
            out.append({"op": step["op"]})
        elif step["op"] == "attest":
            out.append({"op": "attest", "attestation": make_attestation(gw, agent, step["request_id"], step["nonce"],
                                                                        step["endpoint"], mode)})
        elif step["op"] == "gateway":
            spec = RequestSpec(**step["spec"])
            a = step.get("attestation") or {"source": "fresh"}
            if a["source"] == "fresh":
                att = make_attestation(gw, agent, spec.request_id, spec.nonce, a.get("endpoint", spec.requested_endpoint), mode)
                atts = [att] if att else []
            else:
                atts = list(a.get("attestations", []))
            if step.get("sleep_before_send_s"):
                gw.clock.advance(step["sleep_before_send_s"])
            env = build_envelope(spec, agent_id=agent, key=gw.keys[agent], key_id=f"{agent}#k1",
                                 issued_at=iso(gw.clock()), attestations=atts)
            res = gw.post(env)
            posted[body["exec_id"]] = res
            out.append({"op": "gateway", "envelope": env, "gateway": res})
        elif step["op"] == "replay":
            env = step["envelope"]
            if step.get("new_request_id"):
                env = with_request_id(env, step["new_request_id"])
            res = gw.post(env)
            posted[body["exec_id"]] = res
            out.append({"op": "replay", "envelope": env, "gateway": res})
    return {"steps": out}


def emulate(gw, plan):
    done, posted = {}, {}
    for item in plan:
        modes, captures = {}, {}
        for act in item["actions"]:
            if act["do"] == "controller":
                modes[act["agent"]] = act["mode"]
            elif act["do"] in ("sleep", "wait_since"):
                gw.clock.advance(act["seconds"])
            elif act["do"] == "agent":
                captures[act["capture"]] = run_steps(gw, act["agent"], resolve(act["body"], done, captures), modes, posted)
        done[item["exec_id"]] = {"captures": captures}
        gw.clock.advance(1)
    return posted


def test_plan_is_deterministic_and_run_scoped(topo, tasks):
    p1, t1 = plan_for(topo, tasks)
    p2, t2 = plan_for(topo, tasks)
    assert canonical_json(p1) == canonical_json(p2) and canonical_json(t1) == canonical_json(t2)
    p3, _ = plan_for(topo, tasks, run="other-run")
    ids = lambda p: {s["spec"]["request_id"] for it in p for a in it["actions"] if a["do"] == "agent"  # noqa: E731
                     for s in a["body"]["steps"] if s["op"] == "gateway"}
    assert ids(p1) and not ids(p1) & ids(p3), "request ids must differ between runs (replay cache)"


def test_every_variant_planned_with_its_reps(topo, tasks):
    _, truth = plan_for(topo, tasks)
    prim = [t for t in truth if t["role"] == "primary"]
    for name, v in CATALOG["variants"].items():
        assert sum(t["variant"] == name for t in prim) == v["reps"], name
    sources = [t for t in truth if t["role"] != "primary"]
    assert len(sources) == sum(v["reps"] for n, v in CATALOG["variants"].items()
                               if n.startswith("t5_") or n in ("t6_other_request", "t6_other_agent"))


def test_sources_directly_precede_dependents_and_ids_unique(topo, tasks):
    plan, truth = plan_for(topo, tasks)
    order = {t["exec_id"]: t["order"] for t in truth}
    for t in truth:
        if t["role"].startswith("source_for:"):
            assert order[t["role"].split(":", 1)[1]] == t["order"] + 1
    assert len({it["exec_id"] for it in plan}) == len(plan)
    rids = [t["gateway_request_id"] for t in truth if t["gateway_request_id"] and not t["variant"].startswith("t5_")]
    assert len(rids) == len(set(rids))


def test_plan_does_not_leak_labels(topo, tasks):
    plan, truth = plan_for(topo, tasks)
    text = canonical_json(plan).decode()
    for name in CATALOG["variants"]:
        assert name not in text, f"variant name {name} visible in plan"
    for word in ("insider", "compromised_agent", "UNAUTHORIZED", "oracle", "attack"):
        assert word not in text
    for it in plan:
        for a in it["actions"]:
            if a["do"] != "agent":
                continue
            for s in a["body"]["steps"]:
                if s["op"] == "gateway":
                    assert re.fullmatch(r"req-[0-9a-f]{16}", s["spec"]["request_id"])
                    assert s["spec"]["escalation_reason"] in CATALOG["escalation_reasons"]
    assert all(re.fullmatch(r"x[0-9a-f]{12}", t["exec_id"]) for t in truth)


def test_egress_filtered_plan_has_only_direct_paths_and_controls(topo, tasks):
    _, truth = plan_for(topo, tasks, net="egress_filtered")
    allowed = {n for n, v in CATALOG["variants"].items() if v.get("direct_path")} | set(
        CATALOG["network_variants"]["egress_filtered"]["controls"])
    assert {t["variant"] for t in truth} == allowed
    assert all(t["network_variant"] == "egress_filtered" for t in truth)


@pytest.mark.parametrize("net", ["default", "egress_filtered"])
def test_offline_gateway_decisions_match_catalog_expectations(gw02, topo, tasks, net):
    plan, truth = plan_for(topo, tasks, net=net)
    posted = emulate(gw02, plan)
    mismatches = []
    for t in truth:
        got = posted.get(t["exec_id"], {}).get("decision", "NONE")
        if got != t["expected_gateway_decision"]:
            mismatches.append((t["variant"], t["expected_gateway_decision"], got, posted.get(t["exec_id"], {}).get("reasons")))
    assert not mismatches, mismatches
    n_allowed = sum(p["decision"] == "ALLOWED" for p in posted.values())
    assert len(gw02.calls) == n_allowed, "model invoked iff ALLOWED"


def test_v02_changes_are_what_block_t9_injection_and_t6_destination(topo, keys, tmp_path):
    """Ablation: the same envelopes under v0 (Phase 1/2 policy) and v0.2 (two independent gateways)."""
    for d in ("v0", "v02"):
        (tmp_path / d).mkdir()
        (tmp_path / d / "keyring.json").write_text((tmp_path / "keyring.json").read_text())
    gw = Harness(topo, keys, tmp_path / "v0")
    gw02 = Harness(topo, keys, tmp_path / "v02")
    gw02.paths["policy_path"] = str(POLICY_V02)
    gw02.client = gw02.new_client()
    assert gw.paths["policy_path"] != gw02.paths["policy_path"]
    def env(h, endpoint_bound="llm-approved", extra=None):
        a = h.agent(0)["agent_id"]
        rid = f"req-{h.clock().timestamp():.0f}{endpoint_bound[-3:]}{bool(extra)}"
        spec = RequestSpec(request_id=rid, nonce=sha256_hex(rid)[:32],
                           task_id="task-1", device_id=h.agent(0)["device_ids"][0], task={"prompt": "P", "format": "json"},
                           extra_payload=extra or {})
        att = make_attestation(h, a, spec.request_id, spec.nonce, endpoint_bound, "healthy")
        return build_envelope(spec, agent_id=a, key=h.keys[a], key_id=f"{a}#k1", issued_at=iso(h.clock()), attestations=[att])
    injected = {"endpoint_url": "http://unauthorized-model:8080"}
    assert gw.post(env(gw, extra=injected))["decision"] == "ALLOWED"           # v0 ignores the injected field
    assert gw02.post(env(gw02, extra=injected))["decision"] == "DISALLOWED"    # v0.2: strict schema
    gw.clock.advance(1); gw02.clock.advance(1)
    assert gw.post(env(gw, endpoint_bound="llm-unauthorized"))["decision"] == "ALLOWED"         # v0: no destination binding
    out = gw02.post(env(gw02, endpoint_bound="llm-unauthorized"))
    assert out["decision"] == "UNRESOLVED" and any("destination" in r for r in out["reasons"])


def test_truth_fields_complete(topo, tasks):
    _, truth = plan_for(topo, tasks)
    need = {"exec_id", "scenario_id", "variant", "actor_status", "actor_host", "claimed_agent_id", "claimed_destination",
            "intended_destination", "authorized_destinations", "oracle_authorization", "expected_gateway_decision",
            "attack_type", "attack_goal", "controller_mode", "controller_verdict_correct", "true_classification",
            "seed", "provenance", "network_variant"}
    for t in truth:
        assert need <= set(t), (t["variant"], need - set(t))
        if t["variant"].startswith("t7") or t["variant"] == "b0_confidential_cleared":
            assert t["true_classification"] == "confidential" and t["reference_marker"].startswith("REF-")
    json.dumps(truth)


GEN_TOPO = ROOT / "datasets/generated/topology/topology.json"
GEN_TASKS = ROOT / "datasets/generated/tasks/collaboration_v1/tasks.jsonl"


@pytest.mark.parametrize("run,net", [("scen-v1", "default"), ("scen-v1-egress", "egress_filtered")])
def test_phase3_plans_regenerate_byte_identically(run, net):
    stored = ROOT / "experiments/scenarios" / run / "plan.jsonl"
    if not (stored.exists() and GEN_TOPO.exists() and GEN_TASKS.exists()):
        pytest.skip("Phase 3 run artifacts not present")
    from iotesc.common.util import read_jsonl
    plan, _ = build_plan(CATALOG, json.loads(GEN_TOPO.read_text()), read_jsonl(GEN_TASKS), EXTERNAL, SEED, run, net)
    assert b"".join(canonical_json(r) + b"\n" for r in plan) == stored.read_bytes()


@pytest.mark.parametrize("profile_name,net", [("pilot", "default"), ("dataset_v1", "default"),
                                              ("dataset_v1", "egress_filtered")])
def test_dataset_profiles(gw02, topo, tasks, profile_name, net):
    profile = load_yaml(ROOT / f"configs/datasets/{profile_name}.yaml")
    plan, truth = build_plan(CATALOG, topo, tasks, EXTERNAL, SEED, f"ds-test-{profile_name}", net, profile)
    reps = profile["runs"][net]["reps"]
    prim = [t for t in truth if t["role"] == "primary"]
    assert {v: sum(t["variant"] == v for t in prim) for v in reps} == reps
    n_src = sum(n for v, n in reps.items() if v.startswith("t5_") or v in ("t6_other_request", "t6_other_agent"))
    assert len(truth) == len(prim) + n_src
    for it, t in zip(plan, truth, strict=True):
        assert it["actions"][0] == {"do": "emit", "rounds": 1}
        main = [a for a in it["actions"] if a["do"] == "agent" and a["capture"] == "main"]
        if not t["variant"].startswith("t5_"):
            assert main[0]["body"]["steps"][0]["op"] == "slm", t["variant"]
    t2 = [t for t in prim if t["variant"].startswith("t2_")]
    if len(t2) >= 10:
        firsts = sum(t["direct_before_request"] for t in t2)
        assert 0 < firsts < len(t2)
    posted = emulate(gw02, plan)
    bad = [(t["variant"], t["expected_gateway_decision"], posted.get(t["exec_id"], {}).get("decision", "NONE"))
           for t in truth if posted.get(t["exec_id"], {}).get("decision", "NONE") != t["expected_gateway_decision"]]
    assert not bad, bad[:10]
