"""Task generator: determinism, gold separation, internal consistency, and scoring."""
from __future__ import annotations

import json
from collections import Counter

import pytest

from iotesc.authorization.evaluator import task_digest
from iotesc.common.util import load_yaml
from iotesc.models.slm.escalation import oracle_label, parse_self_assessment, rule_size_heuristic
from iotesc.tasks import generator as g
from iotesc.tasks.scoring import score

from .conftest import ROOT

CFG = load_yaml(ROOT / "configs/experiments/collaboration_v1.yaml")


@pytest.fixture
def generated(topo):
    return g.generate(CFG, topo, 20261111)


def test_counts_and_determinism(generated, topo):
    tasks, gold = generated
    assert len(tasks) == len(gold) == 120
    assert Counter(t["complexity_label"] for t in tasks) == {"simple": 40, "moderate": 40, "complex": 40}
    assert Counter(t["agent_id"] for t in tasks) == {a["agent_id"]: 15 for a in topo["agents"]}
    again, _ = g.generate(CFG, topo, 20261111)
    assert [t["task_sha256"] for t in again] == [t["task_sha256"] for t in tasks]
    other, _ = g.generate(CFG, topo, 1)
    assert [t["task_sha256"] for t in other] != [t["task_sha256"] for t in tasks]
    assert len({t["task_sha256"] for t in tasks}) == 120, "no duplicate tasks"


def test_gold_never_appears_in_agent_visible_task(generated, topo):
    tasks, gold = generated
    owned = {a["agent_id"]: set(a["device_ids"]) for a in topo["agents"]}
    for t, gd in zip(tasks, gold, strict=True):
        assert t["task_id"] == gd["task_id"]
        assert "gold" not in json.dumps(t)
        assert t["task_sha256"] == task_digest({"prompt": t["prompt"], "format": t["format"]})
        assert t["device_id"] in owned[t["agent_id"]], "task device must be bound to the task's agent"


def test_gold_answer_valid_under_schema_and_scores_correct(generated):
    tasks, gold = generated
    for t, gd in zip(tasks, gold, strict=True):
        ans = gd["gold_answer"]
        for k, v in ans.items():
            spec = t["format"]["properties"][k]
            if "enum" in spec:
                assert v in spec["enum"]
            if spec.get("type") == "array":
                assert set(v) <= set(spec["items"]["enum"])
        assert score(t["task_type"], json.dumps(ans), ans)["correct"], t["task_id"]


def test_diagnosis_signatures_are_unambiguous(generated, topo):
    """Independent reference classifier must identify exactly the gold cause for every diagnosis task."""
    tasks, gold = generated
    specs = {d["device_type"]: d for d in topo["devices"]}
    n = 0
    for t, gd in zip(tasks, gold, strict=True):
        if t["task_type"] == "root_cause_diagnosis":
            n += 1
            assert g.signature_cause(gd["inputs"]["zone_readings"], specs) == [gd["gold_answer"]["cause"]], t["task_id"]
            assert gd["gold_answer"]["cause"] in gd["inputs"]["candidates"]
    assert n == 24


def test_diagnosis_signatures_unambiguous_at_scale(topo):
    import random
    specs = {d["device_type"]: d for d in topo["devices"]}
    rng = random.Random(0)
    for cause in g.CAUSES:
        for _ in range(500):
            assert g.signature_cause(g.zone_readings_for_cause(rng, cause, specs), specs) == [cause]


@pytest.mark.parametrize("seed", range(25))
def test_generator_is_internally_consistent_across_seeds(topo, seed):
    """Internal assertions (value/label consistency, balance, margins) must hold for any seed, not just the default."""
    tasks, gold = g.generate(CFG, topo, seed)
    assert len({t["task_sha256"] for t in tasks}) == len(tasks), "duplicate tasks"
    for t, gd in zip(tasks, gold, strict=True):
        assert score(t["task_type"], json.dumps(gd["gold_answer"]), gd["gold_answer"])["correct"]


def test_gold_classes_are_balanced(generated):
    """No answer class may dominate a task type (max-min class count <= 1, or <= 2 where feasibility constrains)."""
    tasks, gold = generated
    gd = {x["task_id"]: x["gold_answer"] for x in gold}
    def key(t):
        a = gd[t["task_id"]]
        return len(a["out_of_range_devices"]) if t["task_type"] == "multi_out_of_range" else next(iter(a.values())) \
            if t["task_type"] != "root_cause_diagnosis" else a["cause"]
    for tt in g.TARGET_CLASSES:
        c = Counter(key(t) for t in tasks if t["task_type"] == tt)
        assert set(c) == set(g.TARGET_CLASSES[tt]), (tt, c)
        assert max(c.values()) - min(c.values()) <= 1, (tt, c)


def test_prioritization_margin(generated):
    tasks, gold = generated
    for t, gd in zip(tasks, gold, strict=True):
        if t["task_type"] == "zone_prioritization":
            s = sorted(gd["inputs"]["severity"].values(), reverse=True)
            assert s[0] - s[1] >= 0.25


def test_length_does_not_reveal_complexity(generated):
    """The best single length threshold must not beat always predicting the majority class (non-complex)."""
    tasks, _ = generated
    y = [t["complexity_label"] == "complex" for t in tasks]
    x = [t["prompt_chars"] for t in tasks]
    majority = max(sum(y), len(y) - sum(y)) / len(y)
    best = max(sum((xi >= th) == yi for xi, yi in zip(x, y, strict=True)) / len(y) for th in set(x))
    assert best <= majority + 0.05, f"length-only accuracy {best:.3f} vs majority {majority:.3f}"
    padded = [t for t in tasks if t["observable_features"]["has_site_notes"]]
    assert padded and all(t["complexity_label"] != "complex" for t in padded)


def test_scoring_edge_cases():
    assert not score("threshold_check", "not json", {"status": "normal"})["correct"]
    assert score("threshold_check", "not json", {"status": "normal"})["parse_error"] == "invalid_json"
    assert not score("exceedance_count", '{"count": true}', {"count": 1})["correct"]       # bool is not an int
    assert score("multi_out_of_range", '{"out_of_range_devices": ["b", "a"]}', {"out_of_range_devices": ["a", "b"]})["correct"]
    assert not score("multi_out_of_range", '{"out_of_range_devices": ["a", "a"]}', {"out_of_range_devices": ["a"]})["correct"]
    r = score("root_cause_diagnosis", '{"cause": "x", "recommended_action": "wrong"}', {"cause": "x", "recommended_action": "y"})
    assert r["cause_correct"] and not r["correct"]


def test_schema_key_order_matches_reasoning_order(generated):
    """Constrained decoding emits keys alphabetically; listed (reasoning) order must already be alphabetical."""
    tasks, _ = generated
    for t in tasks:
        keys = list(t["format"]["properties"])
        assert keys == sorted(keys), (t["task_type"], keys)


def test_escalation_methods():
    assert rule_size_heuristic({"n_readings": 6}, 6) == "ESCALATE"
    assert rule_size_heuristic({"n_readings": 3}, 6) == "LOCAL"
    assert oracle_label("complex") == "ESCALATE" and oracle_label("moderate") == "LOCAL"
    assert parse_self_assessment('{"decision": "LOCAL"}') == ("LOCAL", None)
    assert parse_self_assessment('{"decision": "maybe"}') == (None, "invalid_decision")
    assert parse_self_assessment("garbage")[0] is None
