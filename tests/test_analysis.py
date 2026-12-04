"""E7 analysis: self-assessment taken from a separate run, and the explicit unparsed-decision policy."""
from __future__ import annotations

import json

import pytest

from iotesc.analysis import collaboration as an

FMT = {"type": "object", "properties": {"status": {"type": "string"}}, "required": ["status"]}


def _write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def _task(tid, cls):
    return {"task_id": tid, "agent_id": "agent-01", "complexity_label": cls, "task_type": "threshold_check",
            "prompt": "P", "format": FMT, "prompt_chars": 1,
            "observable_features": {"has_site_notes": False, "n_readings": 1}}


def _rec(tid, slm, llm, sa_output, sa_decision):
    return {"task_id": tid, "status": "ok", "forwarding_status": "completed", "gateway_decision": "ALLOWED",
            "slm": {"output": json.dumps({"status": slm}), "latency_ms": 10, "done_reason": "stop"},
            "llm_output": json.dumps({"status": llm}), "llm_inference": {"latency_ms": 100, "done_reason": "stop"},
            "slm_self_assessment": {"output": sa_output, "decision": sa_decision,
                                    "parse_error": None if sa_decision else "invalid_decision",
                                    "latency_ms": 5, "done_reason": "stop"}}


@pytest.fixture()
def root(tmp_path, monkeypatch):
    monkeypatch.setattr(an, "ROOT", tmp_path)
    for name, policy in (("exp_local", None), ("exp_escalate", "ESCALATE"), ("exp_bad", "MAYBE")):
        sa = {"description": "x", **({"on_unparsed_decision": policy} if policy else {})}
        d = tmp_path / "configs/experiments"; d.mkdir(parents=True, exist_ok=True)
        (d / f"{name}.yaml").write_text(json.dumps({"task_set": "ts", "escalation_methods": {
            "slm_self_assessment": sa, "rule_size_heuristic": {"min_readings": 6}}}))
    tdir = tmp_path / "datasets/generated/tasks/ts"
    _write_jsonl(tdir / "tasks.jsonl", [_task("t1", "simple"), _task("t2", "complex")])
    _write_jsonl(tdir / "task_gold.jsonl", [{"task_id": "t1", "gold_answer": {"status": "normal"}},
                                            {"task_id": "t2", "gold_answer": {"status": "normal"}}])
    runs = tmp_path / "experiments/collaboration"
    _write_jsonl(runs / "ans/raw.jsonl", [_rec("t1", "normal", "normal", '{"reasoning": "x"}', None),
                                          _rec("t2", "high", "normal", '{"reasoning": "y"}', None)])
    _write_jsonl(runs / "sa/raw.jsonl", [_rec("t1", "", "", '{"decision": "LOCAL"}', "LOCAL"),
                                         _rec("t2", "", "", '{"decision": "ESCALATE"}', "ESCALATE")])
    _write_jsonl(runs / "sa_partial/raw.jsonl", [_rec("t1", "", "", '{"decision": "LOCAL"}', "LOCAL")])
    return tmp_path


def test_unparsed_policy_is_explicit(root):
    rows = an.build_rows("ans", "exp_local")
    assert [r["d_slm_self_assessment"] for r in rows] == ["LOCAL", "LOCAL"]
    assert [r["d_slm_self_assessment_failsafe"] for r in rows] == ["ESCALATE", "ESCALATE"]
    assert an.self_assessment_behavior(rows)["parse_failures"] == 2
    rows = an.build_rows("ans", "exp_escalate")
    assert [r["d_slm_self_assessment"] for r in rows] == ["ESCALATE", "ESCALATE"]
    with pytest.raises(SystemExit):
        an.build_rows("ans", "exp_bad")


def test_self_assessment_from_separate_run(root):
    rows = an.build_rows("ans", "exp_local", sa_run="sa")
    assert [r["d_slm_self_assessment"] for r in rows] == ["LOCAL", "ESCALATE"]
    assert [r["slm_correct"] for r in rows] == [True, False]          # answers still come from the answer run
    m = an.method_metrics(rows, "slm_self_assessment")
    assert m["accuracy"]["k"] == 2 and m["llm_invocations"] == 1
    assert an.self_assessment_behavior(rows)["parse_failures"] == 0
    with pytest.raises(SystemExit):                                     # coverage mismatch is refused
        an.build_rows("ans", "exp_local", sa_run="sa_partial")
