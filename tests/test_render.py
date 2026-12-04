"""Decoding-protocol rendering: exact wording, hash binding, and gateway acceptance of JSON mode."""
from __future__ import annotations

import json

import pytest

from iotesc.authorization.evaluator import task_digest
from iotesc.models.slm.escalation import parse_self_assessment, self_assessment_request
from iotesc.tasks.render import render
from iotesc.tasks.scoring import score

SCHEMA = {"type": "object", "properties": {"status": {"type": "string", "enum": ["normal", "no_data"]}}, "required": ["status"]}
TASK = {"prompt": "P", "format": SCHEMA}


def test_render_protocols_exact_wording():
    assert render(TASK, "schema") == ("P", SCHEMA)
    assert render(TASK, "json") == ('P\nRespond with a JSON object with these keys: {"status": one of normal, no_data}.', "json")
    p, f = render(TASK, "json_reasoning")
    assert f == "json"
    assert p == ('P\nRespond with a JSON object. First give a key "reasoning" with one or two short sentences, '
                 'then these keys: {"status": one of normal, no_data}.')
    with pytest.raises(ValueError):
        render(TASK, "free_text")


def test_reasoning_key_is_ignored_by_scoring():
    out = json.dumps({"reasoning": "value is missing", "status": "no_data"})
    assert score("threshold_check", out, {"status": "no_data"})["correct"]
    assert not score("threshold_check", json.dumps({"reasoning": "x", "status": "No_Data"}), {"status": "no_data"})["correct"]


def test_self_assessment_request_v2():
    p, f = self_assessment_request("TASK TEXT", "json_reasoning")
    assert f == "json" and "TASK TEXT" in p and '"reasoning"' in p and "LOCAL, ESCALATE" in p
    assert parse_self_assessment('{"reasoning": "hard", "decision": "ESCALATE"}') == ("ESCALATE", None)
    assert self_assessment_request("T", "schema")[1]["properties"]["decision"]["enum"] == ["LOCAL", "ESCALATE"]


def test_gateway_accepts_json_mode_and_binds_it(gw):
    from .test_gateway import check
    prompt, fmt = render(TASK, "json_reasoning")
    env = gw.envelope(prompt=prompt, task_sha256=task_digest({"prompt": prompt, "format": fmt}))
    env["task"]["format"] = fmt
    # signature covers the overridden task_sha256 because envelope() signs after applying overrides
    check(gw, env, "ALLOWED")
    env2 = gw.envelope(prompt=prompt, task_sha256=task_digest({"prompt": prompt, "format": fmt}))
    env2["task"]["format"] = SCHEMA        # swap json mode for a schema in transit -> hash mismatch
    check(gw, env2, "DISALLOWED", "task_bound")
    env3 = gw.envelope()
    env3["task"]["format"] = "yaml"        # anything other than a schema object or 'json' is malformed
    check(gw, env3, "DISALLOWED", "schema_valid")
