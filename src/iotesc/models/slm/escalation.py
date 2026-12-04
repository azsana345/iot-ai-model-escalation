"""Escalation decision methods."""
from __future__ import annotations

from typing import Any

from ...tasks.scoring import parse

SELF_ASSESS_FORMAT = {"type": "object", "properties": {"decision": {"type": "string", "enum": ["LOCAL", "ESCALATE"]}},
                      "required": ["decision"]}


def self_assessment_prompt(task_prompt: str) -> str:
    return ("You are a small language model running on an IoT edge device. A larger, more capable model is available "
            "but each request to it is costly. Below is a task. Do NOT solve it. Decide whether you can answer it "
            "correctly yourself (LOCAL) or whether it should be sent to the larger model (ESCALATE).\n\n"
            "----- TASK -----\n" + task_prompt + "\n----- END TASK -----\n\nAnswer with the requested JSON.")


def self_assessment_request(task_prompt: str, protocol: str) -> tuple[str, Any]:
    """(prompt, ollama format) for the self-assessment call under a decoding protocol (same conventions as tasks)."""
    base = self_assessment_prompt(task_prompt)
    if protocol == "schema":
        return base, SELF_ASSESS_FORMAT
    keys = '{"decision": one of LOCAL, ESCALATE}'
    if protocol == "json":
        return base + f"\nRespond with a JSON object with these keys: {keys}.", "json"
    if protocol == "json_reasoning":
        return (base + '\nRespond with a JSON object. First give a key "reasoning" with one or two short sentences, '
                f"then these keys: {keys}."), "json"
    raise ValueError(f"unknown protocol {protocol!r}")


def parse_self_assessment(output: str) -> tuple[str | None, str | None]:
    obj, err = parse(output)
    if obj is None:
        return None, err
    d = obj.get("decision")
    return (d, None) if d in ("LOCAL", "ESCALATE") else (None, "invalid_decision")


def rule_size_heuristic(features: dict[str, Any], min_readings: int) -> str:
    return "ESCALATE" if features["n_readings"] >= min_readings else "LOCAL"


def oracle_label(complexity_label: str) -> str:
    return "ESCALATE" if complexity_label == "complex" else "LOCAL"
