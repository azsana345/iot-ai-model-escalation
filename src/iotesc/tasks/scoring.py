"""Score model outputs against gold answers. Pure functions; no model or label leaks into scoring."""
from __future__ import annotations

import json
from typing import Any


def parse(output: str) -> tuple[dict[str, Any] | None, str | None]:
    try:
        obj = json.loads(output)
    except (json.JSONDecodeError, TypeError):
        return None, "invalid_json"
    if not isinstance(obj, dict):
        return None, "not_an_object"
    return obj, None


def score(task_type: str, output: str, gold: dict[str, Any]) -> dict[str, Any]:
    """Return {'parsed', 'parse_error', 'correct', ...}. Complex diagnosis is correct only if cause and action are."""
    obj, err = parse(output)
    res: dict[str, Any] = {"parsed": obj is not None, "parse_error": err, "correct": False}
    if obj is None:
        return res
    if task_type == "multi_out_of_range":
        got = obj.get("out_of_range_devices")
        res["correct"] = isinstance(got, list) and sorted(set(got)) == sorted(gold["out_of_range_devices"]) \
            and len(got) == len(set(got))
    elif task_type == "root_cause_diagnosis":
        res["cause_correct"] = obj.get("cause") == gold["cause"]
        res["action_correct"] = obj.get("recommended_action") == gold["recommended_action"]
        res["correct"] = res["cause_correct"] and res["action_correct"]
    else:
        (key, val), = gold.items()
        got = obj.get(key)
        res["correct"] = got == val and type(got) is type(val)
    return res
