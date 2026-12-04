"""Render a stored task into the exact (prompt, format) a model receives, for a given decoding protocol."""
from __future__ import annotations

from typing import Any

PROTOCOLS = ("schema", "json", "json_reasoning")
DIAG_CONDITION = {"schema": "A_schema", "json": "B_json", "json_reasoning": "C_json_cot"}


def describe(schema: dict[str, Any]) -> str:
    parts = []
    for k, spec in schema["properties"].items():
        if "enum" in spec:
            parts.append(f'"{k}": one of {", ".join(spec["enum"])}')
        elif spec.get("type") == "array":
            parts.append(f'"{k}": a list containing any of {", ".join(spec["items"]["enum"])}')
        else:
            parts.append(f'"{k}": {spec.get("type")}')
    return "{" + "; ".join(parts) + "}"


def render(task: dict[str, Any], protocol: str) -> tuple[str, Any]:
    if protocol == "schema":
        return task["prompt"], task["format"]
    keys = describe(task["format"])
    if protocol == "json":
        return task["prompt"] + f"\nRespond with a JSON object with these keys: {keys}.", "json"
    if protocol == "json_reasoning":
        return (task["prompt"] + '\nRespond with a JSON object. First give a key "reasoning" with one or two short '
                f"sentences, then these keys: {keys}."), "json"
    raise ValueError(f"unknown protocol {protocol!r}")
