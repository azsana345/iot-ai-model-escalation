"""Release file catalog and column availability (written to schema.json; enforced by the release validator)."""
from __future__ import annotations

from .layers_gateway import DECISION_COLUMNS, GATEWAY_COLUMNS, INTEGRITY_COLUMNS, REQUEST_COLUMNS
from .layers_hosts import AGENT_COLUMNS, HOST_COLUMNS
from .layers_live import LIVE_DECISION_COLUMNS, LIVE_OBSERVATION_COLUMNS
from .layers_network import NETWORK_COLUMNS
from .layers_static import ACTIVITY_COLUMNS, ENDPOINT_COLUMNS, TOPOLOGY_COLUMNS
from .layers_truth import ENDPOINT_TRUTH_COLUMNS, TASK_COLUMNS, TRUTH_COLUMNS
from .layers_views import POST_COLUMNS, PRE_COLUMNS

AVAILABILITY = ("static", "pre_execution", "decision_outcome", "timestamped", "post_execution", "forensic_only",
                "ground_truth", "join_key", "oracle_assisted")
JOIN_KEYS = {"run_id", "event_id", "request_id", "exchange_id", "record_id", "report_id", "activity_id",
             "related_event_id", "source_event_id"}

# file -> (layer, columns, default availability, per-column overrides)
FILES: dict[str, tuple[str, list[str], str, dict[str, str]]] = {
    "topology.csv": ("A", TOPOLOGY_COLUMNS, "static", {}),
    "endpoints.csv": ("A", ENDPOINT_COLUMNS, "static", {}),
    "device_activity.csv": ("B", ACTIVITY_COLUMNS, "timestamped", {}),
    "tasks.csv": ("C", TASK_COLUMNS, "pre_execution", {
        "actual_larger_model_invoked": "post_execution", "response_sha256": "post_execution",
        "llm_latency_ms": "post_execution"}),
    "task_payloads.jsonl": ("C", ["run_id", "event_id", "task_id", "prompt"], "pre_execution", {}),
    "requests.csv": ("H", REQUEST_COLUMNS, "pre_execution", {}),
    "ground_truth.csv": ("D", TRUTH_COLUMNS, "ground_truth", {}),
    "ground_truth_endpoints.csv": ("D", ENDPOINT_TRUTH_COLUMNS, "ground_truth", {}),
    "network_evidence.csv": ("E", NETWORK_COLUMNS, "timestamped", {"harness_event_id": "oracle_assisted"}),
    "host_evidence.csv": ("F", HOST_COLUMNS, "post_execution", {"harness_event_id": "oracle_assisted"}),
    "agent_evidence.csv": ("G", AGENT_COLUMNS, "post_execution", {"harness_event_id": "oracle_assisted"}),
    "gateway_evidence.csv": ("H", GATEWAY_COLUMNS, "pre_execution", {
        "decision": "decision_outcome", "decision_reasons": "decision_outcome", "gateway_decided_at": "decision_outcome",
        "decision_latency_ms": "decision_outcome", "forwarding_status": "post_execution",
        "forwarded_endpoint": "post_execution", "forwarded_model_reported": "post_execution",
        "forwarding_latency_ms": "post_execution"}),
    "integrity_evidence.csv": ("I", INTEGRITY_COLUMNS, "timestamped", {"presented_in_request_ids": "pre_execution"}),
    "preexecution_evidence.csv": ("J", PRE_COLUMNS, "pre_execution", {}),
    "postexecution_evidence.csv": ("K", POST_COLUMNS, "post_execution", {
        c: "forensic_only" for c in POST_COLUMNS if c.startswith("forensic_")}),
    "authorization_decisions.csv": ("H", DECISION_COLUMNS, "decision_outcome", {}),
}


# Only in releases recorded under a live network policy (v3 on).
LIVE_FILES: dict[str, tuple[str, list[str], str, dict[str, str]]] = {
    "live_network_decisions.csv": ("L", LIVE_DECISION_COLUMNS, "pre_execution", {
        "decision_live": "decision_outcome", "decision_immediate": "decision_outcome",
        "decision_without_network": "decision_outcome"}),
    "live_network_observations.csv": ("L", LIVE_OBSERVATION_COLUMNS, "timestamped", {}),
}


def availability(file: str, column: str) -> str:
    layer, cols, default, over = {**FILES, **LIVE_FILES}[file]
    if column not in cols:
        raise KeyError(f"{column} not in {file}")
    if column in over:
        return over[column]
    if column in JOIN_KEYS:
        return "join_key"
    return default


def schema_document(live: bool = False) -> dict:
    return {"availability_vocabulary": list(AVAILABILITY),
            "files": {f: {"layer": layer, "columns": [{"name": c, "availability": availability(f, c)} for c in cols]}
                      for f, (layer, cols, _, _) in (FILES | (LIVE_FILES if live else {})).items()}}
