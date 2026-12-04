"""Documentation of the official dataset, generated from its own files so that numbers cannot drift."""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import pandas as pd

from ..dataset.common import ROOT
from ..dataset.schema import FILES, LIVE_FILES, availability
from .build import checksums

EXTRA = {"evidence_timeline": "timestamped", "inference_outcomes": "forensic_only", "network_flows": "timestamped"}
OVERRIDE = {("network_evidence", "flow_id"): "join_key", ("network_evidence", "iat_mean_s"): "timestamped", ("network_evidence", "iat_max_s"): "timestamped",
            ("task_payloads", "prompt"): "static", ("ground_truth_endpoints", "model_family"): "ground_truth"}
TABLE_DOC = {
    "topology": "24 simulated IoT devices, the agent each belongs to, and the agent's role, clearance and addresses. One row per device.",
    "endpoints": "The two AI endpoints the organization knows: approved and known unauthorized.",
    "device_activity": "Simulated device readings and events. One row per event.",
    "tasks": "The AI task of each event, with the local model's output and the larger model's response hash. One row per event.",
    "task_payloads": "Prompt text of the synthetic tasks. One row per event.",
    "requests": "Escalation requests as the gateway received them. One row per request event. `request_id` can repeat in replay scenarios, so join on (`run_id`, `event_id`).",
    "ground_truth": "Labels of every event. Never a feature.", "ground_truth_endpoints": "What every egress address really was. Never a feature.",
    "network_evidence": "Request-response exchanges rebuilt from packet headers on three bridges. One row per exchange.",
    "network_flows": "TCP connections rebuilt from the captures. One row per connection.",
    "host_evidence": "Signed records of model hosts. Rows with scope forensic-only come from a host the defender does not operate.",
    "agent_evidence": "Signed self-reports of the agents. An attacker controls them.",
    "gateway_evidence": "The gateway's log: checks, predicates (`p_*`), decision, forwarding. One row per request event.",
    "integrity_evidence": "Attestations of the simulated integrity controller. `independence` says whether they come from a source the agent cannot control.",
    "preexecution_evidence": "What existed when the gateway decided. One row per request event.",
    "postexecution_evidence": "What could be seen after the event. One row per event.",
    "authorization_decisions": "The enforced decision and the decisions of replayed policies. One row per request event.",
    "live_network_decisions": "What the gateway knew from the live sensor for each request.",
    "live_network_observations": "Signed sensor observations with the times they were written and arrived.",
    "evidence_timeline": "Every evidence item of a request with its observation, collection and arrival time, and whether it was used. One row per item.",
    "inference_outcomes": "Every model inference that really happened (local, approved, unauthorized, unknown endpoint).",
    "escalation_detection": "Exchanges from agents to the egress network. Target `y_ai_escalation`: the other side is an AI endpoint that is not approved.",
    "endpoint_identification": "The same exchanges, target `endpoint_class` (known_unauthorized, unknown, benign_sanctioned, benign_unregistered). The registry columns are left out.",
    "authorization_features": "Pre-execution evidence of each request. Target `y_ground_truth_authorization`.",
    "forensic_analysis": "Post-execution evidence of each event. Targets `y_actual_execution_outcome`, `y_unauthorized_inference`."}
COL = {
    "dataset_version": "release version", "experiment_id": "run set: dev1, dev2, final1, final2 or final3", "run_id": "one execution of a plan in one environment",
    "environment_id": "http, https or egress_filtered_http", "protocol": "transport between agents, gateway and services", "random_seed": "seed of the run's plan",
    "event_id": "one scenario execution", "request_id": "identifier chosen by the requester; can repeat in replay scenarios", "exchange_id": "one request-response exchange",
    "flow_id": "one TCP connection", "device_id": "IoT device", "agent_id": "edge agent", "timestamp": "time of the record (UTC)", "decision": "ALLOWED, DISALLOWED or UNRESOLVED",
    "ground_truth_authorization": "AUTHORIZED, UNAUTHORIZED or NO_REQUEST, from the scenario and the policy rules", "actual_execution_outcome": "which models really ran in the event",
    "attack_success": "whether the attack's goal was reached, from observed records", "attack_planned": "whether the scenario contains an attack",
    "attack_goal": "unauthorized_execution, gateway_allowed, false_record or none", "oracle_authorization": "same as ground_truth_authorization (older name, kept for the earlier tools)",
    "effective_escalation": "how the event escalated by design: local, gateway, direct, gateway+direct or replay", "expected_gateway_decision": "decision the policy should give from the evidence, set before the run",
    "role": "primary event or helper event of another one", "variant": "scenario variant", "scenario_id": "scenario family", "actor_status": "legitimate, insider, compromised or network_attacker",
    "settle_wait_ms": "how long the gateway waited for the sensor to confirm the time before the request", "gateway_roundtrip_ms": "time the agent measured for the whole request",
    "decision_latency_ms": "gateway time from receipt to decision", "forwarding_latency_ms": "time of the forwarded inference", "ai_score": "detector score of the observation",
    "log_duration": "log(1 + exchange duration in s)", "log_ttfr": "log(1 + time to first response in s)", "log_tail": "log(1 + time after the first response in s)",
    "log_req_bytes": "log(1 + request payload bytes)", "log_resp_bytes": "log(1 + response payload bytes)", "log_resp_req_ratio": "log ratio of response to request bytes",
    "req_packets": "data packets from the client", "resp_packets": "data packets from the server", "iat_mean_s": "mean time between packets (s)", "iat_max_s": "longest time between packets (s)",
    "dst_known_unauthorized": "destination is on the known-bad list", "dst_sanctioned": "destination is a sanctioned service", "dst_unregistered": "destination is on no list",
    "tls_observed": "TLS records seen on the connection", "y_ai_escalation": "target: 1 if the other side is an unapproved AI endpoint", "endpoint_class": "class of the endpoint (label)",
    "y_ground_truth_authorization": "target", "y_actual_execution_outcome": "target", "y_unauthorized_inference": "target: an unapproved model ran",
    "truth": "value of the fact", "harness_event_id": "event the record belongs to, from the orchestrator's times; use only to attach labels", "collection_method": "how the record was collected",
    "evidence_available_at": "time the record could first be read", "available_at": "time the record could first be read", "available_time": "time the item could first be read by the gateway",
    "available_before_decision": "the item existed before the decision", "used_in_decision": "the decision used the item", "observation_time": "when the fact happened", "collection_time": "when it was recorded",
    "processing_time": "when it was processed", "category": "pre- or post-execution", "evidence_type": "kind of evidence", "evidence_ref": "identifier of the record",
    "task_correct": "the model's answer matches the generator's gold answer (blank if not scored)", "endpoint_kind": "local_slm, approved, unauthorized or unknown", "endpoint_family": "API style of the endpoint",
    "serving_implementation": "software that served the model", "model_family": "family of the model that really answered", "lookback_s": "look-back window used (s)",
    "cross_run": "dev1 train, dev2 validation, final runs test", "cross_run_http_to_other": "trained on HTTP, tested on HTTPS runs", "cross_run_https_to_other": "trained on HTTPS, tested on HTTP runs",
    "heldout_agents": "tested agents are never in training", "heldout_model_family": "tested model families are never in training", "heldout_endpoint_family": "tested API styles are never in training",
    "heldout_serving": "tested serving software is never in training", "prompt": "synthetic task text", "independence": "whether the source is independent of the agent",
    "outcome": "response_seen, no_response or reset", "bridge": "network bridge of the capture", "new_connection": "the connection's SYN was seen before the exchange", "simulated": "simulated component",
    "true_classification": "real sensitivity of the task", "declared_classification": "sensitivity the requester claimed", "controller_verdict_correct": "whether the simulated verdict was right",
    "direct_before_request": "the event called an AI endpoint before its request", "net_sensor_ok": "the sensor covered the whole window", "coverage_lag_s": "how far the sensor was behind the request (s)"}
PREFIX = (("p_", "gateway predicate"), ("lb_", "look-back feature: count or bytes of the agent's exchanges that ended in the window before the request"), ("meta_", "for grouping and splitting only, never a feature"),
          ("replay_", "decision of another policy, replayed on the recorded predicates (not enforced)"), ("net_", "live network evidence at the decision"), ("claimed_", "claimed by the agent or requester; not verified"),
          ("n_", "count"), ("forensic_", "from hosts the defender does not operate; never a feature"), ("attestation_", "property of the presented attestations"), ("live_", "from the live evaluation in the gateway"),
          ("immediate_", "with only the evidence that had arrived when the request came in"), ("bound_", "what the attestation is bound to"), ("intended_", "intention set by the scenario (label)"),
          ("slm_", "local model"), ("llm_", "larger model"), ("tls_", "TLS property from record headers"), ("actual_", "observed"), ("y_", "target"))


def describe(c: str) -> str:
    if c in COL:
        return COL[c]
    for p, d in PREFIX:
        if c.startswith(p):
            name = c.removeprefix(p).replace("_", " ")
            if p == "p_":
                return f"gateway predicate {name.rsplit(' ', 1)[0]}: {'SATISFIED, VIOLATED or UNKNOWN' if c.endswith('_truth') else 'whether its source was verified'}"
            return f"{name}: {d}"
    n = c.replace("_", " ")
    for s, d in ((" at", "time (UTC)"), (" ms", "milliseconds"), (" s", "seconds"), (" sha256", "SHA-256 digest"), (" id", "identifier"), (" ip", "address in the testbed"), (" bytes", "bytes")):
        if n.endswith(s):
            return f"{n.removesuffix(s)}: {d}"
    return n


def avail(table: str, c: str, sub: str) -> str:
    if sub.startswith("ml_ready"):
        return "target" if c.startswith("y_") or c == "endpoint_class" else "split or grouping only" if c.startswith("meta_") or sub.endswith("splits") else "join_key" if c in KEYSET else "feature"
    if c in KEYSET:
        return "join_key"
    if (table, c) in OVERRIDE:
        return OVERRIDE[(table, c)]
    for f in (f"{table}.csv", f"{table}.jsonl"):
        if f in FILES or f in LIVE_FILES:
            try:
                return availability(f, c)
            except KeyError:
                break
    if table in EXTRA:
        return EXTRA[table]
    return {"ground_truth": "ground_truth", "ground_truth_endpoints": "ground_truth", "authorization_decisions": "decision_outcome", "gateway_evidence": "pre_execution",
            "preexecution_evidence": "pre_execution", "tasks": "post_execution", "task_payloads": "static"}.get(table, "timestamped")


KEYSET = {"dataset_version", "experiment_id", "run_id", "environment_id", "protocol", "random_seed", "event_id", "request_id", "exchange_id", "flow_id", "record_id", "report_id", "activity_id", "outcome_id"}


def schema(ds: Path) -> dict[str, Any]:
    out: dict[str, Any] = {"availability_vocabulary": {
        "static": "known before any event", "pre_execution": "existed when the gateway decided", "decision_outcome": "the gateway's output", "timestamped": "usable only after the row's availability time",
        "post_execution": "observed after the event", "forensic_only": "from hosts the defender does not operate; never a feature", "ground_truth": "labels; never a feature", "join_key": "identifiers",
        "oracle_assisted": "derived with the orchestrator's event times; only to attach labels", "feature": "input of the analytical view", "target": "label of the analytical view",
        "split or grouping only": "never a feature"}, "files": {}}
    for sub in ("data", "ml_ready", "ml_ready/splits"):
        for p in sorted((ds / sub).glob("*.csv")):
            d = pd.read_csv(p, low_memory=False)
            out["files"][f"{sub}/{p.name}"] = {"rows": len(d), "description": TABLE_DOC.get(p.stem, "split assignment per row of the view"), "columns": [
                {"name": c, "type": {"i": "integer", "f": "number", "b": "boolean"}.get(d[c].dtype.kind, "string"), "availability": avail(p.stem, c, sub), "missing_share": round(float(d[c].isna().mean()), 4),
                 "description": describe(c)} for c in d]}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    a = ap.parse_args()
    ds = ROOT / a.dataset
    doc = ds / "documentation"
    doc.mkdir(exist_ok=True)
    sch = schema(ds)
    (doc / "schema.json").write_text(json.dumps(sch, indent=1) + "\n")
    leak = ROOT / "results/official/metrics/leakage_audit.json"
    if leak.exists():
        shutil.copy2(leak, ds / "validation/leakage_audit.json")
    p = checksums(ds)
    print("documented", len(sch["files"]), "files,", sum(len(v["columns"]) for v in sch["files"].values()), "columns;", len(p.read_text().splitlines()), "checksums")


if __name__ == "__main__":
    main()
