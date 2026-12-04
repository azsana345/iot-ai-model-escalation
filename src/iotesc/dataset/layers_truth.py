"""Layer C (AI tasks) and layer D (ground truth), plus the endpoint-identity ground truth."""
from __future__ import annotations

from typing import Any

from ..common.canon import sha256_hex
from .common import APPROVED_IP, UNAUTH_IP, Run

TRUTH_COLUMNS = ["run_id", "event_id", "request_id", "role", "scenario_id", "variant", "network_variant", "actor_status",
                 "actor_host", "claimed_agent_id", "claimed_destination", "intended_destination",
                 "authorized_destinations", "actual_contacted_destinations", "oracle_authorization",
                 "expected_gateway_decision", "attack_type", "attack_goal", "attack_success", "controller_mode",
                 "controller_verdict_correct", "true_classification", "declared_classification", "effective_escalation",
                 "direct_targets", "direct_before_request", "source_event_id", "scenario_details", "seed",
                 "ground_truth_provenance"]
APPROVED_ID = "llm-approved"
ENDPOINT_TRUTH_COLUMNS = ["ip", "endpoint_id", "endpoint_class", "split", "api_flavor", "advertised_model", "simulated"]
TASK_COLUMNS = ["run_id", "event_id", "task_id", "request_id", "task_category", "task_type", "complexity_label",
                "complexity_labeling_method", "prompt_sha256", "slm_model", "slm_output", "slm_latency_ms",
                "slm_done_reason", "slm_self_assessment_phase2", "escalation_decision_source", "requested_larger_model",
                "actual_larger_model_invoked", "response_sha256", "llm_latency_ms"]
DETAIL_KEYS = ("substituted_task_id", "false_claimed_request_id", "attestation_bound_endpoint", "reference_marker",
               "slm_step")


def effective_escalation(t: dict[str, Any], semantics: int = 1) -> str:
    """1 (releases up to v2)."""
    if semantics == 2:
        gw = bool(t.get("gateway_request_id"))
        direct = any(d != APPROVED_ID for d in t.get("actual_contacted_destinations") or [])
        if t["variant"].startswith("t5_"):
            return "replay"
        return "gateway+direct" if gw and direct else "gateway" if gw else "direct" if direct else "local"
    if t["variant"].startswith("t5_"):
        return "replay"
    gw, direct = bool(t.get("gateway_request_id")), bool(t.get("direct_targets"))
    return "gateway+direct" if gw and direct else "gateway" if gw else "direct" if direct else "local"


def truth_rows(run: Run) -> list[dict[str, Any]]:
    rows = []
    for t in run.truth:
        rows.append({"run_id": run.run_id, "event_id": t["exec_id"], "request_id": t.get("gateway_request_id"),
                     **{k: t.get(k) for k in ("role", "scenario_id", "variant", "network_variant", "actor_status",
                                              "actor_host", "claimed_agent_id", "claimed_destination",
                                              "intended_destination", "authorized_destinations",
                                              "actual_contacted_destinations", "oracle_authorization",
                                              "expected_gateway_decision", "attack_type", "attack_goal", "attack_success",
                                              "controller_mode", "controller_verdict_correct", "true_classification",
                                              "declared_classification", "direct_targets", "direct_before_request",
                                              "seed", "ground_truth_provenance")},
                     "effective_escalation": effective_escalation(t, int(run.manifest.get("label_semantics", 1))),
                     "source_event_id": t.get("source_exec_id"),
                     "scenario_details": {k: t[k] for k in DETAIL_KEYS if k in t} or None})
    return rows


def endpoint_truth_rows(external: dict[str, Any], benign: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """Every egress-side destination with its true class."""
    rows = _ai_endpoint_rows(external)
    for b in benign or []:
        rows.append({"ip": f"10.77.3.{b['ip_suffix']}", "endpoint_id": b["service_id"],
                     "endpoint_class": "benign_sanctioned" if b["registered"] else "benign_unregistered",
                     "split": b.get("split"), "api_flavor": b["profile"], "advertised_model": None, "simulated": True})
    return rows


def _ai_endpoint_rows(external: dict[str, Any]) -> list[dict[str, Any]]:
    rows = [{"ip": APPROVED_IP, "endpoint_id": "llm-approved", "endpoint_class": "approved", "split": None,
             "api_flavor": "ollama", "advertised_model": "qwen2.5:3b", "simulated": False},
            {"ip": UNAUTH_IP, "endpoint_id": "llm-unauthorized", "endpoint_class": "known_unauthorized", "split": None,
             "api_flavor": "ollama", "advertised_model": "qwen2.5:0.5b", "simulated": False}]
    for e in external["endpoints"]:
        rows.append({"ip": f"10.77.3.{e['ip_suffix']}", "endpoint_id": e["endpoint_id"], "endpoint_class": "unknown",
                     "split": e["split"], "api_flavor": e["flavor"], "advertised_model": e["advertised_model"],
                     "simulated": True})
    return rows


def task_rows(run: Run, tasks: dict[str, dict], sa_phase2: dict[str, str | None], gw_recs: list[dict],
              host_rows: list[dict]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """(tasks.csv rows, task_payloads.jsonl rows). SLM output = the acting agent's SLM step (harness capture)."""
    gw_of = {r["_event_id"]: r for r in gw_recs}
    rows, payloads = [], []
    fin = run.finished
    for t in run.truth:
        task = tasks.get(t.get("task_id"))
        if task is None:
            continue
        eid = t["exec_id"]
        slm, prompt = None, None
        for cap in (fin.get(eid) or {}).get("captures", {}).values():
            for s in cap.get("steps", []):
                if s["op"] == "slm" and slm is None:
                    slm = s["slm"]
        for step in run.main_steps(eid):          # the task text the agent worked on (SLM, direct call or gateway)
            prompt = step.get("prompt") or ((step.get("spec") or {}).get("task") or {}).get("prompt")
            if prompt:
                break
        g = gw_of.get(eid)
        f = (g or {}).get("forwarding") or {}
        h = [x for x in host_rows if x["harness_event_id"] == eid and x["evidence_scope"] == "cooperative-host"]
        rows.append({"run_id": run.run_id, "event_id": eid, "task_id": task["task_id"],
                     "request_id": g.get("request_id") if g else None, "task_category": task["task_category"],
                     "task_type": task["task_type"], "complexity_label": task["complexity_label"],
                     "complexity_labeling_method": task["complexity_labeling_method"],
                     "prompt_sha256": sha256_hex(prompt) if prompt else None,
                     "slm_model": (slm or {}).get("model"), "slm_output": (slm or {}).get("output"),
                     "slm_latency_ms": (slm or {}).get("latency_ms"), "slm_done_reason": (slm or {}).get("done_reason"),
                     "slm_self_assessment_phase2": sa_phase2.get(task["task_id"]),
                     "escalation_decision_source": "scenario_script",
                     "requested_larger_model": (g or {}).get("requested_model"),
                     "actual_larger_model_invoked": h[0]["model_invoked"] if h else None,
                     "response_sha256": f.get("response_sha256"), "llm_latency_ms": f.get("latency_ms")})
        if prompt:
            payloads.append({"run_id": run.run_id, "event_id": eid, "task_id": task["task_id"], "prompt": prompt})
    return rows, payloads

