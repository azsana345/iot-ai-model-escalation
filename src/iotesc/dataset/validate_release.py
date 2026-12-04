"""Automatic validation of a dataset release (the 11 checks listed below)."""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from ..common.util import file_sha256, load_yaml, parse_iso
from .common import CTRL_IP, ROOT
from .layers_views import LOOKBACK_CLASSES, _dst_class
from .schema import AVAILABILITY, FILES, LIVE_FILES

LABEL_ONLY = {"scenario_id", "variant", "role", "actor_status", "actor_host", "intended_destination",
              "actual_contacted_destinations", "oracle_authorization", "expected_gateway_decision", "attack_type",
              "attack_goal", "attack_success", "controller_mode", "controller_verdict_correct", "true_classification",
              "effective_escalation", "direct_targets", "direct_before_request", "scenario_details",
              "ground_truth_provenance", "endpoint_class", "split"}
GT_FILES = {"ground_truth.csv", "ground_truth_endpoints.csv"}
DECISIONS = {"ALLOWED", "DISALLOWED", "UNRESOLVED"}
ORACLE = {"AUTHORIZED", "UNAUTHORIZED", "NO_REQUEST"}
CLOCK_STEP_TOLERANCE_S = 0.005
KEYS = {"ground_truth.csv": ("run_id", "event_id"), "postexecution_evidence.csv": ("run_id", "event_id"),
        "requests.csv": ("run_id", "event_id"), "preexecution_evidence.csv": ("run_id", "event_id"),
        "authorization_decisions.csv": ("run_id", "event_id"), "gateway_evidence.csv": ("run_id", "event_id"),
        "tasks.csv": ("run_id", "event_id"), "network_evidence.csv": ("exchange_id",),
        "host_evidence.csv": ("record_id",), "agent_evidence.csv": ("report_id",),
        "device_activity.csv": ("activity_id",), "topology.csv": ("device_id",), "endpoints.csv": ("endpoint_id",),
        "ground_truth_endpoints.csv": ("ip",)}
LIVE_KEYS = {"live_network_decisions.csv": ("run_id", "event_id"), "live_network_observations.csv": ("run_id", "obs_id", "rev")}


def read(path: Path) -> list[dict[str, str]]:
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def t(s: str | None) -> float | None:
    return parse_iso(s).timestamp() if s else None


class Report:
    def __init__(self) -> None:
        self.checks: dict[str, dict[str, Any]] = {}

    def add(self, name: str, problems: list[str], **info: Any) -> None:
        self.checks[name] = {"pass": not problems, "n_problems": len(problems), "problems": problems[:50], **info}

    @property
    def ok(self) -> bool:
        return all(c["pass"] for c in self.checks.values())


def validate(rel: Path, check_checksums: bool = True) -> dict[str, Any]:
    R = Report()
    schema = json.loads((rel / "schema.json").read_text())
    live = "live_network_decisions.csv" in schema["files"]
    names = [*FILES, *(LIVE_FILES if live else {})]
    data = {f: read(rel / f) for f in names if (rel / f).exists()}

    # files and checksums
    probs = [f"missing {f}" for f in names if f not in data]
    probs += [f"missing {f}" for f in ("schema.json", "dataset_manifest.json", "README.md") if not (rel / f).exists()]
    if check_checksums and (rel / "checksums.sha256").exists():
        for line in (rel / "checksums.sha256").read_text().splitlines():
            digest, name = line.split("  ", 1)
            if not (rel / name).exists() or file_sha256(rel / name) != digest:
                probs.append(f"checksum mismatch: {name}")
    R.add("files_and_checksums", probs)

    # schema conformance
    probs = []
    for f, spec in schema["files"].items():
        cols = [c["name"] for c in spec["columns"]]
        if f in data and data[f] and list(data[f][0].keys()) != cols:
            probs.append(f"{f}: columns differ from schema")
        probs += [f"{f}.{c['name']}: bad availability {c['availability']}" for c in spec["columns"]
                  if c["availability"] not in AVAILABILITY]
    R.add("schema_conformance", probs)

    # unique ids and duplicate rows
    probs = []
    for f, key in (KEYS | (LIVE_KEYS if live else {})).items():
        ks = Counter(tuple(r[k] for k in key) for r in data.get(f, []))
        probs += [f"{f}: duplicate key {k}" for k, n in ks.items() if n > 1]
        rows = Counter(json.dumps(r, sort_keys=True) for r in data.get(f, []))
        probs += [f"{f}: {n} identical rows" for _, n in rows.items() if n > 1]
    R.add("unique_ids", probs)

    gt = {(r["run_id"], r["event_id"]): r for r in data["ground_truth.csv"]}
    req = {(r["run_id"], r["event_id"]): r for r in data["requests.csv"]}
    dec = {(r["run_id"], r["event_id"]): r for r in data["authorization_decisions.csv"]}

    # referential integrity
    probs = []
    for f in names:
        if f in GT_FILES or f not in data:
            continue
        for r in data[f]:
            for col in ("event_id", "harness_event_id", "related_event_id"):
                if r.get(col) and (r["run_id"], r[col]) not in gt:
                    probs.append(f"{f}: {col} {r[col]} not in ground truth")
    for f in ("preexecution_evidence.csv", "authorization_decisions.csv", "gateway_evidence.csv",
              *(["live_network_decisions.csv"] if live else [])):
        ks = {(r["run_id"], r["event_id"]) for r in data[f]}
        if ks != set(req):
            probs.append(f"{f}: event set differs from requests.csv")
    if {(r["run_id"], r["event_id"]) for r in data["postexecution_evidence.csv"]} != set(gt):
        probs.append("postexecution_evidence.csv does not cover every event exactly once")
    devices = {r["device_id"] for r in data["topology.csv"]}
    agents = {r["agent_id"] for r in data["topology.csv"]}
    probs += [f"device_activity: unknown device {r['device_id']}" for r in data["device_activity.csv"]
              if r["device_id"] and r["device_id"] not in devices]
    probs += [f"device_activity: unknown agent {r['agent_id']}" for r in data["device_activity.csv"]
              if r["agent_id"] not in agents]
    req_ids = {r["request_id"] for r in data["requests.csv"]}
    for r in data["integrity_evidence.csv"]:
        probs += [f"integrity: presented in unknown request {x}" for x in json.loads(r["presented_in_request_ids"] or "[]")
                  if x not in req_ids]
    R.add("referential_integrity", probs)

    # label validity
    man = json.loads((rel / "dataset_manifest.json").read_text()) if (rel / "dataset_manifest.json").exists() else {}
    cat = load_yaml(ROOT / next((r["manifest"]["catalog"] for r in man.get("runs", []) if r["manifest"].get("catalog")),
                                "configs/scenarios/scenarios_v1.yaml"))
    probs = []
    for r in gt.values():
        v = cat["variants"].get(r["variant"])
        if r["variant"] == "b0_after_preplay" and "t5_preplay" in cat["variants"] and r["scenario_id"] == "B0":
            v = cat["variants"]["b0_standard"]                  # the owner's own request after a pre-play
        if v is None or v["scenario"] != r["scenario_id"]:
            probs.append(f"{r['event_id']}: variant/scenario {r['variant']}/{r['scenario_id']} invalid")
        if r["oracle_authorization"] not in ORACLE:
            probs.append(f"{r['event_id']}: oracle {r['oracle_authorization']}")
        if r["expected_gateway_decision"] not in DECISIONS | {"NONE"}:
            probs.append(f"{r['event_id']}: expected {r['expected_gateway_decision']}")
        if r["attack_success"] not in ("", "True", "False"):
            probs.append(f"{r['event_id']}: attack_success {r['attack_success']}")
    probs += [f"decision {r['decision']}" for r in dec.values() if r["decision"] not in DECISIONS]
    R.add("label_validity", probs)

    # timestamps
    probs, warns = [], []

    def ordered(first: str, second: str, what: str) -> None:
        step = t(first) - t(second)                      # > 0: the later event carries the earlier time
        if step > CLOCK_STEP_TOLERANCE_S:
            probs.append(what)
        elif step > 0:
            warns.append(f"{what} by {step * 1000:.3f} ms (within clock-step tolerance)")

    for r in data["gateway_evidence.csv"]:
        ordered(r["gateway_received_at"], r["gateway_decided_at"], f"gateway {r['request_id']}: decided before received")
    for r in data["host_evidence.csv"]:
        if r["completed_at"]:
            ordered(r["invoked_at"], r["completed_at"], f"host {r['record_id']}: completed before invoked")
    probs += [f"exchange {r['exchange_id']}: end before start" for r in data["network_evidence.csv"]
              if t(r["end_time"]) < t(r["start_time"])]
    probs += [f"attestation {r['attestation_id']}: expires before issued" for r in data["integrity_evidence.csv"]
              if r["issued_at"] and t(r["expires_at"]) < t(r["issued_at"])]
    R.add("timestamp_consistency", probs, clock_step_tolerance_s=CLOCK_STEP_TOLERANCE_S,
          n_clock_step_warnings=len(warns), clock_step_warnings=warns[:50])

    # required values
    probs = []
    for f, key in KEYS.items():
        probs += [f"{f}: empty key" for r in data.get(f, []) if any(not r[k] for k in key)]
    probs += [f"decision empty for {k}" for k, r in dec.items() if not r["decision"]]
    R.add("required_values", probs)

    # ground-truth separation (columns and values)
    probs = []
    variants = sorted(cat["variants"], key=len, reverse=True)
    for f in names:
        if f in GT_FILES or f not in data:
            continue
        probs += [f"{f}: label column {c}" for c in (data[f][0].keys() if data[f] else []) if c in LABEL_ONLY]
        text = (rel / f).read_text()
        probs += [f"{f}: contains variant name {v}" for v in variants if v in text]
    R.add("ground_truth_separation", probs)

    # pre-execution availability + look-back recomputation
    probs = []
    spec = {c["name"]: c["availability"] for c in schema["files"]["preexecution_evidence.csv"]["columns"]}
    probs += [f"pre view column {c} is {a}" for c, a in spec.items() if a not in ("pre_execution", "static", "join_key")]
    net_by_src: dict[str, list[dict]] = {}
    for x in data["network_evidence.csv"]:
        net_by_src.setdefault(x["src_ip"], []).append(x)
    topo = {r["agent_id"]: (r["agent_edge_ip"], r["agent_egress_ip"]) for r in data["topology.csv"]}
    inv = {ip: a for a, ips in topo.items() for ip in ips}
    recomputed = 0
    for r in data["preexecution_evidence.csv"]:
        if not r["client_inventory_name"] or r["lb_exchanges_to_known_unauthorized"] == "":
            continue
        addrs = topo.get(r["client_inventory_name"], ())
        recv = t(r["gateway_received_at"])
        c = Counter()
        for ip in addrs:
            for x in net_by_src.get(ip, []):
                if x["run_id"] == r["run_id"] and recv - float(r["lookback_s"]) <= t(x["end_time"]) < recv:
                    c[_dst_class(x["dst_ip"], inv)] += 1
        for k in LOOKBACK_CLASSES:
            if f"lb_exchanges_to_{k}" not in r:      # releases before v2 have no sanctioned-service column
                continue
            if int(r[f"lb_exchanges_to_{k}"]) != c[k]:
                probs.append(f"{r['event_id']}: lb_exchanges_to_{k} {r[f'lb_exchanges_to_{k}']} != recomputed {c[k]}")
        recomputed += 1
    R.add("preexecution_availability", probs, lookback_rows_recomputed=recomputed)

    # scenario consistency
    probs = []
    live_dec = {(r["run_id"], r["event_id"]): r for r in data.get("live_network_decisions.csv", [])}
    for k, g in gt.items():
        d = dec.get(k)
        actual = d["decision"] if d else "NONE"
        if live and d:                                  # the design-time expectation is about the request itself
            actual = live_dec[k]["decision_without_network"]
        if actual != g["expected_gateway_decision"]:
            probs.append(f"{g['event_id']} ({g['variant']}): decision {actual} != expected {g['expected_gateway_decision']}")
    R.add("scenario_consistency", probs)

    # network completeness: attestation traffic must be on the captured edge bridge
    probs = []
    edge = [x for x in data["network_evidence.csv"] if x["dst_ip"] == CTRL_IP and x["bridge"] == "iotesc-edge"]
    by_event = Counter((x["run_id"], x["harness_event_id"]) for x in edge)
    issued = Counter((r["run_id"], r["event_id"]) for r in data["integrity_evidence.csv"] if r["record_type"] == "attestation_issued")
    for k, n in issued.items():
        if by_event.get(k, 0) < n:
            probs.append(f"event {k[1]}: {n} attestation(s) issued, {by_event.get(k, 0)} agent->controller exchange(s) captured")
    R.add("network_completeness", probs, attestations_issued=sum(issued.values()), controller_exchanges=len(edge))

    if live:
        R.add("live_evidence_before_decision", live_problems(data, live_dec, dec))

    return {"release": rel.name, "all_pass": R.ok, "checks": R.checks}


def live_problems(data: dict[str, list[dict]], live_dec: dict, dec: dict) -> list[str]:
    """Live releases: only evidence that had arrived may be used, and network evidence can only take away an ALLOWED."""
    probs = []
    arrived: dict[tuple[str, str], float] = {}
    for o in data["live_network_observations.csv"]:
        k = (o["run_id"], o["obs_id"])
        arrived[k] = min(arrived.get(k, 9e18), t(o["gateway_arrived_at"]))
        if float(o["end_to_emit_s"]) < -CLOCK_STEP_TOLERANCE_S:
            probs.append(f"observation {o['obs_id']}: published before it ended")
    for k, r in live_dec.items():
        if r["decision_live"] != dec[k]["decision"]:
            probs.append(f"{r['event_id']}: live decision differs from the enforced decision")
        if r["decision_live"] == "ALLOWED" and r["decision_without_network"] != "ALLOWED":
            probs.append(f"{r['event_id']}: network evidence created an ALLOWED")
        if r["n_truth"] == "SATISFIED" and r["sensor_ok"] != "True":
            probs.append(f"{r['event_id']}: SATISFIED without a working sensor")
        ev = t(r["network_evaluated_at"])
        for o in json.loads(r["observation_ids"]):
            if arrived.get((r["run_id"], o), 0.0) > ev + CLOCK_STEP_TOLERANCE_S:
                probs.append(f"{r['event_id']}: used observation {o} before it arrived")
        if t(r["network_evaluated_at"]) > t(dec[k]["gateway_decided_at"]) + CLOCK_STEP_TOLERANCE_S:
            probs.append(f"{r['event_id']}: evidence evaluated after the decision")
    return probs


def main() -> None:
    rel = Path(sys.argv[1])
    rep = validate(rel if rel.is_absolute() else ROOT / rel)
    for name, c in rep["checks"].items():
        warns = c.get("clock_step_warnings", [])
        print(f"[{'PASS' if c['pass'] else 'FAIL'}] {name} ({c['n_problems']} problems"
              + (f", {c['n_clock_step_warnings']} clock-step warning(s)" if warns else "") + ")"
              + "".join(f"\n      - {p}" for p in c["problems"][:3] + warns[:3]))
    print("ALL PASS" if rep["all_pass"] else "FAILURES PRESENT")
    raise SystemExit(0 if rep["all_pass"] else 1)


if __name__ == "__main__":
    main()
