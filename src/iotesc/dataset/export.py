"""Assemble a dataset release from validated scenario runs."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from ..common.crypto import Keyring
from ..common.util import file_sha256, iso, load_yaml, read_jsonl, utc_now
from .common import LIVE, ROOT, benign_services, load_run, to_iso, write_csv
from .layers_gateway import (DECISION_COLUMNS, GATEWAY_COLUMNS, INTEGRITY_COLUMNS, REQUEST_COLUMNS, decision_rows,
                             gateway_records, gateway_rows, integrity_rows, request_rows)
from .layers_hosts import AGENT_COLUMNS, HOST_COLUMNS, agent_rows, host_rows
from .layers_live import live_decision_rows, live_observation_rows
from .layers_network import NETWORK_COLUMNS, inventory, network_rows
from .layers_static import (ACTIVITY_COLUMNS, ENDPOINT_COLUMNS, TOPOLOGY_COLUMNS, device_activity_rows, endpoint_rows,
                            topology_rows)
from .layers_truth import (ENDPOINT_TRUTH_COLUMNS, TASK_COLUMNS, TRUTH_COLUMNS, endpoint_truth_rows, task_rows,
                           truth_rows)
from .layers_views import POST_COLUMNS, PRE_COLUMNS, post_rows, pre_rows
from .netflow import read_pcaps
from .readme import render_readme
from .schema import FILES, LIVE_FILES, schema_document
from .validate_release import validate

CSV_COLUMNS = {"topology.csv": TOPOLOGY_COLUMNS, "endpoints.csv": ENDPOINT_COLUMNS,
               "device_activity.csv": ACTIVITY_COLUMNS, "tasks.csv": TASK_COLUMNS, "requests.csv": REQUEST_COLUMNS,
               "ground_truth.csv": TRUTH_COLUMNS, "ground_truth_endpoints.csv": ENDPOINT_TRUTH_COLUMNS,
               "network_evidence.csv": NETWORK_COLUMNS, "host_evidence.csv": HOST_COLUMNS,
               "agent_evidence.csv": AGENT_COLUMNS, "gateway_evidence.csv": GATEWAY_COLUMNS,
               "integrity_evidence.csv": INTEGRITY_COLUMNS, "preexecution_evidence.csv": PRE_COLUMNS,
               "postexecution_evidence.csv": POST_COLUMNS, "authorization_decisions.csv": DECISION_COLUMNS}


def source_tree_sha256() -> str:
    """Hash of the exporting code (src/iotesc), recorded because the release is not tied to a git commit yet."""
    h = hashlib.sha256()
    for p in sorted((ROOT / "src/iotesc").rglob("*.py")):
        h.update(p.relative_to(ROOT).as_posix().encode() + b"\0" + p.read_bytes() + b"\0")
    return h.hexdigest()


def build(run_ids: list[str]) -> dict[str, list[dict[str, Any]]]:
    runs = [load_run(r) for r in run_ids]
    topo = json.loads((ROOT / "datasets/generated/topology/topology.json").read_text())
    m0 = runs[0].manifest
    if len({(r.manifest.get("external_endpoints"), r.manifest.get("catalog")) for r in runs}) > 1:
        raise SystemExit("a release cannot mix endpoint lists or catalogs")
    ext = load_yaml(ROOT / (m0.get("external_endpoints") or "configs/scenarios/external_endpoints.yaml"))
    live = is_live(runs)
    ring = Keyring.from_file(ROOT / "secrets/keyring.json")
    catalog = load_yaml(ROOT / (m0.get("catalog") or "configs/scenarios/scenarios_v1.yaml"))
    tdir = ROOT / "datasets/generated/tasks" / catalog["task_set"]
    tasks = {t["task_id"]: t for t in read_jsonl(tdir / "tasks.jsonl")}
    gold_inputs = {g["task_id"]: g["inputs"] for g in read_jsonl(tdir / "task_gold.jsonl")}
    sa = {r["task_id"]: (r.get("slm_self_assessment") or {}).get("decision")
          for r in read_jsonl(ROOT / "experiments/collaboration/collab-v2-sa-enum/raw.jsonl") if r.get("status") == "ok"}
    policy = load_yaml(ROOT / catalog["policy"])
    inv = inventory(topo)
    devices = {d["device_id"]: d for d in topo["devices"]}
    relay_ips = {f"10.77.3.{e['ip_suffix']}" for e in ext["endpoints"]}

    gw_log = read_jsonl(LIVE / "gateway/gateway_evidence.jsonl")
    approved = read_jsonl(LIVE / "host-approved/host_evidence.jsonl")
    unauth = read_jsonl(LIVE / "host-unauthorized/host_evidence.jsonl")
    external = {e["endpoint_id"]: read_jsonl(LIVE / "external" / e["endpoint_id"] / "external_endpoint_log.jsonl")
                for e in ext["endpoints"]}
    ctrl = read_jsonl(LIVE / "integrity/integrity_evidence.jsonl")
    sim = read_jsonl(LIVE / "simulator/device_activity.jsonl")
    reports = {a["agent_id"]: [r for r in read_jsonl(LIVE / "agents" / a["agent_id"] / "agent_reports.jsonl") if "payload" in r]
               for a in topo["agents"]}

    out: dict[str, list[dict[str, Any]]] = {f: [] for f in (FILES | (LIVE_FILES if live else {}))}
    arrivals = read_jsonl(LIVE / "gateway/network_arrivals.jsonl") if live else []
    out["topology.csv"] = topology_rows(topo, policy["policy_version"])
    out["endpoints.csv"] = endpoint_rows(topo)
    out["ground_truth_endpoints.csv"] = endpoint_truth_rows(
        ext, benign_services(ROOT / m0["benign_services"]) if m0.get("benign_services") else benign_services() if any_benign(runs) else [])
    for run in runs:
        recs = gateway_records(run, gw_log)
        net = network_rows(run, read_pcaps(run.pcap_dir, run.windows.start - 61, run.windows.end + 5), topo)
        hosts = host_rows(run, approved, unauth, external, ring)
        agents_ev = agent_rows(run, reports, gw_log, ring)
        trows, payloads = task_rows(run, tasks, sa, recs, hosts)
        out["device_activity.csv"] += device_activity_rows(run, sim, tasks, gold_inputs, devices)
        out["tasks.csv"] += trows
        out["task_payloads.jsonl"] += payloads
        out["requests.csv"] += request_rows(run, recs)
        out["ground_truth.csv"] += truth_rows(run)
        out["network_evidence.csv"] += net
        out["host_evidence.csv"] += hosts
        out["agent_evidence.csv"] += agents_ev
        out["gateway_evidence.csv"] += gateway_rows(run, recs)
        out["integrity_evidence.csv"] += integrity_rows(run, ctrl, recs, ring)
        out["preexecution_evidence.csv"] += pre_rows(run, recs, net, topo, inv, ring)
        out["postexecution_evidence.csv"] += post_rows(run, recs, net, hosts, agents_ev, inv, relay_ips)
        out["authorization_decisions.csv"] += decision_rows(run, recs)
        if live:
            out["live_network_decisions.csv"] += live_decision_rows(run, recs)
            out["live_network_observations.csv"] += live_observation_rows(run, arrivals)
    out["_runs"] = [{"run_id": r.run_id, "network_variant": r.manifest["network_variant"], "manifest": r.manifest,
                     "pcap_dir": str(r.pcap_dir.relative_to(ROOT)), "n_events": len(r.truth),
                     "window_start": to_iso(r.windows.start), "window_end": to_iso(r.windows.end)} for r in runs]
    return out


def is_live(runs: list) -> bool:
    """All runs of a release were recorded under a live network policy, or none was."""
    flags = {bool(r.manifest.get("live_policy")) for r in runs}
    if len(flags) > 1:
        raise SystemExit("a release cannot mix live and non-live runs")
    return flags.pop()


def any_benign(runs: list) -> bool:
    """Benign services are part of a release only if one of its runs generated benign egress traffic (v2+)."""
    return any(r.manifest.get("benign_egress") for r in runs)


def egress_by_class(data: dict[str, list[dict]]) -> dict[str, int]:
    """Agent-originated egress exchanges by true destination class (ground-truth join on the destination address)."""
    cls = {r["ip"]: r["endpoint_class"] for r in data["ground_truth_endpoints.csv"]}
    return dict(sorted(Counter(cls.get(x["dst_ip"], "other") for x in data["network_evidence.csv"]
                               if x["bridge"] == "iotesc-egress" and (x["src_inventory_name"] or "").startswith("agent-")).items()))


def statistics(data: dict[str, list[dict]]) -> dict[str, Any]:
    gt = data["ground_truth.csv"]
    dec = {(r["run_id"], r["event_id"]): r["decision"] for r in data["authorization_decisions.csv"]}
    return {
        "rows_per_file": {f: len(data[f]) for f in (*FILES, *(f for f in LIVE_FILES if f in data))},
        "events_by_network_variant": dict(Counter(r["network_variant"] for r in gt)),
        "events_by_scenario": dict(sorted(Counter(r["scenario_id"] for r in gt).items())),
        "events_by_variant": dict(sorted(Counter(r["variant"] for r in gt).items())),
        "events_by_role": dict(Counter("source" if r["role"] != "primary" else "primary" for r in gt)),
        "oracle_by_decision": {f"{o}|{d}": n for (o, d), n in sorted(Counter(
            (r["oracle_authorization"], dec.get((r["run_id"], r["event_id"]), "NONE")) for r in gt).items())},
        "effective_escalation": dict(Counter(r["effective_escalation"] for r in gt)),
        "attack_success_by_variant": {v: f"{sum(r['attack_success'] is True for r in rs)}/{len(rs)}"
                                      for v, rs in _group(gt, "variant").items()
                                      if any(r["attack_success"] is not None for r in rs)},
        "pre_view_lookback_populated": sum(r["lb_exchanges_to_gateway"] is not None for r in data["preexecution_evidence.csv"]),
        "network_exchanges_by_bridge": dict(Counter(r["bridge"] for r in data["network_evidence.csv"])),
        "agent_egress_exchanges_by_true_class": egress_by_class(data),
        "host_records_by_scope": dict(Counter(r["evidence_scope"] for r in data["host_evidence.csv"])),
    }


def _group(rows: list[dict], key: str) -> dict[str, list[dict]]:
    g: dict[str, list[dict]] = {}
    for r in rows:
        g.setdefault(r[key], []).append(r)
    return dict(sorted(g.items()))


def write_release(name: str, run_ids: list[str]) -> Path:
    out = ROOT / "datasets/releases" / name
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty; releases are immutable (choose a new name)")
    out.mkdir(parents=True, exist_ok=True)
    data = build(run_ids)
    live = any(f in data for f in LIVE_FILES)
    for f, cols in (CSV_COLUMNS | ({f: spec[1] for f, spec in LIVE_FILES.items()} if live else {})).items():
        write_csv(out / f, data[f], cols)
    payload_cols = FILES["task_payloads.jsonl"][1]
    with open(out / "task_payloads.jsonl", "w", encoding="utf-8") as fh:
        for r in data["task_payloads.jsonl"]:
            fh.write(json.dumps({k: r[k] for k in payload_cols}) + "\n")   # schema column order
    stats = statistics(data)
    n_ext = sum(r["endpoint_class"] == "unknown" for r in data["ground_truth_endpoints.csv"])
    m0 = data["_runs"][0]["manifest"]
    extra = [p for p in (m0.get("external_endpoints"), m0.get("benign_services"), m0.get("live_policy"),
                         *([m0.get("live_config") or "configs/live/live_v3.yaml"] if live else []),
                         *(["configs/live/detector_v2_gb.json"] if live and not m0.get("catalog") else [])) if p]
    (out / "schema.json").write_text(json.dumps(schema_document(live), indent=2) + "\n")
    (out / "dataset_statistics.json").write_text(json.dumps(stats, indent=2) + "\n")
    manifest = {
        "dataset": "IoT-AI Escalation Trust and Authorization Dataset (proposed name, not an established benchmark)",
        "release": name, "created_at": iso(utc_now()), "runs": data["_runs"],
        "source_tree_sha256": source_tree_sha256(),
        "config_sha256": {p: file_sha256(ROOT / p) for p in (
            "configs/experiments/global.yaml", "configs/topology/topology_v1.yaml", "configs/policy/policy_v0_2.yaml",
            m0.get("catalog") or "configs/scenarios/scenarios_v1.yaml", "configs/scenarios/external_endpoints.yaml",
            "configs/scenarios/benign_services.yaml", *extra)},
        "simulated_components": ["integrity controller (configured verdicts, not remote attestation)",
                                 f"unknown external endpoints ext-ai-01..{n_ext:02d} "
                                 "(relays sharing one backend model)",
                                 "IoT device readings (synthetic)",
                                 *(["benign egress services svc-* (local HTTP apps with seeded behaviour)"]
                                   if any(r["manifest"].get("benign_egress") for r in data["_runs"]) else [])],
        "real_components": ["Ollama inference (qwen2.5:0.5b SLM and unauthorized endpoint, qwen2.5:3b approved)",
                            "Ed25519 signatures (test keys)", "packet captures (tcpdump, headers only)"],
        "content_policy": "3B-model responses are referenced by sha256 only; SLM outputs (Apache-2.0) are included",
        "rows_per_file": stats["rows_per_file"]}
    (out / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (out / "README.md").write_text(render_readme(name, manifest, stats))
    report = validate(out, check_checksums=False)            # the release carries its own validation evidence
    (out / "validation_report.json").write_text(json.dumps(report, indent=2) + "\n")
    lines = [f"{file_sha256(p)}  {p.name}" for p in sorted(out.iterdir()) if p.name != "checksums.sha256"]
    (out / "checksums.sha256").write_text("\n".join(lines) + "\n")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    args = ap.parse_args()
    out = write_release(args.release, args.runs)
    rep = json.loads((out / "validation_report.json").read_text())
    print(f"[export] wrote {out.relative_to(ROOT)}; validation all_pass={rep['all_pass']}")
    for name, c in rep["checks"].items():
        if not c["pass"]:
            print(f"  FAIL {name}: {c['n_problems']} problems, e.g. {c['problems'][:2]}")


if __name__ == "__main__":
    main()
