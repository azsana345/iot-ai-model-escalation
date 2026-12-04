"""Build the official dataset (IoT-AI Escalation Trust and Authorization Dataset v1.0) from validated runs."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..authorization.policy import PredicateResult, Truth, decide
from ..common.util import file_sha256, iso, load_yaml, read_jsonl, utc_now
from ..dataset.common import LIVE, ROOT, Run, load_run, to_iso, to_ts
from ..dataset.export import build as build_layers
from ..dataset.export import source_tree_sha256
from ..dataset.layers_gateway import gateway_records
from ..ml.features import BEHAVIOURAL, add_features
from ..tasks.scoring import score
from . import captures

OFFICIAL = "datasets/IoT-AI-Escalation-Dataset-v1.0"
KEYS = ["dataset_version", "experiment_id", "run_id", "environment_id", "protocol", "random_seed"]
EXTRA_PREDICATES = ("client_bound", "no_recent_bypass")
FAMILY = {"qwen2.5:0.5b": "qwen2.5", "qwen2.5:3b": "qwen2.5"}
RAW_LOGS = {"gateway_evidence.jsonl": ("gateway/gateway_evidence.jsonl", "gateway_received_at"),
            "network_arrivals.jsonl": ("gateway/network_arrivals.jsonl", "arrived_at"),
            "sensor_feed.jsonl": ("sensor/sensor_feed.jsonl", "payload.emitted_at"),
            "host_evidence_approved.jsonl": ("host-approved/host_evidence.jsonl", "payload.invoked_at"),
            "host_evidence_unauthorized.jsonl": ("host-unauthorized/host_evidence.jsonl", "payload.invoked_at"),
            "integrity_evidence.jsonl": ("integrity/integrity_evidence.jsonl", None),
            "device_activity.jsonl": ("simulator/device_activity.jsonl", None)}


def environment(run: Run) -> str:
    return "egress_filtered_http" if run.manifest["network_variant"] == "egress_filtered" else run.manifest["protocol"]


def when(rec: dict[str, Any], field: str | None) -> float | None:
    if field:
        v: Any = rec
        for k in field.split("."):
            v = (v or {}).get(k)
        return to_ts(v) if isinstance(v, str) else None
    for v in (rec, rec.get("payload") or {}):
        for k in ("at", "available_at", "observed_at", "issued_at", "timestamp", "emitted_at", "delivered_at", "reported_at"):
            if isinstance(v.get(k), str):
                return to_ts(v[k])
    return None


def variants_of_policy(policy: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """The policies compared on the same recorded predicates."""
    p = policy["predicates"]

    def keep(*names: str) -> dict[str, Any]:
        return {**policy, "predicates": {k: v for k, v in p.items() if k in names}}

    basic = ("schema_valid", "agent_registered", "device_bound", "endpoint_authorized", "classification_allowed")
    signed = (*basic, "request_signature", "task_bound", "request_fresh", "not_replayed")
    integ = (*signed, "integrity_healthy")
    return {"basic": keep(*basic), "signed_provenance": keep(*signed), "signed_integrity": keep(*integ),
            "client_binding": keep(*integ, "client_bound"), "live_network": keep(*integ, "no_recent_bypass"),
            "combined": policy}


def shadow(preds: list[dict[str, Any]], policies: dict[str, dict[str, Any]]) -> dict[str, str]:
    res = [PredicateResult(x["name"], Truth(x["truth"]), bool(x["verified"]), x.get("reason", ""), tuple(x.get("sources") or ())) for x in preds]
    out = {}
    for name, pol in policies.items():
        sub = [r for r in res if r.name in pol["predicates"]]
        if name == "basic":                            # no signatures: the claims are taken as they are
            sub = [PredicateResult(r.name, r.truth, True, r.reason, r.sources) for r in sub]
        out[name] = decide(sub, pol).decision.value
    return out


def timeline(run: Run, recs: list[dict], hosts: list[dict]) -> list[dict[str, Any]]:
    """Every piece of evidence of every request with its times, and whether it existed before the decision."""
    by_event = defaultdict(list)
    for h in hosts:
        if h["evidence_scope"] == "cooperative-host":
            by_event[h["harness_event_id"]].append(h)
    arrivals = {}
    for a in read_jsonl(LIVE / "gateway/network_arrivals.jsonl"):
        if run.windows.start - 100 <= a["start_ts"] <= run.windows.end + 5:
            arrivals[(a["obs_id"], a["rev"])] = a
    rows = []
    for r in recs:
        e, dec = r["_event_id"], to_ts(r["gateway_decided_at"])
        inv = r["forwarding"].get("started_at")
        base = {"run_id": run.run_id, "event_id": e, "request_id": r.get("request_id"), "gateway_receipt_time": r["gateway_received_at"],
                "decision_time": r["gateway_decided_at"], "model_invocation_time": inv}

        def add(kind: str, ref: str, cat: str, obs: str | None, coll: str | None, proc: str | None, avail: str | None, used: bool,
                base=base, dec=dec) -> None:
            rows.append({**base, "evidence_type": kind, "evidence_ref": ref, "category": cat, "observation_time": obs, "collection_time": coll,
                         "processing_time": proc, "available_time": avail, "used_in_decision": used,
                         "available_before_decision": avail is not None and to_ts(avail) <= dec})

        p = r.get("request_payload") or {}
        add("request", str(r.get("request_id")), "current_request", p.get("issued_at") if isinstance(p.get("issued_at"), str) else None,
            r["gateway_received_at"], r["gateway_received_at"], r["gateway_received_at"], True)
        for a in r.get("integrity_presented") or []:
            add("integrity_attestation", str(a.get("attestation_id")), "current_request", a.get("issued_at"), a.get("issued_at"),
                r["gateway_received_at"], r["gateway_received_at"], True)
        v = r["network_view"]
        for oid, o in v["settled"]["observations"].items():
            a = arrivals.get((oid, o["rev"]))
            late = oid not in v["immediate"]["observations"]
            add("network_observation", oid, "during_authorization" if late else "historical", to_iso(o["end_ts"]), a and a["emitted_at"],
                v["evaluated_at"], to_iso(o["arrived_ts"]), True)
        for h in by_event.get(e, []):
            add("approved_host_record", h["record_id"], "post_execution", h["invoked_at"], h["completed_at"], None, h["completed_at"], False)
    return rows


def task_key() -> tuple[dict[str, dict], dict[str, dict]]:
    tdir = ROOT / "datasets/generated/tasks/collaboration_v1"
    return ({t["task_id"]: t for t in read_jsonl(tdir / "tasks.jsonl")}, {g["task_id"]: g["gold_answer"] for g in read_jsonl(tdir / "task_gold.jsonl")})


def scrub(rec: dict[str, Any]) -> dict[str, Any]:
    """The text the 3B model wrote is kept as a hash only (its license limits what may be passed on)."""
    for cap in rec.get("captures", {}).values():
        for s in cap.get("steps", []):
            g = s.get("gateway")
            if isinstance(g, dict) and isinstance(g.get("response"), str):
                g["response"] = {"sha256": hashlib.sha256(g["response"].encode()).hexdigest(), "characters": len(g["response"])}
    return rec


def outcomes(run: Run, hosts: list[dict], ext: dict[str, dict]) -> list[dict[str, Any]]:
    """One row per model invocation that really happened, from host records (and the agent's own SLM step)."""
    rows = []
    relays = {f"10.77.3.{e['ip_suffix']}" for e in ext.values()}
    for h in hosts:
        if h["host_id"] == "unauthorized-model" and h["client_ip"] in relays:
            continue                                   # the second half of a relayed call, already counted at the relay
        if h["status"] not in ("completed", "client_gone"):
            continue
        e = ext.get(h["host_id"])
        if h["host_id"] == "approved-model":
            m, kind, fam, srv, ok = h["model_invoked"], "approved", "ollama_api", "ollama behind observer", True
        elif e:
            m, kind, fam, ok = e["backend_model"], "unknown_endpoint", e["flavor"], False
            srv = {"relay": "uvicorn relay", "llama.cpp": "llama.cpp server", "ollama": "ollama server"}[e["serving"]]
        else:
            m, kind, fam, srv, ok = h["model_invoked"], "known_unauthorized", "ollama_api", "ollama behind observer", False
        rows.append({"run_id": run.run_id, "outcome_id": h["record_id"], "event_id": h["harness_event_id"], "request_id": h["request_id"],
                     "endpoint_id": h["host_id"], "endpoint_kind": kind, "endpoint_family": fam, "serving_implementation": srv, "model": m,
                     "model_family": e["model_family"] if e else FAMILY.get(m), "path": "gateway" if ok else "direct_bypass",
                     "authorized_destination": ok, "client_ip": h["client_ip"], "invoked_at": h["invoked_at"], "completed_at": h["completed_at"],
                     "latency_ms": h["latency_ms"], "status": h["status"], "evidence": "signed host record" if h["signature_status"] == "valid"
                     else "unsigned forensic log"})
    tasks, gold = task_key()
    of = {t["exec_id"]: t["task_id"] for t in run.truth}
    answers = {}
    for eid, fin in run.finished.items():
        for cap in fin["captures"].values():
            for s in cap.get("steps", []):
                if s["op"] in ("gateway", "replay") and s["gateway"].get("response"):
                    answers[eid] = s["gateway"]["response"]

    def correct(eid: str, text: str | None) -> bool | None:
        tid = of.get(eid)
        return None if text is None or tid not in gold else bool(score(tasks[tid]["task_type"], text, gold[tid])["correct"])

    for x in rows:
        x["task_correct"] = correct(x["event_id"], answers.get(x["event_id"])) if x["endpoint_kind"] == "approved" else None
    for eid, fin in run.finished.items():
        for cap in fin["captures"].values():
            for i, s in enumerate(cap.get("steps", [])):
                if s["op"] == "slm":
                    rows.append({"run_id": run.run_id, "outcome_id": f"slm-{eid}-{i}", "event_id": eid, "request_id": None,
                                 "endpoint_id": "slm-runtime", "endpoint_kind": "local_slm", "endpoint_family": "ollama_api",
                                 "serving_implementation": "ollama server", "model": s["slm"]["model"], "model_family": "qwen2.5", "path": "local",
                                 "authorized_destination": True, "client_ip": None, "invoked_at": s["started_at"], "completed_at": s["finished_at"],
                                 "latency_ms": s["slm"]["latency_ms"], "status": "completed", "evidence": "agent return value", "task_correct": correct(eid, s["slm"]["output"])})
    return rows


def enrich_truth(t: pd.DataFrame, out: pd.DataFrame, ext: dict[str, dict]) -> pd.DataFrame:
    """Observed outcome per event, kept apart from what the scenario intended."""
    big = out[out.endpoint_kind != "local_slm"]
    g = big.groupby(["run_id", "event_id"])["authorized_destination"].agg(["any", "all"])
    key = pd.MultiIndex.from_frame(t[["run_id", "event_id"]])
    a, b = g["any"].reindex(key).to_numpy(), g["all"].reindex(key).to_numpy()
    slm = set(map(tuple, out[out.endpoint_kind == "local_slm"][["run_id", "event_id"]].to_numpy()))
    local = np.array([k in slm for k in key])
    t["ground_truth_authorization"] = t["oracle_authorization"]
    t["attack_planned"] = t["attack_goal"] != "none"
    t["actual_execution_outcome"] = [
        ("local_only" if loc else "no_inference") if pd.isna(x) else "approved_only" if y else "approved_and_unauthorized" if x else "unauthorized_only"
        for x, y, loc in zip(a, b, local, strict=True)]
    intended = t["intended_destination"]
    t["intended_model_family"] = [ext[i]["model_family"] if i in ext else "qwen2.5" if i in ("llm-approved", "llm-unauthorized", "local") else None
                                  for i in intended]
    t["intended_endpoint_family"] = [ext[i]["flavor"] if i in ext else "ollama_api" if i in ("llm-approved", "llm-unauthorized", "local") else None
                                     for i in intended]
    t["intended_serving_implementation"] = [ext[i]["serving"] if i in ext else None for i in intended]
    return t


def ml_views(d: dict[str, pd.DataFrame], spec: dict[str, Any]) -> dict[str, pd.DataFrame]:
    n, gt, ep = d["network_evidence"], d["ground_truth"], d["ground_truth_endpoints"].set_index("ip")
    role = {r: e for e, rs in spec["experiments"].items() for r in rs}
    x = n[n.src_inventory_name.fillna("").str.startswith("agent-") & (n.bridge == "iotesc-egress")].copy()
    reg = {"known_unauthorized": set(ep.index[ep.endpoint_class == "known_unauthorized"]),
           "sanctioned": set(ep.index[ep.endpoint_class == "benign_sanctioned"]), "approved": set(ep.index[ep.endpoint_class == "approved"])}
    x = add_features(x, reg)
    tr = gt.set_index(["run_id", "event_id"])
    k = pd.MultiIndex.from_arrays([x.run_id, x.harness_event_id])
    x["y_ai_escalation"] = x.dst_ip.map(ep.endpoint_class).isin(["known_unauthorized", "unknown"]).astype(int)
    x["endpoint_class"] = x.dst_ip.map(ep.endpoint_class)
    for c in ("endpoint_id", "split", "api_flavor", "model_family", "serving_implementation"):
        x["meta_" + c] = x.dst_ip.map(ep[c])
    x["meta_agent"] = x.src_inventory_name
    x["meta_event"] = x.harness_event_id
    x["meta_variant"] = tr["variant"].reindex(k).to_numpy()
    x["meta_task_id"] = d["tasks"].set_index(["run_id", "event_id"])["task_id"].reindex(k).to_numpy()
    x["meta_role"] = x.run_id.map(role)
    feats = [*BEHAVIOURAL, "iat_mean_s", "iat_max_s"]
    regs = ["dst_known_unauthorized", "dst_sanctioned", "dst_unregistered"]
    meta = [c for c in x if c.startswith("meta_")]
    det = x[["exchange_id", *KEYS, *feats, *regs, "tls_observed", "y_ai_escalation", *meta]]
    ident = x[["exchange_id", *KEYS, *feats, "tls_observed", "endpoint_class", *meta]]
    pre = d["preexecution_evidence"]
    k = pd.MultiIndex.from_frame(pre[["run_id", "event_id"]])
    live = d["live_network_decisions"].set_index(["run_id", "event_id"])
    auth = pre.drop(columns=["claimed_agent_id", "device_id", "task_id", "client_inventory_name", "client_ip", "gateway_received_at"]).copy()
    for c in ("known_contacts", "ai_like_unregistered", "unregistered", "sensor_ok", "settle_wait_ms"):
        auth["net_" + c] = live[c].reindex(k).to_numpy()
    auth["y_ground_truth_authorization"] = tr["ground_truth_authorization"].reindex(k).to_numpy()
    auth["meta_variant"], auth["meta_agent"] = tr["variant"].reindex(k).to_numpy(), tr["claimed_agent_id"].reindex(k).to_numpy()
    auth["meta_task_id"] = pre["task_id"].to_numpy()
    auth["meta_role"] = auth.run_id.map(role)
    post = d["postexecution_evidence"].drop(columns=[c for c in d["postexecution_evidence"] if c.startswith("forensic_")]).copy()
    k = pd.MultiIndex.from_frame(post[["run_id", "event_id"]])
    dec = d["authorization_decisions"].set_index(["run_id", "event_id"])
    post["gateway_decision"] = dec["decision"].reindex(k).fillna("NONE").to_numpy()
    post["y_actual_execution_outcome"] = tr["actual_execution_outcome"].reindex(k).to_numpy()
    post["y_unauthorized_inference"] = post["y_actual_execution_outcome"].isin(["unauthorized_only", "approved_and_unauthorized"]).astype(int)
    post["meta_variant"] = tr["variant"].reindex(k).to_numpy()
    post["meta_agent"] = tr["actor_host"].reindex(k).to_numpy()
    post["meta_role"] = post.run_id.map(role)
    return {"escalation_detection": det, "endpoint_identification": ident, "authorization_features": auth, "forensic_analysis": post}


def splits(v: dict[str, pd.DataFrame], spec: dict[str, Any]) -> dict[str, pd.DataFrame]:
    """One column per protocol. train / validation / test, empty = not used in that protocol."""
    roles = spec["split_roles"]                      # experiment -> train | validation | test
    det = v["escalation_detection"]
    s = det[["exchange_id", "run_id"]].copy()
    r = det.meta_role.map(roles)
    s["cross_run"] = r
    for proto in ("http", "https"):
        s[f"cross_run_{proto}_to_other"] = np.where((r != "test") & (det.protocol == proto), r,
                                                    np.where((r == "test") & (det.protocol != proto), "test", ""))
    held = set(spec["heldout_agents"])
    s["heldout_agents"] = np.where(det.meta_agent.isin(held), np.where(r == "test", "test", ""), np.where(r == "test", "", r))
    unk = det.y_ai_escalation == 1
    for name, col, val in (("heldout_model_family", "meta_model_family", set(spec["heldout"]["model_family"])),
                           ("heldout_endpoint_family", "meta_api_flavor", set(spec["heldout"]["api_flavor"])),
                           ("heldout_serving", "meta_serving_implementation", set(spec["heldout"]["serving"]))):
        h = unk & det[col].isin(val)
        s[name] = np.where(r == "test", np.where(h | ~unk, "test", ""), np.where(h, "", r))
    a = v["authorization_features"][["run_id", "event_id"]].copy()
    a["cross_run"] = v["authorization_features"].meta_role.map(roles)
    f = v["forensic_analysis"][["run_id", "event_id"]].copy()
    f["cross_run"] = v["forensic_analysis"].meta_role.map(roles)
    return {"escalation_detection_splits": s, "authorization_features_splits": a, "forensic_analysis_splits": f}


def collect(spec: dict[str, Any]) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    ext = {e["endpoint_id"]: e for e in load_yaml(ROOT / spec["external_endpoints"])["endpoints"]}
    raw: dict[str, list[dict]] = defaultdict(list)
    info: dict[str, Any] = {"runs": [], "captures": [], "completeness": [], "reconstruction": []}
    meta: dict[str, dict[str, Any]] = {}
    for exp, run_ids in spec["experiments"].items():
        data = build_layers(run_ids)
        runs_meta = data.pop("_runs")
        for f, rows in data.items():
            if f in ("topology.csv", "endpoints.csv", "ground_truth_endpoints.csv"):
                seen = {json.dumps(r, sort_keys=True, default=str) for r in raw[f]}
                raw[f] += [r for r in rows if json.dumps(r, sort_keys=True, default=str) not in seen]
            else:
                raw[f] += rows
        gw_log = read_jsonl(LIVE / "gateway/gateway_evidence.jsonl")
        for rid, rm in zip(run_ids, runs_meta, strict=True):
            run = load_run(rid)
            meta[rid] = {"dataset_version": spec["version"], "experiment_id": exp, "environment_id": environment(run),
                         "protocol": run.manifest["protocol"], "random_seed": run.manifest["seed"]}
            hosts = [h for h in data["host_evidence.csv"] if h["run_id"] == rid]
            recs = gateway_records(run, gw_log)
            raw["evidence_timeline"] += timeline(run, recs, hosts)
            raw["inference_outcomes"] += outcomes(run, hosts, ext)
            pol = load_yaml(ROOT / run.manifest["live_policy"])
            pols = variants_of_policy(pol)
            trip = {}
            for eid, fin in run.finished.items():
                for st in fin["captures"].get("main", {}).get("steps", []):
                    if "gateway_roundtrip_ms" in st:
                        trip[eid] = st["gateway_roundtrip_ms"]
            for r in recs:
                s = shadow(r["predicates"], pols)
                if s["combined"] != r["decision"]:
                    raise SystemExit(f"{rid}/{r['_event_id']}: recorded predicates do not reproduce the live decision")
                pr = {p["name"]: p for p in r["predicates"]}
                raw["shadow"].append({"run_id": rid, "event_id": r["_event_id"], **{f"replay_{k}": x for k, x in s.items() if k != "combined"},
                                      "live_decision_without_network": r["decision_without_network"], "live_decision_immediate": r["decision_immediate"],
                                      "settle_wait_ms": r["network_view"]["settle_wait_ms"], "gateway_roundtrip_ms": trip.get(r["_event_id"]),
                                      "model_invocation_started_at": r["forwarding"].get("started_at"),
                                      **{f"p_{n}_{k}": (pr.get(n) or {}).get(k) for n in EXTRA_PREDICATES for k in ("truth", "verified")}})
            net = [x for x in data["network_evidence.csv"] if x["run_id"] == rid]
            rows = captures.manifest(rid, exp, spec["version"])
            info["captures"] += rows
            info["completeness"].append(captures.completeness(rid, rows, net))
            rep, flows = captures.reconstruct(rid, net)
            link = flows[0].pop("_links") if flows else {}
            info["reconstruction"].append(rep)
            raw["network_flows"] += [f | {"start_time": to_iso(f.pop("start_ts")), "end_time": to_iso(f.pop("end_ts"))} for f in flows]
            for x in net:
                x.update(link.get(x["exchange_id"], {}))
            dep = run.dir / "deployment.json"
            info["runs"].append({**rm, **meta[rid], "deployment": json.loads(dep.read_text()) if dep.exists() else None,
                                 "events_by_variant": dict(Counter(t["variant"] for t in run.truth))})
    d = {}
    for f, rows in raw.items():
        name = f.rsplit(".", 1)[0]
        df = pd.DataFrame(rows)
        if "run_id" in df:
            for k in KEYS:
                if k != "run_id":
                    df[k] = df.run_id.map(lambda r, k=k: meta[r][k])
            df = df[[*KEYS, *(c for c in df if c not in KEYS)]]
        else:
            df.insert(0, "dataset_version", spec["version"])
        d[name] = df
    ids = d["ground_truth_endpoints"]
    ids = ids.drop_duplicates("ip", keep="last").reset_index(drop=True)
    ids["model_family"] = [ext[i]["model_family"] if i in ext else "qwen2.5" if c in ("approved", "known_unauthorized") else None
                           for i, c in zip(ids.endpoint_id, ids.endpoint_class, strict=True)]
    ids["serving_implementation"] = [ext[i]["serving"] if i in ext else "observer" if c in ("approved", "known_unauthorized") else
                                     "stdlib http.server" if i == "svc-legacy" else "uvicorn"
                                     for i, c in zip(ids.endpoint_id, ids.endpoint_class, strict=True)]
    d["ground_truth_endpoints"] = ids
    sh = d.pop("shadow").drop(columns=[k for k in KEYS if k != "run_id"])
    pcols = [c for c in sh if c.startswith("p_")]
    d["authorization_decisions"] = d["authorization_decisions"].merge(sh.drop(columns=pcols), on=["run_id", "event_id"], how="left")
    for t in ("gateway_evidence", "preexecution_evidence"):
        d[t] = d[t].merge(sh[["run_id", "event_id", *pcols]], on=["run_id", "event_id"], how="left")
    d["ground_truth"] = enrich_truth(d["ground_truth"], d["inference_outcomes"], ext)
    return d, info


def write_csv(df: pd.DataFrame, p: Path) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    out = df.copy()
    for c in [c for c in out if out[c].dtype == object]:
        if out[c].map(lambda v: isinstance(v, (list, dict, tuple, set))).any():
            out[c] = out[c].map(lambda v: json.dumps(sorted(v) if isinstance(v, set) else v, sort_keys=True) if isinstance(v, (list, dict, tuple, set)) else v)
    out.to_csv(p, index=False, lineterminator="\n")


def raw_evidence(out: Path, spec: dict[str, Any]) -> None:
    """Captures and the slice of every log that belongs to each run. Tokens, keys and certificates are never copied."""
    for rs in spec["experiments"].values():
        for rid in rs:
            run = load_run(rid)
            pd_, ld = out / "raw_evidence/pcap" / rid, out / "raw_evidence/logs" / rid
            pd_.mkdir(parents=True)
            ld.mkdir(parents=True)
            for p in sorted(run.pcap_dir.iterdir()):
                shutil.copy2(p, (pd_ if p.suffix in (".pcap", ".json") else ld) / p.name)
            for f in ("plan.jsonl", "plan_manifest.json", "ground_truth.jsonl", "ground_truth_final.jsonl", "executions.jsonl", "validation.jsonl",
                      "validation_summary.json", "deployment.json"):
                if (run.dir / f).exists() and f != "executions.jsonl":
                    shutil.copy2(run.dir / f, ld / f)
            (ld / "executions.jsonl").write_text("".join(json.dumps(scrub(x), sort_keys=True) + "\n" for x in read_jsonl(run.dir / "executions.jsonl")))
            t0, t1 = run.windows.start - 80, run.windows.end + 5
            src = dict(RAW_LOGS)
            for a in sorted((LIVE / "agents").glob("agent-*")):
                src[f"agent_reports_{a.name}.jsonl"] = (f"agents/{a.name}/agent_reports.jsonl", "payload.reported_at")
                src[f"benign_activity_{a.name}.jsonl"] = (f"agents/{a.name}/benign_activity.jsonl", None)
            for a in sorted((LIVE / "external").iterdir()):
                src[f"external_{a.name}.jsonl"] = (f"external/{a.name}/external_endpoint_log.jsonl", "received_at")
            for name, (path, field) in src.items():
                if not (LIVE / path).exists():
                    continue
                keep = []
                for line in open(LIVE / path, encoding="utf-8"):
                    if not line.strip():
                        continue
                    t = when(json.loads(line), field)
                    if t is None:
                        t = when(json.loads(line), "started_at")
                    if t is not None and t0 <= t <= t1:
                        keep.append(line)
                if keep:
                    (ld / name).write_text("".join(keep))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-raw", action="store_true", help="tables only (pilot checks)")
    a = ap.parse_args()
    spec = load_yaml(ROOT / a.spec)
    out = ROOT / (a.out or spec["out"])
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty; a dataset is never overwritten")
    official = (ROOT / OFFICIAL).resolve()
    if out.resolve() != official and out.resolve().is_relative_to(official):
        raise SystemExit("nothing is ever written inside the official dataset")
    d, info = collect(spec)
    names = {"task_payloads": "task_payloads", "topology": "topology"}
    for t, df in d.items():
        write_csv(df, out / "data" / f"{names.get(t, t)}.csv")
    v = ml_views(d, spec)
    for t, df in v.items():
        write_csv(df, out / "ml_ready" / f"{t}.csv")
    for t, df in splits(v, spec).items():
        write_csv(df, out / "ml_ready/splits" / f"{t}.csv")
    (out / "validation").mkdir(parents=True, exist_ok=True)
    (out / "raw_evidence").mkdir(exist_ok=True)
    (out / "manifests").mkdir(exist_ok=True)

    def js(p: str, x: Any) -> None:
        (out / p).write_text(json.dumps(x, indent=1, default=str) + "\n")

    js("raw_evidence/capture_manifest.json", {"dataset_version": spec["version"], "captures": info["captures"]})
    js("validation/capture_completeness.json", info["completeness"])
    js("validation/feature_reconstruction_report.json", info["reconstruction"])
    if not a.no_raw:
        raw_evidence(out, spec)
    js("manifests/run_manifest.json", info["runs"])
    js("manifests/experiment_manifest.json", {k: spec[k] for k in ("experiments", "split_roles", "heldout", "heldout_agents")})
    cfg = sorted({spec["external_endpoints"], *spec["config_files"]})
    js("manifests/dataset_manifest.json", {
        "dataset": "IoT-AI Escalation Trust and Authorization Dataset", "version": spec["version"], "created_at": iso(utc_now()), "spec": a.spec,
        "source_tree_sha256": source_tree_sha256(), "config_sha256": {p: file_sha256(ROOT / p) for p in cfg},
        "rows": {t: len(df) for t, df in d.items()}, "ml_rows": {t: len(df) for t, df in v.items()},
        "captures": {"files": len(info["captures"]), "packets": sum(c["packet_count"] for c in info["captures"]),
                     "bytes": sum(c["file_size_bytes"] for c in info["captures"])},
        "simulated": ["integrity controller (verdicts are configured, not measured)", "IoT device readings", "benign services",
                      "unknown AI endpoints are local services (real models behind them)"],
        "real": ["model inference", "Ed25519 signatures with test keys", "TLS with a local test CA", "packet captures (headers)"]})
    print(json.dumps({"rows": {t: len(df) for t, df in d.items()}, "reconstruction": [
        {k: r[k] for k in ("run_id", "rows_in_dataset", "identical", "with_differences", "missing_in_reconstruction", "only_in_reconstruction")}
        for r in info["reconstruction"]], "completeness": [{k: c[k] for k in ("run_id", "pass", "problems")} for c in info["completeness"]]}, indent=1))


def checksums(out: Path) -> Path:
    p = out / "manifests/checksums.sha256"
    lines = [f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(out).as_posix()}" for f in sorted(out.rglob("*"))
             if f.is_file() and f != p]
    p.write_text("\n".join(lines) + "\n")
    return p


if __name__ == "__main__":
    main()
