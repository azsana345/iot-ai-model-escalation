"""Validate the official dataset and write validation/dataset_validation_report.json and validation/ground_truth_audit.csv."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import pandas as pd

from ..common.util import load_yaml
from ..dataset.common import ROOT

KEYS = {"ground_truth": ["run_id", "event_id"], "requests": ["run_id", "event_id"], "gateway_evidence": ["run_id", "event_id"],
        "authorization_decisions": ["run_id", "event_id"], "preexecution_evidence": ["run_id", "event_id"],
        "postexecution_evidence": ["run_id", "event_id"], "tasks": ["run_id", "event_id"], "live_network_decisions": ["run_id", "event_id"],
        "network_evidence": ["exchange_id"], "network_flows": ["flow_id"], "host_evidence": ["record_id"], "agent_evidence": ["report_id"],
        "device_activity": ["activity_id"], "inference_outcomes": ["outcome_id"], "live_network_observations": ["run_id", "obs_id", "rev"],
        "topology": ["device_id"], "endpoints": ["endpoint_id"], "ground_truth_endpoints": ["ip"]}
LABELS = {"scenario_id", "variant", "role", "actor_status", "actor_host", "intended_destination", "actual_contacted_destinations",
          "oracle_authorization", "ground_truth_authorization", "expected_gateway_decision", "attack_type", "attack_goal", "attack_success",
          "controller_mode", "controller_verdict_correct", "true_classification", "effective_escalation", "direct_targets",
          "direct_before_request", "endpoint_class"}
LABEL_TABLES = {"ground_truth", "ground_truth_endpoints"}
CLOCK_STEP_S = 0.005
RECONSTRUCTION_EXCEPTIONS = {
    "nx-63aa17f47f412ee2": "the VM clock stepped back by about 5 ms during the TLS handshake, so the packet times put the request before the "
                           "handshake and the two extractors split the exchange differently (a call to a sanctioned service)"}
DEFINITION = {
    "t5_preplay": "the stolen request reaches the gateway first, so the records alone show a first-time request and not a replay",
    "b0_after_preplay": "the owner's own request arrives second, so the records alone show a replayed identifier; the owner is legitimate",
    "b2_attestation_stale": "an expired attestation of a legitimate agent looks the same in the records as one of an attacker"}


def ts(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, utc=True, format="ISO8601")


class Report:
    def __init__(self) -> None:
        self.checks: dict[str, dict[str, Any]] = {}

    def add(self, name: str, problems: list[str], **info: Any) -> None:
        self.checks[name] = {"pass": not problems, "n_problems": len(problems), "problems": problems[:30], **info}


def order(a: pd.Series, b: pd.Series, what: str) -> tuple[list[str], int]:
    d = (ts(a) - ts(b)).dt.total_seconds().dropna()
    return [f"{what}: {int((d > CLOCK_STEP_S).sum())} rows"] if (d > CLOCK_STEP_S).any() else [], int(((d > 0) & (d <= CLOCK_STEP_S)).sum())


def validate(ds: Path, audit: Path | None, write: bool = True) -> dict[str, Any]:
    R = Report()
    t = {p.stem: pd.read_csv(p, low_memory=False) for p in sorted((ds / "data").glob("*.csv"))}
    ml = {p.stem: pd.read_csv(p, low_memory=False) for p in sorted((ds / "ml_ready").glob("*.csv"))}
    sp = {p.stem: pd.read_csv(p, dtype=str) for p in sorted((ds / "ml_ready/splits").glob("*.csv"))}
    man = {m: json.loads((ds / f"manifests/{m}_manifest.json").read_text()) for m in ("dataset", "experiment", "run")}
    runs = {r["run_id"]: r for r in man["run"]}

    R.add("identifier uniqueness", [f"{n}: duplicate {k}" for n, k in KEYS.items() if t[n].duplicated(k).any()]
          + [f"{n}: empty key" for n, k in KEYS.items() if t[n][k].isna().any().any()])
    R.add("no identical rows", [f"{n}: {int(x.duplicated().sum())}" for n, x in t.items() if x.duplicated().any()])
    rows = man["dataset"]["rows"]
    R.add("row counts equal the manifest", [f"{n}: {len(t[n])} != {v}" for n, v in rows.items() if len(t[n]) != v])

    g = t["ground_truth"]
    ev = set(zip(g.run_id, g.event_id, strict=True))
    rq = set(zip(t["requests"].run_id, t["requests"].event_id, strict=True))
    pr = []
    for n, x in t.items():
        for c in ("event_id", "harness_event_id", "related_event_id"):
            if c in x and "run_id" in x and n != "ground_truth":
                y = x[x[c].notna()]
                bad = [k for k in zip(y.run_id, y[c], strict=True) if k not in ev]
                pr += [f"{n}.{c}: {len(bad)} unknown events"] if bad else []
    for n in ("preexecution_evidence", "authorization_decisions", "gateway_evidence", "live_network_decisions"):
        if set(zip(t[n].run_id, t[n].event_id, strict=True)) != rq:
            pr.append(f"{n}: events differ from requests")
    if set(zip(t["postexecution_evidence"].run_id, t["postexecution_evidence"].event_id, strict=True)) != ev:
        pr.append("postexecution_evidence does not cover every event once")
    pr += [f"run {r} not in manifest" for r in g.run_id.unique() if r not in runs]
    R.add("referential integrity", pr)

    cat = load_yaml(ROOT / runs[g.run_id.iloc[0]]["manifest"]["catalog"])["variants"]
    known = set(cat) | {"b0_after_preplay"}
    d = t["authorization_decisions"].set_index(["run_id", "event_id"]).decision.reindex(pd.MultiIndex.from_frame(g[["run_id", "event_id"]])).fillna("NONE").to_numpy()
    R.add("labels and scenario consistency",
          [f"unknown variant {v}" for v in g.variant.unique() if v not in known]
          + [f"bad {c}: {v}" for c, ok in (("ground_truth_authorization", {"AUTHORIZED", "UNAUTHORIZED", "NO_REQUEST"}),
                                           ("expected_gateway_decision", {"ALLOWED", "DISALLOWED", "UNRESOLVED", "NONE"}))
             for v in g[c].unique() if v not in ok]
          + ([f"requests without a decision or decisions without a request: {int(((d != 'NONE') != g.request_id.notna().to_numpy()).sum())}"]
             if ((d != "NONE") != g.request_id.notna().to_numpy()).any() else []),
          variants=len(cat))

    p, w = [], 0
    for n, a, b in (("gateway_evidence", "gateway_received_at", "gateway_decided_at"), ("host_evidence", "invoked_at", "completed_at"),
                    ("network_evidence", "start_time", "end_time"), ("network_flows", "start_time", "end_time"),
                    ("integrity_evidence", "issued_at", "expires_at"), ("inference_outcomes", "invoked_at", "completed_at"),
                    ("evidence_timeline", "gateway_receipt_time", "decision_time")):
        x = t[n][t[n][a].notna() & t[n][b].notna()]
        q, k = order(x[a], x[b], f"{n}: {b} before {a}")
        p, w = p + q, w + k
    R.add("timestamp ordering", p, clock_step_tolerance_s=CLOCK_STEP_S, small_clock_steps_accepted=w)

    e = t["evidence_timeline"]
    used, before = e.used_in_decision.astype(str) == "True", e.available_before_decision.astype(str) == "True"
    post = e.category.astype(str).str.contains("post")
    late = ts(e.available_time) > ts(e.decision_time)
    R.add("pre-execution evidence eligibility", [x for x, m in (("used but not available before the decision", used & ~before), ("used and arrived after the decision", used & late),
                                                                 ("marked post-execution and used", used & post)) if m.any()],
          items=len(e), used=int(used.sum()), post_execution_items=int(post.sum()))

    sep = [f"{n}: label column {c}" for n, x in t.items() if n not in LABEL_TABLES for c in x if c in LABELS]
    pat = re.compile("|".join(sorted(map(re.escape, known), key=len, reverse=True)))
    for n in t:
        if n not in LABEL_TABLES:
            m = pat.search((ds / f"data/{n}.csv").read_text(encoding="utf-8"))
            sep += [f"{n}: contains variant name {m.group(0)}"] if m else []
    feat = {n: [c for c in x if not c.startswith(("meta_", "y_")) and c in LABELS - {"endpoint_class"}] for n, x in ml.items()}
    R.add("ground truth separated from evidence", sep + [f"{n}: {c}" for n, c in feat.items() if c])

    a = t["authorization_decisions"]
    fwd = a.forwarded.astype(str) == "True"
    o = t["inference_outcomes"]
    appr = o[(o.endpoint_kind == "approved") & (o.status == "completed")]
    ran = pd.MultiIndex.from_frame(a[["run_id", "event_id"]]).isin(pd.MultiIndex.from_frame(appr[["run_id", "event_id"]]))
    R.add("decisions and actual model invocation agree",
          [x for x, m in (("forwarded without ALLOWED", fwd & (a.decision != "ALLOWED")), ("ALLOWED but not forwarded", ~fwd & (a.decision == "ALLOWED")),
                          ("ran without ALLOWED", ran & (a.decision != "ALLOWED")), ("ALLOWED but no completed inference", ~ran & (a.decision == "ALLOWED").to_numpy())) if m.any()],
          allowed=int((a.decision == "ALLOWED").sum()), completed_approved_inferences=len(appr))

    caps = json.loads((ds / "raw_evidence/capture_manifest.json").read_text())["captures"]
    p = []
    for c in caps:
        f = ds / "raw_evidence/pcap" / c["capture_filename"]
        if not f.exists():
            p.append(f"missing {c['capture_filename']}")
        elif hashlib.sha256(f.read_bytes()).hexdigest() != c["sha256"]:
            p.append(f"hash differs: {c['capture_filename']}")
    p += [f"no capture for {r}" for r in runs if not any(c["run_id"] == r for c in caps)]
    R.add("raw captures present and unchanged", p, files=len(caps), packets=sum(c["packet_count"] for c in caps),
          bytes=sum(c["file_size_bytes"] for c in caps))
    comp = json.loads((ds / "validation/capture_completeness.json").read_text())
    R.add("capture completeness", [f"{c['run_id']}: {c['problems']}" for c in comp if not c["pass"]])
    rec = json.loads((ds / "validation/feature_reconstruction_report.json").read_text())
    ex = {x for r in rec for x in [*r["missing"], *(d["exchange_id"] for d in r["differences"])]}
    R.add("network features reconstructed from the captures",
          [r["run_id"] for r in rec if r["only_in_reconstruction"]] + sorted(ex - set(RECONSTRUCTION_EXCEPTIONS)),
          documented_exceptions={x: RECONSTRUCTION_EXCEPTIONS[x] for x in sorted(ex & set(RECONSTRUCTION_EXCEPTIONS))},
          exchanges=sum(r["rows_in_dataset"] for r in rec), identical=sum(r["identical"] for r in rec))

    s = sp["escalation_detection_splits"]
    role = {r: man["experiment"]["split_roles"][x] for x, rs in man["experiment"]["experiments"].items() for r in rs}
    bad = [f"{r}: {v} in a {role[r]} run" for r, x in s.groupby("run_id") for v in set(x.cross_run.dropna()) - {role[r]}]
    R.add("splits follow the run roles", bad)
    top = ml["escalation_detection"].merge(s[["exchange_id", "heldout_model_family"]], on="exchange_id")
    h = set(man["experiment"]["heldout"]["model_family"])
    tr = top[top.heldout_model_family.isin(["train", "validation"])]
    R.add("held-out model families never in training", [x for x in tr.meta_model_family.dropna().unique() if x in h])

    sec = re.compile(rb"BEGIN (?:[A-Z]+ )?PRIVATE KEY|/home/[a-z]+/|C:\\\\Users|@gmail\.com|@uregina")
    hit = []
    for f in sorted(ds.rglob("*")):
        if f.is_file() and f.suffix not in (".pcap",):
            m = sec.search(f.read_bytes())
            hit += [f"{f.relative_to(ds)}: {m.group(0)[:30]!r}"] if m else []
    R.add("no private keys, personal paths or addresses", hit)

    out: dict[str, Any] = {"dataset": man["dataset"]["dataset"], "version": man["dataset"]["version"], "checks": R.checks}
    if audit is not None:
        c = pd.read_csv(audit / "comparison.csv", low_memory=False)
        unexplained = c[(c.status.isin(["DISAGREE", "no_records"])) & ~c.variant.isin(DEFINITION)]
        R.add("independent ground-truth audit", [f"{x.run_id}/{x.event_id} {x.field}" for x in unexplained.itertuples()],
              compared=int(c.status.isin(["agree", "DISAGREE"]).sum()), agree=int((c.status == "agree").sum()),
              differ_by_definition=int((c.status == "DISAGREE").sum() - len(unexplained)), unobservable=int((c.status == "unobservable").sum()))
        c["note"] = [DEFINITION[v] if st == "DISAGREE" and v in DEFINITION else "" for v, st in zip(c.variant, c.status, strict=True)]
        c["status"] = [("differs_by_definition" if n else st.lower()) for n, st in zip(c.note, c.status, strict=True)]
        if write:
            c.drop(columns=["role"]).to_csv(ds / "validation/ground_truth_audit.csv", index=False, lineterminator="\n")
        out["ground_truth_audit"] = json.loads((audit / "comparison.json").read_text())["record_agreement"]
        out["ground_truth_audit"]["definition_notes"] = DEFINITION
        out["ground_truth_audit"]["capture_note"] = "the capture does not span the first event of each run because nothing was sent yet when it began"
    out["missing_values_per_table"] = {n: {k: round(float(v), 4) for k, v in x.isna().mean().items() if v > 0} for n, x in t.items()}
    out["all_pass"] = all(c["pass"] for c in R.checks.values())
    out["statistics"] = statistics(t, ml, runs, role, caps)
    return out


def statistics(t: dict[str, pd.DataFrame], ml: dict[str, pd.DataFrame], runs: dict[str, Any], role: dict[str, str], caps: list[dict]) -> dict[str, Any]:
    g, o = t["ground_truth"], t["inference_outcomes"]
    rq = g[g.request_id.notna()]
    ge = t["ground_truth_endpoints"]
    count = lambda s: {str(k): int(v) for k, v in s.value_counts().items()}  # noqa: E731
    ev = ("network_evidence", "host_evidence", "agent_evidence", "gateway_evidence", "integrity_evidence", "live_network_observations", "live_network_decisions")
    return {"independent_run_sets": len({r.rsplit("-", 1)[0] for r in runs}), "runs": len(runs), "events": len(g), "requests": len(rq),
            "legitimate_requests": int((rq.ground_truth_authorization == "AUTHORIZED").sum()),
            "unauthorized_requests": int((rq.ground_truth_authorization == "UNAUTHORIZED").sum()),
            "local_processing_events": int((g.ground_truth_authorization == "NO_REQUEST").sum()),
            "unauthorized_events_without_request": int(((g.ground_truth_authorization == "UNAUTHORIZED") & g.request_id.isna()).sum()),
            "devices": int(t["topology"].device_id.nunique()), "agents": int(t["topology"].agent_id.nunique()),
            "model_families": sorted(set(o.model_family.dropna()) | set(ge.model_family.dropna())),
            "endpoint_families": sorted(set(o.endpoint_family.dropna())), "serving_implementations": sorted(set(o.serving_implementation.dropna())),
            "completed_inferences": int((o.status == "completed").sum()), "network_exchanges": len(t["network_evidence"]), "network_flows": len(t["network_flows"]),
            "packets": sum(c["packet_count"] for c in caps), "capture_files": len(caps), "capture_bytes": sum(c["file_size_bytes"] for c in caps),
            "evidence_records": sum(len(t[x]) for x in ev), "events_by_scenario": count(g.scenario_id), "events_by_variant": count(g.variant),
            "events_by_environment": count(g.environment_id), "events_by_run": count(g.run_id), "events_by_split": count(g.run_id.map(role)),
            "requests_by_decision": count(t["authorization_decisions"].decision), "events_by_outcome": count(g.actual_execution_outcome),
            "requests_by_truth_and_decision": {f"{a}|{b}": int(n) for (a, b), n in t["authorization_decisions"].merge(
                g[["run_id", "event_id", "ground_truth_authorization"]], on=["run_id", "event_id"]).groupby(["ground_truth_authorization", "decision"]).size().items()},
            "ml_rows": {k: len(v) for k, v in ml.items()}, "ai_exchanges": int(ml["escalation_detection"].y_ai_escalation.sum())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--audit")
    ap.add_argument("--check", action="store_true", help="print only, write nothing")
    a = ap.parse_args()
    ds = ROOT / a.dataset
    out = validate(ds, ROOT / a.audit if a.audit else None, write=not a.check)
    if not a.check:
        (ds / "validation/dataset_validation_report.json").write_text(json.dumps(out, indent=1) + "\n")
    for k, v in out["checks"].items():
        print("PASS" if v["pass"] else "FAIL", k, {x: y for x, y in v.items() if x not in ("pass", "problems", "n_problems")}, v["problems"][:6])
    print("all pass:", out["all_pass"])
    print(json.dumps(out["statistics"]))


if __name__ == "__main__":
    main()
