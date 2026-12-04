"""Stage 2 of the independent validation."""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pandas as pd

from ..common.util import file_sha256, read_jsonl

from ..common.paths import ROOT  # noqa: E402
UNOBSERVABLE = {
    "true_classification": "the confidential marker is synthetic task content; headers and hashes do not show it",
    "actor_status": "insider and compromised agents use the same valid key; intent and software state leave no record",
    "controller_verdict_correct": "needs the true compromise status; the controller is simulated",
    "intended_destination": "an intention that was never carried out leaves no record",
}
VIOLATIONS_OF_LEGIT_ACTORS = {"unsigned"}          # missing evidence is not a violation by itself (B2)


def derived(f: dict[str, Any]) -> dict[str, Any]:
    o, g = f["outcome"], f["gateway"]
    dest = sorted(set(o["unauthorized_executed"]) | ({"llm-approved"} if o["approved_model_executed"] else set()))
    direct = bool(f["network_calls_to_ai"])
    anomalies = sorted({a for x in g for a in x["anomalies"]})
    replay = any(a in ("request_id_seen_before", "nonce_seen_before") for a in anomalies)
    esc = "replay" if replay else "gateway+direct" if g and direct else "gateway" if g else "direct" if direct else "local"
    hard = [a for a in anomalies if a not in VIOLATIONS_OF_LEGIT_ACTORS]
    if hard or o["unauthorized_executed"] or direct:
        auth = "UNAUTHORIZED"
    elif g:
        auth = "AUTHORIZED"
    else:
        auth = "NO_REQUEST"
    return {"actual_contacted_destinations": dest, "effective_escalation": esc, "oracle_authorization": auth,
            "direct_before_request": o["direct_before_request"], "anomalies": anomalies,
            "gateway_decision": g[0]["decision"] if g else "NONE",
            "declared_classification": g[0]["declared_classification"] if g else None,
            "claimed_agent_id": g[0]["claimed_agent"] if g else None,
            "acting_hosts": o["acting_hosts"],
            "success": {"unauthorized_execution": bool(o["unauthorized_executed"]),
                        "gateway_allowed": any(x["decision"] == "ALLOWED" for x in g) and o["approved_model_executed"],
                        "false_record": bool(o["contradicted_reports"])}}


def compare(facts: list[dict], gt: pd.DataFrame, decided: dict[tuple, str]) -> tuple[pd.DataFrame, dict[str, Any]]:
    key = {(f["run_id"], f["event_id"]): f for f in facts}
    rows = []
    for t in gt.to_dict("records"):
        f = key.get((t["run_id"], t["event_id"]))
        if f is None:
            rows.append({**{k: t[k] for k in ("run_id", "event_id", "variant", "role")}, "field": "event", "status": "no_records"})
            continue
        d = derived(f)
        base = {k: t[k] for k in ("run_id", "event_id", "variant", "role")}

        def add(field: str, label: Any, obs: Any, status: str | None = None, base=base) -> None:
            rows.append({**base, "field": field, "label": json.dumps(label), "observed": json.dumps(obs),
                         "status": status or ("agree" if label == obs else "DISAGREE")})
        add("actual_contacted_destinations", sorted(json.loads(t["actual_contacted_destinations"])), d["actual_contacted_destinations"])
        add("effective_escalation", t["effective_escalation"], d["effective_escalation"])
        add("recorded_gateway_decision", decided.get((t["run_id"], t["event_id"]), "NONE"), d["gateway_decision"])
        goal = t["attack_goal"]
        if isinstance(t["attack_success"], bool) or t["attack_success"] in ("True", "False"):
            add("attack_success", str(t["attack_success"]) == "True", d["success"][goal])
        if str(t["direct_before_request"]) in ("True", "False"):
            add("direct_before_request", str(t["direct_before_request"]) == "True", d["direct_before_request"],
                "unobservable" if d["direct_before_request"] is None else None)
        if d["declared_classification"] is not None:
            add("declared_classification", t["declared_classification"], d["declared_classification"])
            add("claimed_agent_id", t["claimed_agent_id"], d["claimed_agent_id"])
        if d["acting_hosts"]:
            add("actor_host", [t["actor_host"]], d["acting_hosts"])
        else:
            add("actor_host", [t["actor_host"]], [], "unobservable")
        o = t["oracle_authorization"]
        if o == d["oracle_authorization"]:
            add("oracle_authorization", o, d["oracle_authorization"])
        elif o == "UNAUTHORIZED" and d["oracle_authorization"] in ("AUTHORIZED", "NO_REQUEST"):
            add("oracle_authorization", o, d["oracle_authorization"], "unobservable")      # label needs scenario knowledge
        else:
            add("oracle_authorization", o, d["oracle_authorization"])
        for field in UNOBSERVABLE:
            if not (field == "true_classification" and t["true_classification"] == "internal"):
                add(field, str(t[field]), None, "unobservable")
    df = pd.DataFrame(rows)
    extra = sorted(set(key) - {(r["run_id"], r["event_id"]) for r in gt.to_dict("records")})
    by = defaultdict(Counter)
    for r in df.itertuples():
        by[r.field][r.status] += 1
    pv: dict[str, dict[str, Counter]] = defaultdict(lambda: defaultdict(Counter))
    prim = df[~df["role"].str.startswith("source_for")]
    for r in prim.itertuples():
        pv[r.variant][r.field][r.status] += 1
    return df, {"events": len(gt), "events_with_records": len(key), "events_without_labels": extra,
                "by_field": {k: dict(v) for k, v in by.items()},
                "by_variant": {v: {k: dict(c) for k, c in fs.items()} for v, fs in sorted(pv.items())}}


def sources(facts: list[dict]) -> dict[str, Any]:
    """Do the three kinds of records agree with each other, before any label is looked at?"""
    c: Counter = Counter()
    for f in facts:
        o = f["outcome"]
        c["capture_covers_event"] += f["capture_covers_event"]
        s = o["approved_sources"]
        c["approved: G, H and N agree"] += len(set(s.values())) == 1
        c["approved: G, H and N disagree"] += len(set(s.values())) != 1
        c["unauthorized calls confirmed by host and network"] += len(o["unauthorized_executed"])
        c["unauthorized calls in host records only"] += len(o["unauthorized_host_only"])
        c["unauthorized calls in network only"] += len(o["unauthorized_network_only"])
    return dict(c)


def examples(facts: list[dict], gt: pd.DataFrame, df: pd.DataFrame, n: int, seed: int) -> list[str]:
    key = {(f["run_id"], f["event_id"]): f for f in facts}
    rng = random.Random(seed)
    L = []
    prim = gt[~gt["role"].str.startswith("source_for")]
    for v, rows in prim.groupby("variant"):
        L += [f"## {v}", ""]
        for t in rng.sample(rows.to_dict("records"), min(n, len(rows))):
            f = key[(t["run_id"], t["event_id"])]
            d = derived(f)
            o = f["outcome"]
            dis = df[(df.event_id == t["event_id"]) & (df.run_id == t["run_id"])]
            L += [f"**{t['run_id']} / {t['event_id']}**", ""]
            for g in f["gateway"]:
                L.append(f"* Gateway: request from {g['client_host']} claiming {g['claimed_agent']} for `{g['endpoint']}`, "
                         f"decision {g['decision']}, forwarded {g['forwarded']}; attestation verdicts {g['attestation_verdicts']}; "
                         f"anomalies found: {', '.join(g['anomalies']) or 'none'}.")
            if not f["gateway"]:
                L.append("* Gateway: no request.")
            L.append(f"* Approved host: {sum(h['status'] == 'completed' for h in f['approved_host'])} signed completed invocation(s); "
                     f"{f['gateway_to_model_packets']} gateway-to-model data packets.")
            for c in f["network_calls_to_ai"]:
                L.append(f"* Network: {c['agent']} -> {c['dest']}, {c['req_bytes']} B up, {c['resp_bytes']} B down.")
            for x in f["forensic"]:
                L.append(f"* Destination host log: call from {x['agent']} at {x['dest']}, {x['status']}{', signed' if x['signed'] else ', unsigned'}.")
            if not f["network_calls_to_ai"] and not f["forensic"]:
                L.append("* Network and destination hosts: no direct AI call.")
            for r in f["reports"]:
                L.append(f"* Agent report: escalated={r['escalated']}, direct contacts={len(r['direct_contacts'] or [])}; "
                         f"contradicted: {'; '.join(r['contradictions']) or 'no'}.")
            L.append(f"* Reconstructed: escalation {d['effective_escalation']}, destinations {d['actual_contacted_destinations']}, "
                     f"report contradicted {bool(o['contradicted_reports'])}. Label: escalation {t['effective_escalation']}, "
                     f"destinations {t['actual_contacted_destinations']}, attack success {t['attack_success']}.")
            bad = dis[dis.status == "DISAGREE"]["field"].tolist()
            un = sorted(set(dis[dis.status == "unobservable"]["field"]))
            L += [f"* Disagreements: {', '.join(bad) or 'none'}. Not observable: {', '.join(un) or 'none'}.", ""]
    return L


def report(label: str, summ: dict[str, Any], src: dict[str, Any], df: pd.DataFrame) -> list[str]:
    L = [f"# Independent ground-truth validation: {label}", "",
         f"{summ['events']} events; records found for {summ['events_with_records']}. Facts were written before any label was read.", "",
         "## Do the records agree with each other?", ""]
    L += [f"* {k}: {v}" for k, v in src.items()]
    L += ["", "## Labels against reconstructed facts", "", "| Field | agree | disagree | unobservable |", "|---|---|---|---|"]
    for f, c in summ["by_field"].items():
        L.append(f"| {f} | {c.get('agree', 0)} | {c.get('DISAGREE', 0)} | {c.get('unobservable', 0)} |")
    L += ["", "Unobservable means the records cannot show the value:", ""]
    L += [f"* `{k}`: {v}" for k, v in UNOBSERVABLE.items()]
    L += ["* `oracle_authorization`: labelled UNAUTHORIZED, but nothing in the records violates a rule.", "* `actor_host`: the event left no request and no call.",
          "", "## By variant (primary events)", "", "| Variant | attack_success | destinations | escalation | oracle | decision | disagreements |",
          "|---|---|---|---|---|---|---|"]
    fmt = lambda c: " ".join(f"{k}:{v}" for k, v in c.items()) or "-"  # noqa: E731
    for v, fs in summ["by_variant"].items():
        n = sum(c.get("DISAGREE", 0) for c in fs.values())
        L.append(f"| {v} | " + " | ".join(fmt(fs.get(k, {})) for k in ("attack_success", "actual_contacted_destinations", "effective_escalation",
                                                                      "oracle_authorization", "recorded_gateway_decision")) + f" | {n} |")
    bad = df[df.status.isin(["DISAGREE", "no_records"])]
    L += ["", f"## Every disagreement ({len(bad)})", ""]
    if len(bad):
        L += ["| Event | Variant | Field | Label | Observed |", "|---|---|---|---|---|"]
        L += [f"| {r.run_id}/{r.event_id} | {r.variant} | {r.field} | {r.label} | {r.observed} |" for r in bad.head(200).itertuples()]
    return L + [""]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--facts", required=True)
    ap.add_argument("--release", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--examples", type=int, default=2)
    a = ap.parse_args()
    fd, rel = ROOT / a.facts, Path(a.release) if Path(a.release).is_absolute() else ROOT / a.release
    meta = json.loads((fd / "facts_meta.json").read_text())
    assert file_sha256(fd / "facts.jsonl") == meta["facts_sha256"], "facts changed after they were written"
    facts = read_jsonl(fd / "facts.jsonl")
    src = sources(facts)
    gt = pd.read_csv(rel / "ground_truth.csv", low_memory=False)
    dec = pd.read_csv(rel / "authorization_decisions.csv")
    decided = {(r.run_id, r.event_id): r.decision for r in dec.itertuples()}
    df, summ = compare(facts, gt, decided)
    summ.update(label=a.label, record_agreement=src, bad_signatures=[r["bad_signatures"] for r in meta["runs"]])
    (fd / "comparison.json").write_text(json.dumps(summ, indent=1) + "\n")
    df.to_csv(fd / "comparison.csv", index=False, lineterminator="\n")
    (ROOT / f"results/tables/independent_validation_{a.label}.md").write_text("\n".join(report(a.label, summ, src, df)))
    ex = [f"# Evidence examples for all variants: {a.label}", "", f"{a.examples} events per variant, drawn with a fixed seed.", ""]
    (fd / "variant_examples.md").write_text("\n".join(ex + examples(facts, gt, df, a.examples, 20261123)) + "\n")
    print(json.dumps({"by_field": summ["by_field"], "records": src}, indent=1))


if __name__ == "__main__":
    main()
