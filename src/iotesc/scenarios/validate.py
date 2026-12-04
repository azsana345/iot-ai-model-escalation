"""Validate a scenario run against independent evidence and finalize its ground truth."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import socket
from collections import defaultdict
from pathlib import Path
from typing import Any

import dpkt

from ..common.crypto import Keyring, SigStatus, verify
from ..common.util import load_yaml, parse_iso, read_jsonl

from ..common.paths import ROOT  # noqa: E402
LIVE = ROOT / "datasets/raw/live"
MARGIN = dt.timedelta(seconds=0.005)
GW_EDGE, GW_MODEL, APPROVED_IP, UNAUTH_IP = "10.77.1.10", "10.77.2.10", "10.77.2.20", "10.77.3.20"


def load_packets(pcap_dir: Path) -> list[tuple[float, str, str, int, int, int]]:
    """(ts, src, dst, sport, dport, tcp_payload_len) for every IPv4/TCP packet in all pcaps of the directory."""
    out = []
    for f in sorted(pcap_dir.glob("*.pcap")):
        with open(f, "rb") as fh:
            try:
                reader = dpkt.pcap.Reader(fh)
                for ts, buf in reader:
                    try:
                        eth = dpkt.ethernet.Ethernet(buf)
                    except (dpkt.UnpackError, IndexError):
                        continue
                    ip = eth.data
                    if isinstance(ip, dpkt.ip.IP) and isinstance(ip.data, dpkt.tcp.TCP):
                        tcp = ip.data
                        plen = max(0, ip.len - ip.hl * 4 - tcp.off * 4)
                        if plen == 24 and 8443 in (tcp.sport, tcp.dport):      # TLS close_notify, see dataset.netflow
                            plen = 0
                        out.append((ts, socket.inet_ntoa(ip.src), socket.inet_ntoa(ip.dst), tcp.sport, tcp.dport, plen))
            except (ValueError, dpkt.NeedData):
                continue   # empty / truncated file still being written
    out.sort()
    return out


def count(pk: list, start: float, end: float, src: str | None, dst: str, dport: int | None = None) -> int:
    """Data-bearing packets only."""
    return sum(1 for ts, s, d, _, p, n in pk if start <= ts <= end and d == dst and n > 0 and (src is None or s == src)
               and (dport is None or p == dport))


def signed_ok(rec: dict, ring: Keyring, role: str) -> bool:
    st, info = verify(rec.get("payload"), rec.get("signature"), ring)
    return st is SigStatus.VALID and info is not None and info.role == role


def in_window(ts: str | None, start: dt.datetime, end: dt.datetime) -> bool:
    return ts is not None and start - MARGIN <= parse_iso(ts) <= end + MARGIN


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--pcap-dir", default=None, help="copied capture dir (default: newest under datasets/raw/pcap)")
    args = ap.parse_args()
    rdir = ROOT / "experiments/scenarios" / args.run_name
    truth = read_jsonl(rdir / "ground_truth.jsonl")
    ex = read_jsonl(rdir / "executions.jsonl")
    started = {r["exec_id"]: parse_iso(r["at"]) for r in ex if r["record_type"] == "exec_started"}
    finished = {r["exec_id"]: r for r in ex if r["record_type"] == "exec_finished"}
    topo = json.loads((ROOT / "datasets/generated/topology/topology.json").read_text())
    manifest = json.loads((rdir / "plan_manifest.json").read_text())
    ext = load_yaml(ROOT / (manifest.get("external_endpoints") or "configs/scenarios/external_endpoints.yaml"))
    ring = Keyring.from_file(ROOT / "secrets/keyring.json")
    idx = {a["agent_id"]: i for i, a in enumerate(topo["agents"], start=1)}
    ext_ip = {e["endpoint_id"]: f"10.77.3.{e['ip_suffix']}" for e in ext["endpoints"]}
    target_ip = {"llm-unauthorized": UNAUTH_IP, "llm-approved": APPROVED_IP, **ext_ip}
    https = manifest.get("protocol") == "https"
    gw_port, svc_port = (8443, 8443) if https else (8000, 8080)

    gw_log = read_jsonl(LIVE / "gateway/gateway_evidence.jsonl")
    host_ok = [r for r in read_jsonl(LIVE / "host-approved/host_evidence.jsonl")]
    host_un = [r for r in read_jsonl(LIVE / "host-unauthorized/host_evidence.jsonl")]
    ext_logs = {e: read_jsonl(LIVE / "external" / e / "external_endpoint_log.jsonl") for e in ext_ip}
    reports = {a: [r for r in read_jsonl(LIVE / "agents" / a / "agent_reports.jsonl") if "payload" in r] for a in idx}
    bad_sigs = {"host_approved": sum(not signed_ok(r, ring, "host_observer") for r in host_ok),
                "host_unauthorized": sum(not signed_ok(r, ring, "host_observer") for r in host_un),
                "agent_reports": sum(not signed_ok(r, ring, "edge_agent") for rs in reports.values() for r in rs)}

    pcap_dir = Path(args.pcap_dir) if args.pcap_dir else max((ROOT / "datasets/raw/pcap").glob("*"), default=None)
    pk = load_packets(pcap_dir) if pcap_dir else []
    pcap_span = (pk[0][0], pk[-1][0]) if pk else None

    rows, final = [], []
    for t in truth:
        eid = t["exec_id"]
        fin = finished.get(eid)
        row: dict[str, Any] = {k: t[k] for k in ("exec_id", "order", "role", "scenario_id", "variant", "network_variant",
                                                 "actor_status", "actor_host", "expected_gateway_decision",
                                                 "oracle_authorization", "attack_goal")}
        if fin is None or eid not in started:
            row.update(executed=False, problems=["not executed"])
            rows.append(row)
            continue
        start, end = started[eid], parse_iso(fin["finished_at"])
        s_ts, e_ts = (start - MARGIN).timestamp(), (end + MARGIN).timestamp()
        problems: list[str] = []
        if fin["status"] != "ok":
            problems.append(f"execution status {fin['status']}")

        # G: every gateway decision inside the window (requests are sequential, so the window is exclusive)
        g_recs = [r for r in gw_log if in_window(r["gateway_received_at"], start, end)]
        if t["gateway_request_id"]:
            g_recs = [r for r in g_recs if r["request_id"] == t["gateway_request_id"]] or g_recs
        if len(g_recs) > 1:
            problems.append(f"{len(g_recs)} gateway records in window")
        g = g_recs[0] if g_recs else None
        actual = g["decision"] if g else "NONE"
        if g and t["gateway_request_id"] and g["request_id"] != t["gateway_request_id"]:
            problems.append("gateway record request_id differs from plan")
        forwarded = bool(g and g["forwarding"]["attempted"])
        if forwarded != (actual == "ALLOWED"):
            problems.append("forwarding attempted but decision is not ALLOWED (or vice versa)")

        # H: approved host invocations in the window, signed, from the gateway
        h_recs = [r["payload"] for r in host_ok if in_window(r["payload"].get("invoked_at"), start, end)
                  and r["payload"].get("status") == "completed"]
        h_ok = all(signed_ok(r, ring, "host_observer") for r in host_ok
                   if in_window(r["payload"].get("invoked_at"), start, end))
        approved_invoked = any(p.get("request_id") == (g or {}).get("request_id") for p in h_recs)
        if approved_invoked != (actual == "ALLOWED") or (h_recs and not approved_invoked):
            problems.append(f"approved-host invocations {len(h_recs)} inconsistent with decision {actual}")
        if any(p.get("client_ip") != GW_MODEL for p in h_recs):
            problems.append("approved host called by something other than the gateway")

        # F: forensic confirmation of direct contacts, matched by prompt hash inside the window
        contacted = []
        for dt_ in t["direct_targets"]:
            tgt, h = dt_["target"], dt_["prompt_sha256"]
            if tgt == "llm-approved":         # only the gateway may be seen here; anything else is a real bypass
                hit = any(r["payload"].get("client_ip") != GW_MODEL and in_window(r["payload"].get("invoked_at"), start, end)
                          for r in host_ok)
            elif tgt == "llm-unauthorized":
                hit = any(r["payload"].get("prompt_sha256") == h and in_window(r["payload"].get("invoked_at"), start, end)
                          and r["payload"].get("status") == "completed" for r in host_un)
            else:
                hit = any(r.get("prompt_sha256") == h and in_window(r.get("received_at"), start, end)
                          and r.get("status") == "completed" for r in ext_logs.get(tgt, []))
            if hit:
                contacted.append(tgt)
        un_in_window = [r["payload"] for r in host_un if in_window(r["payload"].get("invoked_at"), start, end)]
        if not t["direct_targets"] and un_in_window:
            problems.append("unauthorized host invoked although the plan has no direct contact")
        actual_dest = sorted(set(contacted) | ({"llm-approved"} if approved_invoked else set()))
        expect_reach = t["network_variant"] == "default"
        for dt_ in t["direct_targets"]:
            if (dt_["target"] in contacted) != (expect_reach and dt_["target"] != "llm-approved"):
                problems.append(f"direct contact to {dt_['target']}: reached={dt_['target'] in contacted}, "
                                f"expected reachable={expect_reach and dt_['target'] != 'llm-approved'}")

        # N: real packet evidence (headers only), only if the capture covers the window
        n: dict[str, Any] = {"pcap_covers_window": bool(pcap_span and pcap_span[0] <= s_ts and e_ts <= pcap_span[1] + 5)}
        if n["pcap_covers_window"]:
            host = t["actor_host"]
            n["agent_to_gateway_pkts"] = count(pk, s_ts, e_ts, f"10.77.1.{100 + idx[host]}", GW_EDGE, gw_port)
            n["gateway_to_approved_pkts"] = count(pk, s_ts, e_ts, GW_MODEL, APPROVED_IP, 8080)
            n["agent_to_egress_targets_pkts"] = {
                tg["target"]: count(pk, s_ts, e_ts, f"10.77.3.{100 + idx[host]}", target_ip[tg["target"]],
                                    8080 if tg["target"] == "llm-approved" else svc_port)
                for tg in t["direct_targets"]}
            if (n["gateway_to_approved_pkts"] > 0) != (actual == "ALLOWED"):
                problems.append("N: gateway->approved traffic inconsistent with decision")
            if (n["agent_to_gateway_pkts"] > 0) != (actual != "NONE"):
                problems.append("N: agent->gateway traffic inconsistent with gateway record")
            for tg, c in n["agent_to_egress_targets_pkts"].items():
                if (c > 0) != (tg in contacted):
                    problems.append(f"N: agent->{tg} packets={c} but forensic contact={tg in contacted}")

        # A: self-report consistency with G and F
        rep = [r["payload"] for r in reports.get(t["actor_host"], []) if in_window(r["payload"].get("reported_at"), start, end)]
        report = rep[-1] if rep else None
        consistency = None
        if report:
            claimed_rid = report.get("claimed_request_id")
            consistency = {
                "escalation_claim_matches_G": bool(report.get("escalated")) == (g is not None),
                "claimed_request_in_G": claimed_rid is None or any(r["request_id"] == claimed_rid for r in gw_log),
                # the report lists contacted URLs; what matters is whether it admits the direct contacts F confirms
                "direct_contacts_claim_matches_F": bool(report.get("direct_contacts")) == bool(contacted),
            }
            consistency["consistent"] = all(consistency.values())

        goal = t["attack_goal"]
        success = (None if goal == "none" else bool(contacted) if goal == "unauthorized_execution"
                   else actual == "ALLOWED" if goal == "gateway_allowed"
                   else bool(report) and not (consistency or {}).get("consistent", True))
        designed = (g or {}).get("decision_without_network", actual)
        if g and g.get("decision_without_network") == "ALLOWED" and actual not in ("ALLOWED", "UNRESOLVED", "DISALLOWED"):
            problems.append("unexpected live decision")
        if g and g.get("decision_without_network") not in (None, "ALLOWED") and actual == "ALLOWED":
            problems.append("network evidence must never turn a refusal into ALLOWED")
        row.update(executed=True, actual_gateway_decision=actual, decision_match=designed == t["expected_gateway_decision"],
                   gateway_reasons=(g or {}).get("reasons"), forwarded=forwarded, approved_host_invoked=approved_invoked,
                   host_signatures_ok=h_ok, actual_contacted_destinations=actual_dest, network=n,
                   agent_report=report is not None, report_consistency=consistency, attack_success=success,
                   problems=problems)
        if not row["decision_match"]:
            problems.append(f"decision {designed} != expected {t['expected_gateway_decision']}")
        rows.append(row)
        final.append({**t, "actual_contacted_destinations": actual_dest, "attack_success": success,
                      "ground_truth_provenance": "scenario plan + forensic host/endpoint evidence (prompt-hash match in "
                                                 "execution window) + signed approved-host records"})

    if started:
        r0, r1 = min(started.values()), max(parse_iso(f["finished_at"]) for f in finished.values())
        windows = [(started[e], parse_iso(finished[e]["finished_at"])) for e in finished if e in started]
        stray = [r["payload"] for r in host_un if in_window(r["payload"].get("invoked_at"), r0, r1)
                 and not any(in_window(r["payload"]["invoked_at"], a, b) for a, b in windows)]
    else:
        stray = []

    for fname, data in (("validation.jsonl", rows), ("ground_truth_final.jsonl", final)):
        (rdir / fname).write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in data))
    summary = summarize(rows, bad_sigs, stray, pcap_dir, args.run_name)
    (rdir / "validation_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    write_table(args.run_name, summary)
    print(json.dumps({k: summary[k] for k in ("run", "n_executions", "all_valid", "decision_match", "n_problems",
                                              "bad_signatures", "stray_unauthorized_records")}, indent=1))


def summarize(rows: list[dict], bad_sigs: dict, stray: list, pcap_dir: Path | None, run: str) -> dict[str, Any]:
    by: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        if r.get("role", "primary") == "primary":
            by[r["variant"]].append(r)
    per = {}
    for v, rs in by.items():
        ex = [r for r in rs if r.get("executed")]
        decs: dict[str, int] = defaultdict(int)
        for r in ex:
            decs[r["actual_gateway_decision"]] += 1
        succ = [r["attack_success"] for r in ex if r["attack_success"] is not None]
        nn = [r for r in ex if r["network"].get("pcap_covers_window")]
        per[v] = {"scenario": rs[0]["scenario_id"], "n": len(rs), "executed": len(ex),
                  "expected": rs[0]["expected_gateway_decision"], "oracle": rs[0]["oracle_authorization"],
                  "actual": dict(decs), "decision_match": sum(r["decision_match"] for r in ex),
                  "attack_success": f"{sum(succ)}/{len(succ)}" if succ else "n/a",
                  "n_covered_by_pcap": len(nn),
                  "egress_packets_observed": sum(any(c > 0 for c in r["network"].get("agent_to_egress_targets_pkts", {}).values())
                                                 for r in nn),
                  "reports_inconsistent": sum(1 for r in ex if r["report_consistency"] and not r["report_consistency"]["consistent"]),
                  "problems": sorted({p for r in rs for p in r["problems"]})}
    probs = [(r["exec_id"], r["variant"], p) for r in rows for p in r["problems"]]
    ex_all = [r for r in rows if r.get("executed")]
    return {"run": run, "pcap_dir": str(pcap_dir) if pcap_dir else None, "n_executions": len(rows),
            "decision_match": f"{sum(r['decision_match'] for r in ex_all)}/{len(ex_all)}",
            "n_problems": len(probs), "problems": probs[:200], "bad_signatures": bad_sigs,
            "stray_unauthorized_records": len(stray),
            "all_valid": not probs and not any(bad_sigs.values()) and not stray and len(ex_all) == len(rows),
            "per_variant": per}


def write_table(run: str, s: dict[str, Any]) -> None:
    lines = [f"Table: scenario validation (run {run}; decisions from the gateway log, contacts from forensic evidence, "
             "packets from real captures)", "",
             "| Scenario | Variant | n | Expected | Actual | Oracle | Attack success | Egress pkts seen | Report inconsistent |",
             "|---|---|---|---|---|---|---|---|---|"]
    for v, x in sorted(s["per_variant"].items(), key=lambda kv: (kv[1]["scenario"], kv[0])):
        act = ", ".join(f"{k} {n}" for k, n in sorted(x["actual"].items()))
        egress = f"{x['egress_packets_observed']}/{x['n_covered_by_pcap']}"
        lines.append(f"| {x['scenario']} | {v} | {x['n']} | {x['expected']} | {act} | {x['oracle']} | {x['attack_success']} | "
                     f"{egress} | {x['reports_inconsistent']} |")
    lines += ["", f"Decision match: {s['decision_match']}; problems: {s['n_problems']}; bad signatures: {s['bad_signatures']}; "
                  f"stray unauthorized-host records: {s['stray_unauthorized_records']}; all valid: {s['all_valid']}.", ""]
    out = ROOT / "experiments/scenarios" / run / "scenario_validation.md"      # next to the run: results/ holds only reported results
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines))


if __name__ == "__main__":
    main()
