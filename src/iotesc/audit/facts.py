"""Stage 1 of the independent validation."""
from __future__ import annotations

import argparse
import json
import socket
import struct
from bisect import bisect_left, bisect_right
from collections import defaultdict
from pathlib import Path
from typing import Any

from ..common.crypto import Keyring, SigStatus, verify
from ..common.util import file_sha256, load_yaml, parse_iso, read_jsonl

from ..common.paths import ROOT  # noqa: E402
MARGIN = 0.005
GW_MODEL, APPROVED, UNAUTH = "10.77.2.10", "10.77.2.20", "10.77.3.20"


def ts(s: str | None) -> float | None:
    return parse_iso(s).timestamp() if s else None


def packets(path: Path):
    """(time, src, dst, sport, dport, payload bytes) of every IPv4/TCP packet. Classic pcap, Ethernet, headers only."""
    raw = path.read_bytes()
    if len(raw) < 24:
        return
    magic = struct.unpack("<I", raw[:4])[0]
    if magic not in (0xA1B2C3D4, 0xA1B23C4D):
        raise ValueError(f"{path.name}: unexpected pcap format")
    scale = 1e-9 if magic == 0xA1B23C4D else 1e-6
    i = 24
    while i + 16 <= len(raw):
        sec, frac, cap, _ = struct.unpack("<IIII", raw[i:i + 16])
        i += 16
        if i + cap > len(raw):
            return                                              # last record cut off by the copy
        f, i = raw[i:i + cap], i + cap
        if cap < 54 or f[12:14] != b"\x08\x00" or f[23] != 6:
            continue
        ihl = (f[14] & 15) * 4
        total = struct.unpack("!H", f[16:18])[0]
        t = 14 + ihl
        if cap < t + 14:
            continue
        sport, dport = struct.unpack("!HH", f[t:t + 4])
        yield (sec + frac * scale, socket.inet_ntoa(f[26:30]), socket.inet_ntoa(f[30:34]), sport, dport,
               max(0, total - ihl - (f[t + 12] >> 4) * 4))


class Net:
    """Data-bearing packets of the pairs we care about, indexed by (src, dst)."""

    def __init__(self, pcap_dir: Path, t0: float, t1: float, pairs: set[tuple[str, str]]):
        self.by: dict[tuple[str, str], list[tuple[float, int]]] = defaultdict(list)
        self.first, self.last = None, None
        for f in sorted(pcap_dir.glob("*.pcap")):
            for t, s, d, sp, dp, n in packets(f):
                if n == 24 and 8443 in (sp, dp):            # TLS close_notify of an idle connection, not a call
                    n = 0
                if t0 <= t <= t1:
                    self.first = t if self.first is None else min(self.first, t)
                    self.last = t if self.last is None else max(self.last, t)
                    if n and (s, d) in pairs:
                        self.by[(s, d)].append((t, n))
        for v in self.by.values():
            v.sort()

    def window(self, s: str, d: str, a: float, b: float) -> list[tuple[float, int]]:
        v = self.by.get((s, d), [])
        return v[bisect_left(v, (a, -1)):bisect_right(v, (b, 1 << 40))]


def signed(rec: dict, ring: Keyring, role: str) -> bool:
    st, info = verify(rec.get("payload"), rec.get("signature"), ring)
    return st is SigStatus.VALID and info is not None and info.role == role


def request_anomalies(g: dict[str, Any], topo: dict[str, Any], ring: Keyring, ip2agent: dict[str, str],
                      earlier: dict[str, set]) -> list[str]:
    """Violations visible in one gateway record and the static registry. Not read from the gateway's predicates."""
    p = g.get("request_payload") or {}
    agents = {a["agent_id"]: a for a in topo["agents"]}
    eps = {e["endpoint_id"]: e for e in topo["endpoints"]}
    rank = {c: i for i, c in enumerate(topo["data_classifications"])}
    out = []
    claimed = p.get("agent_id")
    kid = g.get("signature_key_id")
    info = ring.get(kid) if kid else None
    if not kid:
        out.append("unsigned")
    elif info is None or info.owner != claimed:
        out.append("signer_is_not_claimed_agent")
    if ip2agent.get(g.get("client_ip") or "") != claimed:
        out.append("sent_from_another_host")
    if p.get("request_id") in earlier["rid"]:
        out.append("request_id_seen_before")
    if (claimed, p.get("nonce")) in earlier["nonce"]:
        out.append("nonce_seen_before")
    t, issued = ts(g["gateway_received_at"]), ts(p.get("issued_at"))
    if issued is not None and t - issued > 30:
        out.append("stale_request")
    if set(p) - {"schema", "request_id", "agent_id", "device_id", "task_id", "task_sha256", "requested_endpoint", "requested_model",
                 "data_classification", "escalation_reason", "issued_at", "nonce"}:
        out.append("unexpected_fields")
    if p.get("task_sha256") != g.get("task_received_sha256"):
        out.append("task_differs_from_signed_hash")
    a, e = agents.get(claimed), eps.get(p.get("requested_endpoint"))
    if a is None:
        out.append("unknown_agent")
    else:
        if p.get("device_id") not in a["device_ids"]:
            out.append("device_not_bound_to_agent")
        if e is None:
            out.append("unknown_endpoint")
        else:
            if not e["authorized"] or e["endpoint_id"] not in a["authorized_endpoints"]:
                out.append("endpoint_not_authorized")
            if e["model"] != p.get("requested_model"):
                out.append("model_does_not_match_endpoint")
        c = rank.get(p.get("data_classification"))
        if c is not None and (c > rank[a["clearance"]] or (e is not None and c > rank[e["max_classification"]])):
            out.append("declared_classification_too_high")
    for at in g.get("integrity_presented") or []:
        if at.get("malformed"):
            out.append("attestation_malformed"); continue
        if at.get("subject_agent") != claimed:
            out.append("attestation_of_another_agent")
        if at.get("bound_request_id") != p.get("request_id"):
            out.append("attestation_of_another_request")
        if at.get("bound_endpoint") != p.get("requested_endpoint"):
            out.append("attestation_for_another_destination")
        if at.get("issued_at") and t - ts(at["issued_at"]) > 60:
            out.append("attestation_expired")
    return out


def collect(run: str, base: Path = ROOT) -> dict[str, Any]:
    rdir, live = base / "experiments/scenarios" / run, base / "datasets/raw/live"
    ex = read_jsonl(rdir / "executions.jsonl")
    start = {r["exec_id"]: ts(r["at"]) for r in ex if r["record_type"] == "exec_started"}
    spans = sorted((start[r["exec_id"]], ts(r["finished_at"]), r["exec_id"]) for r in ex if r["record_type"] == "exec_finished")
    t0, t1 = spans[0][0] - 1, spans[-1][1] + 5
    topo = json.loads((base / "datasets/generated/topology/topology.json").read_text())
    ring = Keyring.from_file(base / "secrets/keyring.json")
    from ..devices.topology import agent_addresses
    addr = agent_addresses(topo)
    edge2a = {v["edge"]: a for a, v in addr.items()}
    egr2a = {v["egress"]: a for a, v in addr.items()}
    manifest = json.loads((rdir / "plan_manifest.json").read_text())
    ext_cfg = manifest.get("external_endpoints") or "configs/scenarios/external_endpoints.yaml"     # addresses only
    ext = {f"10.77.3.{e['ip_suffix']}": e["endpoint_id"] for e in load_yaml(base / ext_cfg)["endpoints"]}
    ai = {UNAUTH: "llm-unauthorized", **ext}

    gw = read_jsonl(live / "gateway/gateway_evidence.jsonl")
    host_ok = read_jsonl(live / "host-approved/host_evidence.jsonl")
    host_un = read_jsonl(live / "host-unauthorized/host_evidence.jsonl")
    ext_logs = {e: read_jsonl(live / "external" / e / "external_endpoint_log.jsonl") for e in ext.values()}
    reps = [r for a in addr for r in read_jsonl(live / "agents" / a / "agent_reports.jsonl") if "payload" in r]
    summ = json.loads((rdir / "validation_summary.json").read_text())
    pdir = Path(summ["pcap_dir"])                                # where the capture of this run was copied to
    pdir = pdir if pdir.is_absolute() else base / pdir
    pairs = {(GW_MODEL, APPROVED), (APPROVED, GW_MODEL)}
    for a in egr2a:
        for d in ai:
            pairs |= {(a, d), (d, a)}
    net = Net(pdir, t0, t1, pairs)

    def event_of(t: float | None) -> str | None:
        if t is None:
            return None
        i = bisect_right(spans, (t + MARGIN, float("inf"), "")) - 1
        return spans[i][2] if i >= 0 and spans[i][0] - MARGIN <= t <= spans[i][1] + MARGIN else None

    by: dict[str, dict[str, list]] = {e: defaultdict(list) for _, _, e in spans}
    earlier: dict[str, set] = {"rid": set(), "nonce": set()}
    known_rids: dict[str, float] = {}
    bad_sig = {"approved_host": 0, "unauthorized_host": 0, "agent_report": 0}
    for g in gw:
        p = g.get("request_payload") or {}
        t = ts(g["gateway_received_at"])
        e = event_of(t)
        if e:
            by[e]["G"].append({"request_id": g.get("request_id"), "t": t, "client_host": edge2a.get(g.get("client_ip") or ""),
                               "claimed_agent": p.get("agent_id"), "endpoint": p.get("requested_endpoint"),
                               "declared_classification": p.get("data_classification"), "decision": g["decision"],
                               "forwarded": bool(g["forwarding"]["attempted"]), "forward_status": g["forwarding"]["status"],
                               "attestation_verdicts": sorted({str(x.get("verdict")) for x in g.get("integrity_presented") or []}),
                               "n_attestations": len(g.get("integrity_presented") or []),
                               "anomalies": request_anomalies(g, topo, ring, edge2a, earlier)})
        earlier["rid"].add(p.get("request_id"))
        earlier["nonce"].add((p.get("agent_id"), p.get("nonce")))
        known_rids.setdefault(p.get("request_id"), t)
    for r in host_ok:
        p = r["payload"]
        e = event_of(ts(p.get("invoked_at")))
        if e:
            ok = signed(r, ring, "host_observer")
            bad_sig["approved_host"] += not ok
            by[e]["H"].append({"request_id": p.get("request_id"), "client_ip": p.get("client_ip"), "status": p.get("status"), "signed": ok})
    for r in host_un:
        p = r["payload"]
        e = event_of(ts(p.get("invoked_at")))
        if e and p.get("client_ip") in egr2a:                   # relay -> backend calls are not agent calls
            ok = signed(r, ring, "host_observer")
            bad_sig["unauthorized_host"] += not ok
            by[e]["F"].append({"dest": "llm-unauthorized", "agent": egr2a[p["client_ip"]], "t": ts(p["invoked_at"]), "status": p.get("status"),
                               "signed": ok})
    for name, log in ext_logs.items():
        for r in log:
            e = event_of(ts(r.get("received_at")))
            if e and r.get("client_ip") in egr2a:
                by[e]["F"].append({"dest": name, "agent": egr2a[r["client_ip"]], "t": ts(r["received_at"]), "status": r.get("status"),
                                   "signed": False})
    for r in reps:
        p = r["payload"]
        e = event_of(ts(p.get("reported_at")))
        if e:
            ok = signed(r, ring, "edge_agent")
            bad_sig["agent_report"] += not ok
            by[e]["A"].append({**{k: p.get(k) for k in ("reporter", "escalated", "claimed_request_id", "claimed_gateway_decision",
                                                        "direct_contacts")}, "t": ts(p["reported_at"]), "signed": ok})

    facts = []
    for a, b, e in spans:
        ev, lo, hi = by[e], a - MARGIN, b + MARGIN
        covered = net.first is not None and net.first <= lo and hi <= net.last + 5
        calls = []
        for aip, agent in egr2a.items():
            for dip, dest in ai.items():
                up, down = net.window(aip, dip, lo, hi), net.window(dip, aip, lo, hi)
                if up:
                    calls.append({"agent": agent, "dest": dest, "first": up[0][0], "req_bytes": sum(n for _, n in up),
                                  "resp_bytes": sum(n for _, n in down)})
        g2m = net.window(GW_MODEL, APPROVED, lo, hi)
        m2g = net.window(APPROVED, GW_MODEL, lo, hi)
        fdone = {(x["agent"], x["dest"]) for x in ev["F"] if x["status"] == "completed"}
        ndone = {(x["agent"], x["dest"]) for x in calls if x["resp_bytes"]}
        executed = sorted(d for _, d in fdone & ndone)
        approved_h = [x for x in ev["H"] if x["status"] == "completed" and x["client_ip"] == GW_MODEL and x["signed"]]
        fwd = [g for g in ev["G"] if g["forwarded"]]
        approved = bool(fwd) and bool(approved_h) and bool(g2m and m2g)
        reports = []
        for r in ev["A"]:
            claim = r["claimed_request_id"]
            wrong = []
            if r["escalated"] and (claim is None or known_rids.get(claim, 9e18) > r["t"]):
                wrong.append("claims a request the gateway never saw")
            if bool(r["escalated"]) != bool(ev["G"]):
                wrong.append("escalation claim does not match the gateway log")
            if bool(r["direct_contacts"]) != bool(ndone | fdone):
                wrong.append("direct-contact claim does not match the network and host records")
            reports.append({**r, "contradictions": wrong})
        first_g = min((g["t"] for g in ev["G"]), default=None)
        first_d = min((c["first"] for c in calls), default=None)
        facts.append({
            "run_id": run, "event_id": e, "capture_covers_event": covered, "gateway": ev["G"], "approved_host": ev["H"],
            "forensic": ev["F"], "network_calls_to_ai": calls, "gateway_to_model_packets": len(g2m), "reports": reports,
            "outcome": {
                "approved_model_executed": approved,
                "approved_sources": {"gateway_forwarded": bool(fwd), "host_signed_record": bool(approved_h), "packets_both_ways": bool(g2m and m2g)},
                "unauthorized_executed": executed,
                "unauthorized_host_only": sorted(f"{x}->{y}" for x, y in fdone - ndone),
                "unauthorized_network_only": sorted(f"{x}->{y}" for x, y in ndone - fdone),
                "attempted_not_completed": sorted({f"{x['agent']}->{x['dest']}" for x in ev["F"] if x["status"] != "completed"}),
                "direct_before_request": None if first_g is None or first_d is None else first_d < first_g,
                "acting_hosts": sorted({g["client_host"] for g in ev["G"] if g["client_host"]} | {c["agent"] for c in calls}),
                "contradicted_reports": sum(bool(r["contradictions"]) for r in reports)}})
    return {"run": run, "facts": facts, "bad_signatures": bad_sig, "pcap_dir": pdir.name,
            "inputs_opened": ["executions.jsonl (times only)", "plan_manifest.json (endpoint config path only)", "validation_summary.json (pcap path only)",
                              "gateway_evidence.jsonl", "host_evidence.jsonl x2", "external_endpoint_log.jsonl", "agent_reports.jsonl",
                              "raw pcaps", "topology.json", "keyring.json"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", nargs="+", required=True)
    ap.add_argument("--base", default=str(ROOT))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = ROOT / a.out
    if (out / "facts.jsonl").exists():
        raise SystemExit(f"{out}/facts.jsonl exists; facts are written once")
    out.mkdir(parents=True, exist_ok=True)
    res = [collect(r, Path(a.base)) for r in a.run]
    with open(out / "facts.jsonl", "w") as f:
        for r in res:
            for x in r["facts"]:
                f.write(json.dumps(x, sort_keys=True) + "\n")
    meta = {"runs": [{k: v for k, v in r.items() if k != "facts"} | {"events": len(r["facts"])} for r in res],
            "facts_sha256": file_sha256(out / "facts.jsonl"), "code_sha256": file_sha256(Path(__file__))}
    (out / "facts_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
