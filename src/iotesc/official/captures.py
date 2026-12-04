"""Raw captures of the official dataset."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import socket
import struct
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from ..common.util import read_jsonl
from ..dataset.common import ROOT, load_run, to_iso, to_ts

SERVICE = {8000, 8080, 8443, 11434}
FIELDS_EXACT = ("req_packets", "req_payload_bytes", "resp_packets", "resp_payload_bytes", "outcome")
FIELDS_TIME = ("duration_s", "time_to_first_response_s")
TIME_TOL_S = 2e-6                 # both sides round to microseconds


def raw_packets(path: Path) -> tuple[list[tuple], dict[str, Any]]:
    """([(time, src, dst, sport, dport, flags, payload_len, first payload byte, ip_len)], file info)"""
    b = path.read_bytes()
    info: dict[str, Any] = {"packets": 0, "tcp_packets": 0, "truncated_tail": False, "valid_header": False, "first": None, "last": None,
                            "time_went_back": 0, "snaplen": None, "linktype": None}
    out: list[tuple] = []
    if len(b) < 24:
        return out, info
    magic = struct.unpack("<I", b[:4])[0]
    if magic not in (0xA1B2C3D4, 0xA1B23C4D):
        return out, info
    unit = 1e-9 if magic == 0xA1B23C4D else 1e-6
    info.update(valid_header=True, snaplen=struct.unpack("<I", b[16:20])[0], linktype=struct.unpack("<I", b[20:24])[0])
    pos, prev = 24, 0.0
    while pos < len(b):
        if pos + 16 > len(b):
            info["truncated_tail"] = True
            break
        sec, frac, cap, _ = struct.unpack("<IIII", b[pos:pos + 16])
        pos += 16
        if pos + cap > len(b):
            info["truncated_tail"] = True
            break
        f = b[pos:pos + cap]
        pos += cap
        t = sec + frac * unit
        info["packets"] += 1
        info["first"] = t if info["first"] is None else min(info["first"], t)
        info["last"] = t if info["last"] is None else max(info["last"], t)
        info["time_went_back"] += t < prev
        prev = t
        if len(f) < 54 or f[12:14] != b"\x08\x00" or f[14] >> 4 != 4 or f[23] != 6:
            continue
        ihl = 4 * (f[14] & 15)
        total, frag = struct.unpack("!H", f[16:18])[0], struct.unpack("!H", f[20:22])[0] & 0x1FFF
        o = 14 + ihl
        if frag or len(f) < o + 14:
            continue
        sp, dp = struct.unpack("!HH", f[o:o + 4])
        doff = 4 * (f[o + 12] >> 4)
        n = max(0, total - ihl - doff)
        first = f[o + doff] if n and len(f) > o + doff else -1
        info["tcp_packets"] += 1
        out.append((t, socket.inet_ntoa(f[26:30]), socket.inet_ntoa(f[30:34]), sp, dp, f[o + 13], n, first, total))
    return out, info


def connections(pk: list[tuple]) -> list[dict[str, Any]]:
    """Group packets into TCP connections. A SYN from the client starts a new one on the same 4-tuple."""
    cur: dict[tuple, dict[str, Any]] = {}
    out = []
    for p in sorted(pk, key=lambda x: x[0]):
        t, s, d, sp, dp, flags, *_ = p
        if dp in SERVICE and sp not in SERVICE:
            k, up = (s, sp, d, dp), True
        elif sp in SERVICE and dp not in SERVICE:
            k, up = (d, dp, s, sp), False
        else:
            continue
        # a retransmitted SYN belongs to the connection attempt that is already open
        if k not in cur or (up and flags & 2 and any(not u and x[6] for u, x in cur[k]["p"])):
            cur[k] = {"key": k, "p": []}
            out.append(cur[k])
        cur[k]["p"].append((up, p))
    return out


def application_packets(c: dict[str, Any]) -> list[tuple]:
    """Packets that carry application data."""
    data = [(u, x) for u, x in c["p"] if x[6] > 0]
    if c["key"][3] != 8443:
        return data
    saw_syn = any(u and x[5] & 2 for u, x in c["p"])
    out, server_spoke = [], not saw_syn
    for u, x in data:
        n, b0 = x[6], x[7]
        if b0 == 0x17 and n == 24:
            continue
        if u and (not server_spoke or b0 == 0x16 or (b0 == 0x14 and n <= 200)):
            continue
        server_spoke |= not u
        out.append((u, x))
    return out


def split(c: dict[str, Any]) -> list[dict[str, Any]]:
    """Exchanges of one connection: a client packet after a server packet opens a new one."""
    ex: list[dict[str, Any]] = []
    state = None
    for u, x in application_packets(c):
        if u and state in (None, "down"):
            ex.append({"up": [], "down": []})
        if not ex:                                  # server data before any request (the capture started in the middle)
            continue
        ex[-1]["up" if u else "down"].append(x)
        state = "up" if u else "down"
    out = []
    for i, e in enumerate(ex):
        first, every = e["up"][0][0], [x[0] for x in e["up"] + e["down"]]
        nxt = ex[i + 1]["up"][0][0] if i + 1 < len(ex) else float("inf")
        rst = any(x[5] & 4 for _, x in c["p"] if first <= x[0] < nxt)
        gaps = [b - a for a, b in zip(sorted(every), sorted(every)[1:], strict=False)]
        out.append({"src_ip": c["key"][0], "src_port": c["key"][1], "dst_ip": c["key"][2], "dst_port": c["key"][3], "start": first,
                    "req_packets": len(e["up"]), "req_payload_bytes": sum(x[6] for x in e["up"]), "resp_packets": len(e["down"]),
                    "resp_payload_bytes": sum(x[6] for x in e["down"]), "duration_s": max(every) - first,
                    "time_to_first_response_s": min(x[0] for x in e["down"]) - first if e["down"] else None,
                    "outcome": "response_seen" if e["down"] else "reset" if rst else "no_response",
                    "iat_mean_s": sum(gaps) / len(gaps) if gaps else None, "iat_max_s": max(gaps) if gaps else None})
    return out


def flow_row(c: dict[str, Any]) -> dict[str, Any]:
    """One TCP connection. No payload is read; TLS facts come from record headers and sizes."""
    ps = c["p"]
    up, dn = [x for u, x in ps if u], [x for u, x in ps if not u]
    ts = sorted(x[0] for _, x in ps)
    gaps = [b - a for a, b in zip(ts, ts[1:], strict=False)]
    mean = sum(gaps) / len(gaps) if gaps else None
    tls = c["key"][3] == 8443 and any(x[7] in (0x14, 0x16, 0x17) for _, x in ps)
    hello = next((x for u, x in ps if u and x[7] == 0x16), None)
    app = application_packets(c)
    flags = 0
    for _, x in ps:
        flags |= x[5]
    return {"src_ip": c["key"][0], "src_port": c["key"][1], "dst_ip": c["key"][2], "dst_port": c["key"][3], "protocol": "tcp",
            "start_ts": ts[0], "end_ts": ts[-1], "duration_s": round(ts[-1] - ts[0], 6), "packets_up": len(up), "packets_down": len(dn),
            "payload_bytes_up": sum(x[6] for x in up), "payload_bytes_down": sum(x[6] for x in dn),
            "ip_bytes": sum(x[8] for _, x in ps), "iat_mean_s": mean and round(mean, 9), "iat_max_s": round(max(gaps), 6) if gaps else None,
            "iat_sd_s": round(math.sqrt(sum((g - mean) ** 2 for g in gaps) / len(gaps)), 9) if gaps else None,
            "syn_seen": bool(flags & 2), "fin_seen": bool(flags & 1), "rst_seen": bool(flags & 4), "tls_observed": tls,
            "tls_client_hello_bytes": hello[6] if hello else None,
            "tls_handshake_s": round(app[0][1][0] - hello[0], 6) if hello and app else None, "n_exchanges": len(split(c))}


def drops(log: Path) -> dict[str, Any]:
    """Packet-loss counters tcpdump prints when it stops."""
    txt = log.read_text(errors="replace") if log.exists() else ""
    kern = [int(x) for x in re.findall(r"(\d+) packets? dropped by kernel", txt)]
    return {"captured_reported": [int(x) for x in re.findall(r"(\d+) packets? captured", txt)], "dropped_by_kernel": kern,
            "available": bool(kern)}


def manifest(run_id: str, experiment_id: str, version: str) -> list[dict[str, Any]]:
    run = load_run(run_id)
    meta = [json.loads(p.read_text()) for p in sorted(run.pcap_dir.glob("capture-meta-*.json"))]
    tool = meta[-1]["tool"] if meta else "tcpdump"
    d = drops(run.pcap_dir / "tcpdump.log")
    truth = {t["exec_id"]: t for t in run.truth}
    rows = []
    for p in sorted(run.pcap_dir.glob("*.pcap")):
        _, info = raw_packets(p)
        a, b = info["first"], info["last"]
        cov = sorted({truth[e]["scenario_id"] for s, f, e in run.windows.spans if a is not None and s <= b and f >= a})
        rows.append({"capture_id": "cap-" + hashlib.sha256(f"{run_id}|{p.name}".encode()).hexdigest()[:12], "dataset_version": version,
                     "experiment_id": experiment_id, "run_id": run_id, "random_seed": run.manifest["seed"],
                     "capture_filename": f"{run_id}/{p.name}", "capture_interface": p.name.rsplit("-", 1)[0], "capture_filter": "none",
                     "capture_start": to_iso(a), "capture_end": to_iso(b), "packet_count": info["packets"],
                     "file_size_bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                     "capture_tool": "tcpdump", "capture_tool_version": tool, "snaplen": info["snaplen"],
                     "dropped_by_kernel_run": d["dropped_by_kernel"] or None, "scenario_coverage": cov,
                     "valid_header": info["valid_header"], "truncated_tail": info["truncated_tail"],
                     "related_log_files": [f"logs/{run_id}/{x}" for x in ("executions.jsonl", "gateway_evidence.jsonl", "sensor_feed.jsonl",
                                                                          "host_evidence_approved.jsonl")]})
    return rows


def completeness(run_id: str, rows: list[dict[str, Any]], evidence: list[dict[str, Any]]) -> dict[str, Any]:
    """Automatic checks of one run's captures against its processed network evidence."""
    run = load_run(run_id)
    prob: list[str] = []
    ifaces = {"iotesc-edge", "iotesc-model", "iotesc-egress"}
    by: dict[str, list] = defaultdict(list)
    for r in rows:
        by[r["capture_interface"]].append(r)
        if not r["valid_header"]:
            prob.append(f"{r['capture_filename']}: not a pcap file")
        if not r["packet_count"]:
            prob.append(f"{r['capture_filename']}: empty")
        if not r["run_id"]:
            prob.append(f"{r['capture_filename']}: no run id")
        if r["capture_start"] and to_ts(r["capture_start"]) > to_ts(r["capture_end"]):
            prob.append(f"{r['capture_filename']}: end before start")
    prob += [f"no capture of {i}" for i in ifaces - set(by)]
    dup = [h for h, n in Counter(r["sha256"] for r in rows).items() if n > 1]
    prob += [f"duplicate capture {h[:12]}" for h in dup]
    for i, rs in by.items():
        if min(to_ts(r["capture_start"]) for r in rs if r["capture_start"]) > run.windows.start:
            prob.append(f"{i}: capture starts after the run")
        if i == "iotesc-edge" and max(to_ts(r["capture_end"]) for r in rs if r["capture_end"]) < run.windows.end - 1:
            prob.append(f"{i}: capture ends before the run")
    spans = {i: [(to_ts(r["capture_start"]), to_ts(r["capture_end"])) for r in rs if r["capture_start"]] for i, rs in by.items()}
    orphan = sum(not any(a - 1e-6 <= to_ts(x["start_time"]) <= b + 1e-6 for a, b in spans.get(x["bridge"], [])) for x in evidence)
    if orphan:
        prob.append(f"{orphan} network evidence rows outside every capture file")
    d = drops(run.pcap_dir / "tcpdump.log")
    if not d["available"]:
        prob.append("no packet-loss counters recorded")
    elif sum(d["dropped_by_kernel"]):
        prob.append(f"kernel dropped {sum(d['dropped_by_kernel'])} packets")
    return {"run_id": run_id, "files": len(rows), "packets": sum(r["packet_count"] for r in rows), "pass": not prob, "problems": prob,
            "truncated_tails": sum(r["truncated_tail"] for r in rows), "drop_counters": d,
            "known_visibility_limits": ["packet headers only (first 128 bytes)", "the control network and the network between relays and "
                                        "their models are not captured", "three bridges, each captured on its own"]}


def reconstruct(run_id: str, evidence: list[dict[str, Any]], base: Path | None = None) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """(comparison with network_evidence rows of this run, flow rows)."""
    run = load_run(run_id, base)
    t0, t1 = run.windows.start - 61, run.windows.end + 5
    rec: dict[tuple, dict] = {}
    flows: list[dict] = []
    for br in ("iotesc-edge", "iotesc-model", "iotesc-egress"):
        pk = [x for p in sorted(run.pcap_dir.glob(f"{br}-*.pcap")) for x in raw_packets(p)[0] if t0 <= x[0] <= t1]
        for c in connections(pk):
            fr = flow_row(c)
            key = f"{run_id}|{br}|{fr['src_ip']}|{fr['src_port']}|{fr['dst_ip']}|{fr['dst_port']}|{fr['start_ts']:.6f}"
            fid = "fl-" + hashlib.sha256(key.encode()).hexdigest()[:16]
            kept = False
            for e in split(c):
                if run.windows.contains(e["start"]):
                    kept = True
                    rec[(br, e["src_ip"], e["src_port"], e["dst_ip"], e["dst_port"], round(e["start"], 6))] = e | {"flow_id": fid}
            if kept:
                flows.append({"run_id": run_id, "flow_id": fid, "bridge": br, **fr})
    exact, diff, missing = 0, [], []
    worst = {f: 0.0 for f in FIELDS_TIME}
    link: dict[str, dict] = {}
    for x in evidence:
        k = (x["bridge"], x["src_ip"], int(x["src_port"]), x["dst_ip"], int(x["dst_port"]), round(to_ts(x["start_time"]), 6))
        e = rec.pop(k, None)
        if e is None:
            for d in (-1, 1):                         # the last digit of a rounded time may differ by one
                e = e or rec.pop((*k[:5], round(k[5] + d * 1e-6, 6)), None)
        if e is None:
            missing.append(x["exchange_id"])
            continue
        link[x["exchange_id"]] = {"flow_id": e["flow_id"], "iat_mean_s": e["iat_mean_s"], "iat_max_s": e["iat_max_s"]}
        bad = [f for f in FIELDS_EXACT if str(x[f]) != str(e[f])]
        for f in FIELDS_TIME:
            a, b = x[f], e[f]
            a = None if a in ("", None) else float(a)
            if (a is None) != (b is None):
                bad.append(f)
            elif a is not None:
                worst[f] = max(worst[f], abs(a - b))
                if abs(a - b) > TIME_TOL_S:
                    bad.append(f)
        if bad:
            diff.append({"exchange_id": x["exchange_id"], "fields": {f: [x[f], e[f]] for f in bad}})
        else:
            exact += 1
    rep = {"run_id": run_id, "rows_in_dataset": len(evidence), "matched": len(evidence) - len(missing), "identical": exact,
           "with_differences": len(diff), "differences": diff[:50], "missing_in_reconstruction": len(missing), "missing": missing[:50],
           "only_in_reconstruction": len(rec), "only_examples": [str(k) for k in list(rec)[:20]],
           "largest_time_difference_s": worst, "time_tolerance_s": TIME_TOL_S, "flows": len(flows),
           "not_reconstructable_from_pcap": {"src/dst_inventory_name": "address registry", "harness_event_id": "orchestrator times",
                                             "endpoint identity": "ground truth", "request_id": "gateway log (payload is not captured)"}}
    return rep, [f | {"_links": link} if i == 0 else f for i, f in enumerate(flows)]


def main() -> None:
    from ..dataset.layers_network import network_rows
    from ..dataset.netflow import read_pcaps
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    a = ap.parse_args()
    run = load_run(a.run)
    topo = json.loads((ROOT / "datasets/generated/topology/topology.json").read_text())
    ev = network_rows(run, read_pcaps(run.pcap_dir, run.windows.start - 61, run.windows.end + 5), topo)
    rows = manifest(a.run, "check", "0")
    print(json.dumps(completeness(a.run, rows, ev), indent=1))
    print(json.dumps({k: v for k, v in reconstruct(a.run, ev)[0].items() if k != "missing"}, indent=1)[:4000])
    print(len(read_jsonl(run.dir / "executions.jsonl")), "harness records")


if __name__ == "__main__":
    main()
