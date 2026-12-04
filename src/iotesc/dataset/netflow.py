"""Network evidence (layer E) from real header-only packet captures."""
from __future__ import annotations

import socket
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import dpkt

SERVICE_PORTS = {8000, 8080, 8443, 11434}
TLS_PORTS = {8443}
FIN, SYN, RST = 0x01, 0x02, 0x04


@dataclass
class Pkt:
    ts: float
    src: str
    dst: str
    sport: int
    dport: int
    flags: int
    ip_len: int
    payload: int
    bridge: str
    b0: int = -1


def tls_noise(p: Pkt, c2s: bool, waiting: bool) -> bool:
    """TLS records that are not application data, judged from what stays visible."""
    if p.payload <= 0 or (p.dport if c2s else p.sport) not in TLS_PORTS:
        return False
    return (c2s and (waiting or p.b0 == 0x16 or (p.b0 == 0x14 and p.payload <= 200))) or (p.b0 == 0x17 and p.payload == 24)


def read_pcaps(pcap_dir: Path, t0: float | None = None, t1: float | None = None) -> list[Pkt]:
    out: list[Pkt] = []
    for f in sorted(pcap_dir.glob("*.pcap")):
        bridge = f.name.split("-")[0] + "-" + f.name.split("-")[1] if "-" in f.name else f.name
        with open(f, "rb") as fh:
            try:
                for ts, buf in dpkt.pcap.Reader(fh):
                    if (t0 is not None and ts < t0) or (t1 is not None and ts > t1):
                        continue
                    try:
                        ip = dpkt.ethernet.Ethernet(buf).data
                    except (dpkt.UnpackError, IndexError):
                        continue
                    if not (isinstance(ip, dpkt.ip.IP) and isinstance(ip.data, dpkt.tcp.TCP)):
                        continue
                    tcp = ip.data
                    out.append(Pkt(ts, socket.inet_ntoa(ip.src), socket.inet_ntoa(ip.dst), tcp.sport, tcp.dport,
                                   tcp.flags, ip.len, plen := max(0, ip.len - ip.hl * 4 - tcp.off * 4), bridge,
                                   tcp.data[0] if plen and tcp.data else -1))
            except (ValueError, dpkt.NeedData):
                continue    # empty or truncated file (still being written when copied)
    out.sort(key=lambda p: p.ts)
    return out


@dataclass
class Exchange:
    client: str
    cport: int
    server: str
    sport: int
    bridge: str
    conn_new: bool                    # the connection's SYN was seen before this exchange's first data
    tls: bool = False
    start: float = 0.0
    end: float = 0.0
    first_response: float | None = None
    req_pkts: int = 0
    req_bytes: int = 0
    resp_pkts: int = 0
    resp_bytes: int = 0
    ip_bytes: int = 0
    flags: set[str] = field(default_factory=set)

    def row(self) -> dict[str, Any]:
        return {"bridge": self.bridge, "src_ip": self.client, "src_port": self.cport, "dst_ip": self.server,
                "dst_port": self.sport, "protocol": "tcp", "start_ts": self.start, "end_ts": self.end,
                "duration_s": round(self.end - self.start, 6),
                "time_to_first_response_s": None if self.first_response is None else round(self.first_response - self.start, 6),
                "req_packets": self.req_pkts, "req_payload_bytes": self.req_bytes, "resp_packets": self.resp_pkts,
                "resp_payload_bytes": self.resp_bytes, "ip_bytes_total": self.ip_bytes,
                "new_connection": self.conn_new,
                "outcome": "response_seen" if self.resp_pkts else ("reset" if "RST" in self.flags else "no_response"),
                "tcp_flags_seen": ",".join(sorted(self.flags)), "tls_observed": self.tls}


def exchanges(pkts: list[Pkt]) -> list[dict[str, Any]]:
    """Split every TCP connection into request/response exchanges (data-bearing packets define the boundaries)."""
    conns: dict[tuple, dict[str, Any]] = {}
    done: list[Exchange] = []
    for p in pkts:
        if p.dport in SERVICE_PORTS and p.sport not in SERVICE_PORTS:
            key, c2s = (p.src, p.sport, p.dst, p.dport), True
        elif p.sport in SERVICE_PORTS and p.dport not in SERVICE_PORTS:
            key, c2s = (p.dst, p.dport, p.src, p.sport), False
        else:
            continue
        st = conns.setdefault(key, {"cur": None, "last_dir": None, "syn": False, "wait": False})
        if p.flags & SYN and c2s:
            st["syn"] = True
            st["wait"] = key[3] in TLS_PORTS
            if st["wait"] and st["cur"] is not None and st["cur"].resp_pkts:     # the port was reused: the server's handshake
                done.append(st["cur"])                                           # must not be counted into the old exchange
                st["cur"], st["last_dir"] = None, None
        if tls_noise(p, c2s, st["wait"]):
            continue
        if p.payload > 0 and not c2s:
            st["wait"] = False
        cur: Exchange | None = st["cur"]
        if p.payload > 0 and c2s and (cur is None or st["last_dir"] == "s2c"):
            if cur is not None:
                done.append(cur)
            cur = Exchange(key[0], key[1], key[2], key[3], p.bridge, conn_new=st["syn"], tls=key[3] in TLS_PORTS, start=p.ts, end=p.ts)
            st["cur"], st["syn"] = cur, False
        if cur is None:
            continue
        cur.ip_bytes += p.ip_len
        for bit, name in ((FIN, "FIN"), (SYN, "SYN"), (RST, "RST")):
            if p.flags & bit:
                cur.flags.add(name)
        if p.payload > 0:
            cur.end = p.ts
            if c2s:
                cur.req_pkts += 1
                cur.req_bytes += p.payload
            else:
                cur.resp_pkts += 1
                cur.resp_bytes += p.payload
                if cur.first_response is None:
                    cur.first_response = p.ts
            st["last_dir"] = "c2s" if c2s else "s2c"
    done.extend(st["cur"] for st in conns.values() if st["cur"] is not None)
    done.sort(key=lambda e: (e.start, e.client, e.cport))
    return [e.row() for e in done]
