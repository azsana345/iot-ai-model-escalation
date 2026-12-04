"""Online version of dataset.netflow."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..common.canon import sha256_hex
from ..dataset.netflow import FIN, RST, SERVICE_PORTS, SYN, TLS_PORTS, Exchange, Pkt, tls_noise


@dataclass
class _Conn:
    cur: Exchange | None = None
    last_dir: str | None = None
    syn: bool = False
    rev: int = 0
    dirty: bool = False                # changed since the last emission
    last_seen: float = 0.0
    closed: bool = False
    wait: bool = False                 # TLS: nothing from the server yet


def obs_id(x: Exchange) -> str:
    return "lo-" + sha256_hex(f"{x.client}|{x.cport}|{x.server}|{x.sport}|{x.start:.6f}")[:16]


@dataclass
class LiveTracker:
    idle_s: float = 0.25
    forget_s: float = 300.0
    reset_reused_tls: bool = False
    conns: dict[tuple, _Conn] = field(default_factory=dict)

    def _emit(self, st: _Conn, reason: str) -> dict[str, Any]:
        x = st.cur
        assert x is not None
        st.rev += 1
        st.dirty = False
        return {"obs_id": obs_id(x), "rev": st.rev, "close_reason": reason, **x.row()}

    def feed(self, p: Pkt) -> list[dict[str, Any]]:
        if p.dport in SERVICE_PORTS and p.sport not in SERVICE_PORTS:
            key, c2s = (p.src, p.sport, p.dst, p.dport), True
        elif p.sport in SERVICE_PORTS and p.dport not in SERVICE_PORTS:
            key, c2s = (p.dst, p.dport, p.src, p.sport), False
        else:
            return []
        out: list[dict[str, Any]] = []
        st = self.conns.setdefault(key, _Conn())
        st.last_seen = p.ts
        if p.flags & SYN and c2s:
            if self.reset_reused_tls and key[3] in TLS_PORTS and st.cur is not None and st.cur.resp_pkts:
                if st.dirty:
                    out.append(self._emit(st, "superseded"))
                st.cur, st.last_dir = None, None
            st.syn, st.closed, st.wait = True, False, key[3] in TLS_PORTS
        if tls_noise(p, c2s, st.wait):
            return out
        if p.payload > 0 and not c2s:
            st.wait = False
        if p.payload > 0 and c2s and (st.cur is None or st.last_dir == "s2c"):
            if st.cur is not None and st.dirty:
                out.append(self._emit(st, "superseded"))
            st.cur = Exchange(key[0], key[1], key[2], key[3], p.bridge, conn_new=st.syn, tls=key[3] in TLS_PORTS, start=p.ts, end=p.ts)
            st.syn, st.rev, st.dirty = False, 0, False
        x = st.cur
        if x is None:
            return out
        x.ip_bytes += p.ip_len
        for bit, name in ((FIN, "FIN"), (SYN, "SYN"), (RST, "RST")):
            if p.flags & bit:
                x.flags.add(name)
        if p.payload > 0:
            x.end, st.dirty = p.ts, True
            if c2s:
                x.req_pkts += 1
                x.req_bytes += p.payload
            else:
                x.resp_pkts += 1
                x.resp_bytes += p.payload
                if x.first_response is None:
                    x.first_response = p.ts
            st.last_dir = "c2s" if c2s else "s2c"
        if p.flags & (FIN | RST):
            st.closed = True
            if st.dirty and (x.resp_pkts or p.flags & RST):
                out.append(self._emit(st, "closed"))
        return out

    def tick(self, now: float) -> list[dict[str, Any]]:
        """Emit exchanges that went quiet; forget connections not seen for a long time."""
        out = [self._emit(st, "idle") for st in self.conns.values()
               if st.dirty and st.cur is not None and st.last_dir == "s2c" and now - st.cur.end >= self.idle_s]
        for k in [k for k, st in self.conns.items() if not st.dirty and now - st.last_seen > self.forget_s]:
            del self.conns[k]
        return out
