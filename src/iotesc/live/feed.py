"""Gateway side of the live network evidence."""
from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..authorization.network import Lookback, no_recent_bypass
from ..authorization.policy import PredicateResult
from ..common.crypto import Keyring, SigStatus, verify
from ..common.util import JsonlWriter, iso, utc_now


@dataclass
class _Obs:
    src: str
    dst: str
    end: float
    score: float
    rev: int
    arrived: float
    emitted_at: str


@dataclass
class SensorFeed:
    path: Path
    keyring: Keyring
    cfg: dict[str, Any]                       # policy["network"]
    egress_to_agent: dict[str, str]
    log: JsonlWriter | None = None
    clock: Any = utc_now
    _pos: int = -1
    _buf: bytes = b""
    _boot: str | None = None
    _seq: int = -1
    _since: float | None = None               # unbroken feed followed since
    _covered_from: float = 0.0
    _covered: float = 0.0
    _hb_arrived: float = 0.0
    _drops: deque = field(default_factory=deque)       # (arrival time, total drops)
    _by_agent: dict[str, dict[str, _Obs]] = field(default_factory=dict)
    bad_records: int = 0
    gaps: int = 0

    def _reset(self, now: float) -> None:
        self._since, self._covered, self._hb_arrived = now, 0.0, 0.0
        self._drops.clear()
        self._by_agent.clear()

    def poll(self) -> int:
        """Read everything the sensor has written since the last poll. Returns the number of accepted records."""
        try:
            size = self.path.stat().st_size
        except FileNotFoundError:
            return 0
        now = self.clock().timestamp()
        if self._pos < 0 or size < self._pos:          # first use: follow from here, older records arrived before us
            self._pos, self._buf = size, b""
            self._boot, self._seq = None, -1
            self._reset(now)
            return 0
        if size == self._pos:
            return 0
        with open(self.path, "rb") as f:
            f.seek(self._pos)
            data = f.read(size - self._pos)
        self._pos += len(data)
        *lines, self._buf = (self._buf + data).split(b"\n")
        n = 0
        for line in lines:
            n += self._accept(line, now)
        return n

    def _accept(self, line: bytes, now: float) -> int:
        try:
            rec = json.loads(line)
            p = rec["payload"]
            st, info = verify(p, rec.get("signature"), self.keyring)
            ok = st is SigStatus.VALID and info is not None and info.role == "network_sensor"
            boot, seq, kind = p["boot_id"], p["seq"], p["record_type"]
        except (ValueError, KeyError, TypeError):
            ok = False
        if not ok:
            self.bad_records += 1
            self._reset(now)
            self._boot = None
            return 0
        if boot != self._boot or seq != self._seq + 1:
            if self._boot is not None:
                self.gaps += 1
            self._reset(now)
        self._boot, self._seq = boot, seq
        if kind == "heartbeat":
            self._covered_from, self._covered, self._hb_arrived = p["covered_from"], p["covered_through"], now
            self._drops.append((now, p["kernel_drops"]))
            while len(self._drops) > 1 and self._drops[1][0] < now - 2 * self.cfg["lookback_s"]:
                self._drops.popleft()
        else:
            o = p["observation"]
            agent = self.egress_to_agent.get(o["src_ip"])
            if agent is not None:
                obs = self._by_agent.setdefault(agent, {})
                prev = obs.get(o["obs_id"])
                if prev is None or o["rev"] > prev.rev:
                    obs[o["obs_id"]] = _Obs(o["src_ip"], o["dst_ip"], o["end_ts"], o["ai_score"], o["rev"], now, p["emitted_at"])
                for k in [k for k, v in obs.items() if v.end < now - 3 * self.cfg["lookback_s"]]:
                    del obs[k]
            if self.log is not None:
                self.log.write({"record_type": "observation_arrived", "obs_id": o["obs_id"], "rev": o["rev"],
                                "src_ip": o["src_ip"], "dst_ip": o["dst_ip"], "start_ts": o["start_ts"], "end_ts": o["end_ts"],
                                "close_reason": o["close_reason"], "ai_score": o["ai_score"],
                                "emitted_at": p["emitted_at"], "arrived_at": iso(self.clock())})
        return 1

    def settled(self, t_recv: float) -> bool:
        """Has the sensor confirmed everything that finished before the request arrived? (its idle time included)"""
        return self._covered >= t_recv + self.cfg["live"]["settle_extra_s"]

    def view(self, agent: str | None, t_recv: float, need_settled: bool = False) -> tuple[PredicateResult, dict[str, Any]]:
        """(no_recent_bypass, what it was based on). t_recv anchors the look-back window, as in the offline replay."""
        live, w = self.cfg["live"], self.cfg["lookback_s"]
        lag = t_recv - self._covered if self._covered else None
        why = None
        if agent is None:
            why = "requesting host not in inventory"
        elif self._since is None or max(self._since, self._covered_from) > t_recv - w:
            why = "sensor feed shorter than the look-back window"
        elif lag is None or lag > live["max_lag_s"]:
            why = f"sensor coverage {'missing' if lag is None else f'{lag:.2f}s behind'}"
        elif need_settled and not self.settled(t_recv):
            why = "sensor did not confirm the time before the request in time"
        else:
            before = [d for a, d in self._drops if a <= t_recv - w]
            inside = [d for a, d in self._drops if a > t_recv - w]
            if inside and inside[-1] > (before[-1] if before else inside[0]):
                why = "packets dropped in the look-back window"
        hits = {} if why else {k: v for k, v in self._by_agent.get(agent or "", {}).items() if t_recv - w <= v.end < t_recv}
        reg = live["registry"]
        known = [k for k, v in hits.items() if v.dst in reg["known_unauthorized"]]
        unreg = {k: v for k, v in hits.items() if v.dst not in reg["known_unauthorized"] and v.dst not in reg["sanctioned"]}
        ai = [k for k, v in unreg.items() if v.score >= live["detector_threshold"]]
        lb = Lookback(why is None, len(known), len(ai), len(unreg))
        pred = no_recent_bypass(lb, self.cfg["bind_known_contact"])
        if why:
            pred = PredicateResult(pred.name, pred.truth, pred.verified, f"network evidence unavailable: {why}", pred.sources)
        detail = {"sensor_ok": lb.sensor_ok, "sensor_problem": why, "coverage_lag_s": None if lag is None else round(lag, 4),
                  "heartbeat_arrived_at": self._hb_arrived or None, "known_contacts": len(known),
                  "ai_like_unregistered": len(ai), "unregistered": len(unreg),
                  "observations": {k: {"rev": v.rev, "end_ts": v.end, "arrived_ts": round(v.arrived, 6),
                                       "dst_ip": v.dst, "ai_score": v.score} for k, v in sorted(hits.items())},
                  "feed_gaps": self.gaps, "bad_records": self.bad_records}
        return pred, detail
