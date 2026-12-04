"""Live network sensor."""
from __future__ import annotations

import json
import os
import secrets
import select
import socket
import struct
import time
from pathlib import Path
from typing import Any

from ..common.crypto import load_private_key, sign
from ..common.util import env, iso, load_yaml, utc_now
from ..dataset.netflow import Pkt
from .detector import Detector, features
from .flow import LiveTracker

ETH_P_ALL, SNAPLEN = 0x0003, 128
SO_TIMESTAMPNS = 35
SOL_PACKET, PACKET_STATISTICS = 263, 6


def parse_frame(buf: bytes, ts: float, bridge: str) -> Pkt | None:
    """Ethernet/IPv4/TCP headers only; payload length comes from the IP total length."""
    if len(buf) < 34 or buf[12:14] != b"\x08\x00":
        return None
    ihl = (buf[14] & 0x0F) * 4
    if buf[14] >> 4 != 4 or buf[23] != 6 or len(buf) < 14 + ihl + 14:
        return None
    if struct.unpack("!H", buf[20:22])[0] & 0x1FFF:              # later IP fragments carry no TCP header
        return None
    total = struct.unpack("!H", buf[16:18])[0]
    t = 14 + ihl
    sport, dport = struct.unpack("!HH", buf[t:t + 4])
    off = (buf[t + 12] >> 4) * 4
    plen = max(0, total - ihl - off)
    return Pkt(ts, socket.inet_ntoa(buf[26:30]), socket.inet_ntoa(buf[30:34]), sport, dport, buf[t + 13], total, plen, bridge,
               buf[t + off] if plen and len(buf) > t + off else -1)


class Feed:
    """Append-only signed feed."""

    def __init__(self, path: Path, key: Any, key_id: str, clock=utc_now):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(path, "ab", buffering=0)
        self.key, self.key_id, self.clock = key, key_id, clock
        self.boot_id, self.seq = secrets.token_hex(8), 0

    def write(self, kind: str, body: dict[str, Any]) -> None:
        p = {"schema": "live-network/v1", "record_type": kind, "sensor_id": "network-sensor", "boot_id": self.boot_id,
             "seq": self.seq, "emitted_at": iso(self.clock()), **body}
        self.seq += 1
        self.f.write(json.dumps({"payload": p, "signature": sign(p, self.key, self.key_id)},
                                separators=(",", ":")).encode() + b"\n")


class Sensor:
    def __init__(self, feed: Feed, detector: Detector, registry: dict[str, list[str]], *, idle_s: float):
        self.feed, self.det = feed, detector
        self.known, self.sanctioned = set(registry["known_unauthorized"]), set(registry["sanctioned"])
        self.watch = set(registry["watch_sources"])
        self.tracker = LiveTracker(idle_s=idle_s)
        self.n_packets = self.drops = 0

    def publish(self, obs: list[dict[str, Any]]) -> None:
        for o in obs:
            if o["src_ip"] not in self.watch:
                continue
            k, s = o["dst_ip"] in self.known, o["dst_ip"] in self.sanctioned
            o["ai_score"] = round(self.det.score(features(o, k, s)), 9)
            self.feed.write("observation", {"observation": o})

    def packet(self, p: Pkt) -> None:
        self.n_packets += 1
        self.publish(self.tracker.feed(p))

    def tick(self, now: float) -> None:
        self.publish(self.tracker.tick(now))

    def heartbeat(self, covered_from: float, covered_through: float) -> None:
        self.feed.write("heartbeat", {"covered_from": covered_from, "covered_through": covered_through,
                                      "packets": self.n_packets, "kernel_drops": self.drops})


def open_socket(bridge: str, timeout_s: float = 120.0) -> socket.socket:
    end = time.monotonic() + timeout_s
    while not Path(f"/sys/class/net/{bridge}").exists():
        if time.monotonic() > end:
            raise SystemExit(f"bridge {bridge} never appeared")
        time.sleep(0.5)
    s = socket.socket(socket.AF_PACKET, socket.SOCK_RAW, socket.htons(ETH_P_ALL))
    s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 8 << 20)
    s.setsockopt(socket.SOL_SOCKET, SO_TIMESTAMPNS, 1)
    s.bind((bridge, 0))
    s.setblocking(False)
    return s


def drain(s: socket.socket, bridge: str, sensor: Sensor, limit: int = 5000) -> bool:
    """Read what is queued. Returns True when the queue was emptied."""
    for _ in range(limit):
        try:
            buf, anc, _, _ = s.recvmsg(SNAPLEN, 64)
        except BlockingIOError:
            return True
        ts = time.time()
        for level, typ, data in anc:
            if level == socket.SOL_SOCKET and typ == SO_TIMESTAMPNS:
                sec, ns = struct.unpack("ll", data[:16])
                ts = sec + ns / 1e9
        p = parse_frame(buf, ts, bridge)
        if p is not None:
            sensor.packet(p)
    return False


def main() -> None:
    cfg = load_yaml(env("LIVE_CONFIG", "/app/configs/live/live_v3.yaml"))
    bridge = cfg["bridge"]
    s = open_socket(bridge)
    key = load_private_key(env("KEY_PATH"))
    os.setgroups([])
    os.setgid(int(env("RUN_GID")))
    os.setuid(int(env("RUN_UID")))                                # root is only needed to open the socket
    feed = Feed(Path(env("DATA_DIR")) / "sensor_feed.jsonl", key, "network-sensor#k1")
    sensor = Sensor(feed, Detector.load(env("DETECTOR_PATH")), cfg["registry"], idle_s=cfg["idle_s"])
    covered_from = time.time()
    last_hb = 0.0
    print(f"live sensor on {bridge}, boot {feed.boot_id}", flush=True)
    while True:
        select.select([s], [], [], cfg["tick_s"])
        now = time.time()                                        # taken before draining: everything older is processed
        empty = drain(s, bridge, sensor)
        _, dropped = struct.unpack("II", s.getsockopt(SOL_PACKET, PACKET_STATISTICS, 8))
        sensor.drops += dropped                                  # reading the counter resets it
        sensor.tick(now)
        if empty and now - last_hb >= cfg["heartbeat_s"]:
            sensor.heartbeat(covered_from, now)
            last_hb = now


if __name__ == "__main__":
    main()
