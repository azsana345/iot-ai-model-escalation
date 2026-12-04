"""Live network evidence: the online tracker, the signed feed, and the gateway deciding on what had arrived."""
from __future__ import annotations

import json
import random
import struct
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from iotesc.common.crypto import Keyring, generate_private_key, public_key_b64, sign
from iotesc.common.util import load_yaml, read_jsonl
from iotesc.dataset.netflow import FIN, SYN, Pkt, exchanges
from iotesc.devices.topology import agent_addresses
from iotesc.gateway.app import create_app
from iotesc.live.detector import Detector, features
from iotesc.live.feed import SensorFeed
from iotesc.live.flow import LiveTracker
from iotesc.live.sensor import Feed, Sensor, parse_frame

ROOT = Path(__file__).resolve().parents[1]
POLICY = ROOT / "configs/policy/policy_v0_3_live.yaml"
UNAUTH, EXT, BENIGN = "10.77.3.20", "10.77.3.31", "10.77.3.41"


class FakeDet:
    threshold = 0.5

    def score(self, f):
        return 0.9 if f["log_duration"] > 1.0 else 0.1


def traffic(seed: int) -> list[Pkt]:
    r, out = random.Random(seed), []
    for c in range(12):
        t, sport = r.uniform(0, 30), 40000 + c
        srv = r.choice([UNAUTH, EXT, BENIGN])
        out.append(Pkt(t, "10.77.3.101", srv, sport, 8080, SYN, 60, 0, "b"))
        for _ in range(r.randint(1, 4)):
            for _ in range(r.randint(1, 3)):
                t += r.uniform(0.0001, 0.05)
                out.append(Pkt(t, "10.77.3.101", srv, sport, 8080, 0x18, 500, r.randint(1, 448), "b"))
            for _ in range(r.randint(1, 4)):
                t += r.uniform(0.001, 1.5)
                out.append(Pkt(t, srv, "10.77.3.101", 8080, sport, 0x18, 900, r.randint(1, 848), "b"))
            t += r.uniform(0.01, 3)
        if r.random() < 0.5:
            out.append(Pkt(t + 0.01, "10.77.3.101", srv, sport, 8080, FIN, 52, 0, "b"))
    return sorted(out, key=lambda p: p.ts)


@pytest.mark.parametrize("seed", range(8))
def test_live_tracker_ends_up_with_the_offline_exchanges(seed):
    pk = traffic(seed)
    tr, last = LiveTracker(idle_s=0.25), {}
    now = 0.0
    for p in pk:
        while now < p.ts:
            for o in tr.tick(now):
                last[o["obs_id"]] = o
            now += 0.05
        for o in tr.feed(p):
            last[o["obs_id"]] = o
    for o in tr.tick(pk[-1].ts + 10):
        last[o["obs_id"]] = o
    strip = lambda rows: sorted(({k: v for k, v in x.items() if k not in ("obs_id", "rev", "close_reason")} for x in rows),  # noqa: E731
                                key=lambda x: (x["start_ts"], x["src_port"]))
    off, live = strip(exchanges(pk)), strip(last.values())
    assert len(off) == len(live)
    for a, b in zip(off, live, strict=True):
        a, b = dict(a), dict(b)
        for k in ("tcp_flags_seen", "ip_bytes_total"):           # ACK/FIN bytes after the last data may arrive later
            a.pop(k), b.pop(k)
        assert a == b


def test_tracker_never_emits_an_exchange_without_response():
    tr = LiveTracker(idle_s=0.25)
    assert tr.feed(Pkt(1.0, "10.77.3.101", UNAUTH, 40000, 8080, 0x18, 100, 60, "b")) == []
    assert tr.tick(100.0) == []


def test_paused_stream_is_emitted_again_with_a_higher_revision():
    tr = LiveTracker(idle_s=0.25)
    tr.feed(Pkt(1.0, "10.77.3.101", UNAUTH, 40000, 8080, 0x18, 100, 60, "b"))
    tr.feed(Pkt(2.0, UNAUTH, "10.77.3.101", 8080, 40000, 0x18, 100, 60, "b"))
    a = tr.tick(2.3)
    tr.feed(Pkt(3.0, UNAUTH, "10.77.3.101", 8080, 40000, 0x18, 100, 60, "b"))
    b = tr.tick(3.3)
    assert a[0]["obs_id"] == b[0]["obs_id"] and (a[0]["rev"], b[0]["rev"]) == (1, 2)
    assert b[0]["end_ts"] == 3.0 and b[0]["resp_packets"] == 2


def test_parse_frame_reads_headers_only():
    ip = struct.pack("!BBHHHBBH4s4s", 0x45, 0, 1040, 0, 0, 64, 6, 0, bytes([10, 77, 3, 101]), bytes([10, 77, 3, 20]))
    tcp = struct.pack("!HHIIBBHHH", 40000, 8080, 1, 1, 0x50, 0x18, 0, 0, 0)
    p = parse_frame(b"\0" * 12 + b"\x08\x00" + ip + tcp, 5.0, "b")
    assert (p.src, p.dst, p.sport, p.dport, p.payload) == ("10.77.3.101", UNAUTH, 40000, 8080, 1000)
    assert parse_frame(b"\0" * 12 + b"\x86\xdd" + ip + tcp, 5.0, "b") is None
    assert parse_frame(b"\0" * 20, 5.0, "b") is None


def test_frozen_detector_matches_sklearn():
    if not (ROOT / "configs/live/detector_v2_gb.json").exists():
        pytest.skip("detector not exported")
    from iotesc.ml import detection as det
    from iotesc.ml.features import FEATURE_SETS, load_release
    from iotesc.ml.features import exchanges as ex
    d = Detector.load(ROOT / "configs/live/detector_v2_gb.json")
    x = ex(load_release(ROOT / "datasets/releases/v2"))
    x = x[x["path"] == "agent_egress"].reset_index(drop=True)
    cols = FEATURE_SETS["behavioural+registry"]
    assert d.cols == cols
    m = det.fit("gradient_boosting", x, cols, 0, load_yaml(ROOT / "configs/ml/phase5.yaml"))
    s = x.sample(200, random_state=1)
    ours = np.array([d.score(features(r, bool(r["dst_known_unauthorized"]), bool(r["dst_sanctioned"])))
                     for r in s.to_dict("records")])
    assert np.abs(ours - m.score(s, cols)).max() < 1e-9


@pytest.fixture
def live(gw, keys, tmp_path, topo):
    k = generate_private_key()
    ring = json.loads((tmp_path / "keyring.json").read_text())
    ring["network-sensor#k1"] = {"owner": "network-sensor", "role": "network_sensor", "public_key": public_key_b64(k)}
    (tmp_path / "keyring.json").write_text(json.dumps(ring))
    cfg = load_yaml(POLICY)["network"]
    path = tmp_path / "sensor_feed.jsonl"
    out = Feed(path, k, "network-sensor#k1", gw.clock)
    reg = {**load_yaml(ROOT / "configs/live/live_v3.yaml")["registry"]}
    sensor = Sensor(out, FakeDet(), reg, idle_s=0.25)
    addr = agent_addresses(topo)
    feed = SensorFeed(path, Keyring.from_file(tmp_path / "keyring.json"), cfg, {v["egress"]: a for a, v in addr.items()},
                      clock=gw.clock)

    class L:
        pass

    o = L()
    o.gw, o.sensor, o.feed, o.path, o.out, o.addr, o.key = gw, sensor, feed, path, out, addr, k
    o.t0 = gw.clock().timestamp()

    def hb(extra=0.0):
        sensor.heartbeat(o.t0, gw.clock().timestamp() + extra)

    def call(agent, dst, start, dur):
        sport = 40000 + random.randint(0, 20000)
        sensor.packet(Pkt(start, addr[agent]["egress"], dst, sport, 8080, 0x18, 300, 240, "b"))
        sensor.packet(Pkt(start + dur, dst, addr[agent]["egress"], 8080, sport, 0x18, 300, 240, "b"))
    o.hb, o.call = hb, call
    feed.poll()
    hb()
    feed.poll()
    return o


def warm(o, s=70):
    for _ in range(s):
        o.gw.clock.advance(1)
        o.hb()
        o.feed.poll()


def test_short_feed_is_missing_evidence(live):
    a = live.gw.agent(0)["agent_id"]
    p, d = live.feed.view(a, live.gw.clock().timestamp())
    assert p.truth == "UNKNOWN" and "shorter" in d["sensor_problem"]


def test_clean_feed_is_satisfied_and_host_outside_inventory_is_unknown(live):
    warm(live)
    t = live.gw.clock().timestamp()
    p, _ = live.feed.view(live.gw.agent(0)["agent_id"], t)
    assert p.truth == "SATISFIED" and p.verified
    assert live.feed.view(None, t)[0].truth == "UNKNOWN"


@pytest.mark.parametrize("dst,dur,truth", [(UNAUTH, 0.2, "VIOLATED"), (EXT, 5.0, "UNKNOWN"), (EXT, 0.2, "SATISFIED"),
                                           (BENIGN, 5.0, "SATISFIED")])
def test_contacts(live, dst, dur, truth):
    warm(live)
    a, t = live.gw.agent(0)["agent_id"], live.gw.clock().timestamp()
    live.call(a, dst, t - 10, dur)
    live.sensor.tick(t)
    live.hb()
    live.feed.poll()
    p, _ = live.feed.view(a, t)
    assert p.truth == truth and (truth != "VIOLATED" or not p.verified)
    assert live.feed.view(live.gw.agent(1)["agent_id"], t)[0].truth == "SATISFIED"        # other hosts unaffected


def test_evidence_that_has_not_arrived_is_not_used(live):
    """The exchange is over, but the sensor has not published it yet: the immediate view cannot know."""
    warm(live)
    a, t = live.gw.agent(0)["agent_id"], live.gw.clock().timestamp()
    live.call(a, UNAUTH, t - 0.2, 0.15)                      # ended 50 ms ago, idle time not over
    live.sensor.tick(t)
    live.hb()
    live.feed.poll()
    assert live.feed.view(a, t)[0].truth == "SATISFIED"
    assert live.feed.view(a, t, need_settled=True)[0].truth == "UNKNOWN"      # not confirmed yet: no claim
    live.gw.clock.advance(0.3)
    live.sensor.tick(live.gw.clock().timestamp())
    live.hb()
    live.feed.poll()
    assert live.feed.view(a, t, need_settled=True)[0].truth == "VIOLATED"


def test_contact_after_the_request_is_not_in_its_window(live):
    warm(live)
    a, t = live.gw.agent(0)["agent_id"], live.gw.clock().timestamp()
    live.call(a, UNAUTH, t + 0.01, 0.1)
    live.gw.clock.advance(1)
    live.sensor.tick(live.gw.clock().timestamp())
    live.hb()
    live.feed.poll()
    assert live.feed.view(a, t, need_settled=True)[0].truth == "SATISFIED"


@pytest.mark.parametrize("fault", ["late", "drops", "gap", "forged", "restart"])
def test_sensor_faults_make_evidence_missing(live, fault):
    warm(live)
    a = live.gw.agent(0)["agent_id"]
    if fault == "late":
        live.gw.clock.advance(5)
    elif fault == "drops":
        live.sensor.drops = 3
        live.hb()
    elif fault == "gap":
        live.out.seq += 1
        live.hb()
    elif fault == "forged":
        Feed(live.path, generate_private_key(), "network-sensor#k1", live.gw.clock).write("heartbeat", {
            "covered_from": 0, "covered_through": 9e9, "packets": 0, "kernel_drops": 0})
        live.hb()
    else:
        live.out.boot_id, live.out.seq = "other", 0
        live.hb()
    live.feed.poll()
    p, d = live.feed.view(a, live.gw.clock().timestamp())
    assert p.truth == "UNKNOWN" and not p.verified, (fault, d)


def test_other_signers_cannot_write_evidence(live):
    live.out.key, live.out.key_id = live.gw.keys["agent-01"], "agent-01#k1"
    live.hb()
    live.feed.poll()
    assert live.feed.bad_records == 1


def test_gateway_enforces_on_arrived_evidence_and_records_all_three_decisions(live, tmp_path):
    g = live.gw
    g.paths.update(policy_path=str(POLICY), data_dir=str(tmp_path / "gwl"), sensor_feed_path=str(live.path))
    client = TestClient(create_app(**g.paths, forwarder=g.forward, clock=g.clock), client=(live.addr["agent-01"]["edge"], 5000))
    g.client = client

    def envelope():                           # the policy binds attestations to the destination
        e = g.envelope()
        a = {**e["evidence"]["integrity"][0]["payload"], "schema": "integrity-attestation/v2", "bound_endpoint": "llm-approved"}
        e["evidence"]["integrity"] = [{"payload": a, "signature": sign(a, g.keys["integrity-controller"], "integrity-controller#k1")}]
        return e

    for _ in range(70):                       # the gateway only trusts what it followed itself
        g.clock.advance(1)
        live.hb(1.0)
        g.post(g.envelope(attest=False)) if _ % 30 == 0 else client.get("/health")
        live.feed.poll()
    live.hb(1.0)
    out = g.post(envelope())
    rec = read_jsonl(tmp_path / "gwl/gateway_evidence.jsonl")[-1]
    assert rec["policy_version"] == "0.3.0-live"
    assert rec["decision_without_network"] == "ALLOWED"
    assert out["decision"] == rec["decision"] == "ALLOWED", (out["reasons"], rec["network_view"])
    n = len(g.calls)
    t = g.clock().timestamp()
    live.call("agent-01", UNAUTH, t - 5, 0.2)
    live.sensor.tick(t)
    live.hb(1.0)
    out = g.post(envelope())
    rec = read_jsonl(tmp_path / "gwl/gateway_evidence.jsonl")[-1]
    assert out["decision"] == "UNRESOLVED" and len(g.calls) == n, "no model call on UNRESOLVED"
    assert rec["decision_without_network"] == "ALLOWED" and rec["decision_immediate"] == "UNRESOLVED"
    assert rec["network_view"]["settled"]["known_contacts"] == 1


def test_live_policy_refuses_to_start_without_a_feed(gw):
    with pytest.raises(ValueError, match="sensor feed"):
        create_app(**{**gw.paths, "policy_path": str(POLICY)}, forwarder=gw.forward, clock=gw.clock)


def test_live_policy_has_the_v03_predicates():
    base, ext, lv = (load_yaml(ROOT / f"configs/policy/{n}.yaml") for n in ("policy_v0_2", "policy_v0_3", "policy_v0_3_live"))
    drop = lambda p: {k: (v["mandatory"], v["on_violation"]) for k, v in p.items()}  # noqa: E731
    assert drop(lv["predicates"]) == drop({**base["predicates"], **ext["predicates_added"]})
    assert {k: lv["network"][k] for k in ext["network"]} == ext["network"] and lv["freshness"] == base["freshness"]
    cfg = load_yaml(ROOT / "configs/live/live_v3.yaml")
    assert lv["network"]["live"]["settle_extra_s"] > cfg["idle_s"]
    assert all(lv["network"]["live"]["registry"][k] == cfg["registry"][k] for k in ("known_unauthorized", "sanctioned"))
