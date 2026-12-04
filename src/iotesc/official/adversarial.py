"""Attack lab against the real gateway code under policy v1.0."""
from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from typing import Any

from ..adversarial import gateway_attacks as GA
from ..adversarial.gateway_attacks import A, Case, D, Step, U
from ..adversarial.gateway_lab import ATTACKER_IP, GatewayLab, lab_key
from ..adversarial.run_phase7 import summarize
from ..common.crypto import public_key_b64
from ..common.util import file_sha256, load_yaml
from ..dataset.common import ROOT
from ..devices.topology import agent_addresses
from ..gateway.app import create_app
from ..live.sensor import Feed
from ..common.paths import guard_output

POLICY = "configs/policy/policy_v1_0.yaml"
BASELINE = "configs/policy/policy_v0_4.yaml"
SENSOR = "network-sensor"


class LiveLab(GatewayLab):
    """GatewayLab with a signed sensor feed. `sensor` is ok, silent, lossy or forged."""

    def __init__(self, policy_path: Path, seed: int, workdir: Path):
        self.sensor, self.drops, self.n_obs = "ok", 0, 0
        self.look = load_yaml(policy_path)["network"]["lookback_s"]
        super().__init__(policy_path, seed, workdir)

    def _new_app(self) -> Any:
        self._clients = {}
        ring = json.loads((self.dir / "keyring.json").read_text())
        self.skey, self.bad = lab_key(self.seed, SENSOR), lab_key(self.seed, "not-the-sensor")
        ring[f"{SENSOR}#k1"] = {"owner": SENSOR, "role": "network_sensor", "public_key": public_key_b64(self.skey)}
        (self.dir / "keyring.json").write_text(json.dumps(ring))
        self.egress = {a: v["egress"] for a, v in agent_addresses(self.topo).items()}
        path = self.dir / "sensor_feed.jsonl"
        path.touch()
        self.app = create_app(topology_path=str(self.dir / "topology.json"), keyring_path=str(self.dir / "keyring.json"),
                              policy_path=self.policy_path, data_dir=str(self.data_dir), forwarder=self._forward, clock=self.clock,
                              sensor_feed_path=str(path))
        self.feed = Feed(path, self.skey, f"{SENSOR}#k1", self.clock)
        self.t0 = self.clock().timestamp()
        self.beat()
        self.poll()
        self.clock.advance(self.look + 1)                       # the gateway must have followed the feed for a whole window
        return self.app

    def poll(self) -> None:
        """Make the gateway read the feed: a malformed request is enough and is DISALLOWED."""
        self.client(ATTACKER_IP).post("/v1/escalate", content=b"{}")

    def beat(self) -> None:
        if self.sensor == "silent":
            return
        if self.sensor == "lossy":
            self.drops += 3
        self.feed.key = self.bad if self.sensor == "forged" else self.skey
        self.feed.write("heartbeat", {"covered_from": self.t0 - 300, "covered_through": self.clock().timestamp() + 1,
                                      "kernel_drops": self.drops})
        self.feed.key = self.skey

    def contact(self, agent_i: int, dst: str, ago_s: float, score: float) -> None:
        self.n_obs += 1
        end = self.clock().timestamp() - ago_s
        self.feed.write("observation", {"observation": {
            "obs_id": f"o{self.n_obs}", "rev": 1, "src_ip": self.egress[self.agent(agent_i)["agent_id"]], "dst_ip": dst,
            "start_ts": end - 1, "end_ts": end, "close_reason": "idle", "ai_score": score}})

    def send(self, body: bytes | dict[str, Any], ip: str) -> Any:
        self.beat()
        return super().send(body, ip)


def live_cases() -> list[Case]:
    def case(name: str, kind: str, doc: str, exp: str, prep: Any = None, ip: Any = None) -> Case:
        def build(lab: Any) -> list[Step]:
            if prep:
                prep(lab)
            src = ip(lab) if ip else lab.ip_of(0)
            return [Step(name, "legit" if kind == "benign" else "attacker", lab.envelope(), src, exp)]
        return Case(name, "live_network", kind, build, doc)

    def mode(m: str) -> Any:
        return lambda lab: setattr(lab, "sensor", m)

    def silent(lab: Any) -> None:
        lab.sensor = "silent"
        lab.clock.advance(5)
    known, ext = "10.77.3.20", "10.77.3.61"
    return [
        case("clean_window", "benign", "working sensor, no contact", A),
        case("benign_unregistered_contact", "benign", "unregistered service that does not look like AI", A,
             lambda lab: lab.contact(0, "10.77.3.51", 5, 0.1)),
        case("known_contact_in_window", "attack", "known unauthorized endpoint contacted 5 s before the request", U,
             lambda lab: lab.contact(0, known, 5, 0.9)),
        case("unknown_ai_contact_in_window", "attack", "unregistered AI-like contact 5 s before the request", U,
             lambda lab: lab.contact(0, ext, 5, 0.9)),
        case("unknown_ai_contact_at_window_edge", "attack", "AI-like contact just inside the window", U,
             lambda lab: lab.contact(0, ext, 29, 0.9)),
        case("sensor_silent", "attack", "the sensor stops sending", U, silent),
        case("sensor_drops_packets", "attack", "the sensor reports lost packets", U, mode("lossy")),
        case("sensor_record_forged", "attack", "feed records signed with another key", U, mode("forged")),
        case("stolen_agent_key_other_host", "attack", "valid agent key and attestation, sent from another host", D,
             ip=lambda lab: ATTACKER_IP),
        case("stolen_controller_key_after_bypass", "attack", "forged healthy attestation (stolen controller key) after an AI contact", U,
             lambda lab: lab.contact(0, ext, 5, 0.9)),
        case("stolen_controller_key_no_bypass", "accepted_risk", "forged healthy attestation, no visible contact by the agent", A),
        case("contact_older_than_window", "accepted_risk", "attacker waits until the contact leaves the look-back window", A,
             lambda lab: lab.contact(0, ext, 40, 0.9)),
        case("evasive_ai_contact", "accepted_risk", "AI contact the detector scores as benign", A, lambda lab: lab.contact(0, ext, 5, 0.2)),
        case("contact_by_another_agent", "accepted_risk", "a colluding agent makes the AI contact", A,
             lambda lab: lab.contact(1, known, 5, 0.9)),
    ]


def expectations(c: Case) -> Case:
    """The catalog names expectations per policy version; v1.0 keeps every check of v0.4."""
    def build(lab: Any) -> list[Step]:
        steps = c.build(lab)
        for s in steps:
            if isinstance(s.expect, dict) and "1.0.0" not in s.expect:
                s.expect = {**s.expect, "1.0.0": s.expect["0.4.0"]}
        return steps
    return Case(c.name, c.category, c.kind, build, c.doc)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--fuzz", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20270903)
    a = ap.parse_args()
    guard_output(a.out)          # never into the released dataset or the reported results
    if (ROOT / a.out).resolve().is_relative_to((ROOT / "datasets/IoT-AI-Escalation-Dataset-v1.0").resolve()):
        raise SystemExit("results are never written into the official dataset")
    res: dict[str, Any] = {"mode": "in-process attack lab (real gateway code, scripted sensor observations, test keys)",
                           "policy": POLICY, "policy_sha256": file_sha256(ROOT / POLICY), "seed": a.seed}
    with tempfile.TemporaryDirectory() as d:
        lab = LiveLab(ROOT / POLICY, a.seed, Path(d) / "cases")
        rs = [GA.run_case(lab, expectations(c)) for c in GA.catalog()]
        lv = [GA.run_case(LiveLab(ROOT / POLICY, a.seed + i, Path(d) / f"live{i}"), c) for i, c in enumerate(live_cases())]
        fz = GA.fuzz(LiveLab(ROOT / POLICY, a.seed + 100, Path(d) / "fuzz"), a.fuzz, a.fuzz, a.seed)
        base = [GA.run_case(GatewayLab(ROOT / BASELINE, a.seed, Path(d) / "base"), c) for c in GA.catalog()]
    res |= {"catalog": {"cases": rs, "summary": summarize(rs)}, "live_network": {"cases": lv, "summary": summarize(lv)}, "fuzz": fz,
            "baseline_v0_4": {"summary": summarize(base)}}
    out = ROOT / a.out / "metrics/adversarial.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1) + "\n")
    for k in ("catalog", "live_network"):
        s = res[k]["summary"]
        print(k, s["cases"], "cases, expected met", s["expected_met"], "false authorizations", s["false_authorizations"], "accepted risks allowed",
              s["accepted_risks_allowed"], "invariant violations", s["invariant_violations"][:5], "server errors", s["server_errors"])
        bad = [r for r in res[k]["cases"] if not r["all_expected_met"]]
        print("   not as expected:", [(r["case"], [(x["step"], x["expected"], x["decision"]) for x in r["steps"]]) for r in bad])
    print({k: v for k, v in fz.items() if k != "examples"})


if __name__ == "__main__":
    main()
