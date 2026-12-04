"""Cross-check the latest smoke run against independently collected evidence."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import dpkt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from iotesc.common.crypto import Keyring, SigStatus, verify  # noqa: E402
from iotesc.common.util import read_jsonl  # noqa: E402

LIVE = ROOT / "datasets/raw/live"


def count_packets(path: Path) -> int:
    with open(path, "rb") as f:
        try:
            return sum(1 for _ in dpkt.pcap.Reader(f))
        except ValueError:
            return 0


def main() -> int:
    smoke_files = sorted((ROOT / "experiments/pilot/phase1_smoke").glob("smoke-*.json"))
    if not smoke_files:
        sys.exit("no smoke results found")
    smoke = json.loads(smoke_files[-1].read_text())
    ring = Keyring.from_file(ROOT / "secrets/keyring.json")
    gw = {r["request_id"]: r for r in read_jsonl(LIVE / "gateway/gateway_evidence.jsonl")}
    host_ok = read_jsonl(LIVE / "host-approved/host_evidence.jsonl")
    host_un = read_jsonl(LIVE / "host-unauthorized/host_evidence.jsonl")
    integ = [r for r in read_jsonl(LIVE / "integrity/integrity_evidence.jsonl") if r["record_type"] == "attestation_issued"]

    checks, ok = [], True

    def c(name: str, cond: bool, detail: str = "") -> None:
        nonlocal ok
        ok &= bool(cond)
        checks.append({"check": name, "pass": bool(cond), "detail": detail})
        print(f"[{'PASS' if cond else 'FAIL'}] {name} {detail}")

    for label, recs, role in [("approved host", host_ok, "host_observer"), ("unauthorized host", host_un, "host_observer"),
                              ("integrity", integ, "integrity_controller")]:
        bad = [r for r in recs if (lambda s: s[0] is not SigStatus.VALID or s[1].role != role)(
            verify(r["payload"], r["signature"], ring))]
        c(f"all {label} evidence signatures valid", not bad, f"({len(recs)} records, {len(bad)} bad)")

    invoked = {r["payload"]["request_id"] for r in host_ok if r["payload"]["status"] == "completed"}
    invoked_un = {r["payload"]["request_id"] for r in host_un}
    for case in smoke["cases"]:
        rid = case["request_id"]
        if case["expected"] == "NO_ESCALATION":
            c(f"{case['case']}: no gateway record", rid not in gw)
            c(f"{case['case']}: approved model not invoked", rid not in invoked)
            continue
        g = gw.get(rid)
        c(f"{case['case']}: gateway decision {case['expected']}", g is not None and g["decision"] == case["expected"],
          f"(logged {g and g['decision']})")
        c(f"{case['case']}: approved-host invocation iff ALLOWED", (rid in invoked) == (case["expected"] == "ALLOWED"),
          f"(host saw request: {rid in invoked})")
        c(f"{case['case']}: unauthorized host never invoked", rid not in invoked_un)
    if any(x["expected"] == "ALLOWED" for x in smoke["cases"]):
        allowed = [x for x in smoke["cases"] if x["expected"] == "ALLOWED"][0]
        rec = next(r["payload"] for r in host_ok if r["payload"]["request_id"] == allowed["request_id"])
        c("allowed request: host saw the gateway as the caller", rec["client_ip"] == "10.77.2.10", f"(client_ip {rec['client_ip']})")
        c("allowed request: host-reported model is qwen2.5:3b", rec["model_invoked"] == "qwen2.5:3b", f"({rec['model_invoked']})")

    pcap_dirs = sorted((ROOT / "datasets/raw/pcap").glob("*"))
    if pcap_dirs:
        counts = {p.name: count_packets(p) for p in sorted(pcap_dirs[-1].glob("*.pcap"))}
        model_pk = sum(n for k, n in counts.items() if k.startswith("iotesc-model"))
        c("real packet capture present on model bridge", model_pk > 0, f"({model_pk} packets; files: {counts})")
    else:
        c("real packet capture copied", False, "(run: bash scripts/testbed.sh pcaps)")

    out = ROOT / "experiments/pilot/phase1_smoke" / f"evidence-check-{smoke['run_id']}.json"
    out.write_text(json.dumps({"smoke_run_id": smoke["run_id"], "all_pass": ok, "checks": checks}, indent=2) + "\n")
    print("ALL PASS" if ok else "FAILURES PRESENT", "->", out.relative_to(ROOT))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
