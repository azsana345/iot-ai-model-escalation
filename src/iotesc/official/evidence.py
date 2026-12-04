"""Verify the official dataset from its own raw evidence only."""
from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd

from ..audit import compare as AC
from ..audit import facts as AF
from ..common.util import parse_iso, read_jsonl
from ..dataset.common import ROOT
from . import captures
from ..common.paths import guard_output

LIVE = {"gateway_evidence.jsonl": "gateway/gateway_evidence.jsonl", "network_arrivals.jsonl": "gateway/network_arrivals.jsonl",
        "sensor_feed.jsonl": "sensor/sensor_feed.jsonl", "host_evidence_approved.jsonl": "host-approved/host_evidence.jsonl",
        "host_evidence_unauthorized.jsonl": "host-unauthorized/host_evidence.jsonl", "integrity_evidence.jsonl": "integrity/integrity_evidence.jsonl",
        "device_activity.jsonl": "simulator/device_activity.jsonl"}
OFFICIAL = ROOT / "datasets/IoT-AI-Escalation-Dataset-v1.0"
RUN_FILES = ("executions.jsonl", "plan.jsonl", "plan_manifest.json", "ground_truth.jsonl", "ground_truth_final.jsonl", "validation_summary.json", "deployment.json")


def link(src: Path, dst: Path) -> None:
    assert not dst.parent.resolve().is_relative_to(OFFICIAL.resolve()), f"refusing to write into the dataset: {dst}"
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.exists() and not dst.exists():
        dst.symlink_to(src.resolve())


def mirror(ds: Path, run: str, keys: Path, tmp: Path) -> Path:
    """A project-shaped directory for one run that points into the released files."""
    base = tmp / run
    logs = ds / "raw_evidence/logs" / run
    for f in RUN_FILES:
        link(logs / f, base / "experiments/scenarios" / run / f)
    for f, to in LIVE.items():
        link(logs / f, base / "datasets/raw/live" / to)
    for p in logs.glob("agent_reports_*.jsonl"):
        link(p, base / "datasets/raw/live/agents" / p.stem.removeprefix("agent_reports_") / "agent_reports.jsonl")
    for p in logs.glob("external_*.jsonl"):
        link(p, base / "datasets/raw/live/external" / p.stem.removeprefix("external_") / "external_endpoint_log.jsonl")
    summ = json.loads((logs / "validation_summary.json").read_text())
    for f in sorted((ds / "raw_evidence/pcap" / run).iterdir()):      # file by file: a linked directory would let writes reach the dataset
        link(f, base / summ["pcap_dir"] / f.name)
    link(logs / "tcpdump.log", base / summ["pcap_dir"] / "tcpdump.log")
    link(keys, base / "secrets/keyring.json")
    for f in ("datasets/generated/topology/topology.json", "datasets/generated/tasks/collaboration_v1"):
        link(ROOT / f, base / f)
    cfg = json.loads((logs / "plan_manifest.json").read_text()).get("external_endpoints")
    if cfg:
        link(ROOT / cfg, base / cfg)
    return base


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="datasets/IoT-AI-Escalation-Dataset-v1.0")
    ap.add_argument("--keys", default="datasets/supplements/v1.0-public-keyring/keyring_public.json")
    ap.add_argument("--out", default="reproduced/evidence")
    ap.add_argument("--runs", nargs="*")
    a = ap.parse_args()
    guard_output(a.out)          # never into the released dataset or the reported results
    ds, out, keys = ROOT / a.dataset, ROOT / a.out, ROOT / a.keys
    if out.resolve().is_relative_to(ds.resolve()):
        raise SystemExit("the report is never written into the dataset")
    out.mkdir(parents=True, exist_ok=True)
    rep: dict[str, Any] = {"dataset": a.dataset, "inputs": "released files only (raw_evidence, data, manifests) plus the public test keyring and the topology generated from configs"}

    bad = [n for line in (ds / "manifests/checksums.sha256").read_text().splitlines() for d, n in [line.split("  ", 1)] if sha256(ds / n) != d]
    rep["1_checksums"] = {"files": len((ds / "manifests/checksums.sha256").read_text().splitlines()), "mismatches": bad, "pass": not bad}
    print("1 checksums", "pass" if not bad else bad[:5], flush=True)

    caps = json.loads((ds / "raw_evidence/capture_manifest.json").read_text())["captures"]
    diff = []
    for c in caps:
        _, info = captures.raw_packets(ds / "raw_evidence/pcap" / c["capture_filename"])
        if info["packets"] != c["packet_count"] or not info["valid_header"]:
            diff.append(c["capture_filename"])
    rep["2_pcap_parsing"] = {"files": len(caps), "packets": sum(c["packet_count"] for c in caps), "count_mismatches": diff, "pass": not diff}
    print("2 pcaps", len(caps), "files", "pass" if not diff else diff[:5], flush=True)

    ne = pd.read_csv(ds / "data/network_evidence.csv", low_memory=False, dtype=str, keep_default_na=False)   # empty stays "", as in the build
    gt = pd.read_csv(ds / "data/ground_truth.csv", low_memory=False)
    runs = a.runs or sorted(gt.run_id.unique())
    rec, links, avail, facts = [], {"compared": 0, "same_flow": 0, "differences": []}, {"requests": 0, "observations_used": 0, "late": [], "unknown": []}, []
    with tempfile.TemporaryDirectory() as td:
        for run in runs:
            base = mirror(ds, run, keys, Path(td))
            ev = ne[ne.run_id == run].to_dict("records")
            r, flows = captures.reconstruct(run, ev, base / "experiments/scenarios")
            rec.append({k: v for k, v in r.items() if k != "not_reconstructable_from_pcap"})
            lk = flows[0].get("_links", {}) if flows else {}
            for x in ev:
                if x["exchange_id"] in lk:
                    links["compared"] += 1
                    if lk[x["exchange_id"]]["flow_id"] == x["flow_id"]:
                        links["same_flow"] += 1
                    elif len(links["differences"]) < 20:
                        links["differences"].append(x["exchange_id"])
            arr = {(o["obs_id"], o["rev"]): parse_iso(o["arrived_at"]).timestamp() for o in read_jsonl(base / "datasets/raw/live/gateway/network_arrivals.jsonl")}
            for g in read_jsonl(base / "datasets/raw/live/gateway/gateway_evidence.jsonl"):
                v = (g.get("network_view") or {}).get("settled") or {}
                if not v:
                    continue
                avail["requests"] += 1
                t = parse_iso(g["network_view"]["evaluated_at"]).timestamp()
                for oid, o in (v.get("observations") or {}).items():
                    avail["observations_used"] += 1
                    at = arr.get((oid, o["rev"]))
                    if at is None:
                        avail["unknown"].append(f"{run}/{oid}")
                    elif at > t + 1e-6:
                        avail["late"].append(f"{run}/{oid}")
            facts += AF.collect(run, base)["facts"]
            print("  ", run, f"exchanges {r['identical']}/{r['rows_in_dataset']}", flush=True)
    ex = {x for r in rec for x in [*r["missing"], *(d["exchange_id"] for d in r["differences"])]}
    from .validate import RECONSTRUCTION_EXCEPTIONS
    rep["3_features"] = {"exchanges": sum(r["rows_in_dataset"] for r in rec), "identical": sum(r["identical"] for r in rec),
                         "only_in_reconstruction": sum(r["only_in_reconstruction"] for r in rec), "differences": sorted(ex),
                         "documented_exceptions": {x: RECONSTRUCTION_EXCEPTIONS[x] for x in ex if x in RECONSTRUCTION_EXCEPTIONS},
                         "pass": not (ex - set(RECONSTRUCTION_EXCEPTIONS)) and not sum(r["only_in_reconstruction"] for r in rec), "per_run": rec}
    rep["4_request_to_flow"] = links | {"pass": links["compared"] == links["same_flow"]}
    rep["5_evidence_availability"] = {"requests_with_network_view": avail["requests"], "observations_used": avail["observations_used"],
                                      "arrived_after_evaluation": avail["late"][:20], "not_found_in_arrivals": avail["unknown"][:20],
                                      "pass": not avail["late"] and not avail["unknown"]}
    dec = pd.read_csv(ds / "data/authorization_decisions.csv", low_memory=False)
    df, summ = AC.compare(facts, gt[gt.run_id.isin(runs)], {(r.run_id, r.event_id): r.decision for r in dec.itertuples()})
    from .validate import DEFINITION
    un = df[(df.status.isin(["DISAGREE", "no_records"])) & ~df.variant.isin(DEFINITION)]
    rep["6_ground_truth"] = {"label_values_compared": int(df.status.isin(["agree", "DISAGREE"]).sum()), "agree": int((df.status == "agree").sum()),
                             "differ_by_definition": int((df.status == "DISAGREE").sum() - len(un)), "unexplained": len(un), "unobservable": int((df.status == "unobservable").sum()),
                             "record_agreement": AC.sources(facts), "by_field": summ["by_field"], "pass": len(un) == 0}
    df.to_csv(out / "ground_truth_reconstruction.csv", index=False, lineterminator="\n")
    rep["all_pass"] = all(v["pass"] for k, v in rep.items() if isinstance(v, dict) and "pass" in v)
    (out / "evidence_verification.json").write_text(json.dumps(rep, indent=1, default=str) + "\n")
    for k, v in rep.items():
        if isinstance(v, dict) and "pass" in v:
            print(k, "PASS" if v["pass"] else "FAIL", {x: y for x, y in v.items() if isinstance(y, (int, float)) and not isinstance(y, bool)})
    n_files = sum(1 for _ in ds.rglob("*"))
    assert all(not q.is_symlink() for q in ds.rglob("*")), "a link appeared inside the dataset"
    print("all pass:", rep["all_pass"], f"(dataset untouched: {n_files} entries, no links)")


if __name__ == "__main__":
    main()
