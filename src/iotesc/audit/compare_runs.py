from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from ..common.util import file_sha256

VOLATILE = re.compile(r"(created_at|generated_at|generated_utc|source_sha256|source_tree_sha256|offline_policy_eval_ms_per_request)$")


def _walk(a: Any, b: Any, p: str, out: list[str]) -> None:
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            _walk(a.get(k), b.get(k), f"{p}.{k}", out)
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            _walk(x, y, f"{p}[{i}]", out)
    elif a != b:
        out.append(p)


def compare_outputs(old: Path, new: Path) -> dict[str, Any]:
    fa = {p.relative_to(old).as_posix() for p in old.rglob("*") if p.is_file()}
    fb = {p.relative_to(new).as_posix() for p in new.rglob("*") if p.is_file()}
    res: dict[str, Any] = {"identical": 0, "only_run_metadata": [], "results_differ": [], "only_old": sorted(fa - fb), "only_new": sorted(fb - fa)}
    for f in sorted(fa & fb):
        a, b = old / f, new / f
        if file_sha256(a) == file_sha256(b):
            res["identical"] += 1
        elif f.endswith(".json"):
            d: list[str] = []
            _walk(json.loads(a.read_text()), json.loads(b.read_text()), "", d)
            # a manifest of hashes changes when a file it lists changed only in metadata
            hard = [p for p in d if not VOLATILE.search(p) and not f.endswith("MANIFEST.json")]
            (res["results_differ"] if hard else res["only_run_metadata"]).append({"file": f, "fields": (hard or d)[:10]})
        elif f.endswith(".pdf"):
            strip = lambda p: re.sub(rb"/CreationDate \([^)]*\)", b"", p.read_bytes())  # noqa: E731
            (res["only_run_metadata"] if strip(a) == strip(b) else res["results_differ"]).append({"file": f, "fields": ["creation date"]})
        else:
            la, lb = a.read_text().splitlines(), b.read_text().splitlines()
            diff = [(x, y) for x, y in zip(la, lb, strict=False) if x != y]
            timing = len(la) == len(lb) and all("offline policy evaluation" in x for x, _ in diff)
            (res["only_run_metadata"] if timing else res["results_differ"]).append({"file": f, "fields": [x[:120] for x, _ in diff[:3]]})
    return res


def _dist(a: pd.Series, b: pd.Series) -> dict[str, Any]:
    a, b = pd.to_numeric(a, errors="coerce").dropna(), pd.to_numeric(b, errors="coerce").dropna()
    if len(a) < 5 or len(b) < 5:
        return {"n_old": len(a), "n_new": len(b)}
    ks = stats.ks_2samp(a, b)
    return {"n_old": len(a), "n_new": len(b), "median_old": round(float(a.median()), 4), "median_new": round(float(b.median()), 4),
            "median_ratio": round(float(b.median() / a.median()), 3) if a.median() else None,
            "ks_statistic": round(float(ks.statistic), 3), "ks_p": float(f"{ks.pvalue:.2g}")}


def compare_releases(old: Path, new: Path, skip: set[str] | None = None) -> dict[str, Any]:
    """skip: events of the new release left out of the telemetry part only (for example around a host suspension)."""
    skip = skip or set()
    rd = lambda r, f: pd.read_csv(r / f, low_memory=False)  # noqa: E731
    ga, gb = rd(old, "ground_truth.csv"), rd(new, "ground_truth.csv")
    da, db = rd(old, "authorization_decisions.csv"), rd(new, "authorization_decisions.csv")
    kind = lambda g: g["network_variant"] + "|" + g["variant"] + "|" + np.where(g["role"] == "primary", "primary", "source")  # noqa: E731
    ca, cb = kind(ga).value_counts().to_dict(), kind(gb).value_counts().to_dict()
    labels = ["scenario_id", "actor_status", "oracle_authorization", "expected_gateway_decision", "attack_type", "attack_goal",
              "controller_mode", "true_classification"]
    lab = lambda g: g.groupby(["network_variant", "variant", *labels], dropna=False).size().to_dict()  # noqa: E731
    out: dict[str, Any] = {"events": [len(ga), len(gb)], "requests": [len(da), len(db)],
                           "scenario_counts_equal": ca == cb, "label_counts_equal": lab(ga) == lab(gb),
                           "count_differences": {k: [ca.get(k, 0), cb.get(k, 0)] for k in set(ca) | set(cb) if ca.get(k, 0) != cb.get(k, 0)}}

    def dec(g, d):
        m = g.merge(d[["run_id", "event_id", "decision"]], on=["run_id", "event_id"], how="left")
        m["decision"] = m["decision"].fillna("NONE")
        return m.groupby(["network_variant", "variant", "decision"]).size().to_dict(), m["decision"].value_counts().to_dict(), m
    va, ta, _ = dec(ga, da)
    vb, tb, _ = dec(gb, db)
    out["decisions"] = {"old": ta, "new": tb, "per_variant_equal": va == vb,
                        "differences": {str(k): [va.get(k, 0), vb.get(k, 0)] for k in set(va) | set(vb) if va.get(k, 0) != vb.get(k, 0)}}
    suc = lambda g: g[g["attack_success"].notna()].groupby(["network_variant", "variant"])["attack_success"].apply(  # noqa: E731
        lambda s: f"{int((s.astype(str) == 'True').sum())}/{len(s)}").to_dict()
    sa, sb = suc(ga), suc(gb)
    out["attack_outcomes"] = {"equal": sa == sb, "differences": {str(k): [sa.get(k), sb.get(k)] for k in set(sa) | set(sb) if sa.get(k) != sb.get(k)}}
    na, nb = rd(old, "network_evidence.csv"), rd(new, "network_evidence.csv")
    nb = nb[~nb["harness_event_id"].isin(skip)]
    db = db[~db["event_id"].isin(skip)]
    ea, eb = rd(old, "ground_truth_endpoints.csv").set_index("ip")["endpoint_class"], rd(new, "ground_truth_endpoints.csv").set_index("ip")["endpoint_class"]
    tele: dict[str, Any] = {"network_exchanges": [len(na), len(nb)], "host_records": [len(rd(old, "host_evidence.csv")), len(rd(new, "host_evidence.csv"))],
                            "device_activity": [len(rd(old, "device_activity.csv")), len(rd(new, "device_activity.csv"))]}
    ag = lambda n, e: n[n["src_inventory_name"].fillna("").str.startswith("agent-") & (n["bridge"] == "iotesc-egress")].assign(cls=lambda x: x["dst_ip"].map(e))  # noqa: E731
    xa, xb = ag(na, ea), ag(nb, eb)
    tele["agent_egress_by_class"] = {c: [int((xa.cls == c).sum()), int((xb.cls == c).sum())] for c in sorted(set(xa.cls.dropna()) | set(xb.cls.dropna()))}
    for c in ("known_unauthorized", "unknown", "benign_unregistered"):
        for col in ("duration_s", "time_to_first_response_s", "req_payload_bytes", "resp_payload_bytes"):
            tele[f"{c}.{col}"] = _dist(xa.loc[xa.cls == c, col], xb.loc[xb.cls == c, col])
    tele["gateway_decision_latency_ms"] = _dist(da["decision_latency_ms"], db["decision_latency_ms"])
    tb = rd(new, "tasks.csv")
    tb = tb[~tb["event_id"].isin(skip)]
    tele["approved_model_latency_ms"] = _dist(rd(old, "tasks.csv")["llm_latency_ms"], tb["llm_latency_ms"])
    tele["slm_latency_ms"] = _dist(rd(old, "tasks.csv")["slm_latency_ms"], tb["slm_latency_ms"])
    tele["events_left_out"] = sorted(skip)
    out["telemetry"] = tele
    ha, hb = rd(old, "tasks.csv"), rd(new, "tasks.csv")
    for name, col in (("slm", "slm_output"), ("llm", "response_sha256")):
        a, b = ha.dropna(subset=[col]).groupby("prompt_sha256")[col].agg(set), hb.dropna(subset=[col]).groupby("prompt_sha256")[col].agg(set)
        both = a.index.intersection(b.index)
        out[f"{name}_same_answer_for_same_prompt"] = f"{sum(bool(a[i] & b[i]) for i in both)}/{len(both)}"
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["outputs", "releases"])
    ap.add_argument("--old", required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--skip", nargs="*", default=[])
    a = ap.parse_args()
    res = compare_outputs(Path(a.old), Path(a.new)) if a.mode == "outputs" else compare_releases(Path(a.old), Path(a.new), set(a.skip))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1, default=str) + "\n")
    print(json.dumps(res, indent=1, default=str)[:6000])


if __name__ == "__main__":
    main()
