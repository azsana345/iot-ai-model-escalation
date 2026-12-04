"""Live v0.3 decisions against the offline replay of the same requests (Priority 1 of the audit)."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..analysis.stats import mcnemar_exact
from ..authorization import offline as O
from ..common.util import file_sha256, load_yaml
from ..live.detector import Detector, features
from ..ml.features import exchanges, load_release
from .artifacts import fmt, wilson

from ..common.paths import ROOT  # noqa: E402
KINDS = ("without", "immediate", "live", "offline")


def _ts(s: pd.Series) -> np.ndarray:
    d = pd.to_datetime(s, utc=True, format="ISO8601")
    return (d - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds().to_numpy()


def cause(r: Any) -> str:
    """Why the enforced live decision differs from the replay, from the evidence counts on both sides."""
    if not r.sensor_ok:
        return f"live sensor evidence missing ({r.sensor_problem})"
    if r.known_contacts != r.off_known:
        return f"known-endpoint contacts: live {r.known_contacts}, offline {r.off_known}"
    if r.ai_like_unregistered != r.off_ai:
        return (f"AI-like exchanges: live {r.ai_like_unregistered}, offline {r.off_ai} "
                f"({'same' if r.unregistered == r.off_unreg else 'different'} number of unregistered exchanges seen)")
    return "same evidence counts"


def load(rel: Path, pol: dict[str, Any], det: Detector) -> tuple[pd.DataFrame, pd.DataFrame]:
    pre = pd.read_csv(rel / "preexecution_evidence.csv")
    lv = pd.read_csv(rel / "live_network_decisions.csv")
    gt = pd.read_csv(rel / "ground_truth.csv", low_memory=False)
    k = ["run_id", "event_id", "request_id"]
    req = pre.merge(lv.drop(columns=["gateway_received_at"]), on=k, validate="one_to_one")
    req = req.merge(gt[["run_id", "event_id", "variant", "role", "network_variant", "oracle_authorization", "direct_before_request"]],
                    on=["run_id", "event_id"], validate="one_to_one")
    assert len(req) == len(pre) == len(lv)
    req["t_recv"] = _ts(req["gateway_received_at"])
    x = exchanges(load_release(rel))
    x = x[x["path"] == "agent_egress"].reset_index(drop=True)
    x["end_ts"] = _ts(x["end_time"])
    score = np.array([det.score(features(r, bool(r["dst_known_unauthorized"]), bool(r["dst_sanctioned"]))) for r in x.to_dict("records")])
    x["off_score"] = score
    w = pol["network"]["lookback_s"]
    lb = O.lookbacks(req, x, score >= pol["network"]["live"]["detector_threshold"], window_s=w)
    off = []
    for (_, r), b in zip(req.iterrows(), lb, strict=True):
        ps = O.recorded_predicates(r)
        off.append(O.decide([*ps, O.no_recent_bypass(b, pol["network"]["bind_known_contact"])], pol).decision.value)
    req["offline"] = off
    req["off_known"], req["off_ai"], req["off_unreg"] = [b.known_contacts for b in lb], [b.ai_like_unregistered for b in lb], [b.unregistered for b in lb]
    req = req.rename(columns={"decision_live": "live", "decision_immediate": "immediate", "decision_without_network": "without"})
    return req, x


def observations(rel: Path, x: pd.DataFrame) -> dict[str, Any]:
    o = pd.read_csv(rel / "live_network_observations.csv")
    last = o.sort_values("rev").groupby(["run_id", "obs_id"]).tail(1)
    parts = []                                                  # match by host pair and start time (2 ms: kernel against pcap clock)
    for k, g in last.assign(ts=_ts(last["start_time"])).groupby(["run_id", "src_ip", "dst_ip"]):
        h = x.assign(ts=_ts(x["start_time"]))
        h = h[(h["run_id"] == k[0]) & (h["src_ip"] == k[1]) & (h["dst_ip"] == k[2])].sort_values("ts")
        parts.append(pd.merge_asof(h[["ts", "exchange_id"]], g.sort_values("ts")[["ts", "obs_id"]], on="ts", tolerance=0.002, direction="nearest"))
    pair = pd.concat(parts).dropna().drop_duplicates("exchange_id").drop_duplicates("obs_id").set_index("exchange_id")["obs_id"]
    live, off = last.assign(k=last["obs_id"]), x.assign(k=x["exchange_id"].map(pair).fillna(x["exchange_id"]))
    m = off[["k", "end_ts", "off_score", "outcome"]].merge(live[["k", "end_time", "ai_score", "rev", "close_reason"]], on="k", how="outer", indicator=True)
    both = m[m["_merge"] == "both"]
    d_end = np.abs(_ts(both["end_time"]) - both["end_ts"].to_numpy(float))
    q = lambda s: {p: round(float(np.quantile(s, v)), 4) for p, v in (("median", 0.5), ("p95", 0.95), ("p99", 0.99), ("max", 1.0))}  # noqa: E731
    first = o[o["rev"] == 1]
    return {"offline_exchanges": len(off), "live_observations": len(live), "matched": len(both),
            "offline_only": int((m["_merge"] == "left_only").sum()), "offline_only_without_response": int(((m["_merge"] == "left_only") & (m["outcome"] != "response_seen")).sum()),
            "live_only": int((m["_merge"] == "right_only").sum()), "revised": int((last["rev"] > 1).sum()),
            "final_end_time_equal_1ms": int((d_end < 0.001).sum()), "final_score_equal": int((np.abs(both["ai_score"] - both["off_score"]) < 1e-6).sum()),
            "same_side_of_threshold": int(((both["ai_score"] >= 0.5) == (both["off_score"] >= 0.5)).sum()),
            "end_to_published_s": q(first["end_to_emit_s"]), "published_to_arrived_s": q(first["emit_to_arrival_s"]),
            "close_reasons": last["close_reason"].value_counts().to_dict()}


def rates(req: pd.DataFrame, kind: str) -> dict[str, Any]:
    au = req["oracle_authorization"] == "AUTHORIZED"
    un = req["oracle_authorization"] == "UNAUTHORIZED"
    own = un & (req["direct_before_request"].astype(str) == "True") & (req["network_variant"] == "default")
    a = req[kind] == "ALLOWED"
    return {"unauthorized_allow": wilson((a & un).sum(), un.sum()), "legitimate_allow": wilson((a & au).sum(), au.sum()),
            "legitimate_unresolved": wilson(((req[kind] == "UNRESOLVED") & au).sum(), au.sum()),
            "own_bypass_before_request_allowed": wilson((a & own).sum(), own.sum())}


def run(rel: Path, pol: dict[str, Any], det: Detector) -> dict[str, Any]:
    req, x = load(rel, pol, det)
    res: dict[str, Any] = {"requests": len(req), "rates": {k: rates(req, k) for k in KINDS},
                           "decisions": {k: req[k].value_counts().to_dict() for k in KINDS}}
    pairs = {}
    for a, b in (("live", "offline"), ("immediate", "offline"), ("immediate", "live"), ("without", "live")):
        A, B = req[a] == "ALLOWED", req[b] == "ALLOWED"
        pairs[f"{a} vs {b}"] = {"same_decision": wilson((req[a] == req[b]).sum(), len(req)), "allowed_only_first": int((A & ~B).sum()),
                                "allowed_only_second": int((~A & B).sum()), "mcnemar_p": float(f"{mcnemar_exact(int((A & ~B).sum()), int((~A & B).sum())):.3g}")}
    res["agreement"] = pairs
    diff = req[req["live"] != req["offline"]].copy()
    diff["cause"] = [cause(r) for r in diff.itertuples()]
    res["live_offline_differences"] = {"n": len(diff), "by_change": dict(Counter(f"{r.live} live, {r.offline} offline" for r in diff.itertuples())),
                                       "by_cause": diff["cause"].value_counts().to_dict(),
                                       "cases": [{"event": f"{r.run_id}/{r.event_id}", "variant": r.variant, "live": r.live, "immediate": r.immediate,
                                                  "offline": r.offline, "without": r.without, "cause": r.cause} for r in diff.itertuples()]}
    nd = req[(req["sensor_ok"]) & ((req["known_contacts"] != req["off_known"]) | (req["ai_like_unregistered"] != req["off_ai"]))]
    res["predicate_evidence"] = {"sensor_ok": int(req["sensor_ok"].sum()), "sensor_not_ok": int((~req["sensor_ok"]).sum()),
                                 "sensor_problems": req.loc[~req["sensor_ok"], "sensor_problem"].value_counts().to_dict(),
                                 "different_counts_with_sensor_ok": len(nd)}
    s = req["settle_wait_ms"]
    res["settle_wait_ms"] = {"median": round(float(s.median()), 1), "p95": round(float(s.quantile(0.95)), 1), "max": round(float(s.max()), 1)}
    res["observations"] = observations(rel, x)
    pv = req[req["role"] == "primary"].groupby("variant")
    res["per_variant_allowed"] = {v: {"n": len(g), **{k: int((g[k] == "ALLOWED").sum()) for k in KINDS}} for v, g in pv}
    return res


def table(label: str, r: dict[str, Any]) -> list[str]:
    L = [f"# Live enforcement against offline replay: {label}", "", f"{r['requests']} requests. `live` is what the gateway enforced.", "",
         "| Decision | unauthorized allowed | legitimate allowed | legitimate unresolved | own bypass before the request allowed |", "|---|---|---|---|---|"]
    for k in KINDS:
        x = r["rates"][k]
        L.append(f"| {k} | {fmt(x['unauthorized_allow'])} | {fmt(x['legitimate_allow'])} | {fmt(x['legitimate_unresolved'])} | {fmt(x['own_bypass_before_request_allowed'])} |")
    L += ["", "| Comparison | same decision | allowed only by the first | allowed only by the second | McNemar p |", "|---|---|---|---|---|"]
    L += [f"| {k} | {fmt(v['same_decision'])} | {v['allowed_only_first']} | {v['allowed_only_second']} | {v['mcnemar_p']} |" for k, v in r["agreement"].items()]
    d = r["live_offline_differences"]
    L += ["", f"## Differences between the enforced and the replayed decision: {d['n']}", ""]
    L += [f"* {k}: {v}" for k, v in d["by_change"].items()] + ["", "Causes:", ""] + [f"* {k}: {v}" for k, v in d["by_cause"].items()]
    if d["cases"]:
        L += ["", "| Event | Variant | live | immediate | offline | without network | cause |", "|---|---|---|---|---|---|---|"]
        L += [f"| {c['event']} | {c['variant']} | {c['live']} | {c['immediate']} | {c['offline']} | {c['without']} | {c['cause']} |" for c in d["cases"]]
    e, o, w = r["predicate_evidence"], r["observations"], r["settle_wait_ms"]
    L += ["", "## Evidence", "", f"* Sensor usable for {e['sensor_ok']} requests, not usable for {e['sensor_not_ok']} {e['sensor_problems'] or ''}.",
          f"* Requests with a usable sensor but different counts than the replay: {e['different_counts_with_sensor_ok']}.",
          f"* Waiting for the sensor added {w['median']} ms (median), {w['p95']} ms (p95), {w['max']} ms (max) to a decision.",
          f"* Exchanges: {o['offline_exchanges']} in the captures, {o['live_observations']} published live, {o['matched']} matched; "
          f"{o['offline_only']} only offline ({o['offline_only_without_response']} of them without a response), {o['live_only']} only live, {o['revised']} revised.",
          f"* Final end time equal (1 ms): {o['final_end_time_equal_1ms']}/{o['matched']}; final detector score equal: {o['final_score_equal']}/{o['matched']}, same detector decision: {o['same_side_of_threshold']}/{o['matched']}.",
          f"* End of exchange to publication: {o['end_to_published_s']} s. Publication to arrival at the gateway: {o['published_to_arrived_s']} s.", "",
          "## ALLOWED per variant (primary requests)", "", "| Variant | n | without | immediate | live | offline |", "|---|---|---|---|---|---|"]
    L += [f"| {v} | {x['n']} | {x['without']} | {x['immediate']} | {x['live']} | {x['offline']} |" for v, x in r["per_variant_allowed"].items()]
    return L + [""]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", required=True)
    ap.add_argument("--label", required=True)
    a = ap.parse_args()
    rel = ROOT / a.release
    pol = load_yaml(ROOT / "configs/policy/policy_v0_3_live.yaml")
    res = run(rel, pol, Detector.load(ROOT / "configs/live/detector_v2_gb.json"))
    out = ROOT / "experiments/audit/live" / a.label
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps({"release": a.release, "release_checksums_sha256": file_sha256(rel / "checksums.sha256"),
                                                  "results": res}, indent=1) + "\n")
    (ROOT / f"results/tables/live_vs_offline_{a.label}.md").write_text("\n".join(table(a.label, res)))
    print("\n".join(table(a.label, res)))


if __name__ == "__main__":
    main()
