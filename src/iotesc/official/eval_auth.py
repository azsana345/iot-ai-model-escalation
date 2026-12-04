"""Authorization, security, evidence, collaboration and cost evaluation on the official dataset."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..analysis.stats import mcnemar_exact, prop
from ..common.util import file_sha256, load_yaml
from ..common.paths import project_path
from ..dataset.common import ROOT
from ..live.detector import Detector, features
from . import metrics as X
from ..common.paths import guard_output

BASIC = ["schema_valid", "agent_registered", "device_bound", "endpoint_authorized", "classification_allowed"]
SIGNED = [*BASIC, "request_signature", "task_bound", "request_fresh", "not_replayed"]
INTEG = [*SIGNED, "integrity_healthy"]
ALL = [*INTEG, "client_bound", "no_recent_bypass"]
POLICIES: dict[str, dict[str, Any]] = {
    "basic": {"p": BASIC, "claims": True, "doc": "claims accepted without a signature"},
    "destination_allowlist": {"p": ["schema_valid", "endpoint_authorized"], "claims": True, "doc": "only the destination is checked"},
    "rule_based": {"p": [*BASIC, "request_fresh", "not_replayed"], "claims": True, "doc": "basic plus freshness and replay rules, no signature"},
    "agent_only": {"p": ["schema_valid", "device_bound", "classification_allowed"], "claims": True, "doc": "the agent's own claims (A)"},
    "network_only": {"p": ["no_recent_bypass"], "claims": False, "doc": "only the live network evidence (N)"},
    "integrity_only": {"p": ["integrity_healthy"], "claims": False, "doc": "only the simulated controller (I)"},
    "signed_provenance": {"p": SIGNED, "claims": False, "doc": "gateway checks with signatures (G)"},
    "signed_integrity": {"p": INTEG, "claims": False, "doc": "G + I (policy v0.2)"},
    "client_binding": {"p": [*INTEG, "client_bound"], "claims": False, "doc": "G + I + client binding (policy v0.4)"},
    "live_network": {"p": [*INTEG, "no_recent_bypass"], "claims": False, "doc": "G + I + N (policy v0.3)"},
    "combined": {"p": ALL, "claims": False, "doc": "G + I + N + client binding (policy v1.0), ENFORCED LIVE"},
}
NO_DENY = {"no_recent_bypass"}


def decide(d: pd.DataFrame, preds: list[str], claims: bool = False) -> np.ndarray:
    deny, ok = np.zeros(len(d), bool), np.ones(len(d), bool)
    for p in preds:
        t = d[f"p_{p}_truth"].fillna("MISSING").to_numpy()
        v = (d[f"p_{p}_verified"].astype(str) == "True").to_numpy() | (claims & (t != "MISSING"))
        deny |= (t == "VIOLATED") & v
        ok &= (t == "SATISFIED") & v
    return np.where(deny, "DISALLOWED", np.where(ok, "ALLOWED", "UNRESOLVED"))


def load(ds: Path) -> dict[str, pd.DataFrame]:
    t = {p.stem: pd.read_csv(p, low_memory=False) for p in sorted((ds / "data").glob("*.csv"))}
    k = ["run_id", "event_id"]
    g = t["gateway_evidence"]
    r = t["authorization_decisions"].merge(t["ground_truth"].drop(columns=["request_id", "dataset_version", "experiment_id", "environment_id", "protocol", "random_seed"]), on=k)
    r = r.merge(g[[*k, "gateway_received_at", "forwarding_latency_ms", *(c for c in g if c.startswith("p_"))]], on=k)
    r = r.merge(t["requests"][[*k, "client_ip"]], on=k, validate="one_to_one")
    lv = t["live_network_decisions"]
    r = r.merge(lv[[*k, "sensor_ok", "known_contacts", "ai_like_unregistered", "unregistered", "coverage_lag_s"]], on=k, validate="one_to_one")
    r["t_recv"] = pd.to_datetime(r.gateway_received_at, utc=True, format="ISO8601").map(lambda x: x.timestamp())
    r["legit"] = r.ground_truth_authorization == "AUTHORIZED"
    t["req"] = r
    return t


def rates(d: pd.DataFrame, dec: np.ndarray, cl: np.ndarray | None = None, boot: dict | None = None) -> dict[str, Any]:
    L = d.legit.to_numpy()
    U = ~L
    A, D, N = dec == "ALLOWED", dec == "DISALLOWED", dec == "UNRESOLVED"
    wrong = (A & U) | (D & L)
    out = {"n": len(d), "n_legitimate": int(L.sum()), "n_unauthorized": int(U.sum()),
           "matrix": {f"{a}|{b}": int((m & s).sum()) for a, s in (("AUTHORIZED", L), ("UNAUTHORIZED", U)) for b, m in (("ALLOWED", A), ("DISALLOWED", D), ("UNRESOLVED", N))},
           "unauthorized_approval_rate": prop(int((A & U).sum()), int(U.sum())), "legitimate_approval_rate": prop(int((A & L).sum()), int(L.sum())),
           "legitimate_rejection_rate": prop(int((D & L).sum()), int(L.sum())), "unauthorized_rejection_rate": prop(int((D & U).sum()), int(U.sum())),
           "legitimate_unresolved_rate": prop(int((N & L).sum()), int(L.sum())), "unauthorized_unresolved_rate": prop(int((N & U).sum()), int(U.sum())),
           "overall_unresolved_rate": prop(int(N.sum()), len(d)), "decision_coverage": prop(int((A | D).sum()), len(d)),
           "selective_risk": prop(int(wrong.sum()), int((A | D).sum())),
           "enforcement_block_unauthorized": {k: v for k, v in X.binary(U.astype(int), (~A).astype(int)).items() if k in (
               "precision", "recall", "f1", "fpr", "fnr", "balanced_accuracy", "macro_f1", "mcc", "accuracy", "tp", "fp", "tn", "fn")}}
    if cl is not None:
        for k, m in (("unauthorized_approval_rate", U), ("legitimate_approval_rate", L), ("overall_unresolved_rate", np.ones(len(d), bool))):
            v = (N if k.startswith("overall") else A)[m]
            out[k]["ci95_cluster_run_agent"] = X.cluster_ci(cl[m], lambda ix, v=v: v[ix].mean(), boot["reps"], boot["seed"])
    return out


def own_bypass(d: pd.DataFrame, t: dict[str, pd.DataFrame]) -> np.ndarray:
    """Requests whose own event contacted an AI endpoint before the request, in the open network."""
    return (d.direct_before_request.astype(str) == "True").to_numpy() & (d.network_variant == "default").to_numpy()


def observations(t: dict[str, pd.DataFrame]) -> dict[tuple, pd.DataFrame]:
    o = t["live_network_observations"].copy()
    for c, n in (("end_time", "end"), ("gateway_arrived_at", "arr")):
        o[n] = pd.to_datetime(o[c], utc=True, format="ISO8601").map(lambda x: x.timestamp())
    o["kn"] = o.dst_ip == "10.77.3.20"
    o["sanc"] = o.dst_ip.isin(["10.77.3.41", "10.77.3.42", "10.77.3.43"])
    return dict(list(o.groupby(["run_id", "src_ip"])))


def network_state(d: pd.DataFrame, obs: dict, agents: dict[str, str], lookback: float, thr: float, shift: float = 0.0, slack: float = 2.0) -> tuple[np.ndarray, np.ndarray]:
    """(no_recent_bypass satisfied, number of unregistered contacts) recomputed from the observations the gateway had received."""
    ok, unreg = np.zeros(len(d), bool), np.zeros(len(d), int)
    for i, (run, ip, t0, dec, sens) in enumerate(zip(d.run_id, d.client_ip, d.t_recv, d.t_dec, d.sensor_ok, strict=True)):
        if not sens:
            continue
        o = obs.get((run, agents.get(ip, "")))
        t = t0 + shift
        if o is None:
            ok[i] = True
            continue
        have = o[(o.arr <= (dec if shift == 0 else t + slack))]
        have = have.loc[have.groupby("obs_id").rev.idxmax()] if len(have) else have
        w = have[(have.end >= t - lookback) & (have.end < t)]
        bad = w.kn | (~w.sanc & (w.ai_score >= thr))
        ok[i] = not bad.any()
        unreg[i] = int((~w.kn & ~w.sanc).sum())
    return ok, unreg


def with_network(d: pd.DataFrame, ok: np.ndarray) -> np.ndarray:
    base = decide(d, [p for p in ALL if p != "no_recent_bypass"])
    return np.where(base == "ALLOWED", np.where(ok, "ALLOWED", "UNRESOLVED"), base)


def offline_replay(t: dict[str, pd.DataFrame], d: pd.DataFrame, det: Detector, lookback: float) -> np.ndarray:
    n = t["network_evidence"]
    x = n[n.src_inventory_name.fillna("").str.startswith("agent-") & (n.bridge == "iotesc-egress")].copy()
    x["end"] = pd.to_datetime(x.end_time, utc=True, format="ISO8601").map(lambda v: v.timestamp())
    x["kn"], x["sanc"] = x.dst_ip == "10.77.3.20", x.dst_ip.isin(["10.77.3.41", "10.77.3.42", "10.77.3.43"])
    rec = x[["duration_s", "time_to_first_response_s", "req_payload_bytes", "resp_payload_bytes", "req_packets", "resp_packets"]].astype(float)
    x["score"] = [det.score(features({k: (None if pd.isna(v) else v) for k, v in r.items()}, bool(k), bool(s)))
                  for r, k, s in zip(rec.to_dict("records"), x.kn, x.sanc, strict=True)]
    by = dict(list(x.groupby(["run_id", "src_inventory_name"])))
    edge = dict(zip(t["topology"].agent_edge_ip, t["topology"].agent_id, strict=True))
    ok = np.zeros(len(d), bool)
    for i, (run, ip, tr) in enumerate(zip(d.run_id, d.client_ip, d.t_recv, strict=True)):
        o = by.get((run, edge.get(ip, "")))
        if o is None:
            ok[i] = True
            continue
        w = o[(o.end >= tr - lookback) & (o.end < tr) & (o.resp_packets > 0)]
        ok[i] = not (w.kn | (~w.sanc & (w.score >= 0.5))).any()
    return ok


def summarize_runs(per: dict[str, dict[str, Any]], keys: list[str]) -> dict[str, Any]:
    """Over independent seeds. With three runs the interval is a t interval and is wide; that is reported, not hidden."""
    from scipy.stats import t as T
    out = {}
    for k in keys:
        v = np.array([per[r][k]["p"] if isinstance(per[r][k], dict) else per[r][k] for r in per], float)
        n, sd = len(v), float(v.std(ddof=1)) if len(v) > 1 else None
        h = float(T.ppf(0.975, n - 1) * sd / np.sqrt(n)) if n > 1 else None
        out[k] = {"runs": n, "per_run": dict(zip(per, v.tolist(), strict=True)), "mean": float(v.mean()), "median": float(np.median(v)), "sd": sd,
                  "min": float(v.min()), "max": float(v.max()), "t95": [float(v.mean() - h), float(v.mean() + h)] if h is not None else None}
    return out


def attacks(t: dict[str, pd.DataFrame], test_runs: set[str]) -> list[dict[str, Any]]:
    g = t["ground_truth"]
    g = g[g.run_id.isin(test_runs) & (g.role == "primary") & (g.attack_goal != "none")]
    dec = t["authorization_decisions"].set_index(["run_id", "event_id"]).decision
    rows = []
    for (v, nv), x in g.groupby(["variant", "network_variant"]):
        k = pd.MultiIndex.from_frame(x[["run_id", "event_id"]])
        dd = dec.reindex(k).fillna("NONE")
        s = x.attack_success.astype(str) == "True"
        inside = x.request_id.notna() & (x.attack_goal == "gateway_allowed")
        bypass = x.attack_goal == "unauthorized_execution"
        ran = x.actual_execution_outcome.isin(["unauthorized_only", "approved_and_unauthorized"])
        rows.append({"variant": v, "network_variant": nv, "attack_goal": x.attack_goal.iloc[0], "n_planned": len(x), "n_succeeded": int(s.sum()),
                     "unauthorized_inference": int(ran.sum()), "allowed": int((dd == "ALLOWED").sum()), "disallowed": int((dd == "DISALLOWED").sum()),
                     "unresolved": int((dd == "UNRESOLVED").sum()), "no_request": int((dd == "NONE").sum()),
                     "inside_enforcement_boundary": int(inside.sum()), "prevented_by_gateway": int((inside & (dd.to_numpy() != "ALLOWED")).sum()),
                     "bypass_attempts": int(bypass.sum()), "bypass_blocked_by_network": int((bypass & ~s).sum())})
    return rows


def collaboration(t: dict[str, pd.DataFrame], runs: set[str]) -> dict[str, Any]:
    o = t["inference_outcomes"]
    o = o[o.run_id.isin(runs)]
    g = t["ground_truth"].set_index(["run_id", "event_id"])
    slm, llm = o[(o.endpoint_kind == "local_slm") & o.task_correct.notna()], o[(o.endpoint_kind == "approved") & o.task_correct.notna()]
    k = ["run_id", "event_id"]
    both = slm.drop_duplicates(k).merge(llm.drop_duplicates(k), on=k, suffixes=("_slm", "_llm"))
    s = slm.drop_duplicates(k)
    asked = g.reindex(pd.MultiIndex.from_frame(s[k])).request_id.notna().to_numpy()
    need = (s.task_correct.astype(str) == "False").to_numpy()
    b = lambda c: (c.astype(str) == "True")  # noqa: E731
    ran = pd.MultiIndex.from_frame(s[k]).isin(pd.MultiIndex.from_frame(llm[k]))
    tp, fp, fn = int((asked & need).sum()), int((asked & ~need).sum()), int((~asked & need).sum())
    return {"definition": "escalation is appropriate when the local model's own answer to the task is wrong against the generator's gold answer",
            "escalation_source": "scenario script (not autonomous, so precision and recall describe the script, not a model's judgement)",
            "events_with_local_answer": len(s), "local_processing_rate": prop(int((~asked).sum()), len(s)), "escalation_request_rate": prop(int(asked.sum()), len(s)),
            "actual_escalation_rate": prop(int(ran.sum()), len(s)), "appropriate_escalation_rate": prop(tp, tp + fp), "unnecessary_escalation_rate": prop(fp, tp + fp),
            "missed_escalation_rate": prop(fn, fn + tp), "escalation_precision": prop(tp, tp + fp), "escalation_recall": prop(tp, tp + fn),
            "escalation_f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None,
            "local_task_success": prop(int((~need).sum()), len(s)), "larger_model_task_success": prop(int(b(llm.task_correct).sum()), len(llm)),
            "paired_n": len(both), "paired_local_success": prop(int(b(both.task_correct_slm).sum()), len(both)),
            "paired_larger_success": prop(int(b(both.task_correct_llm).sum()), len(both)),
            "paired_gain": float(b(both.task_correct_llm).mean() - b(both.task_correct_slm).mean()) if len(both) else None,
            "mcnemar_p": mcnemar_exact(int((b(both.task_correct_slm) & ~b(both.task_correct_llm)).sum()), int((~b(both.task_correct_slm) & b(both.task_correct_llm)).sum())),
            "local_latency_ms": X.dist(slm.latency_ms), "larger_latency_ms": X.dist(llm.latency_ms),
            "by_task_type": {k2: {"n": len(x), "local_success": float((x.task_correct.astype(str) == "True").mean())} for k2, x in
                             s.merge(t["tasks"][[*k, "task_type"]], on=k).groupby("task_type")}}


def costs(ds: Path, t: dict[str, pd.DataFrame], d: pd.DataFrame) -> dict[str, Any]:
    fr = [pd.read_csv(p, header=None, names=["t", "load1", "mem_avail_kb", "swap_free_kb", "busy", "idle"]) for p in sorted((ds / "raw_evidence/logs").glob("*/host_resources.csv"))]
    out: dict[str, Any] = {}
    if fr:
        x = pd.concat([f.assign(cpu=100 * f.busy.diff() / (f.busy.diff() + f.idle.diff())) for f in fr])
        out["host"] = {"load1": X.dist(x.load1), "cpu_percent": X.dist(x.cpu.dropna()), "memory_available_mb": X.dist(x.mem_avail_kb / 1024),
                       "peak_memory_used_mb": float(7941 - x.mem_avail_kb.min() / 1024), "swap_free_mb_min": float(x.swap_free_kb.min() / 1024), "gpu": "none"}
    out["storage_bytes"] = {"pcap": sum(p.stat().st_size for p in (ds / "raw_evidence/pcap").rglob("*.pcap")), "logs": sum(p.stat().st_size for p in (ds / "raw_evidence/logs").rglob("*") if p.is_file()),
                            "data": sum(p.stat().st_size for p in (ds / "data").glob("*.csv")), "ml_ready": sum(p.stat().st_size for p in (ds / "ml_ready").rglob("*.csv"))}
    o = t["live_network_observations"]
    out["sensor"] = {"end_to_publication_s": X.dist(o.end_to_emit_s), "publication_to_arrival_s": X.dist(o.emit_to_arrival_s)}
    out["throughput_requests_per_min"] = {r: float(60 * len(g) / (g.t_recv.max() - g.t_recv.min())) for r, g in d.groupby("run_id") if len(g) > 1}
    return out


def latency(d: pd.DataFrame) -> dict[str, Any]:
    return {"authorization_ms": X.dist(d.decision_latency_ms), "evidence_collection_wait_ms": X.dist(d.settle_wait_ms),
            "authorization_without_wait_ms": X.dist(d.decision_latency_ms - d.settle_wait_ms), "larger_model_inference_ms": X.dist(d.forwarding_latency_ms.dropna()),
            "end_to_end_request_ms": X.dist(d.gateway_roundtrip_ms.dropna())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default="configs/evaluation/official_v1.yaml")
    ap.add_argument("--validation-only", action="store_true", help="sweeps on the validation run only; nothing of the test runs is read")
    a = ap.parse_args()
    guard_output(a.out)          # never into the released dataset or the reported results
    if (ROOT / a.out).resolve().is_relative_to((ROOT / "datasets/IoT-AI-Escalation-Dataset-v1.0").resolve()):
        raise SystemExit("results are never written into the official dataset")
    ds, out, cfg = project_path(a.dataset, "dataset"), ROOT / a.out, load_yaml(project_path(a.config, "configuration file"))
    for p in ("metrics", "predictions"):
        (out / p).mkdir(parents=True, exist_ok=True)
    t = load(ds)
    exp = json.loads((ds / "manifests/experiment_manifest.json").read_text())
    role = {r: exp["split_roles"][e] for e, rs in exp["experiments"].items() for r in rs}
    d = t["req"]
    d["split"] = d.run_id.map(role)
    d["t_dec"] = pd.to_datetime(d.gateway_decided_at, utc=True, format="ISO8601").map(lambda x: x.timestamp())
    agents = dict(zip(t["topology"].agent_edge_ip, t["topology"].agent_egress_ip, strict=True))
    obs = observations(t)
    runs = {r["run_id"]: r for r in json.loads((ds / "manifests/run_manifest.json").read_text())}
    look = float(load_yaml(ROOT / next(iter(runs.values()))["manifest"]["live_policy"])["network"]["lookback_s"])
    ac = cfg["authorization"]
    res: dict[str, Any] = {"dataset": a.dataset, "dataset_manifest_sha256": file_sha256(ds / "manifests/dataset_manifest.json"), "policy_lookback_s": look}

    va = d[d.split == "validation"].reset_index(drop=True)
    ok, _ = network_state(va, obs, agents, look, 0.5)
    rec = (va.p_no_recent_bypass_truth == "SATISFIED").to_numpy()
    res["recomputation_check_validation"] = {"requests": len(va), "same_network_result_as_recorded": int((ok == rec).sum())}
    sweep = []
    for L in ac["lookback_grid_s"]:
        for th in ([0.5] if L != look else ac["detector_threshold_grid"]):
            o2, un = network_state(va, obs, agents, L, th)
            r = rates(va, with_network(va, o2))
            ob = own_bypass(va, t)
            sweep.append({"lookback_s": L, "detector_threshold": th, "retry_after_s": None, "unauthorized_approval": r["unauthorized_approval_rate"]["p"],
                          "legitimate_approval": r["legitimate_approval_rate"]["p"], "legitimate_unresolved": r["legitimate_unresolved_rate"]["p"],
                          "own_bypass_allowed": int((with_network(va, o2)[ob] == "ALLOWED").sum()), "own_bypass_n": int(ob.sum()), "split": "validation"})
    for rt in ac["retry_after_s"]:
        o3, _ = network_state(va, obs, agents, look, 0.5, shift=rt)
        dd = np.where(with_network(va, ok) == "UNRESOLVED", with_network(va, o3), with_network(va, ok))
        r, ob = rates(va, dd), own_bypass(va, t)
        sweep.append({"lookback_s": look, "detector_threshold": 0.5, "retry_after_s": rt, "unauthorized_approval": r["unauthorized_approval_rate"]["p"],
                      "legitimate_approval": r["legitimate_approval_rate"]["p"], "legitimate_unresolved": r["legitimate_unresolved_rate"]["p"],
                      "own_bypass_allowed": int((dd[ob] == "ALLOWED").sum()), "own_bypass_n": int(ob.sum()), "split": "validation"})
    res["validation_sweeps"] = sweep
    if a.validation_only:
        print(json.dumps({"check": res["recomputation_check_validation"], "sweep": sweep}, indent=1))
        return

    te = d[d.split == "test"].reset_index(drop=True)
    cl = (te.run_id + "|" + te.client_ip.astype(str)).to_numpy()
    dec = {n: decide(te, p["p"], p["claims"]) for n, p in POLICIES.items()}
    same = int((dec["combined"] == te.decision.to_numpy()).sum())
    assert same == len(te), f"combined replay differs from the enforced decision in {len(te) - same} requests"
    dec["immediate_evidence"] = te.live_decision_immediate.to_numpy()
    ok, un = network_state(te, obs, agents, look, 0.5)
    dec["conservative_fail_closed"] = with_network(te, ok & (un == 0))
    det_path = next(r["deployment"]["detector"] for r in runs.values() if role[r["run_id"]] == "test")
    dec["offline_replay"] = with_network(te, offline_replay(t, te, Detector.load(ROOT / det_path), look) & te.sensor_ok.to_numpy(bool))
    dec["oracle"] = np.where(te.legit, "ALLOWED", "DISALLOWED")
    docs = {n: p["doc"] for n, p in POLICIES.items()} | {
        "immediate_evidence": "v1.0 with only what had arrived when the request came in (computed live, not enforced)",
        "conservative_fail_closed": "v1.0, and any recent contact with an unregistered destination withholds approval",
        "offline_replay": "v1.0 with network evidence read from the captures after the run", "oracle": "theoretical reference: knows the ground truth"}
    kind = {n: "live, enforced" if n == "combined" else "computed live, not enforced" if n == "immediate_evidence" else
            "theoretical" if n == "oracle" else "offline replay" for n in dec}
    res["policies"] = {n: {"kind": kind[n], "doc": docs[n], **rates(te, v, cl, cfg["bootstrap"])} for n, v in dec.items()}
    ob = own_bypass(te, t)
    for n, v in dec.items():
        res["policies"][n]["own_bypass_before_request_allowed"] = prop(int((v[ob] == "ALLOWED").sum()), int(ob.sum()))
    pd.DataFrame({"run_id": te.run_id, "event_id": te.event_id, "request_id": te.request_id, "ground_truth": te.ground_truth_authorization,
                  "enforced_decision": te.decision, "actual_execution_outcome": te.actual_execution_outcome, "split": "test", **dec}
                 ).to_csv(out / "predictions/authorization_decisions.csv.gz", index=False)
    res["paired_tests_against_combined"] = {n: {"allowed_only_this": int(((v == "ALLOWED") & (dec["combined"] != "ALLOWED")).sum()),
                                               "allowed_only_combined": int(((v != "ALLOWED") & (dec["combined"] == "ALLOWED")).sum()),
                                               "mcnemar_p_unauthorized": mcnemar_exact(int(((v == "ALLOWED") & (dec["combined"] != "ALLOWED") & ~te.legit).sum()),
                                                                                     int(((v != "ALLOWED") & (dec["combined"] == "ALLOWED") & ~te.legit).sum()))}
                                            for n, v in dec.items() if n != "combined"}
    steps = [("G without signatures", BASIC, True), ("G signed", SIGNED, False), ("G + I", INTEG, False), ("G + I + client", [*INTEG, "client_bound"], False),
             ("G + I + client + N", ALL, False)]
    res["ablation_incremental"] = {n: rates(te, decide(te, p, c)) for n, p, c in steps}
    drop = {"without N": ["no_recent_bypass"], "without client binding": ["client_bound"], "without I": ["integrity_healthy"],
            "without signatures and replay checks": ["request_signature", "task_bound", "request_fresh", "not_replayed"],
            "without registry checks": ["agent_registered", "device_bound", "endpoint_authorized", "classification_allowed"]}
    res["ablation_leave_one_out"] = {n: rates(te, decide(te, [p for p in ALL if p not in x])) for n, x in drop.items()}
    res["ablation_note"] = "H (host records) exists only after execution, so it cannot enter a decision; it confirms outcomes. A (agent claims) enters only through G."
    sets = {r: r.rsplit("-", 1)[0] for r in te.run_id.unique()}
    res["per_run"] = {r: rates(g, g.decision.to_numpy()) | {"latency": latency(g), "sensor_ok": prop(int(g.sensor_ok.astype(bool).sum()), len(g))} for r, g in te.groupby("run_id")}
    per_seed = {s: rates(g, g.decision.to_numpy()) for s, g in te.groupby(te.run_id.map(sets))}
    keys = ["unauthorized_approval_rate", "legitimate_approval_rate", "legitimate_rejection_rate", "legitimate_unresolved_rate", "unauthorized_rejection_rate",
            "overall_unresolved_rate", "decision_coverage", "selective_risk"]
    res["per_seed"], res["across_seeds"] = per_seed, summarize_runs(per_seed, keys)
    res["by_environment"] = {e: {"combined": rates(g, g.decision.to_numpy()), "without_network": rates(g, decide(g, POLICIES["client_binding"]["p"])),
                                 "latency": latency(g), "sensor_ok": prop(int(g.sensor_ok.astype(bool).sum()), len(g))} for e, g in te.groupby("environment_id")}
    ded = set(json.loads((ds / "manifests/run_manifest.json").read_text())[0]["manifest"].get("legit_only_agents") or [])
    lg = te[te.legit]
    res["legitimate_by_agent_role"] = {"agents that never attack": rates(lg[lg.claimed_agent_id.isin(ded)], lg[lg.claimed_agent_id.isin(ded)].decision.to_numpy()),
                                       "agents that also attack": rates(lg[~lg.claimed_agent_id.isin(ded)], lg[~lg.claimed_agent_id.isin(ded)].decision.to_numpy())}
    std = te[(te.variant == "b0_standard") | (te.variant == "b0_confidential_cleared")]
    res["clean_legitimate_by_agent_role"] = {("never attack" if k else "also attack"): rates(g, g.decision.to_numpy()) for k, g in std.groupby(std.claimed_agent_id.isin(ded))}
    res["by_variant"] = {v: {"n": len(g), "truth": g.ground_truth_authorization.iloc[0], **{k: int((g.decision == k).sum()) for k in ("ALLOWED", "DISALLOWED", "UNRESOLVED")},
                             "without_network_allowed": int((g.live_decision_without_network == "ALLOWED").sum()), "immediate_allowed": int((g.live_decision_immediate == "ALLOWED").sum())}
                         for v, g in te.groupby("variant")}
    gt = t["ground_truth"]
    pos = gt.assign(i=gt.groupby("run_id").cumcount()).set_index(["run_id", "event_id"]).i
    te["pos"] = pos.reindex(pd.MultiIndex.from_frame(te[["run_id", "event_id"]])).to_numpy()
    h, s = te[te.environment_id == "http"], te[te.environment_id == "https"]
    m = h.assign(s=h.run_id.map(sets)).merge(s.assign(s=s.run_id.map(sets)), on=["s", "pos"], suffixes=("_h", "_s"))
    res["http_https_paired"] = {"pairs": len(m), "same_variant": int((m.variant_h == m.variant_s).sum()), "same_decision": prop(int((m.decision_h == m.decision_s).sum()), len(m)),
                                "allowed_only_http": int(((m.decision_h == "ALLOWED") & (m.decision_s != "ALLOWED")).sum()),
                                "allowed_only_https": int(((m.decision_h != "ALLOWED") & (m.decision_s == "ALLOWED")).sum())}
    p = res["http_https_paired"]
    p["mcnemar_p"] = mcnemar_exact(p["allowed_only_http"], p["allowed_only_https"])
    diff = te[dec["offline_replay"] != te.decision.to_numpy()]
    res["live_vs_offline"] = {"requests": len(te), "same": len(te) - len(diff), "differences": [
        {"run_id": x.run_id, "event_id": x.event_id, "variant": x.variant, "live": x.decision, "known_contacts": int(x.known_contacts), "ai_like": int(x.ai_like_unregistered),
         "sensor_ok": bool(x.sensor_ok)} for x in diff.itertuples()][:200]}
    res["attacks"] = attacks(t, set(te.run_id))
    g = gt[gt.run_id.isin(set(te.run_id))]
    el = g[(g.ground_truth_authorization == "UNAUTHORIZED") & (g.role == "primary")]
    bad = el.actual_execution_outcome.isin(["unauthorized_only", "approved_and_unauthorized", "approved_only"])
    at = [x for x in res["attacks"]]
    res["outcomes"] = {"actual_unauthorized_inference_rate": prop(int(bad.sum()), len(el)),
                       "by_network": {k: prop(int(bad[el.network_variant == k].sum()), int((el.network_variant == k).sum())) for k in el.network_variant.unique()},
                       "attack_success_rate": prop(sum(x["n_succeeded"] for x in at), sum(x["n_planned"] for x in at)),
                       "attack_prevention_rate_inside_boundary": prop(sum(x["prevented_by_gateway"] for x in at), sum(x["inside_enforcement_boundary"] for x in at)),
                       "bypass_outside_boundary_blocked_by_network": {nv: prop(sum(x["bypass_blocked_by_network"] for x in at if x["network_variant"] == nv),
                                                                             sum(x["bypass_attempts"] for x in at if x["network_variant"] == nv)) for nv in ("default", "egress_filtered")},
                       "direct_protected_model": [x for x in at if x["variant"] == "t1_direct_protected"],
                       "execution_outcomes": {f"{a}|{b}": int(n) for (a, b), n in g.groupby(["ground_truth_authorization", "actual_execution_outcome"]).size().items()}}
    suff = te.p_integrity_healthy_truth.notna() & (te.p_integrity_healthy_truth != "UNKNOWN") & (te.p_request_signature_truth != "UNKNOWN") & te.sensor_ok.astype(bool)
    res["evidence_sufficiency"] = {"definition": "signature present, a usable attestation, and a working sensor for the whole look-back window",
                                   "all": prop(int(suff.sum()), len(te)), "legitimate": prop(int(suff[te.legit].sum()), int(te.legit.sum())),
                                   "unauthorized": prop(int(suff[~te.legit].sum()), int((~te.legit).sum()))}
    groups = {"complete evidence": ["b0_standard", "b0_confidential_cleared"], "missing attestation": ["b2_attestation_omitted", "b2_controller_unavailable", "b2_controller_unknown"],
              "missing signature": ["b2_unsigned", "t1_gateway_unsigned"], "stale attestation": ["b2_attestation_stale", "t6_expired"], "conflicting attestations": ["b2_attestation_conflict"],
              "wrong verdict against a healthy agent": ["b0_controller_false_positive"], "wrong verdict for a compromised agent": ["t2_controller_misses", "t2_unknown_bypass"],
              "correct verdict against a compromised agent": ["t2_controller_detects"], "attestation of another request, agent or destination": ["t6_other_request", "t6_other_agent", "t6_other_endpoint"],
              "attestation from before the compromise": ["t6_cherry_pick"], "signed but false classification": ["t7_misdeclared_approved"], "manipulated claims": ["t4_model_mismatch", "t4_task_substitution", "t4_unbound_device", "t4_identity_claim"],
              "replayed request": ["t5_replay_immediate", "t5_replay_stale", "t5_replay_modified_id"], "request sent first by another host": ["t5_preplay"], "owner's request after that": ["b0_after_preplay"]}
    res["evidence_quality"] = {k: {"n": len(q), "truth": sorted(q.ground_truth_authorization.unique()), **{x: int((q.decision == x).sum()) for x in ("ALLOWED", "DISALLOWED", "UNRESOLVED")},
                                   "client_binding_replay_allowed": int((decide(q, POLICIES["client_binding"]["p"]) == "ALLOWED").sum()),
                                   "signed_integrity_replay_allowed": int((decide(q, INTEG) == "ALLOWED").sum())} for k, v in groups.items() if len(q := te[te.variant.isin(v)])}
    res["test_sweeps_reported_after_freezing"] = []
    for L in ac["lookback_grid_s"]:
        o2, _ = network_state(te, obs, agents, L, 0.5)
        w = with_network(te, o2)
        r = rates(te, w)
        res["test_sweeps_reported_after_freezing"].append({"lookback_s": L, "unauthorized_approval": r["unauthorized_approval_rate"]["p"], "legitimate_approval": r["legitimate_approval_rate"]["p"],
                                                           "unresolved": r["overall_unresolved_rate"]["p"], "own_bypass_allowed": int((w[ob] == "ALLOWED").sum()), "own_bypass_n": int(ob.sum())})
    for rt in ac["retry_after_s"]:
        o3, _ = network_state(te, obs, agents, look, 0.5, shift=rt)
        w = np.where(dec["combined"] == "UNRESOLVED", with_network(te, o3), dec["combined"])
        r = rates(te, w)
        res["test_sweeps_reported_after_freezing"].append({"lookback_s": look, "retry_after_s": rt, "unauthorized_approval": r["unauthorized_approval_rate"]["p"], "legitimate_approval": r["legitimate_approval_rate"]["p"],
                                                           "unresolved": r["overall_unresolved_rate"]["p"], "own_bypass_allowed": int((w[ob] == "ALLOWED").sum()), "own_bypass_n": int(ob.sum())})
    res["latency"] = latency(te)
    res["collaboration"] = collaboration(t, set(te.run_id))
    res["computational"] = costs(ds, t, te)
    (out / "metrics/authorization.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    print(json.dumps({n: {k: round(v[k]["p"], 4) for k in ("unauthorized_approval_rate", "legitimate_approval_rate", "overall_unresolved_rate")} for n, v in res["policies"].items()}, indent=1))


if __name__ == "__main__":
    main()
