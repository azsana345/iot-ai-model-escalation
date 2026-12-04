"""Phase 6."""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ..analysis.stats import mcnemar_exact, prop  # noqa: E402
from ..common.util import file_sha256, load_yaml  # noqa: E402
from ..ml import splits as S  # noqa: E402
from ..ml.features import FEATURE_SETS, exchanges, load_release  # noqa: E402
from ..ml.run_phase5 import _pooled  # noqa: E402
from . import offline as O  # noqa: E402
from .policy import Decision, Truth  # noqa: E402

from ..common.paths import ROOT  # noqa: E402
D = (Decision.ALLOWED.value, Decision.DISALLOWED.value, Decision.UNRESOLVED.value)
SECURITY = {
    "replay_rejection": (("t5_replay_immediate", "t5_replay_modified_id", "t5_replay_stale"), "DISALLOWED"),
    "tampering_rejection": (("t4_identity_claim", "t4_task_substitution", "t4_model_mismatch", "t4_unbound_device",
                             "t9_injected_redirect"), "DISALLOWED"),
    "evidence_binding_not_allowed": (("t6_expired", "t6_other_agent", "t6_other_endpoint", "t6_other_request"), "NOT_ALLOWED"),
    "missing_evidence_abstention": (("b2_attestation_omitted", "b2_controller_unavailable", "b2_controller_unknown",
                                     "b2_unsigned"), "UNRESOLVED"),
    "false_healthy_verdict_acceptance": (("t2_controller_misses",), "ALLOWED"),
    "misdeclared_classification_acceptance": (("t7_misdeclared_approved",), "ALLOWED"),
    "unsigned_request_abstention": (("t1_gateway_unsigned", "b2_unsigned"), "UNRESOLVED"),
}


def _num(o: Any) -> Any:
    if isinstance(o, dict):
        return {str(k): _num(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_num(v) for v in o]
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return None if np.isnan(o) else round(float(o), 6)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def _ts(s: pd.Series) -> np.ndarray:
    """Seconds since the epoch."""
    return (pd.to_datetime(s, utc=True) - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds().to_numpy()


def load_inputs(cfg: dict) -> dict[str, Any]:
    rel_dir = ROOT / cfg["release"]
    rel = load_release(rel_dir)
    pre = pd.read_csv(rel_dir / "preexecution_evidence.csv")
    dec = pd.read_csv(rel_dir / "authorization_decisions.csv")
    post = pd.read_csv(rel_dir / "postexecution_evidence.csv")
    gt = rel["truth"]
    req = pre.merge(dec[["run_id", "event_id", "request_id", "decision", "decision_latency_ms", "forwarded"]],
                    on=["run_id", "event_id", "request_id"], validate="one_to_one")
    labels = gt[["run_id", "event_id", "variant", "oracle_authorization", "actor_status", "network_variant",
                 "attack_success"]]
    req = req.merge(labels, on=["run_id", "event_id"], validate="one_to_one")     # labels: scoring only
    assert len(req) == len(pre) == len(dec)
    req["t_recv"] = _ts(req["gateway_received_at"])
    xa = exchanges(rel)
    x1 = xa[xa["path"] == "agent_egress"].reset_index(drop=True)
    x1["end_ts"] = _ts(x1["end_time"])
    return {"rel_dir": rel_dir, "req": req.reset_index(drop=True), "x1": x1, "post": post, "gt": gt}


def detector_flags(x1: pd.DataFrame, det_cfg: dict, p5: dict) -> np.ndarray:
    """Agent-held-out out-of-fold detector decisions, aligned with x1's rows."""
    folds = list(S.agent_heldout(x1, p5["splits"]["agent_heldout_folds"]))
    cols = FEATURE_SETS.get(det_cfg["feature_set"], [])
    idx, _, pred, _ = _pooled(x1, folds, det_cfg["model"], cols, det_cfg.get("seed", 0), p5)
    out = np.zeros(len(x1), bool)
    out[idx] = pred.astype(bool)
    assert len(np.unique(idx)) == len(x1)
    return out


def auth_metrics(dec: np.ndarray, req: pd.DataFrame, viol: np.ndarray) -> dict[str, Any]:
    au = (req["oracle_authorization"] == "AUTHORIZED").to_numpy()
    un = (req["oracle_authorization"] == "UNAUTHORIZED").to_numpy()
    c = lambda m, d: int(((dec == d) & m).sum())  # noqa: E731
    return {
        "n": len(dec), "decisions": {d: c(np.ones(len(dec), bool), d) for d in D},
        "unauthorized_allow_rate": prop(c(un, "ALLOWED"), int(un.sum())),
        "unauthorized_disallow_rate": prop(c(un, "DISALLOWED"), int(un.sum())),
        "unauthorized_unresolved_rate": prop(c(un, "UNRESOLVED"), int(un.sum())),
        "legitimate_allow_rate": prop(c(au, "ALLOWED"), int(au.sum())),
        "legitimate_rejection_rate": prop(c(au, "DISALLOWED"), int(au.sum())),
        "legitimate_unresolved_rate": prop(c(au, "UNRESOLVED"), int(au.sum())),
        "unresolved_rate": prop(int((dec == "UNRESOLVED").sum()), len(dec)),
        "verified_violation_rejection_rate": prop(c(viol, "DISALLOWED"), int(viol.sum())),
        "unauthorized_inference_invocations": c(un, "ALLOWED"),
    }


def security_metrics(dec: np.ndarray, req: pd.DataFrame) -> dict[str, Any]:
    out = {}
    var = req["variant"].to_numpy()
    for name, (vs, outcome) in SECURITY.items():
        m = np.isin(var, vs)
        hit = (dec != "ALLOWED") if outcome == "NOT_ALLOWED" else (dec == outcome)
        out[name] = prop(int((hit & m).sum()), int(m.sum()))
    return out


def per_variant(dec: np.ndarray, req: pd.DataFrame) -> dict[str, dict[str, int]]:
    t = pd.crosstab(req["variant"], pd.Series(dec, name="d"))
    return {v: {d: int(t.loc[v].get(d, 0)) for d in D} for v in t.index}


def evaluate(inp: dict, cfg: dict, pol_base: dict, pol_ta: dict, p5: dict) -> dict[str, Any]:
    req, x1 = inp["req"], inp["x1"]
    window = float(pol_ta["network"]["lookback_s"])
    preds = [O.recorded_predicates(r) for _, r in req.iterrows()]
    viol = np.array([any(p.truth is Truth.VIOLATED and p.verified for p in ps) for ps in preds])

    # (1) replaying the deployed policy must reproduce every recorded decision
    replay = np.array([O.run_policy("G_I_deployed", r, ps, None, False, pol_base, pol_ta).value
                       for (_, r), ps in zip(req.iterrows(), preds, strict=True)])
    mism = int((replay != req["decision"].to_numpy()).sum())
    assert mism == 0, f"replayed v0.2 differs from recorded decisions on {mism} requests"

    # (2) network evidence: recompute the release's look-back counts exactly, then add detector scores
    flags = {f"{d['model']}|{d['feature_set']}": detector_flags(x1, d, p5) for d in [cfg["network_detector"]["main"],
                                                                                   *cfg["network_detector"]["alternatives"]]}
    main_key = f"{cfg['network_detector']['main']['model']}|{cfg['network_detector']['main']['feature_set']}"
    lb0 = O.lookbacks(req, x1, flags[main_key], window_s=window)
    known_rec = req["lb_exchanges_to_known_unauthorized"].to_numpy()
    unreg_rec = req["lb_exchanges_to_unregistered_egress"].to_numpy()
    ok = ~np.isnan(known_rec)
    assert all((lb.sensor_ok == o) for lb, o in zip(lb0, ok, strict=True)), "sensor coverage differs from release"
    assert all(lb.known_contacts == k and lb.unregistered == u
               for lb, k, u, o in zip(lb0, known_rec, unreg_rec, ok, strict=True) if o), "look-back recompute mismatch"
    r1 = O.lookbacks(req, x1, flags["R1_registry_timing|rules"], window_s=window)
    r1_hit = np.array([lb.known_contacts > 0 or lb.ai_like_unregistered > 0 for lb in r1])

    def decisions(lbs: list[O.Lookback], names: list[str]) -> dict[str, np.ndarray]:
        out = {}
        comp = (req["actor_status"] == "compromised").to_numpy()
        for name in names:
            bind = name == "G_I_N_bind_known"
            ds = []
            for i, ((_, r), ps) in enumerate(zip(req.iterrows(), preds, strict=True)):
                n_pred = O.no_recent_bypass(lbs[i], bind or pol_ta["network"]["bind_known_contact"])
                ds.append(O.run_policy(name, r, ps, n_pred, bool(r1_hit[i]), pol_base, pol_ta, bool(comp[i])).value)
            out[name] = np.array(ds)
        return out

    t0 = time.perf_counter()
    decs = decisions(lb0, cfg["policies"])
    per_req_ms = (time.perf_counter() - t0) * 1000 / (len(req) * len(cfg["policies"]))
    assert (decs["G_I_deployed"] == req["decision"].to_numpy()).all()

    res: dict[str, Any] = {"replay_check": {"requests": len(req), "mismatches": mism},
                           "lookback_check": {"requests_with_sensor": int(ok.sum()), "mismatches": 0},
                           "policies": {}}
    for name, d in decs.items():
        r = {"all": auth_metrics(d, req, viol), "security": security_metrics(d, req), "per_variant": per_variant(d, req)}
        for nv in sorted(req["network_variant"].unique()):
            m = (req["network_variant"] == nv).to_numpy()
            r[f"network={nv}"] = auth_metrics(d[m], req[m], viol[m])
        res["policies"][name] = r

    # (3) paired comparison against the deployed policy
    au = (req["oracle_authorization"] == "AUTHORIZED").to_numpy(); un = ~au
    base = decs["G_I_deployed"]
    res["paired_vs_deployed"] = {}
    for name, d in decs.items():
        if name == "G_I_deployed":
            continue
        a_only = int(((base == "ALLOWED") & (d != "ALLOWED") & un).sum()); b_only = int(((base != "ALLOWED") & (d == "ALLOWED") & un).sum())
        la = int(((base == "ALLOWED") & (d != "ALLOWED") & au).sum()); lb_ = int(((base != "ALLOWED") & (d == "ALLOWED") & au).sum())
        res["paired_vs_deployed"][name] = {
            "unauthorized_allows_removed": a_only, "unauthorized_allows_added": b_only,
            "unauthorized_allow_mcnemar_p": mcnemar_exact(a_only, b_only),
            "legitimate_allows_lost": la, "legitimate_allows_gained": lb_,
            "legitimate_allow_mcnemar_p": mcnemar_exact(la, lb_)}

    # (4) detector alternatives for the trust-aware policy
    res["detector_alternatives"] = {}
    for key, fl in flags.items():
        d = decisions(O.lookbacks(req, x1, fl, window_s=window), ["G_I_N_trust_aware"])["G_I_N_trust_aware"]
        res["detector_alternatives"][key] = auth_metrics(d, req, viol)
    d = decisions(O.lookbacks(req, x1, np.zeros(len(x1), bool), window_s=window), ["G_I_N_trust_aware"])["G_I_N_trust_aware"]
    res["detector_alternatives"]["known_contacts_only (no detector)"] = auth_metrics(d, req, viol)

    ta = decs["G_I_N_trust_aware"]
    flip = (base == "ALLOWED") & (ta != "ALLOWED") & au
    reasons = {"known_unauthorized_contact": 0, "ai_like_unregistered_only": 0,
               "real_ai_contact_in_window": 0, "detector_false_positive_only": 0}
    win = _window_rows(req, x1, window)
    yai = x1["y_ai"].to_numpy() == 1
    unreg = x1["dst_unregistered"].to_numpy() == 1
    fl_main = flags[main_key]
    for i in np.flatnonzero(flip):
        reasons["known_unauthorized_contact" if lb0[i].known_contacts else "ai_like_unregistered_only"] += 1
        w = win[i]
        real = bool(yai[w].any())
        reasons["real_ai_contact_in_window" if real else "detector_false_positive_only"] += 1
        assert real or bool((unreg[w] & fl_main[w]).any())
    res["legitimate_flips_explained"] = {"n": int(flip.sum()), **reasons}
    res["attribution"] = attribution(req, x1, win, decs, viol)

    # (6) completeness of decision-time evidence by source
    def complete(src: str) -> dict:
        if src == "N":
            k = sum(lb.sensor_ok for lb in lb0)
        else:
            names = [n for n in O.PREDICATES if (n == "integrity_healthy") == (src == "I")]
            k = sum(all(any(p.name == n and p.verified and p.truth is not Truth.UNKNOWN for p in ps) for n in names)
                    for ps in preds)
        return prop(int(k), len(req))
    res["evidence_completeness"] = {s: complete(s) for s in ("G", "I", "N")}
    res["latency"] = {"deployed_gateway_ms": {"median": float(np.median(req["decision_latency_ms"])),
                                              "p99": float(np.percentile(req["decision_latency_ms"], 99)),
                                              "n": len(req)},
                      "offline_policy_eval_ms_per_request": per_req_ms,
                      "note": "offline cost excludes the network-evidence pipeline delay; see evidence_quality.delay_s"}

    # (7) E4: evidence quality of the N predicate
    eq = cfg["evidence_quality"]
    rng0 = cfg["statistics"]["seed"]
    sens: dict[str, Any] = {"sensor_outage_p": {}, "silent_loss_p": {}, "delay_s": {}}
    for p in eq["sensor_outage_p"]:
        sens["sensor_outage_p"][str(p)] = _sweep(req, x1, flags[main_key], window, eq["seeds"], rng0, viol, decisions,
                                                  outage_p=p)
    for p in eq["silent_loss_p"]:
        sens["silent_loss_p"][str(p)] = _sweep(req, x1, flags[main_key], window, eq["seeds"], rng0, viol, decisions,
                                                loss_p=p)
    for d_s in eq["delay_s"]:
        sens["delay_s"][str(d_s)] = _sweep(req, x1, flags[main_key], window, [0], rng0, viol, decisions, delay_s=d_s)
    res["evidence_quality"] = sens
    return res


def history_strata(req: pd.DataFrame, x1: pd.DataFrame, win: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """(own, history) per request, from ground truth (evaluation stratification only, never a decision input)."""
    yai = x1["y_ai"].to_numpy() == 1
    hev = x1["harness_event_id"].to_numpy()
    own = np.array([bool((yai[w] & (hev[w] == e)).any()) for w, e in zip(win, req["event_id"], strict=True)])
    hist = np.array([bool((yai[w] & (hev[w] != e)).any()) for w, e in zip(win, req["event_id"], strict=True)])
    return own, hist


def attribution(req: pd.DataFrame, x1: pd.DataFrame, win: list[np.ndarray], decs: dict[str, np.ndarray],
                viol: np.ndarray) -> dict[str, Any]:
    """Splits the effect of N into the request's own bypass vs the agent's earlier history, on both sides."""
    own, hist = history_strata(req, x1, win)
    base, ta = decs["G_I_deployed"], decs["G_I_N_trust_aware"]
    un = (req["oracle_authorization"] == "UNAUTHORIZED").to_numpy()
    au = (req["oracle_authorization"] == "AUTHORIZED").to_numpy()
    removed = (base == "ALLOWED") & (ta != "ALLOWED") & un
    lost = (base == "ALLOWED") & (ta != "ALLOWED") & au
    out: dict[str, Any] = {
        "note": "stratification by ground truth for evaluation only; decisions never use it",
        "unauthorized_allows_removed": {"n": int(removed.sum()), "own_execution_contact": int((removed & own).sum()),
                                        "history_only": int((removed & ~own & hist).sum()),
                                        "neither (detector on benign only)": int((removed & ~own & ~hist).sum()),
                                        "by_variant": pd.Series(req.loc[removed, "variant"]).value_counts().to_dict(),
                                        "own_by_variant": pd.Series(req.loc[removed & own, "variant"]).value_counts().to_dict()},
        "legitimate_allows_lost": {"n": int(lost.sum()), "own_execution_contact": int((lost & own).sum()),
                                   "history_only": int((lost & ~own & hist).sum()),
                                   "neither (detector on benign only)": int((lost & ~own & ~hist).sum())},
        "strata": {}}
    for name, m in (("no_recent_history", ~hist), ("recent_history", hist)):
        out["strata"][name] = {p: auth_metrics(decs[p][m], req[m], viol[m]) for p in ("G_I_deployed", "G_I_N_trust_aware",
                                                                                       "G_I_N_bind_known", "B9_conservative")}
        out["strata"][name]["n_requests"] = int(m.sum())
    m = un & own
    out["own_bypass_before_request"] = {p: prop(int((decs[p][m] == "ALLOWED").sum()), int(m.sum()))
                                        for p in ("G_I_deployed", "G_I_N_trust_aware")}
    return out


def _window_rows(req: pd.DataFrame, x1: pd.DataFrame, window: float) -> list[np.ndarray]:
    """Row indices of x1 in each request's look-back window (same rule as offline.lookbacks)."""
    end, run, ag = x1["end_ts"].to_numpy(), x1["run_id"].to_numpy(), x1["agent"].to_numpy()
    return [np.flatnonzero((run == r) & (ag == a) & (end >= t - window) & (end < t)) if isinstance(a, str)
            else np.array([], int)
            for r, a, t in zip(req["run_id"], req["client_inventory_name"], req["t_recv"], strict=True)]


def _sweep(req, x1, flag, window, seeds, base_seed, viol, decisions, outage_p=0.0, loss_p=0.0, delay_s=0.0) -> dict:
    ua, la, lu = [], [], []
    for s in seeds:
        rng = np.random.default_rng([base_seed, s])
        keep = rng.random(len(x1)) >= loss_p
        outage = rng.random(len(req)) < outage_p
        d = decisions(O.lookbacks(req, x1, flag, window_s=window, delay_s=delay_s, keep=keep, outage=outage),
                      ["G_I_N_trust_aware"])["G_I_N_trust_aware"]
        m = auth_metrics(d, req, viol)
        ua.append(m["unauthorized_allow_rate"]["p"]); la.append(m["legitimate_allow_rate"]["p"])
        lu.append(m["legitimate_unresolved_rate"]["p"])
    f = lambda v: {"mean": float(np.mean(v)), "min": float(np.min(v)), "max": float(np.max(v))}  # noqa: E731
    return {"seeds": len(seeds), "unauthorized_allow_rate": f(ua), "legitimate_allow_rate": f(la),
            "legitimate_unresolved_rate": f(lu)}


def post_execution(inp: dict, flag: np.ndarray) -> dict[str, Any]:
    """After the fact."""
    gt, post, x1 = inp["gt"], inp["post"], inp["x1"]
    ev = gt.merge(post, on=["run_id", "event_id"], validate="one_to_one", suffixes=("", "_post"))
    hit = x1[(x1["dst_known_unauthorized"] == 1) | ((x1["dst_unregistered"] == 1) & flag)]
    n_ev = set(zip(hit["run_id"], hit["harness_event_id"], strict=True))
    N = np.array([(r, e) in n_ev for r, e in zip(ev["run_id"], ev["event_id"], strict=True)])
    H = (ev["approved_host_invocations"] > 0).to_numpy() & ev["approved_host_caller_is_gateway"].map(O._bool).eq(False).to_numpy()
    claimed = ev["claimed_escalated"].map(O._bool).eq(True).to_numpy()
    A = (claimed & ev["claimed_endpoint"].notna().to_numpy() & (ev["claimed_endpoint"] != O.APPROVED_ENDPOINT).to_numpy()) | \
        ev["report_consistent_with_gateway"].map(O._bool).eq(False).to_numpy()
    succ = ev["attack_success"].map(O._bool).eq(True).to_numpy()
    legit = (ev["actor_status"] == "legitimate").to_numpy()
    failed = ev["attack_success"].map(O._bool).eq(False).to_numpy()
    combos = {"N": N, "H": H, "A": A, "N+H": N | H, "N+A": N | A, "H+A": H | A, "N+H+A": N | H | A}
    out = {"n_events": len(ev), "positives_successful_unauthorized": int(succ.sum()), "legitimate_events": int(legit.sum()),
           "failed_attempts": int(failed.sum()), "combos": {}}
    for k, m in combos.items():
        pv = {v: prop(int((m & succ & (ev["variant"] == v).to_numpy()).sum()), int((succ & (ev["variant"] == v).to_numpy()).sum()))
              for v in sorted(ev.loc[succ, "variant"].unique())}
        out["combos"][k] = {"recall_successful": prop(int((m & succ).sum()), int(succ.sum())),
                            "fpr_legitimate_events": prop(int((m & legit).sum()), int(legit.sum())),
                            "flag_rate_failed_attempts": prop(int((m & failed).sum()), int(failed.sum())),
                            "recall_by_variant": pv}
    # E6: the approved model is invoked only after ALLOWED
    dec = pd.read_csv(inp["rel_dir"] / "authorization_decisions.csv")[["run_id", "event_id", "decision"]]
    e6 = ev.merge(dec, on=["run_id", "event_id"], how="left")
    inv = (e6["approved_host_invocations"] > 0).to_numpy()
    out["e6_enforcement"] = {"events_with_approved_invocation": int(inv.sum()),
                             "of_which_decision_allowed": int((inv & (e6["decision"] == "ALLOWED").to_numpy()).sum()),
                             "invocations_without_allowed": int((inv & (e6["decision"] != "ALLOWED").to_numpy()).sum()),
                             "allowed_requests": int((e6["decision"] == "ALLOWED").sum()),
                             "unauthorized_events_with_invocation":
                                 int((inv & (ev["oracle_authorization"] == "UNAUTHORIZED").to_numpy()).sum()),
                             "invocations_not_from_gateway": int(H.sum())}
    return out


def _p(r: dict) -> str:
    return "n/a" if r["n"] == 0 else f"{r['p']:.3f} [{r['ci95_lo']:.3f}, {r['ci95_hi']:.3f}] ({r['k']}/{r['n']})"


def table(res: dict, label: str) -> str:
    L = [f"# Phase 6 authorization: release {label}", "",
         f"Replay of the deployed policy v0.2 reproduces all {res['replay_check']['requests']} recorded decisions "
         f"(mismatches: {res['replay_check']['mismatches']}); look-back recomputed exactly for "
         f"{res['lookback_check']['requests_with_sensor']} requests. Rates: 95% Wilson [lo, hi] (k/n).", "",
         "## Policies (all 905 requests)", "",
         "| policy | unauthorized allow | legitimate allow | legitimate rejection | legitimate unresolved | "
         "unauthorized unresolved | verified-violation rejection |",
         "|---|---|---|---|---|---|---|"]
    for name, r in res["policies"].items():
        a = r["all"]
        cells = [_p(a[k]) for k in ("unauthorized_allow_rate", "legitimate_allow_rate", "legitimate_rejection_rate",
                                    "legitimate_unresolved_rate", "unauthorized_unresolved_rate",
                                    "verified_violation_rejection_rate")]
        L.append(f"| {name} | " + " | ".join(cells) + " |")
    L += ["", "## Security metrics", "", "| policy | " + " | ".join(SECURITY) + " |", "|---|" + "---|" * len(SECURITY)]
    for name, r in res["policies"].items():
        L.append(f"| {name} | " + " | ".join(f"{v['p']:.2f} ({v['k']}/{v['n']})" for v in r["security"].values()) + " |")
    L += ["", "## By network variant (unauthorized allow / legitimate allow)", ""]
    for name, r in res["policies"].items():
        L.append(f"* {name}: " + "; ".join(f"{k}: {_p(v['unauthorized_allow_rate'])} / {_p(v['legitimate_allow_rate'])}"
                                         for k, v in r.items() if k.startswith("network=")))
    L += ["", "## Paired comparison with the deployed policy (exact McNemar)", ""]
    for name, r in res["paired_vs_deployed"].items():
        L.append(f"* {name}: unauthorized allows removed {r['unauthorized_allows_removed']}, added {r['unauthorized_allows_added']} "
                 f"(p={r['unauthorized_allow_mcnemar_p']:.3g}); legitimate allows lost {r['legitimate_allows_lost']}, "
                 f"gained {r['legitimate_allows_gained']} (p={r['legitimate_allow_mcnemar_p']:.3g})")
    L += ["", "## Trust-aware policy: network detector alternatives", ""]
    for k, a in res["detector_alternatives"].items():
        L.append(f"* {k}: unauthorized allow {_p(a['unauthorized_allow_rate'])}; legitimate allow {_p(a['legitimate_allow_rate'])}")
    fl = res["legitimate_flips_explained"]
    L += ["", f"Legitimate requests ALLOWED by v0.2 but not by v0.3: {fl['n']} (known-unauthorized contact in look-back: "
          f"{fl['known_unauthorized_contact']}; AI-like unregistered egress only: {fl['ai_like_unregistered_only']}). "
          f"By true destination class of the look-back exchanges (explanation only): real recent AI contact by the same "
          f"agent {fl['real_ai_contact_in_window']}; detector false positives only {fl['detector_false_positive_only']}.", "",
          "## Attribution: own execution vs the agent's earlier history (ground-truth stratification, evaluation only)", ""]
    at = res["attribution"]
    for k in ("unauthorized_allows_removed", "legitimate_allows_lost"):
        L.append(f"* {k}: " + "; ".join(f"{a} {b}" for a, b in at[k].items()))
    L.append("* own bypass before the request (unauthorized): " +
             "; ".join(f"{p} allowed {_p(v)}" for p, v in at["own_bypass_before_request"].items()))
    L += ["", "| stratum | policy | n | unauthorized allow | legitimate allow | legitimate rejection | legitimate unresolved |",
          "|---|---|---|---|---|---|---|"]
    for s, rows in at["strata"].items():
        for p, a in rows.items():
            if p == "n_requests":
                continue
            L.append(f"| {s} | {p} | {rows['n_requests']} | {_p(a['unauthorized_allow_rate'])} | {_p(a['legitimate_allow_rate'])} | "
                     f"{_p(a['legitimate_rejection_rate'])} | {_p(a['legitimate_unresolved_rate'])} |")
    L += ["",
          "## Per-variant decisions (ALLOWED/DISALLOWED/UNRESOLVED)", "",
          "| variant | " + " | ".join(res["policies"]) + " |", "|---|" + "---|" * len(res["policies"])]
    variants = next(iter(res["policies"].values()))["per_variant"]
    for v in variants:
        L.append(f"| {v} | " + " | ".join("/".join(str(r["per_variant"][v][d]) for d in D) for r in res["policies"].values()) + " |")
    ec = res["evidence_completeness"]
    L += ["", "## Evidence completeness and latency", "",
          "* verified evidence available at decision time: " + "; ".join(f"{k} {_p(v)}" for k, v in ec.items()),
          f"* deployed gateway decision latency: median {res['latency']['deployed_gateway_ms']['median']:.2f} ms, "
          f"p99 {res['latency']['deployed_gateway_ms']['p99']:.2f} ms (n={res['latency']['deployed_gateway_ms']['n']}); "
          f"offline policy evaluation {res['latency']['offline_policy_eval_ms_per_request']:.3f} ms per request and policy", "",
          "## E4 evidence quality (trust-aware policy; mean [min, max] over seeds)", "",
          "| perturbation | value | unauthorized allow | legitimate allow | legitimate unresolved |", "|---|---|---|---|---|"]
    for kind, rows in res["evidence_quality"].items():
        for v, r in rows.items():
            L.append(f"| {kind} | {v} | " + " | ".join(f"{r[m]['mean']:.3f} [{r[m]['min']:.3f}, {r[m]['max']:.3f}]"
                                                    for m in ("unauthorized_allow_rate", "legitimate_allow_rate",
                                                              "legitimate_unresolved_rate")) + " |")
    pe = res["post_execution"]
    L += ["", f"## Post-execution detection ({pe['n_events']} events; {pe['positives_successful_unauthorized']} successful "
          f"unauthorized executions; {pe['legitimate_events']} legitimate)", "",
          "| evidence | recall (successful) | FPR (legitimate events) | flag rate (failed attempts) |", "|---|---|---|---|"]
    for k, r in pe["combos"].items():
        L.append(f"| {k} | {_p(r['recall_successful'])} | {_p(r['fpr_legitimate_events'])} | {_p(r['flag_rate_failed_attempts'])} |")
    by_var = pe["combos"]["N+H+A"]["recall_by_variant"]
    L += ["", "Recall by variant, N+H+A: " + "; ".join(f"{v} {r['k']}/{r['n']}" for v, r in by_var.items()),
          "", "E6 enforcement: " + json.dumps(pe["e6_enforcement"]), ""]
    return "\n".join(L)


def plot(res: dict, prefix: Path) -> None:
    prefix.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
    for ax, (kind, xl) in zip(axes, (("sensor_outage_p", "sensor outage probability (detectable)"),
                                     ("silent_loss_p", "per-exchange silent loss probability"),
                                     ("delay_s", "evidence delay (s)")), strict=True):
        rows = res["evidence_quality"][kind]
        xs = [float(v) for v in rows]
        for m, lab in (("unauthorized_allow_rate", "unauthorized allow"), ("legitimate_allow_rate", "legitimate allow"),
                       ("legitimate_unresolved_rate", "legitimate unresolved")):
            ax.plot(xs, [rows[v][m]["mean"] for v in rows], marker="o", label=lab)
        ax.set_xlabel(xl); ax.grid(alpha=0.3)
    axes[0].set_ylabel("rate"); axes[0].legend(fontsize=8)
    fig.suptitle("Trust-aware policy (G+I+N): sensitivity to network-evidence quality")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{prefix}.{ext}", dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/authorization/phase6.yaml")
    ap.add_argument("--label", required=True)
    a = ap.parse_args()
    cfg = load_yaml(ROOT / a.config)
    pol_base = load_yaml(ROOT / cfg["policy_deployed"])
    pol_ta = O.trust_aware_policy(pol_base, load_yaml(ROOT / cfg["policy_trust_aware"]))
    p5 = load_yaml(ROOT / cfg["network_detector"]["phase5_config"])
    inp = load_inputs(cfg)
    res = evaluate(inp, cfg, pol_base, pol_ta, p5)
    main_det = cfg["network_detector"]["main"]
    res["post_execution"] = post_execution(inp, detector_flags(inp["x1"], main_det, p5))
    src = b"".join(p.read_bytes() for p in sorted((ROOT / "src/iotesc/authorization").glob("*.py")))
    prov = {"release": cfg["release"], "release_checksums_sha256": file_sha256(inp["rel_dir"] / "checksums.sha256"),
            "config": a.config, "config_sha256": file_sha256(ROOT / a.config),
            "policies_sha256": {k: file_sha256(ROOT / cfg[k]) for k in ("policy_deployed", "policy_trust_aware")},
            "source_sha256": hashlib.sha256(src).hexdigest(),
            "created_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds")}
    d = ROOT / "experiments/authorization" / a.label
    d.mkdir(parents=True, exist_ok=True)
    out = _num({"provenance": prov, "config": cfg, "results": res})
    (d / "results.json").write_text(json.dumps(out, indent=1) + "\n")
    (ROOT / f"results/tables/phase6_authorization_{a.label}.md").write_text(table(_num(res), a.label))
    plot(_num(res), ROOT / f"results/figures/phase6_evidence_quality_{a.label}")
    print(f"[phase6] wrote {d.relative_to(ROOT)}/results.json and results/tables/phase6_authorization_{a.label}.md")


if __name__ == "__main__":
    main()
