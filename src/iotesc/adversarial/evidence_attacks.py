"""Phase 7 offline analyses on a release."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ..analysis.stats import prop
from ..authorization import offline as O
from ..authorization.policy import Decision, PredicateResult, Truth, decide
from ..authorization.run_phase6 import auth_metrics
from ..ml import detection as det
from ..ml import splits as S
from ..ml.features import FEATURE_SETS, add_features

POLICIES = ("v0.2_G_I", "v0.3_G_I_N", "v0.4_G_I_client", "v0.4_G_I_client_N")


def client_pred(row: pd.Series) -> PredicateResult:
    v = O._bool(row.get("client_matches_claimed_agent"))
    if v is None:
        return PredicateResult("client_bound", Truth.UNKNOWN, False, "client unknown", ("G",))
    return PredicateResult("client_bound", Truth.SATISFIED if v else Truth.VIOLATED, True, "recorded client address", ("G",))


def decide_all(req: pd.DataFrame, preds: list[list[PredicateResult]], lbs: list[O.Lookback], pols: dict[str, dict],
               integrity: str | None = None) -> dict[str, np.ndarray]:
    """Decisions of the four policies. integrity: None (as recorded) | forge_healthy | silenced | framing."""
    out: dict[str, list[str]] = {p: [] for p in POLICIES}
    for i, ((_, row), ps) in enumerate(zip(req.iterrows(), preds, strict=True)):
        ps = _integrity(ps, integrity)
        n = O.no_recent_bypass(lbs[i], False)
        c = client_pred(row)
        out["v0.2_G_I"].append(decide(ps, pols["v0.2"]).decision.value)
        out["v0.3_G_I_N"].append(decide([*ps, n], pols["v0.3"]).decision.value)
        out["v0.4_G_I_client"].append(decide([*ps, c], pols["v0.4"]).decision.value)
        out["v0.4_G_I_client_N"].append(decide([*ps, c, n], pols["v0.4N"]).decision.value)
    return {k: np.array(v) for k, v in out.items()}


def _integrity(ps: list[PredicateResult], mode: str | None) -> list[PredicateResult]:
    if mode is None or not any(p.name == "integrity_healthy" for p in ps):
        return ps
    auth = O.authenticated(ps)
    new = {"forge_healthy": PredicateResult("integrity_healthy", Truth.SATISFIED, auth, "compromised controller", ("I",)),
           "silenced": PredicateResult("integrity_healthy", Truth.UNKNOWN, False, "controller unavailable", ("I",)),
           "framing": PredicateResult("integrity_healthy", Truth.VIOLATED, True, "controller frames agent", ("I",))}[mode]
    return [new if p.name == "integrity_healthy" else p for p in ps]


def source_compromise(req, preds, x1, flag, pols, viol, window) -> dict[str, Any]:
    yai = x1["y_ai"].to_numpy() == 1
    base = O.lookbacks(req, x1, flag, window_s=window)
    blind = O.lookbacks(req, x1, flag, window_s=window, keep=~yai)               # attacker hides its AI traffic
    framed = [O.Lookback(lb.sensor_ok, max(lb.known_contacts, 1), lb.ai_like_unregistered, lb.unregistered) for lb in base]
    scen = {"none": (base, None), "controller_forges_healthy": (base, "forge_healthy"),
            "controller_silenced": (base, "silenced"), "controller_framing": (base, "framing"),
            "sensor_hides_attacker_traffic": (blind, None), "sensor_framing_all_agents": (framed, None),
            "controller_forges_and_sensor_hides": (blind, "forge_healthy")}
    out: dict[str, Any] = {}
    ref = decide_all(req, preds, base, pols)["v0.2_G_I"]
    for name, (lbs, imode) in scen.items():
        d = decide_all(req, preds, lbs, pols, imode)
        out[name] = {p: auth_metrics(v, req, viol) for p, v in d.items()}
        # monotonicity: adding a mandatory predicate can only remove ALLOWs (checked for every scenario)
        out[name]["_subset_checks"] = {
            "v0.3 allows within v0.2": bool(np.all((d["v0.3_G_I_N"] != "ALLOWED") | (d["v0.2_G_I"] == "ALLOWED"))),
            "v0.4 allows within v0.2": bool(np.all((d["v0.4_G_I_client"] != "ALLOWED") | (d["v0.2_G_I"] == "ALLOWED"))),
            "v0.4+N allows within v0.4": bool(np.all((d["v0.4_G_I_client_N"] != "ALLOWED")
                                                     | (d["v0.4_G_I_client"] == "ALLOWED")))}
        assert all(out[name]["_subset_checks"].values()), name
    out["_reference_v0.2_allowed"] = int((ref == "ALLOWED").sum())
    return out


def timing_attacker(req, preds, x1, flag, pols, viol, windows: list[float]) -> dict[str, Any]:
    """An adaptive attacker who knows the look-back window L places its direct call more than L seconds before the request (or after it)."""
    end, run, ag, yai, hev = (x1["end_ts"].to_numpy(), x1["run_id"].to_numpy(), x1["agent"].to_numpy(),
                              x1["y_ai"].to_numpy() == 1, x1["harness_event_id"].to_numpy())
    un = (req["oracle_authorization"] == "UNAUTHORIZED").to_numpy()
    au = ~un
    gaps = []
    own_any = np.zeros(len(req), bool)
    for i, (r, a, t, e) in enumerate(zip(req["run_id"], req["client_inventory_name"], req["t_recv"], req["event_id"],
                                         strict=True)):
        m = (run == r) & (ag == a) & (hev == e) & yai & (end < t)
        if m.any():
            own_any[i] = True
            gaps.append(float(t - end[m].max()))
    g = np.array(gaps)
    out: dict[str, Any] = {"own_bypass_before_request": {"n": int(own_any.sum()), "unauthorized": int((own_any & un).sum()),
                                                         "gap_s_quantiles": {q: float(np.quantile(g, q)) for q in
                                                                             (0.0, 0.25, 0.5, 0.75, 0.9, 1.0)}},
                           "windows": {}}
    for L in windows:
        lbs = O.lookbacks(req, x1, flag, window_s=L)
        d = decide_all(req, preds, lbs, pols)["v0.3_G_I_N"]
        hist = np.array([bool(((run == r) & (ag == a) & (hev != e) & yai & (end < t) & (end >= t - L)).any())
                         for r, a, t, e in zip(req["run_id"], req["client_inventory_name"], req["t_recv"], req["event_id"],
                                               strict=True)])
        m = auth_metrics(d, req, viol)
        out["windows"][str(L)] = {"unauthorized_allow_rate": m["unauthorized_allow_rate"],
                                  "legitimate_allow_rate": m["legitimate_allow_rate"],
                                  "own_bypass_blocked": prop(int(((d != "ALLOWED") & own_any & un).sum()), int((own_any & un).sum())),
                                  "legitimate_with_recent_history": prop(int((hist & au).sum()), int(au.sum()))}
    return out


PERTURBATIONS = {   # name: (who must control it, description)
    "none": ("-", "unperturbed"),
    "pad_request": ("client", "pad the request to a sampled benign-unregistered request size (never smaller)"),
    "chunked_upload": ("client", "upload in chunks like log shipping: request packets and size from svc-logs samples"),
    "pad_response": ("endpoint", "pad the response to a sampled benign-unregistered response size"),
    "stream_first_token": ("endpoint", "stream: first byte after 0.05-0.3 s, total duration unchanged"),
    "stream_and_pad_both": ("endpoint", "streaming plus request and response padding"),
}


def perturb(x: pd.DataFrame, name: str, benign: pd.DataFrame, logs: pd.DataFrame, rng: np.random.Generator,
            reg: dict[str, set[str]]) -> pd.DataFrame:
    y = x.copy()
    n = len(y)

    def sample(col: str, src: pd.DataFrame) -> np.ndarray:
        return src[col].to_numpy()[rng.integers(0, len(src), n)]

    if name in ("pad_request", "stream_and_pad_both"):
        y["req_payload_bytes"] = np.maximum(y["req_payload_bytes"], sample("req_payload_bytes", benign))
    if name == "chunked_upload":
        y["req_packets"] = np.maximum(y["req_packets"], sample("req_packets", logs))
        y["req_payload_bytes"] = np.maximum(y["req_payload_bytes"], sample("req_payload_bytes", logs))
    if name in ("pad_response", "stream_and_pad_both"):
        y["resp_payload_bytes"] = np.maximum(y["resp_payload_bytes"], sample("resp_payload_bytes", benign))
    if name in ("stream_first_token", "stream_and_pad_both"):
        y["time_to_first_response_s"] = np.minimum(y["time_to_first_response_s"], rng.uniform(0.05, 0.3, n))
    return add_features(y, reg)


def detector_evasion(x1: pd.DataFrame, reg: dict[str, set[str]], p5: dict, detectors: list[dict], seed: int) -> dict:
    folds = list(S.agent_heldout(x1, p5["splits"]["agent_heldout_folds"]))
    benign = x1[x1["truth_class"] == "benign_unregistered"]
    logs = x1[x1["truth_endpoint"] == "svc-logs"]
    out: dict[str, Any] = {"perturbations": {k: {"controlled_by": v[0], "doc": v[1]} for k, v in PERTURBATIONS.items()},
                           "recall": {}}
    thr = p5["models"]["decision_threshold"]
    for dcfg in detectors:
        key = f"{dcfg['model']}|{dcfg['feature_set']}"
        cols = FEATURE_SETS.get(dcfg["feature_set"], [])
        res = {p: {"known_unauthorized": [0, 0], "unknown": [0, 0]} for p in PERTURBATIONS}
        for fi, (_, tr, te) in enumerate(folds):
            f = det.fit(dcfg["model"], x1.iloc[tr], cols, dcfg.get("seed", 0), p5)
            xt = x1.iloc[te]
            pos = xt[xt["y_ai"] == 1]
            for pi, p in enumerate(PERTURBATIONS):
                rng = np.random.default_rng([seed, fi, pi])
                xp = perturb(pos, p, benign, logs, rng, reg)
                hit = f.score(xp, cols) >= thr
                for cls in ("known_unauthorized", "unknown"):
                    m = (xp["truth_class"] == cls).to_numpy()
                    res[p][cls][0] += int(hit[m].sum()); res[p][cls][1] += int(m.sum())
        out["recall"][key] = {p: {c: prop(k, n) for c, (k, n) in v.items()} for p, v in res.items()}
    return out


def security_summary(req: pd.DataFrame, decs: dict[str, np.ndarray], gt: pd.DataFrame) -> dict[str, Any]:
    un = (req["oracle_authorization"] == "UNAUTHORIZED").to_numpy()
    out: dict[str, Any] = {"gateway_mediated": {}, "direct_path": {}}
    for p, d in decs.items():
        allowed = (d == Decision.ALLOWED.value) & un
        by_actor = {a: {"attempts": int(((req["actor_status"] == a).to_numpy() & un).sum()),
                        "falsely_authorized": int((allowed & (req["actor_status"] == a).to_numpy()).sum())}
                    for a in sorted(req.loc[un, "actor_status"].unique())}
        out["gateway_mediated"][p] = {"unauthorized_requests": int(un.sum()),
                                      "false_authorizations": prop(int(allowed.sum()), int(un.sum())),
                                      "inference_blocked": prop(int((~allowed & un).sum()), int(un.sum())),
                                      "by_actor": by_actor,
                                      "false_authorizations_by_variant":
                                          pd.Series(req.loc[allowed, "variant"]).value_counts().to_dict()}
    direct = gt[gt["direct_targets"].notna() & (gt["direct_targets"] != "[]")]
    for nv, g in direct.groupby("network_variant"):
        succ = g["attack_success"].map(O._bool).eq(True)
        out["direct_path"][nv] = {"attempts": len(g), "succeeded": int(succ.sum()), "did_not_succeed": int((~succ).sum()),
                                  "by_variant": {v: f"{int(s.sum())}/{len(s)}" for v, s in
                                                 succ.groupby(g["variant"])}}
    return out
