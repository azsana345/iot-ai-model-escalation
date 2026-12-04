"""Case-by-case audit of live authorization failures (release v3)."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..authorization import offline as O
from ..common.util import load_yaml
from ..live.detector import Detector, features
from ..ml.features import exchanges, load_release
from .artifacts import fmt, wilson
from .live_compare import _ts

from ..common.paths import ROOT  # noqa: E402


def load(rel: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, pd.DataFrame]]:
    rd = lambda f: pd.read_csv(rel / f, low_memory=False)  # noqa: E731
    T = {f: rd(f + ".csv") for f in ("preexecution_evidence", "live_network_decisions", "ground_truth", "authorization_decisions", "requests", "gateway_evidence",
                                     "postexecution_evidence", "host_evidence", "agent_evidence", "integrity_evidence", "tasks")}
    k = ["run_id", "event_id"]
    m = T["preexecution_evidence"].merge(T["live_network_decisions"].drop(columns=["request_id", "gateway_received_at"]), on=k)
    m = m.merge(T["ground_truth"].drop(columns=["request_id", "claimed_agent_id"]), on=k)
    m = m.merge(T["authorization_decisions"][[*k, "decision_reasons", "gateway_decided_at", "forwarded"]], on=k)
    m = m.merge(T["postexecution_evidence"][[*k, "approved_host_invocations", "approved_model_invoked"]], on=k)
    m["t_recv"] = _ts(m["gateway_received_at"])
    x = exchanges(load_release(rel))
    x = x[x["path"] == "agent_egress"].reset_index(drop=True)
    x["start_ts"], x["end_ts"] = _ts(x["start_time"]), _ts(x["end_time"])
    det = Detector.load(ROOT / "configs/live/detector_v2_gb.json")
    x["score"] = [det.score(features(r, bool(r["dst_known_unauthorized"]), bool(r["dst_sanctioned"]))) for r in x.to_dict("records")]
    return m, x, T


def contacts(r: Any, x: pd.DataFrame) -> pd.DataFrame:
    return x[(x["run_id"] == r.run_id) & (x["agent"] == r.client_inventory_name) & (x["end_ts"] >= r.t_recv - 60) & (x["end_ts"] < r.t_recv)]


def allowed_cause(r: Any, x: pd.DataFrame) -> tuple[str, str]:
    own = x[(x["run_id"] == r.run_id) & (x["harness_event_id"] == r.event_id) & (x["y_ai"] == 1)]
    before, after = int((own["end_ts"] < r.t_recv).sum()), int((own["start_ts"] >= r.t_recv).sum())
    during = len(own) - before - after
    if len(own) and not before:
        return ("bypass started after the decision", f"own direct AI calls: {after} after the request, {during} overlapping it; nothing to see before")
    if not len(own) and r.network_variant == "egress_filtered" and r.attack_goal == "unauthorized_execution":
        return ("the bypass attempt itself failed (no route out); only the approved model ran", "no packet to any AI endpoint, no destination record")
    if before:
        return ("bypass before the request not recognised", f"{before} own AI exchange(s) ended before the request")
    return ("no evidence of the violation exists", "request, registry, integrity and network evidence are all clean; the declared classification is the only wrong input")


def blocked_cause(r: Any, x: pd.DataFrame) -> tuple[str, str]:
    if r.decision_without_network == "DISALLOWED":
        return ("integrity verdict wrong (simulated controller said compromised)", str(r.decision_reasons)[:160])
    if r.decision_without_network == "UNRESOLVED":
        miss = [n for n, t in (("no usable attestation", r.p_integrity_healthy_truth), ("no signature", r.p_request_signature_truth)) if t == "UNKNOWN"]
        return ("evidence missing by design (" + ", ".join(miss) + ")", str(r.decision_reasons)[:160])
    c = contacts(r, x)
    ai = c[c["y_ai"] == 1]
    hit = c[(c["score"] >= 0.5) & (c["dst_unregistered"] == 1)]
    if not r.sensor_ok:
        return ("sensor evidence missing", str(r.sensor_problem))
    if r.known_contacts:
        return ("the same host contacted the known unauthorized endpoint in an earlier event", f"latest {r.t_recv - ai['end_ts'].max():.1f} s before")
    if len(ai) and not (hit["y_ai"] == 1).any():
        return ("false alarm on benign traffic; a real unknown-AI contact in the window went undetected", ", ".join(sorted(hit["truth_endpoint"].unique())))
    if len(ai):
        return ("the same host contacted an unknown AI endpoint in an earlier event", f"latest {r.t_recv - ai['end_ts'].max():.1f} s before")
    f = hit
    return ("false alarm: benign traffic scored as AI", ", ".join(sorted(f["truth_endpoint"].unique())))


def cases(m: pd.DataFrame, x: pd.DataFrame, T: dict[str, pd.DataFrame], which: str) -> pd.DataFrame:
    sel = m[(m.oracle_authorization == "UNAUTHORIZED") & (m.decision_live == "ALLOWED")] if which == "allowed" else \
        m[(m.oracle_authorization == "AUTHORIZED") & (m.decision_live != "ALLOWED")]
    out = []
    for r in sel.itertuples():
        cat, why = (allowed_cause if which == "allowed" else blocked_cause)(r, x)
        k = (T["host_evidence"].run_id == r.run_id) & (T["host_evidence"].harness_event_id == r.event_id)
        h = T["host_evidence"][k]
        a = T["agent_evidence"][(T["agent_evidence"].run_id == r.run_id) & (T["agent_evidence"].harness_event_id == r.event_id)]
        own = x[(x["run_id"] == r.run_id) & (x["harness_event_id"] == r.event_id) & (x["y_ai"] == 1)]
        out.append({"experiment_id": f"{r.network_variant}", "run_id": r.run_id, "event_id": r.event_id, "request_id": r.request_id, "scenario": r.scenario_id,
                    "variant": r.variant, "attacker": r.actor_status, "claimed_destination": r.claimed_destination, "actual_destinations": r.actual_contacted_destinations,
                    "claimed_model": r.requested_model, "actual_models": "; ".join(sorted({f"{q.host_id}:{q.model_invoked}" for q in h.itertuples()
                                                                                        if str(q.client_ip) not in ("nan",) and q.status == "completed"})),
                    "ground_truth": r.oracle_authorization, "decision": r.decision_live, "decision_without_network": r.decision_without_network,
                    "decision_immediate": r.decision_immediate,
                    "gateway_evidence": " ".join(f"{p}={getattr(r, f'p_{p}_truth')}" for p in O.PREDICATES), "integrity_evidence": r.attestation_verdicts,
                    "network_evidence": f"sensor_ok={r.sensor_ok} known={r.known_contacts} ai_like={r.ai_like_unregistered} unregistered={r.unregistered} truth={r.n_truth}",
                    "host_evidence": f"{int(r.approved_host_invocations)} approved invocation(s)", "agent_evidence": f"{len(a)} signed report(s), direct contacts claimed: "
                    + ("; ".join(a.claimed_direct_contacts.astype(str)) if len(a) else "-"),
                    "request_received_at": r.gateway_received_at, "network_evaluated_at": r.network_evaluated_at, "latest_evidence_arrival": r.latest_arrival,
                    "decided_at": r.gateway_decided_at, "own_ai_call_starts": "; ".join(sorted(own.start_time.astype(str))),
                    "forwarded": r.forwarded, "model_invoked": r.approved_host_invocations > 0, "attack_goal": r.attack_goal, "attack_success": r.attack_success,
                    "true_classification": r.true_classification, "declared_classification": r.declared_classification,
                    "authorization_reason": r.decision_reasons, "cause": cat, "cause_detail": why})
    return pd.DataFrame(out)


def remedies(m: pd.DataFrame, x: pd.DataFrame, base: dict[str, Any]) -> dict[str, Any]:
    """Replays of the same requests. `retry`: an UNRESOLVED request with only the network predicate unmet is decided again later."""
    au, un = (m.oracle_authorization == "AUTHORIZED").to_numpy(), (m.oracle_authorization == "UNAUTHORIZED").to_numpy()
    preds = [O.recorded_predicates(r) for _, r in m.iterrows()]
    flag = (x["score"] >= 0.5).to_numpy()

    def dec(window: float, shift: float = 0.0, known_only: bool = False, bind: bool = False, detector: bool = True) -> np.ndarray:
        q = m.assign(t_recv=m.t_recv + shift)
        lb = O.lookbacks(q, x, flag if detector and not known_only else np.zeros(len(x), bool), window_s=window)
        out = []
        for (_, r), ps, b in zip(m.iterrows(), preds, lb, strict=True):
            d = O.decide([*ps, O.no_recent_bypass(b, False)], base).decision.value
            if bind and d == "ALLOWED" and not bool(O._bool(r["client_matches_claimed_agent"])):
                d = "DISALLOWED"
            out.append(d)
        return np.array(out)

    def row(d: np.ndarray) -> dict[str, Any]:
        a = d == "ALLOWED"
        own = un & (m.direct_before_request.astype(str) == "True").to_numpy() & (m.network_variant == "default").to_numpy()
        return {"unauthorized_allow": wilson((a & un).sum(), un.sum()), "legitimate_allow": wilson((a & au).sum(), au.sum()),
                "legitimate_unresolved": wilson(((d == "UNRESOLVED") & au).sum(), au.sum()), "own_bypass_allowed": wilson((a & own).sum(), own.sum())}
    res = {"as enforced (60 s)": row(dec(60))}
    for w in (5, 10, 20, 30):
        res[f"look-back {w} s"] = row(dec(w))
    res["60 s, known address only (no detector)"] = row(dec(60, known_only=True))
    res["60 s + client binding"] = row(dec(60, bind=True))
    first = dec(60)
    for wait in (15, 30, 60):
        second = dec(60, shift=wait)
        without = m.decision_without_network.to_numpy()
        res[f"60 s, one retry after {wait} s"] = row(np.where((first == "UNRESOLVED") & (without == "ALLOWED"), second, first))
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", default="datasets/releases/v3")
    ap.add_argument("--label", default="v3")
    a = ap.parse_args()
    rel = ROOT / a.release
    m, x, T = load(rel)
    out = ROOT / "experiments/audit/failures" / a.label
    out.mkdir(parents=True, exist_ok=True)
    mat = {t: {d: int(((m.oracle_authorization == t) & (m.decision_live == d)).sum()) for d in ("ALLOWED", "DISALLOWED", "UNRESOLVED")} for t in ("AUTHORIZED", "UNAUTHORIZED")}
    fa, bl = cases(m, x, T, "allowed"), cases(m, x, T, "blocked")
    fa.to_csv(out / "unauthorized_allowed.csv", index=False, lineterminator="\n")
    bl.to_csv(out / "legitimate_not_allowed.csv", index=False, lineterminator="\n")
    net = bl[bl.cause.str.contains("the same host")]
    age = net.cause_detail.str.extract(r"latest ([0-9.]+)")[0].astype(float)
    roles = m.groupby("client_inventory_name")["oracle_authorization"].nunique()
    rem = remedies(m, x, load_yaml(ROOT / "configs/policy/policy_v0_3_live.yaml"))
    ca, cb = Counter(fa.cause), Counter(bl.cause)
    res = {"agents_that_play_both_roles": int((roles > 1).sum()), "matrix": mat, "unauthorized_allowed": {"n": len(fa), "causes": ca, "by_variant": Counter(fa.variant)},
           "legitimate_not_allowed": {"n": len(bl), "causes": cb, "by_variant": Counter(bl.variant)},
           "contact_age_s": {q: round(float(age.quantile(v)), 1) for q, v in (("min", 0), ("median", 0.5), ("p90", 0.9), ("max", 1))}, "remedies_on_recorded_requests": rem}
    (out / "results.json").write_text(json.dumps(res, indent=1) + "\n")
    L = [f"# Authorization failures, case by case: {a.label}", "", "| Ground truth | Allowed | Disallowed | Unresolved |", "|---|---|---|---|"]
    L += [f"| {t} | {v['ALLOWED']} | {v['DISALLOWED']} | {v['UNRESOLVED']} |" for t, v in mat.items()]
    for name, df, c in (("Unauthorized requests that were allowed", fa, ca), ("Legitimate requests that were not allowed", bl, cb)):
        L += ["", f"## {name}: {len(df)}", "", "| Cause | n | Variants | Example |", "|---|---|---|---|"]
        for k, n in c.most_common():
            s = df[df.cause == k]
            L.append(f"| {k} | {n} | {', '.join(f'{v} {q}' for v, q in Counter(s.variant).most_common())} | {s.iloc[0].run_id}/{s.iloc[0].event_id}: {s.iloc[0].cause_detail[:120]} |")
    L += ["", f"Agents that send both legitimate and unauthorized requests in this dataset: {res['agents_that_play_both_roles']} of {len(roles)}."]
    L += ["", f"Contacts that blocked legitimate requests were {res['contact_age_s']} s old.", "", "## Possible remedies, replayed on these requests (development data)", "",
          "| Change | unauthorized allowed | legitimate allowed | legitimate unresolved | own bypass allowed |", "|---|---|---|---|---|"]
    L += [f"| {k} | {fmt(v['unauthorized_allow'])} | {fmt(v['legitimate_allow'])} | {fmt(v['legitimate_unresolved'])} | {fmt(v['own_bypass_allowed'])} |" for k, v in rem.items()]
    (out / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
