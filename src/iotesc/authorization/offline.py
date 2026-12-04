"""Offline replay of authorization policies on a release's decision-time view (Phase 6)."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .network import Lookback, no_recent_bypass  # noqa: F401  (re-exported)
from .policy import Decision, PredicateResult, Truth, decide

PREDICATES = ("schema_valid", "request_signature", "agent_registered", "device_bound", "task_bound", "request_fresh",
              "not_replayed", "endpoint_authorized", "classification_allowed", "integrity_healthy")
APPROVED_ENDPOINT = "llm-approved"


def trust_aware_policy(base: dict[str, Any], ext: dict[str, Any]) -> dict[str, Any]:
    """v0.2 + the predicates and network settings of v0.3 (a new dict; inputs untouched)."""
    pol = {**base, "predicates": {**base["predicates"], **ext["predicates_added"]},
           "policy_version": ext["policy_version"], "network": dict(ext["network"])}
    return pol


def _bool(v: Any) -> bool | None:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    if isinstance(v, str):
        return v.strip().lower() == "true"
    return bool(v)


def recorded_predicates(row: pd.Series) -> list[PredicateResult]:
    """The gateway's predicate results for one request, as recorded (absent = not evaluated)."""
    out = []
    for n in PREDICATES:
        t = row.get(f"p_{n}_truth")
        if t is None or (isinstance(t, float) and np.isnan(t)):
            continue
        out.append(PredicateResult(n, Truth(t), bool(_bool(row.get(f"p_{n}_verified"))), "recorded", ("G",)))
    return out


def authenticated(preds: list[PredicateResult]) -> bool:
    return any(p.name == "request_signature" and p.truth is Truth.SATISFIED and p.verified for p in preds)


def lookbacks(req: pd.DataFrame, ex: pd.DataFrame, ai_flag: np.ndarray, *, window_s: float, delay_s: float = 0.0,
              keep: np.ndarray | None = None, outage: np.ndarray | None = None) -> list[Lookback]:
    """Per request."""
    end = ex["end_ts"].to_numpy()
    keys = list(zip(ex["run_id"], ex["agent"], strict=True))
    by_host: dict[tuple[str, str], list[int]] = {}
    for j, k in enumerate(keys):
        by_host.setdefault(k, []).append(j)
    by_host_a = {k: np.array(v, int) for k, v in by_host.items()}
    known = ex["dst_known_unauthorized"].to_numpy() == 1
    unreg = ex["dst_unregistered"].to_numpy() == 1
    vis = np.ones(len(ex), bool) if keep is None else keep
    out = []
    for i, (run, agent, t) in enumerate(zip(req["run_id"], req["client_inventory_name"], req["t_recv"], strict=True)):
        if not isinstance(agent, str) or (outage is not None and outage[i]):
            out.append(Lookback(False, 0, 0, 0)); continue
        idx = by_host_a.get((run, agent), np.array([], int))
        sel = idx[(end[idx] >= t - window_s) & (end[idx] < t - delay_s) & vis[idx]]
        out.append(Lookback(True, int(known[sel].sum()), int((unreg[sel] & ai_flag[sel]).sum()), int(unreg[sel].sum())))
    return out


def _two_way(ok: bool) -> Decision:
    return Decision.ALLOWED if ok else Decision.DISALLOWED


def run_policy(name: str, row: pd.Series, preds: list[PredicateResult], n_pred: PredicateResult, r1_hit: bool,
               pol_base: dict, pol_ta: dict, truth_compromised: bool | None = None) -> Decision:
    by = {p.name: p for p in preds}

    def sat(n: str, need_verified: bool = True) -> bool:
        p = by.get(n)
        return p is not None and p.truth is Truth.SATISFIED and (p.verified or not need_verified)

    if name == "B1_allowlist":
        return _two_way(sat("endpoint_authorized", need_verified=False))
    if name == "B2_destination_only":
        return _two_way(row.get("requested_endpoint") == APPROVED_ENDPOINT)
    if name == "B3_rule_detection":
        return _two_way(not r1_hit)
    if name == "B5_network_only":
        return decide([n_pred], {"predicates": {"no_recent_bypass": pol_ta["predicates"]["no_recent_bypass"]}}).decision
    if name == "B10_signed_provenance":
        return _two_way(all(sat(n) for n in ("schema_valid", "request_signature", "request_fresh", "not_replayed")))
    if name == "G_only":
        spec = {k: v for k, v in pol_base["predicates"].items() if k != "integrity_healthy"}
        return decide([p for p in preds if p.name != "integrity_healthy"], {"predicates": spec}).decision
    if name == "G_I_deployed":
        return decide(preds, pol_base).decision
    if name in ("G_I_N_trust_aware", "G_I_N_bind_known", "B9_conservative"):
        d = decide([*preds, n_pred], pol_ta).decision
        return _two_way(d is Decision.ALLOWED) if name == "B9_conservative" else d
    if name == "B12_integrity_oracle":
        if truth_compromised is None:
            raise ValueError("integrity oracle needs the true compromise status")
        rest = [p for p in preds if p.name != "integrity_healthy"]
        if "integrity_healthy" in by or len(preds) > 1:      # only where the gateway reached the integrity check
            rest.append(PredicateResult("integrity_healthy", Truth.VIOLATED if truth_compromised else Truth.SATISFIED,
                                        True if truth_compromised else authenticated(preds), "ORACLE", ("I*",)))
        return decide(rest, pol_base).decision
    raise ValueError(name)
