"""Per-request decision-time evidence grouped by source, and policies composed from any subset of sources."""
from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
import pandas as pd

from ..authorization import offline as O
from ..authorization.policy import PredicateResult, Truth, decide
from ..adversarial.evidence_attacks import client_pred

Evidence = dict[str, list[PredicateResult]]


def build_evidence(req: pd.DataFrame, preds: list[list[PredicateResult]], lbs: list[O.Lookback],
                   sources: dict[str, list[str]]) -> list[Evidence]:
    owner = {p: s for s, names in sources.items() for p in names}
    out = []
    for (_, row), ps, lb in zip(req.iterrows(), preds, lbs, strict=True):
        ev: Evidence = {s: [] for s in sources}
        for p in ps:
            ev[owner[p.name]].append(p)
        ev["N"] = [O.no_recent_bypass(lb, False)]
        ev["C"] = [client_pred(row)]
        out.append(ev)
    return out


def policy_spec(full: dict[str, Any], subset: Iterable[str], sources: dict[str, list[str]]) -> dict[str, Any]:
    names = {p for s in subset for p in sources[s]}
    return {"predicates": {k: v for k, v in full["predicates"].items() if k in names}}


def decisions(evs: list[Evidence], subset: tuple[str, ...], full: dict[str, Any], sources: dict[str, list[str]]) -> np.ndarray:
    spec = policy_spec(full, subset, sources)
    return np.array([decide([p for s in subset for p in ev[s]], spec).decision.value for ev in evs])


def _replace(ps: list[PredicateResult], truth: Truth, verified: bool, why: str) -> list[PredicateResult]:
    return [PredicateResult(p.name, truth, verified, why, p.sources) for p in ps]


def with_missing(evs: list[Evidence], source: str, mask: np.ndarray, handling: str) -> list[Evidence]:
    """Detectable missingness of one source on the masked requests, handled as abstain | fail_open | fail_closed."""
    t, v = {"abstain": (Truth.UNKNOWN, False), "fail_open": (Truth.SATISFIED, True),
            "fail_closed": (Truth.VIOLATED, True)}[handling]
    return [{**ev, source: _replace(ev[source], t, v, f"{source} missing ({handling})")} if m and ev[source] else ev
            for ev, m in zip(evs, mask, strict=True)]


def with_controller(evs: list[Evidence], compromised: np.ndarray, fnr: float, fpr: float,
                    rng: np.random.Generator) -> list[Evidence]:
    """Redraw every usable attestation verdict (recorded SATISFIED or VIOLATED) from the agent's true state."""
    u = rng.random(len(evs))
    out = []
    for ev, comp, x in zip(evs, compromised, u, strict=True):
        ps = ev["I"]
        if not ps or ps[0].truth is Truth.UNKNOWN:
            out.append(ev); continue
        healthy = (x < fnr) if comp else (x >= fpr)
        auth = any(p.name == "request_signature" and p.truth is Truth.SATISFIED and p.verified for p in ev["G_msg"])
        p = PredicateResult("integrity_healthy", Truth.SATISFIED if healthy else Truth.VIOLATED,
                            auth if healthy else True, "simulated controller", ("I",))
        out.append({**ev, "I": [p]})
    return out


def with_n(evs: list[Evidence], lbs: list[O.Lookback]) -> list[Evidence]:
    return [{**ev, "N": [O.no_recent_bypass(lb, False)]} for ev, lb in zip(evs, lbs, strict=True)]
