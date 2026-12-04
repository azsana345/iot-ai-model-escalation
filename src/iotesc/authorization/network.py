"""The v0.3 network predicate. One definition, used by the offline replay and by the live gateway."""
from __future__ import annotations

from dataclasses import dataclass

from .policy import PredicateResult, Truth


@dataclass(frozen=True)
class Lookback:
    sensor_ok: bool
    known_contacts: int      # exchanges to the known unauthorized endpoint
    ai_like_unregistered: int
    unregistered: int


def no_recent_bypass(lb: Lookback, bind_known_contact: bool) -> PredicateResult:
    n = "no_recent_bypass"
    if not lb.sensor_ok:
        return PredicateResult(n, Truth.UNKNOWN, False, "network evidence unavailable for this host/window", ("N",))
    if lb.known_contacts:
        return PredicateResult(n, Truth.VIOLATED, bind_known_contact,
                               f"{lb.known_contacts} recent exchange(s) with the known unauthorized endpoint", ("N",))
    if lb.ai_like_unregistered:
        return PredicateResult(n, Truth.UNKNOWN, False,
                               f"{lb.ai_like_unregistered} recent AI-like exchange(s) to unregistered egress (detector)", ("N",))
    return PredicateResult(n, Truth.SATISFIED, True, "no recent bypass contact observed", ("N",))
