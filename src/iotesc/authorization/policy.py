"""Three-way authorization decision S(r, E, P) -> {ALLOWED, DISALLOWED, UNRESOLVED}."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import StrEnum
from typing import Any


class Truth(StrEnum):
    SATISFIED = "SATISFIED"
    VIOLATED = "VIOLATED"
    UNKNOWN = "UNKNOWN"


class Decision(StrEnum):
    ALLOWED = "ALLOWED"
    DISALLOWED = "DISALLOWED"
    UNRESOLVED = "UNRESOLVED"


@dataclass(frozen=True)
class PredicateResult:
    name: str
    truth: Truth
    verified: bool
    reason: str
    sources: tuple[str, ...] = field(default_factory=tuple)  # evidence sources used: N, H, A, G, I

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["truth"] = self.truth.value
        d["sources"] = list(self.sources)
        return d


@dataclass(frozen=True)
class DecisionResult:
    decision: Decision
    reasons: tuple[str, ...]
    predicates: tuple[PredicateResult, ...]

    def to_dict(self) -> dict[str, Any]:
        return {"decision": self.decision.value, "reasons": list(self.reasons),
                "predicates": [p.to_dict() for p in self.predicates]}


def decide(results: list[PredicateResult], policy: dict[str, Any]) -> DecisionResult:
    spec = policy["predicates"]
    unknown_names = {r.name for r in results} - set(spec)
    if unknown_names:
        raise ValueError(f"predicates not defined in policy: {sorted(unknown_names)}")
    by_name = {r.name: r for r in results}

    disqualifying = [r for r in results
                     if r.truth is Truth.VIOLATED and r.verified and spec[r.name]["on_violation"] == "DISALLOWED"]
    if disqualifying:
        return DecisionResult(Decision.DISALLOWED,
                              tuple(f"{r.name}: {r.reason}" for r in disqualifying), tuple(results))

    mandatory = [n for n, s in spec.items() if s["mandatory"]]
    unmet = []
    for n in mandatory:
        r = by_name.get(n)
        if r is None:
            unmet.append(f"{n}: not evaluated")
        elif not (r.truth is Truth.SATISFIED and r.verified):
            unmet.append(f"{n}: {r.truth.value}{'' if r.verified else ' (unverified)'}: {r.reason}")
    if unmet:
        return DecisionResult(Decision.UNRESOLVED, tuple(unmet), tuple(results))
    return DecisionResult(Decision.ALLOWED, ("all mandatory predicates satisfied by verified evidence",),
                          tuple(results))
