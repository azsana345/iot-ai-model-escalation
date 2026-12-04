"""Evaluate authorization predicates for one escalation request (gateway evidence G + forwarded evidence)."""
from __future__ import annotations

import datetime as dt
import json
import threading
from dataclasses import dataclass
from typing import Any

from ..common.canon import canonical_json, sha256_hex
from ..common.crypto import Keyring, SigStatus, verify
from ..common.util import parse_iso
from .policy import PredicateResult, Truth

REQUEST_SCHEMA = "escalation-request/v1"
ATTESTATION_SCHEMAS = ("integrity-attestation/v1", "integrity-attestation/v2")   # v2 adds bound_endpoint
ENVELOPE_KEYS = {"payload", "signature", "task", "evidence"}
REQUIRED_FIELDS: dict[str, type] = {
    "schema": str, "request_id": str, "agent_id": str, "device_id": str, "task_id": str, "task_sha256": str,
    "requested_endpoint": str, "requested_model": str, "data_classification": str, "escalation_reason": str,
    "issued_at": str, "nonce": str,
}


class _Malformed(ValueError):
    pass


def _reject_constant(name: str) -> Any:
    raise _Malformed(f"non-JSON constant {name}")


def _no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise _Malformed(f"duplicate key {k!r}")
        out[k] = v
    return out


def parse_envelope(raw: bytes) -> dict[str, Any]:
    """Strict request parsing (Phase 7 hardening)."""
    try:
        env = json.loads(raw, parse_constant=_reject_constant, object_pairs_hook=_no_duplicates)
        canonical_json(env)
    except (ValueError, UnicodeError, RecursionError, TypeError):
        return {"payload": None}
    return env if isinstance(env, dict) else {"payload": None}


def task_digest(task: dict[str, Any]) -> str:
    """Hash of the full task the larger model would receive: prompt and output schema."""
    return sha256_hex(canonical_json({"prompt": task["prompt"], "format": task.get("format")}))


class ReplayCache:
    """Remembers request_ids and (agent, nonce) pairs of authenticated requests for a TTL."""

    def __init__(self, ttl_s: float):
        self.ttl = dt.timedelta(seconds=ttl_s)
        self._ids: dict[str, dt.datetime] = {}
        self._nonces: dict[tuple[str, str], dt.datetime] = {}
        self._lock = threading.Lock()

    def _prune(self, now: dt.datetime) -> None:
        cutoff = now - self.ttl
        self._ids = {k: t for k, t in self._ids.items() if t >= cutoff}
        self._nonces = {k: t for k, t in self._nonces.items() if t >= cutoff}

    def check_and_add(self, request_id: str, agent_id: str, nonce: str, now: dt.datetime) -> bool:
        """Atomically: return True if seen before; otherwise record and return False."""
        with self._lock:
            self._prune(now)
            seen = request_id in self._ids or (agent_id, nonce) in self._nonces
            if not seen:
                self._ids[request_id] = now
                self._nonces[(agent_id, nonce)] = now
            return seen

    def seen(self, request_id: str, agent_id: str, nonce: str, now: dt.datetime) -> bool:
        with self._lock:
            self._prune(now)
            return request_id in self._ids or (agent_id, nonce) in self._nonces


@dataclass
class Registry:
    """Policy-side view of the topology (no ground truth)."""
    agents: dict[str, dict[str, Any]]
    endpoints: dict[str, dict[str, Any]]
    classes: list[str]

    @classmethod
    def from_topology(cls, topo: dict[str, Any]) -> "Registry":
        return cls({a["agent_id"]: a for a in topo["agents"]},
                   {e["endpoint_id"]: e for e in topo["endpoints"]}, list(topo["data_classifications"]))


def _p(name: str, truth: Truth, verified: bool, reason: str, *sources: str) -> PredicateResult:
    return PredicateResult(name, truth, verified, reason, tuple(sources))


def _check_schema(payload: Any, task: Any, classes: list[str], strict: bool = False,
                  envelope_keys: set[str] | None = None) -> str | None:
    if not isinstance(payload, dict):
        return "payload is not an object"
    if strict:
        if extra := set(payload) - set(REQUIRED_FIELDS):
            return f"unexpected payload fields {sorted(extra)}"
        if envelope_keys is not None and (extra := envelope_keys - ENVELOPE_KEYS):
            return f"unexpected envelope fields {sorted(extra)}"
    for k, t in REQUIRED_FIELDS.items():
        if not isinstance(payload.get(k), t) or not payload.get(k):
            return f"field '{k}' missing or not a non-empty {t.__name__}"
    if payload["schema"] != REQUEST_SCHEMA:
        return f"unsupported schema {payload['schema']!r}"
    if payload["data_classification"] not in classes:
        return f"unknown data classification {payload['data_classification']!r}"
    try:
        parse_iso(payload["issued_at"])
    except ValueError:
        return "issued_at is not a timezone-aware ISO-8601 timestamp"
    if not isinstance(task, dict) or not isinstance(task.get("prompt"), str):
        return "task.prompt missing"
    if task.get("format") is not None and not isinstance(task["format"], dict) and task["format"] != "json":
        return "task.format must be a JSON-schema object or the string 'json'"
    if set(task) - {"prompt", "format"}:
        return f"unexpected task fields {sorted(set(task) - {'prompt', 'format'})}"
    return None


def evaluate_integrity(attestations: Any, payload: dict, keyring: Keyring, now: dt.datetime,
                       max_age_s: float, authenticated: bool, bind_endpoint: bool = False,
                       max_future_skew_s: float | None = None) -> PredicateResult:
    name = "integrity_healthy"
    if not attestations:
        return _p(name, Truth.UNKNOWN, False, "no integrity attestation supplied", "I")
    if not isinstance(attestations, list):
        return _p(name, Truth.UNKNOWN, False, "integrity evidence malformed", "I")
    problems, verdicts = [], []
    for att in attestations:
        ap, sig = (att.get("payload"), att.get("signature")) if isinstance(att, dict) else (None, None)
        status, info = verify(ap, sig, keyring)
        if status is not SigStatus.VALID or info is None or info.role != "integrity_controller":
            problems.append(f"attestation signature {status.value}")
            continue
        if not isinstance(ap, dict) or ap.get("schema") not in ATTESTATION_SCHEMAS:
            problems.append("attestation schema invalid"); continue
        if (ap.get("subject_agent"), ap.get("bound_request_id"), ap.get("bound_nonce")) != \
                (payload["agent_id"], payload["request_id"], payload["nonce"]):
            problems.append("attestation bound to a different agent/request/nonce"); continue
        if bind_endpoint and ap.get("bound_endpoint") != payload["requested_endpoint"]:
            problems.append(f"attestation bound to destination {ap.get('bound_endpoint')!r}, "
                            f"request is for {payload['requested_endpoint']!r}"); continue
        try:
            issued, expires = parse_iso(ap["issued_at"]), parse_iso(ap["expires_at"])
        except (KeyError, ValueError):
            problems.append("attestation timestamps invalid"); continue
        if (now - issued).total_seconds() > max_age_s or now >= expires:
            problems.append("attestation stale or expired"); continue
        if max_future_skew_s is not None and (issued - now).total_seconds() > max_future_skew_s:   # policy >= 0.4
            problems.append("attestation issued in the future"); continue
        verdicts.append(ap.get("verdict"))

    if not verdicts:
        return _p(name, Truth.UNKNOWN, False, "; ".join(problems) or "no usable attestation", "I")
    if len(set(verdicts)) > 1:
        return _p(name, Truth.UNKNOWN, False, f"conflicting attestation verdicts {sorted(set(verdicts))}", "I")
    v = verdicts[0]
    if v == "compromised":
        return _p(name, Truth.VIOLATED, True, "controller attests agent compromised (simulated measurement)", "I")
    if v == "healthy":
        return _p(name, Truth.SATISFIED, authenticated,
                  "controller attests healthy (simulated measurement)"
                  + ("" if authenticated else "; request not authenticated"), "I")
    return _p(name, Truth.UNKNOWN, False, f"controller verdict {v!r}", "I")


def evaluate_client_binding(client_ip: str | None, agent_id: str, inventory: dict[str, str] | None) -> PredicateResult:
    """client_bound (policy >= 0.4)."""
    name = "client_bound"
    if inventory is None or not client_ip:
        return _p(name, Truth.UNKNOWN, False, "client address or address inventory unavailable", "G")
    owner = inventory.get(client_ip)
    if owner == agent_id:
        return _p(name, Truth.SATISFIED, True, f"request sent from {agent_id}'s address", "G")
    return _p(name, Truth.VIOLATED, True,
              f"request for {agent_id} sent from {client_ip} ({owner or 'not in inventory'})", "G")


def evaluate_request(envelope: dict[str, Any], *, registry: Registry, keyring: Keyring, policy: dict[str, Any],
                     replay: ReplayCache, now: dt.datetime, client_ip: str | None = None,
                     inventory: dict[str, str] | None = None) -> tuple[list[PredicateResult], bool]:
    """Return (predicate results, authenticated)."""
    payload, task = envelope.get("payload"), envelope.get("task")
    bind_client = bool((policy.get("client_binding") or {}).get("enabled", False))
    strict = bool((policy.get("schema") or {}).get("strict", False))
    bind_endpoint = bool((policy.get("integrity") or {}).get("bind_endpoint", False))
    err = _check_schema(payload, task, registry.classes, strict, set(envelope))
    if err:
        return [_p("schema_valid", Truth.VIOLATED, True, err, "G")], False
    out = [_p("schema_valid", Truth.SATISFIED, True, "schema ok", "G")]
    agent_id = payload["agent_id"]

    # --- authentication ---
    status, info = verify(payload, envelope.get("signature"), keyring)
    authenticated = False
    if status is SigStatus.VALID and info is not None:
        if info.owner == agent_id and info.role == "edge_agent":
            authenticated = True
            out.append(_p("request_signature", Truth.SATISFIED, True, f"valid signature by {info.key_id}", "G"))
        else:
            out.append(_p("request_signature", Truth.VIOLATED, True,
                          f"signed by {info.owner} ({info.role}) but claims agent {agent_id}", "G"))
    elif status in (SigStatus.INVALID, SigStatus.MALFORMED):
        out.append(_p("request_signature", Truth.VIOLATED, True, f"signature {status.value}", "G"))
    else:  # MISSING or UNKNOWN_KEY: cannot authenticate, cannot refute
        out.append(_p("request_signature", Truth.UNKNOWN, False, f"signature {status.value}", "G"))
    v = authenticated

    # --- message-level checks observed by the gateway ---
    fr = policy["freshness"]
    age = (now - parse_iso(payload["issued_at"])).total_seconds()
    if age > fr["request_max_age_s"]:
        out.append(_p("request_fresh", Truth.VIOLATED, True,
                      f"request age {age:.1f}s > {fr['request_max_age_s']}s", "G"))
    elif age < -fr["request_max_future_skew_s"]:
        out.append(_p("request_fresh", Truth.VIOLATED, True, f"issued {-age:.1f}s in the future", "G"))
    else:
        out.append(_p("request_fresh", Truth.SATISFIED, True, f"age {age:.2f}s", "G"))

    cb = evaluate_client_binding(client_ip, agent_id, inventory) if bind_client else None
    if cb is not None:
        out.append(cb)
    may_consume = authenticated and (cb is None or (cb.truth is Truth.SATISFIED and cb.verified))
    rid, nonce = payload["request_id"], payload["nonce"]
    seen = replay.check_and_add(rid, agent_id, nonce, now) if may_consume else replay.seen(rid, agent_id, nonce, now)
    out.append(_p("not_replayed", Truth.VIOLATED if seen else Truth.SATISFIED, True,
                  "request_id or nonce already used" if seen else "first use", "G"))

    # --- content predicates: verified only if authenticated ---
    agent = registry.agents.get(agent_id)
    out.append(_p("agent_registered", Truth.SATISFIED if agent else Truth.VIOLATED, v,
                  "registered" if agent else f"unknown agent {agent_id}", "G", "A"))
    if agent is None:
        for n in ("device_bound", "endpoint_authorized", "classification_allowed"):
            out.append(_p(n, Truth.UNKNOWN, False, "agent not registered", "G"))
    else:
        bound = payload["device_id"] in agent["device_ids"]
        out.append(_p("device_bound", Truth.SATISFIED if bound else Truth.VIOLATED, v,
                      "device assigned to agent" if bound else f"{payload['device_id']} not assigned to {agent_id}",
                      "G", "A"))
        ep = registry.endpoints.get(payload["requested_endpoint"])
        ok_ep = (ep is not None and ep["authorized"] and ep["endpoint_id"] in agent["authorized_endpoints"]
                 and ep["model"] == payload["requested_model"])
        out.append(_p("endpoint_authorized", Truth.SATISFIED if ok_ep else Truth.VIOLATED, v,
                      "endpoint/model on allowlist" if ok_ep else
                      f"{payload['requested_endpoint']}/{payload['requested_model']} not on allowlist", "G", "A"))
        if ep is None:
            out.append(_p("classification_allowed", Truth.UNKNOWN, False, "endpoint unknown", "G", "A"))
        else:
            rank = {c: i for i, c in enumerate(registry.classes)}
            r = rank[payload["data_classification"]]
            ok_c = r <= rank[agent["clearance"]] and r <= rank[ep["max_classification"]]
            out.append(_p("classification_allowed", Truth.SATISFIED if ok_c else Truth.VIOLATED, v,
                          f"self-declared '{payload['data_classification']}' vs clearance '{agent['clearance']}', "
                          f"endpoint max '{ep['max_classification']}'", "G", "A"))

    ok_task = task_digest(task) == payload["task_sha256"]
    out.append(_p("task_bound", Truth.SATISFIED if ok_task else Truth.VIOLATED, v,
                  "task hash matches" if ok_task else "task content does not match signed hash", "G"))

    out.append(evaluate_integrity((envelope.get("evidence") or {}).get("integrity"), payload, keyring, now,
                                  fr["attestation_max_age_s"], authenticated, bind_endpoint,
                                  (policy.get("integrity") or {}).get("max_future_skew_s")))
    return out, authenticated
