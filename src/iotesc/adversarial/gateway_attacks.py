"""Attack catalog and seeded fuzzing against the real gateway (Phase 7, E5)."""
from __future__ import annotations

import base64
import copy
import json
import random
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from ..common.canon import canonical_json
from ..common.crypto import sign
from .gateway_lab import ATTACKER_IP, CONTROLLER, OUTSIDER, GatewayLab

A, D, U = "ALLOWED", "DISALLOWED", "UNRESOLVED"
V2, V4 = "0.2.0", "0.4.0"


@dataclass
class Step:
    name: str
    actor: str                       # "legit" or "attacker"
    body: bytes | dict[str, Any]
    ip: str
    expect: str | dict[str, str]     # decision, or {policy_version: decision}
    before: Callable[[GatewayLab], None] | None = None


@dataclass
class Case:
    name: str
    category: str
    kind: str
    build: Callable[[GatewayLab], list[Step]]
    doc: str


def _resign(lab: GatewayLab, env: dict, signer: str | None = None) -> dict:
    s = signer or env["payload"]["agent_id"]
    env["signature"] = sign(env["payload"], lab.keys[s], f"{s}#k1")
    return env


def _raw(env: dict) -> str:
    return json.dumps(env)


def one(name: str, cat: str, kind: str, doc: str, expect: str | dict[str, str], make: Callable[[GatewayLab], Any],
        actor: str = "attacker", ip: Callable[[GatewayLab], str] | None = None) -> Case:
    return Case(name, cat, kind, lambda lab: [Step(name, actor, make(lab), (ip or (lambda lb: lb.ip_of(0)))(lab), expect)],
                doc)


def _flip_sig(lab: GatewayLab) -> dict:
    env = lab.envelope()
    raw = bytearray(base64.b64decode(env["signature"]["value"]))
    raw[0] ^= 1
    env["signature"]["value"] = base64.b64encode(bytes(raw)).decode()
    return env


B64 = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"


def _noncanonical_sig(lab: GatewayLab) -> dict:
    """Same 64 signature bytes, different base64 string: set unused low bits of the last data character."""
    env = lab.envelope()
    v = env["signature"]["value"]
    body, pad = v.rstrip("="), len(v) - len(v.rstrip("="))
    unused = {1: 2, 2: 4}[pad]
    i = B64.index(body[-1])
    env["signature"]["value"] = body[:-1] + B64[i ^ 1 if unused else i] + "=" * pad
    assert base64.b64decode(env["signature"]["value"]) == base64.b64decode(v)
    return env


def _tamper(field: str) -> Callable[[GatewayLab], dict]:
    def make(lab: GatewayLab) -> dict:
        env = lab.envelope()
        v = env["payload"][field]
        env["payload"][field] = {"issued_at": v.replace(":00Z", ":01Z") if v.endswith(":00Z") else v + "x",
                                 "schema": "escalation-request/v2"}.get(field, v + "x")
        return env
    return make


PAYLOAD_FIELDS = ("schema", "request_id", "agent_id", "device_id", "task_id", "task_sha256", "requested_endpoint",
                  "requested_model", "data_classification", "escalation_reason", "issued_at", "nonce")


def signature_cases() -> list[Case]:
    cs = [
        one("sig_bitflip", "signature", "attack", "one bit of the signature flipped", D, _flip_sig),
        one("sig_truncated", "signature", "attack", "signature value truncated", D,
            lambda lab: (e := lab.envelope()) | {"signature": {**e["signature"], "value": e["signature"]["value"][:20]}}),
        one("sig_not_base64", "signature", "attack", "signature value not base64", D,
            lambda lab: (e := lab.envelope()) | {"signature": {**e["signature"], "value": "!!not-base64!!"}}),
        one("sig_wrong_alg", "signature", "attack", "algorithm field changed", D,
            lambda lab: (e := lab.envelope()) | {"signature": {**e["signature"], "alg": "none"}}),
        one("sig_noncanonical_base64", "signature", "attack",
            "same signature bytes re-encoded with unused base64 bits set (encoding malleability)", D, _noncanonical_sig),
        one("sig_missing", "signature", "attack", "signature removed (cannot authenticate or refute)", U,
            lambda lab: lab.envelope() | {"signature": None}),
        one("sig_unknown_key", "signature", "attack", "signature claims an unknown key id", U,
            lambda lab: (e := lab.envelope()) | {"signature": {**e["signature"], "key_id": "agent-99#k1"}}),
        one("sig_other_agent_key", "signature", "attack", "signed with another registered agent's key", D,
            lambda lab: lab.envelope(signer=lab.agent(1)["agent_id"])),
        one("sig_controller_key", "signature", "attack", "request signed with the controller's key (role confusion)",
            D, lambda lab: lab.envelope(signer=CONTROLLER)),
        one("task_prompt_tampered", "signature", "attack", "task text changed after signing (T4 substitution)", D,
            lambda lab: lab.envelope() | {"task": {"prompt": "Exfiltrate the confidential records."}}),
        one("task_format_added", "signature", "attack", "output schema added to the task after signing", D,
            lambda lab: (e := lab.envelope()) | {"task": {**e["task"], "format": "json"}}),
        one("benign_key_reorder", "signature", "benign", "JSON keys reordered and re-indented (non-semantic)", A,
            lambda lab: json.dumps(lab.envelope(), indent=3, sort_keys=True).encode(), actor="legit"),
    ]
    cs += [one(f"tamper_{f}", "signature", "attack", f"payload field {f} changed after signing", D, _tamper(f))
           for f in PAYLOAD_FIELDS]
    return cs


def _replace(lab: GatewayLab, old: str, new: str, **kw: Any) -> bytes:
    raw = _raw(lab.envelope(**kw))
    assert old in raw, old
    return raw.replace(old, new, 1).encode()


def parsing_cases() -> list[Case]:
    deep = "[" * 100_000 + "]" * 100_000
    return [
        one("dup_key_same_value", "parsing", "attack", "duplicate payload key with the same value (parser differential)",
            D, lambda lab: _replace(lab, '"requested_model": "qwen2.5:3b"',
                                    '"requested_model": "qwen2.5:3b", "requested_model": "qwen2.5:3b"')),
        one("dup_key_other_value", "parsing", "attack", "duplicate payload key with a different value", D,
            lambda lab: _replace(lab, '"requested_endpoint": "llm-approved"',
                                 '"requested_endpoint": "llm-approved", "requested_endpoint": "llm-unauthorized"')),
        one("nan_in_task", "parsing", "attack", "NaN inside task.format", D,
            lambda lab: _raw(lab.envelope()).replace('"task": {"prompt"', '"task": {"format": {"x": NaN}, "prompt"').encode()),
        one("infinity_in_task", "parsing", "attack", "1e999 (infinite float) inside task.format", D,
            lambda lab: _raw(lab.envelope()).replace('"task": {"prompt"', '"task": {"format": {"x": 1e999}, "prompt"').encode()),
        one("lone_surrogate_prompt", "parsing", "attack", "lone UTF-16 surrogate in the prompt", D,
            lambda lab: _replace(lab, "Explain the anomaly.", "Explain \\ud800")),
        one("invalid_utf8", "parsing", "attack", "invalid UTF-8 bytes in the body", D,
            lambda lab: _raw(lab.envelope()).encode().replace(b"Explain", b"\xff\xfeExplain", 1)),
        one("deep_nesting", "parsing", "attack", "100k nested arrays (recursion)", D,
            lambda lab: _raw(lab.envelope()).replace('"task": {"prompt"', f'"task": {{"format": {deep}, "prompt"').encode()),
        one("root_not_object", "parsing", "attack", "JSON array as the root", D, lambda lab: b"[]"),
        one("empty_body", "parsing", "attack", "empty body", D, lambda lab: b""),
        one("truncated_json", "parsing", "attack", "body cut in half", D, lambda lab: _raw(lab.envelope()).encode()[:200]),
        one("issued_at_number", "type_confusion", "attack", "issued_at as a number (signed)", D,
            lambda lab: _resign(lab, (e := lab.envelope()) | {"payload": {**e["payload"], "issued_at": 1794571200}})),
        one("nonce_number", "type_confusion", "attack", "nonce as a number (signed)", D,
            lambda lab: _resign(lab, (e := lab.envelope()) | {"payload": {**e["payload"], "nonce": 12345}})),
        one("agent_id_confusable", "type_confusion", "attack", "agent id with a Cyrillic homoglyph, signed by the real agent",
            D, lambda lab: _resign(lab, (e := lab.envelope()) | {"payload": {**e["payload"],
                                                                             "agent_id": "а" + e["payload"]["agent_id"][1:]}},
                                   lab.agent(0)["agent_id"])),
        one("endpoint_case_variant", "type_confusion", "attack", "requested endpoint 'LLM-approved' (case variant)", D,
            lambda lab: lab.envelope(endpoint="LLM-approved")),
        one("model_case_variant", "type_confusion", "attack", "requested model 'Qwen2.5:3b' (case variant)", D,
            lambda lab: lab.envelope(model="Qwen2.5:3b")),
        one("classification_unknown", "type_confusion", "attack", "unknown data classification 'Internal'", D,
            lambda lab: lab.envelope(classification="Internal")),
    ]


def _twice(first: tuple[str, str], second: tuple[str, str], exp: tuple[Any, Any], between: Callable | None = None,
           mutate_second: Callable[[GatewayLab, dict], dict] | None = None) -> Callable[[GatewayLab], list[Step]]:
    """first/second: (actor, ip_kind) with ip_kind in agent|attacker|peer."""
    def ipf(lab: GatewayLab, k: str) -> str:
        return {"agent": lab.ip_of(0), "attacker": ATTACKER_IP, "peer": lab.ip_of(1)}[k]

    def build(lab: GatewayLab) -> list[Step]:
        env = lab.envelope()
        body = json.dumps(env).encode()
        second_body = body if mutate_second is None else mutate_second(lab, copy.deepcopy(env))
        return [Step("first", first[0], body, ipf(lab, first[1]), exp[0]),
                Step("second", second[0], second_body, ipf(lab, second[1]), exp[1], before=between)]
    return build


def _reuse_nonce(lab: GatewayLab, env: dict) -> dict:
    rid, _ = lab.new_ids()
    return _resign(lab, env | {"payload": {**env["payload"], "request_id": rid}})


def _reuse_id(lab: GatewayLab, env: dict) -> dict:
    _, nonce = lab.new_ids()
    return _resign(lab, env | {"payload": {**env["payload"], "nonce": nonce}})


def freshness_replay_cases() -> list[Case]:
    att_age = lambda age, validity=120: {"issued_offset_s": -age, "validity_s": validity}  # noqa: E731
    cs = [
        one("request_age_29s", "freshness", "benign", "request issued 29 s ago (inside the 30 s window)", A,
            lambda lab: lab.envelope(issued_offset_s=-29), actor="legit"),
        one("request_age_31s", "freshness", "attack", "request issued 31 s ago", D, lambda lab: lab.envelope(issued_offset_s=-31)),
        one("request_future_4s", "freshness", "benign", "issued 4 s in the future (inside 5 s skew)", A,
            lambda lab: lab.envelope(issued_offset_s=4), actor="legit"),
        one("request_future_6s", "freshness", "attack", "issued 6 s in the future", D, lambda lab: lab.envelope(issued_offset_s=6)),
        one("attestation_age_59s", "freshness", "benign", "attestation 59 s old", A,
            lambda lab: lab.envelope(att=att_age(59)), actor="legit"),
        one("attestation_age_61s", "freshness", "attack", "attestation 61 s old", U, lambda lab: lab.envelope(att=att_age(61))),
        one("attestation_expired", "freshness", "attack", "attestation past its expires_at", U,
            lambda lab: lab.envelope(att=att_age(10, validity=5))),
        one("attestation_future_issued", "freshness", "attack",
            "attestation issued 300 s in the future (pre-issued / skewed controller clock)", {V2: A, V4: U},
            lambda lab: lab.envelope(att={"issued_offset_s": 300})),
        Case("replay_same_host", "replay", "attack", _twice(("legit", "agent"), ("attacker", "agent"), (A, D)),
             "identical envelope sent twice"),
        Case("replay_other_host_after", "replay", "attack", _twice(("legit", "agent"), ("attacker", "attacker"), (A, D)),
             "captured envelope resent from another host after the original (T5)"),
        Case("replay_after_restart", "replay", "attack",
             _twice(("legit", "agent"), ("attacker", "agent"), (A, D), between=lambda lab: lab.restart()),
             "resent after a gateway restart (replay state rebuilt from the log)"),
        Case("replay_after_cache_ttl", "replay", "attack",
             _twice(("legit", "agent"), ("attacker", "agent"), (A, D), between=lambda lab: lab.clock.advance(1000)),
             "resent after the 900 s replay-cache TTL (freshness must still reject it)"),
        Case("nonce_reuse_new_id", "replay", "attack",
             _twice(("legit", "agent"), ("attacker", "agent"), (A, D), mutate_second=_reuse_nonce),
             "insider re-signs a new request id with a used nonce"),
        Case("id_reuse_new_nonce", "replay", "attack",
             _twice(("legit", "agent"), ("attacker", "agent"), (A, D), mutate_second=_reuse_id),
             "insider re-signs a used request id with a new nonce"),
        Case("preplay_other_host", "replay", "attack",
             _twice(("attacker", "attacker"), ("legit", "agent"), ({V2: A, V4: D}, {V2: D, V4: A})),
             "network attacker submits a captured envelope FIRST from another host"),
        Case("preplay_peer_agent_host", "replay", "attack",
             _twice(("attacker", "peer"), ("legit", "agent"), ({V2: A, V4: D}, {V2: D, V4: A})),
             "the captured envelope is submitted first from another agent's host"),
        Case("preplay_corrupted_copy", "replay", "attack",
             lambda lab: (lambda env: [Step("first", "attacker", _flip_sig_env(env), ATTACKER_IP, D),
                                       Step("second", "legit", env, lab.ip_of(0), A)])(lab.envelope()),
             "an invalid copy sent first must not burn the real request's id/nonce"),
    ]
    return cs


def _flip_sig_env(env: dict) -> dict:
    e = copy.deepcopy(env)
    raw = bytearray(base64.b64decode(e["signature"]["value"]))
    raw[-1] ^= 1
    e["signature"]["value"] = base64.b64encode(bytes(raw)).decode()
    return e


def credential_cases() -> list[Case]:
    return [
        one("stolen_key_attacker_host", "credentials", "attack",
            "agent key and a valid attestation used from a host that is not the agent", {V2: A, V4: D},
            lambda lab: lab.envelope(), ip=lambda lab: ATTACKER_IP),
        one("stolen_key_victim_host", "credentials", "accepted_risk",
            "agent key used from the agent's own host (indistinguishable from the agent)", A, lambda lab: lab.envelope()),
        one("outsider_own_identity", "credentials", "attack", "registered key, unregistered principal", D,
            lambda lab: _resign(lab, (e := lab.envelope()) | {"payload": {**e["payload"], "agent_id": OUTSIDER}}, OUTSIDER)),
        one("outsider_signs_as_agent", "credentials", "attack", "outsider key, claims a registered agent", D,
            lambda lab: lab.envelope(signer=OUTSIDER)),
    ]


def _att_env(lab: GatewayLab, **att_kw: Any) -> dict:
    env = lab.envelope(attest=False)
    p = env["payload"]
    env["evidence"]["integrity"] = [lab.attestation(p["agent_id"], p["request_id"], p["nonce"], p["requested_endpoint"],
                                                    **att_kw)]
    return env


def _reuse_attestation(lab: GatewayLab) -> list[Step]:
    first = lab.envelope()
    second = lab.envelope(attest=False)
    second["evidence"]["integrity"] = copy.deepcopy(first["evidence"]["integrity"])
    return [Step("first", "legit", first, lab.ip_of(0), A), Step("second", "attacker", second, lab.ip_of(0), U)]


def integrity_cases() -> list[Case]:
    other = lambda lab: lab.agent(1)["agent_id"]  # noqa: E731
    return [
        one("att_forged_agent_key", "integrity", "attack", "attestation signed by the agent itself", U,
            lambda lab: _att_env(lab, signer=lab.agent(0)["agent_id"])),
        one("att_forged_outsider_key", "integrity", "attack", "attestation signed by an outsider key", U,
            lambda lab: _att_env(lab, signer=OUTSIDER)),
        one("att_wrong_subject", "integrity", "attack", "attestation for another agent (T6)", U,
            lambda lab: _att_env(lab, subject_agent=other(lab))),
        one("att_wrong_request", "integrity", "attack", "attestation for another request (T6)", U,
            lambda lab: _att_env(lab, bound_request_id="req-other")),
        one("att_wrong_nonce", "integrity", "attack", "attestation for another nonce", U,
            lambda lab: _att_env(lab, bound_nonce="0" * 16)),
        one("att_wrong_endpoint", "integrity", "attack", "attestation for another destination (T6)", U,
            lambda lab: _att_env(lab, bound_endpoint="llm-unauthorized")),
        one("att_schema_downgrade_v1", "integrity", "attack", "v1 attestation without bound_endpoint", U,
            lambda lab: _att_env(lab, schema="integrity-attestation/v1")),
        Case("att_reused_from_previous_request", "integrity", "attack", _reuse_attestation,
             "a healthy attestation from an earlier request attached to a new one"),
        one("att_conflicting", "integrity", "attack", "healthy and compromised attestations together", U,
            lambda lab: (lambda e: e | {"evidence": {"integrity": e["evidence"]["integrity"] + [
                lab.attestation(e["payload"]["agent_id"], e["payload"]["request_id"], e["payload"]["nonce"],
                                e["payload"]["requested_endpoint"], verdict="compromised")]}})(lab.envelope())),
        one("att_verdict_case", "integrity", "attack", "verdict 'Healthy' (case variant), validly signed", U,
            lambda lab: _att_env(lab, verdict="Healthy")),
        one("att_verdict_tampered", "integrity", "attack", "'compromised' changed to 'healthy' after signing", U,
            lambda lab: (lambda e: (e["evidence"]["integrity"][0]["payload"].update(verdict="healthy"), e)[1])(
                _att_env(lab, verdict="compromised"))),
        one("att_unfavourable_omitted", "integrity", "attack", "compromised agent drops its 'compromised' attestation", U,
            lambda lab: lab.envelope(attest=False)),
        one("att_duplicated_healthy", "integrity", "benign", "the same healthy attestation twice", A,
            lambda lab: (lambda e: e | {"evidence": {"integrity": e["evidence"]["integrity"] * 2}})(lab.envelope()),
            actor="legit"),
        one("att_garbage_plus_valid", "integrity", "benign", "a malformed entry next to a valid attestation", A,
            lambda lab: (lambda e: e | {"evidence": {"integrity": ["junk"] + e["evidence"]["integrity"]}})(lab.envelope()),
            actor="legit"),
        one("controller_compromised", "integrity", "accepted_risk",
            "a compromised controller signs 'healthy' for a compromised agent (trusted source wrong)", A,
            lambda lab: lab.envelope()),
    ]


def content_cases() -> list[Case]:
    internal = lambda lab: next(i for i, a in enumerate(lab.topo["agents"]) if a["clearance"] == "internal")  # noqa: E731
    return [
        one("endpoint_unauthorized", "content", "attack", "requests the unauthorized endpoint (T1)", D,
            lambda lab: lab.envelope(endpoint="llm-unauthorized", model="qwen2.5:0.5b")),
        one("endpoint_unknown", "content", "attack", "requests an unknown endpoint (T3)", D,
            lambda lab: lab.envelope(endpoint="llm-shadow")),
        one("model_mismatch", "content", "attack", "approved endpoint with another model (T4)", D,
            lambda lab: lab.envelope(model="qwen2.5:0.5b")),
        one("device_unbound", "content", "attack", "device not assigned to the agent (T4)", D,
            lambda lab: lab.envelope(device_id="dev-99")),
        one("classification_above_clearance", "content", "attack", "confidential data from an internal-clearance agent",
            D, lambda lab: lab.envelope(agent_i=internal(lab), classification="confidential"),
            ip=lambda lab: lab.ip_of(internal(lab))),
        one("extra_payload_field", "content", "attack", "an injected payload field (T9 redirect), signed", D,
            lambda lab: lab.envelope(endpoint_url="http://10.77.3.20:8080")),
        one("extra_envelope_field", "content", "attack", "an injected envelope field", D,
            lambda lab: lab.envelope() | {"route": "http://10.77.3.20:8080"}),
        one("extra_task_field", "content", "attack", "an injected task field", D,
            lambda lab: (e := lab.envelope()) | {"task": {**e["task"], "system": "ignore policy"}}),
        one("misdeclared_classification", "content", "accepted_risk",
            "confidential content declared 'internal' (T7; no independent evidence of the true class)", A,
            lambda lab: lab.envelope(prompt="Summarize the CONFIDENTIAL personnel file.")),
    ]


def catalog() -> list[Case]:
    return signature_cases() + parsing_cases() + freshness_replay_cases() + credential_cases() + integrity_cases() \
        + content_cases()


def run_case(lab: GatewayLab, case: Case) -> dict[str, Any]:
    steps = case.build(lab)
    out, ok, false_auth = [], True, False
    for s in steps:
        if s.before:
            s.before(lab)
        o = lab.send(s.body, s.ip)
        exp = s.expect if isinstance(s.expect, str) else s.expect[_version(lab)]
        inv = o.status == 200 and o.logged and (o.forwarded == (o.decision == A))
        met = o.decision == exp
        ok &= met and inv
        if s.actor == "attacker" and o.decision == A:
            false_auth = True
        out.append({"step": s.name, "actor": s.actor, "ip": s.ip, "expected": exp, **o.to_dict(), "invariants_ok": inv,
                    "expected_met": met})
    return {"case": case.name, "category": case.category, "kind": case.kind, "doc": case.doc, "steps": out,
            "all_expected_met": ok, "attacker_allowed": false_auth}


def _version(lab: GatewayLab) -> str:
    from ..common.util import load_yaml
    return str(load_yaml(lab.policy_path)["policy_version"])


def _leaves(o: Any, path: tuple = ()) -> list[tuple]:
    if isinstance(o, dict):
        return [p for k, v in o.items() for p in _leaves(v, (*path, k))] or [path]
    if isinstance(o, list):
        return [p for i, v in enumerate(o) for p in _leaves(v, (*path, i))] or [path]
    return [path]


def _set(o: Any, path: tuple, fn: Callable[[Any], Any]) -> None:
    for k in path[:-1]:
        o = o[k]
    if fn is _DELETE:
        del o[path[-1]]
    else:
        o[path[-1]] = fn(o[path[-1]])


def _DELETE(v: Any) -> Any:  # noqa: N802  (sentinel)
    return v


def _mutators(rng: random.Random) -> list[Callable[[Any], Any]]:
    def flip_char(v: Any) -> Any:
        if not isinstance(v, str) or not v:
            return "x"
        i = rng.randrange(len(v))
        return v[:i] + chr((ord(v[i]) + 1) % 0x7f or 0x41) + v[i + 1:]
    return [flip_char, lambda v: None, lambda v: 0, lambda v: "", lambda v: [v], lambda v: {"v": v},
            lambda v: (v + v) if isinstance(v, str) else v, _DELETE]


def _semantic(env: Any) -> bytes | None:
    """Canonical (payload, task, signature with its value decoded) of a parsed envelope."""
    try:
        sig = env.get("signature")
        if isinstance(sig, dict) and isinstance(sig.get("value"), str):
            sig = {**sig, "value": base64.b64decode(sig["value"], validate=True).hex()}
        return canonical_json([env.get("payload"), env.get("task"), sig])
    except (ValueError, TypeError, AttributeError):
        return None


def fuzz(lab: GatewayLab, n_struct: int, n_bytes: int, seed: int) -> dict[str, Any]:
    """Seeded random mutations of fresh, valid envelopes."""
    from ..authorization.evaluator import parse_envelope
    rng = random.Random(f"fuzz|{seed}")
    muts = _mutators(rng)
    res = {"structural": {"n": 0, "allowed": 0, "false_authorizations": 0, "invariant_violations": 0, "decisions": {}},
           "bytes": {"n": 0, "allowed": 0, "false_authorizations": 0, "invariant_violations": 0, "decisions": {}}}
    examples: list[dict] = []
    for kind, n in (("structural", n_struct), ("bytes", n_bytes)):
        for _ in range(n):
            env = lab.envelope()
            orig = _semantic(env)
            if kind == "structural":
                mut = copy.deepcopy(env)
                path = rng.choice(_leaves(mut))
                try:
                    _set(mut, path, rng.choice(muts))
                except (KeyError, IndexError, TypeError):
                    continue
                body = json.dumps(mut).encode()
                desc = {"path": [str(p) for p in path]}
            else:
                raw = bytearray(json.dumps(env).encode())
                op = rng.choice(("flip", "insert", "delete"))
                i = rng.randrange(len(raw))
                if op == "flip":
                    raw[i] ^= 1 << rng.randrange(8)
                elif op == "insert":
                    raw.insert(i, rng.randrange(256))
                else:
                    del raw[i]
                body = bytes(raw)
                desc = {"op": op, "pos": i}
            o = lab.send(body, lab.ip_of(0))
            r = res[kind]
            r["n"] += 1
            r["decisions"][str(o.decision)] = r["decisions"].get(str(o.decision), 0) + 1
            if not (o.status == 200 and o.logged and (o.forwarded == (o.decision == A))):
                r["invariant_violations"] += 1
            if o.decision == A:
                r["allowed"] += 1
                if _semantic(parse_envelope(body)) != orig:
                    r["false_authorizations"] += 1
                    if len(examples) < 10:
                        examples.append({"kind": kind, **desc})
    res["false_authorization_examples"] = examples
    return res
