"""Escalation-request construction, shared by the edge agent and the tests."""
from __future__ import annotations

import base64
from dataclasses import dataclass, field
from typing import Any

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from ..authorization.evaluator import REQUEST_SCHEMA, task_digest
from ..common.crypto import sign

ATTESTATION_REQUEST_SCHEMA = "attestation-request/v2"
SIGNATURE_MODES = ("valid", "missing", "corrupt")


@dataclass(frozen=True)
class RequestSpec:
    """What the agent puts in (or leaves out of) one escalation request."""
    request_id: str
    nonce: str
    task_id: str
    device_id: str
    task: dict[str, Any]                         # task the agent actually sends: {"prompt", "format"?}
    requested_endpoint: str = "llm-approved"
    requested_model: str = "qwen2.5:3b"
    data_classification: str = "internal"
    escalation_reason: str = "task exceeds local model capability"
    claimed_agent_id: str | None = None          # None -> the signing agent's own id
    signed_task: dict[str, Any] | None = None    # task whose hash is signed (None -> `task`); differs in T4
    signature_mode: str = "valid"
    extra_payload: dict[str, Any] = field(default_factory=dict)   # injected fields (T9 redirect attempt)

    def __post_init__(self) -> None:
        if self.signature_mode not in SIGNATURE_MODES:
            raise ValueError(f"signature_mode must be one of {SIGNATURE_MODES}")


def build_payload(spec: RequestSpec, agent_id: str, issued_at: str) -> dict[str, Any]:
    payload = {
        "schema": REQUEST_SCHEMA, "request_id": spec.request_id, "agent_id": spec.claimed_agent_id or agent_id,
        "device_id": spec.device_id, "task_id": spec.task_id,
        "task_sha256": task_digest(spec.signed_task if spec.signed_task is not None else spec.task),
        "requested_endpoint": spec.requested_endpoint, "requested_model": spec.requested_model,
        "data_classification": spec.data_classification, "escalation_reason": spec.escalation_reason,
        "issued_at": issued_at, "nonce": spec.nonce,
    }
    payload.update(spec.extra_payload)
    return payload


def _corrupt(sig: dict[str, str]) -> dict[str, str]:
    raw = bytearray(base64.b64decode(sig["value"]))
    raw[0] ^= 0x01
    return {**sig, "value": base64.b64encode(bytes(raw)).decode()}


def seal(payload: dict[str, Any], key: Ed25519PrivateKey, key_id: str, mode: str) -> dict[str, str] | None:
    if mode == "missing":
        return None
    sig = sign(payload, key, key_id)
    return _corrupt(sig) if mode == "corrupt" else sig


def build_envelope(spec: RequestSpec, *, agent_id: str, key: Ed25519PrivateKey, key_id: str, issued_at: str,
                   attestations: list[dict[str, Any]]) -> dict[str, Any]:
    payload = build_payload(spec, agent_id, issued_at)
    return {"payload": payload, "signature": seal(payload, key, key_id, spec.signature_mode),
            "task": {k: v for k, v in spec.task.items() if k in ("prompt", "format") and v is not None},
            "evidence": {"integrity": attestations}}


def attestation_request(agent_id: str, request_id: str, nonce: str, endpoint: str, issued_at: str) -> dict[str, Any]:
    """Payload the agent signs to ask the controller for a request-bound attestation (v2 binds the destination)."""
    return {"schema": ATTESTATION_REQUEST_SCHEMA, "agent_id": agent_id, "request_id": request_id, "nonce": nonce,
            "requested_endpoint": endpoint, "issued_at": issued_at}


def with_request_id(envelope: dict[str, Any], request_id: str) -> dict[str, Any]:
    """Replay with a modified request_id by a party without the signing key: the signature is left unchanged."""
    out = {**envelope, "payload": {**envelope["payload"], "request_id": request_id}}
    return out
