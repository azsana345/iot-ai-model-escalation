"""Ed25519 signing for requests and evidence."""
from __future__ import annotations

import base64
import json
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

from .canon import canonical_json

ALG = "Ed25519"


class SigStatus(StrEnum):
    VALID = "valid"
    INVALID = "invalid"          # signature present but does not verify (tampering / wrong key)
    MISSING = "missing"          # no signature supplied
    UNKNOWN_KEY = "unknown_key"  # key_id not in keyring
    MALFORMED = "malformed"      # signature object structurally wrong


@dataclass(frozen=True)
class KeyInfo:
    key_id: str
    owner: str
    role: str
    public_key: Ed25519PublicKey


class Keyring:
    """Public-key registry: key_id -> (owner, role, public key)."""

    def __init__(self, entries: dict[str, KeyInfo]):
        self._entries = entries

    @classmethod
    def from_file(cls, path: str | Path) -> "Keyring":
        raw = json.loads(Path(path).read_text())
        return cls.from_dict(raw)

    @classmethod
    def from_dict(cls, raw: dict[str, dict[str, str]]) -> "Keyring":
        entries = {
            kid: KeyInfo(kid, v["owner"], v["role"],
                         Ed25519PublicKey.from_public_bytes(base64.b64decode(v["public_key"])))
            for kid, v in raw.items()
        }
        return cls(entries)

    def get(self, key_id: str) -> KeyInfo | None:
        return self._entries.get(key_id)

    def key_ids_for(self, owner: str) -> list[str]:
        return [k for k, v in self._entries.items() if v.owner == owner]


def generate_private_key() -> Ed25519PrivateKey:
    return Ed25519PrivateKey.generate()


def private_key_pem(key: Ed25519PrivateKey) -> bytes:
    return key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                             serialization.NoEncryption())


def load_private_key(path: str | Path) -> Ed25519PrivateKey:
    key = serialization.load_pem_private_key(Path(path).read_bytes(), password=None)
    if not isinstance(key, Ed25519PrivateKey):
        raise TypeError(f"{path} is not an Ed25519 private key")
    return key


def public_key_b64(key: Ed25519PrivateKey | Ed25519PublicKey) -> str:
    pub = key.public_key() if isinstance(key, Ed25519PrivateKey) else key
    raw = pub.public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    return base64.b64encode(raw).decode()


def sign(payload: dict[str, Any], key: Ed25519PrivateKey, key_id: str) -> dict[str, str]:
    return {"alg": ALG, "key_id": key_id,
            "value": base64.b64encode(key.sign(canonical_json(payload))).decode()}


def verify(payload: Any, signature: Any, keyring: Keyring) -> tuple[SigStatus, KeyInfo | None]:
    """Verify `signature` over canonical(payload). Returns status and the signing key's info."""
    if signature is None:
        return SigStatus.MISSING, None
    if (not isinstance(signature, dict) or signature.get("alg") != ALG
            or not isinstance(signature.get("key_id"), str) or not isinstance(signature.get("value"), str)):
        return SigStatus.MALFORMED, None
    info = keyring.get(signature["key_id"])
    if info is None:
        return SigStatus.UNKNOWN_KEY, None
    try:
        sig_bytes = base64.b64decode(signature["value"], validate=True)
        if base64.b64encode(sig_bytes).decode() != signature["value"]:   # non-canonical base64 (unused bits set)
            return SigStatus.MALFORMED, None
        info.public_key.verify(sig_bytes, canonical_json(payload))
    except (InvalidSignature, ValueError, TypeError):
        return SigStatus.INVALID, info
    return SigStatus.VALID, info


def signed(payload: dict[str, Any], key: Ed25519PrivateKey, key_id: str) -> dict[str, Any]:
    """Wrap a payload as {payload, signature}."""
    return {"payload": payload, "signature": sign(payload, key, key_id)}
