"""Generate test-only Ed25519 keys and harness tokens for the testbed."""
from __future__ import annotations

import argparse
import json
import os
import secrets
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from iotesc.common.crypto import generate_private_key, private_key_pem, public_key_b64  # noqa: E402

SECRETS = ROOT / "secrets"


def principals(topology: dict) -> list[tuple[str, str]]:
    out = [(a["agent_id"], "edge_agent") for a in topology["agents"]]
    out += [("integrity-controller", "integrity_controller"),
            ("host-observer-approved", "host_observer"),
            ("host-observer-unauthorized", "host_observer"),
            ("ai-gateway", "gateway"), ("network-sensor", "network_sensor")]
    return out


def write_private(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(data)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="regenerate even if keys exist")
    args = ap.parse_args()
    topo_path = ROOT / "datasets/generated/topology/topology.json"
    if not topo_path.exists():
        sys.exit("generate the topology first: python -m iotesc.devices.topology")
    if (SECRETS / "keyring.json").exists() and not args.force:
        ring = json.loads((SECRETS / "keyring.json").read_text())     # add keys for new principals, keep the others
        for owner, role in principals(json.loads(topo_path.read_text())):
            if f"{owner}#k1" not in ring:
                key = generate_private_key()
                write_private(SECRETS / "keys" / f"{owner}.pem", private_key_pem(key))
                ring[f"{owner}#k1"] = {"owner": owner, "role": role, "public_key": public_key_b64(key)}
                print(f"added key for {owner}")
        (SECRETS / "keyring.json").write_text(json.dumps(ring, indent=2, sort_keys=True) + "\n")
        print("keys exist (use --force to regenerate all)"); return

    keyring = {}
    for owner, role in principals(json.loads(topo_path.read_text())):
        key = generate_private_key()
        write_private(SECRETS / "keys" / f"{owner}.pem", private_key_pem(key))
        keyring[f"{owner}#k1"] = {"owner": owner, "role": role, "public_key": public_key_b64(key)}
    (SECRETS / "keyring.json").write_text(json.dumps(keyring, indent=2, sort_keys=True) + "\n")
    for name in ("agent_cmd", "controller_admin"):
        write_private(SECRETS / "tokens" / f"{name}.token", secrets.token_urlsafe(32).encode())
    print(f"generated {len(keyring)} test keys and 2 harness tokens in {SECRETS}")


if __name__ == "__main__":
    main()
