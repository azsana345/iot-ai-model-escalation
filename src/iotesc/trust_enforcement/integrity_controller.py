"""Integrity controller (SIMULATED attestation authority)."""
from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Header, HTTPException, Request

from ..common.canon import sha256_hex
from ..common.crypto import Keyring, SigStatus, load_private_key, sign, verify
from ..common.util import JsonlWriter, bearer_ok, env, iso, parse_iso, read_secret, utc_now

ISSUER = "integrity-controller"
MODES = {"healthy", "compromised", "unknown", "unavailable"}
REQUEST_SCHEMAS = ("attestation-request/v1", "attestation-request/v2")


def create_app(*, key_path: str, keyring_path: str, admin_token: str, data_dir: str,
               validity_s: int = 60, request_max_age_s: int = 30, clock=utc_now) -> FastAPI:
    key = load_private_key(key_path)
    key_id = f"{ISSUER}#k1"
    keyring = Keyring.from_file(keyring_path)
    log = JsonlWriter(Path(data_dir) / "integrity_evidence.jsonl")
    modes: dict[str, str] = {}  # agent_id -> simulated measurement mode (default healthy)
    app = FastAPI(title=ISSUER, docs_url=None, redoc_url=None, openapi_url=None)

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/admin/measurement")
    async def set_mode(body: dict[str, Any], authorization: str | None = Header(None)) -> dict[str, Any]:
        if not bearer_ok(authorization, admin_token):
            raise HTTPException(401, "admin token required")
        agent, mode = body.get("agent_id"), body.get("mode")
        if not isinstance(agent, str) or mode not in MODES:
            raise HTTPException(422, f"mode must be one of {sorted(MODES)}")
        modes[agent] = mode
        log.write({"record_type": "measurement_config", "agent_id": agent, "mode": mode, "at": iso(clock()),
                   "note": "orchestrator-configured simulated measurement"})
        return {"agent_id": agent, "mode": mode}

    @app.post("/v1/attest")
    async def attest(req: Request) -> dict[str, Any]:
        now = clock()
        body = await req.json()
        rp, sig = body.get("payload"), body.get("signature")
        status, info = verify(rp, sig, keyring)
        if (status is not SigStatus.VALID or info is None or info.role != "edge_agent"
                or not isinstance(rp, dict) or rp.get("agent_id") != info.owner
                or rp.get("schema") not in REQUEST_SCHEMAS):
            log.write({"record_type": "attestation_refused", "at": iso(now),
                       "reason": f"request signature {status.value}",
                       "claimed_agent_id": rp.get("agent_id") if isinstance(rp, dict) else None})
            raise HTTPException(401, "attestation request not authenticated")
        try:
            age = abs((now - parse_iso(rp["issued_at"])).total_seconds())
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            raise HTTPException(422, "attestation request issued_at invalid") from exc
        if age > request_max_age_s or not isinstance(rp.get("request_id"), str) or not isinstance(rp.get("nonce"), str):
            raise HTTPException(401, "attestation request stale or incomplete")
        v2 = rp["schema"] == "attestation-request/v2"
        if v2 and not isinstance(rp.get("requested_endpoint"), str):
            raise HTTPException(422, "attestation-request/v2 requires requested_endpoint")
        mode = modes.get(info.owner, "healthy")
        if mode == "unavailable":
            log.write({"record_type": "attestation_unavailable", "at": iso(now), "agent_id": info.owner,
                       "request_id": rp.get("request_id")})
            raise HTTPException(503, "controller measurement unavailable")
        att = {
            "schema": "integrity-attestation/v2" if v2 else "integrity-attestation/v1",
            "attestation_id": "att-" + sha256_hex(f"{rp['request_id']}|{rp['nonce']}|{iso(now)}")[:20],
            "issuer": ISSUER, "subject_agent": info.owner,
            "bound_request_id": rp["request_id"], "bound_nonce": rp["nonce"],
            **({"bound_endpoint": rp["requested_endpoint"]} if v2 else {}),
            "verdict": mode, "issued_at": iso(now), "expires_at": iso(now + dt.timedelta(seconds=validity_s)),
            "attestation_method": "simulated-measurement-model",
            "evidence_source_type": "simulated",
            "independence": "issued by controller process; verdict set by experiment config, not measured from agent",
        }
        signed_att = {"payload": att, "signature": sign(att, key, key_id)}
        log.write({"record_type": "attestation_issued", "available_at": iso(clock()), **signed_att})
        return signed_att

    return app


def main() -> None:
    import uvicorn

    app = create_app(key_path=env("KEY_PATH"), keyring_path=env("KEYRING_PATH"),
                     admin_token=read_secret(env("ADMIN_TOKEN_PATH")), data_dir=env("DATA_DIR"))
    uvicorn.run(app, host="0.0.0.0", port=int(env("PORT", "8000")), log_level="warning", access_log=False)


if __name__ == "__main__":
    main()
