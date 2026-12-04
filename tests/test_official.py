"""Official dataset: TLS packet handling, native model servers, the new scenario variants, paired plans."""
from __future__ import annotations

import asyncio
import json
import ssl
import subprocess
from pathlib import Path

import httpx
import pytest

from iotesc.common.canon import sha256_hex
from iotesc.common.util import load_yaml, read_jsonl
from iotesc.dataset.netflow import FIN, SYN, Pkt, exchanges
from iotesc.live.flow import LiveTracker
from iotesc.scenarios.plan import build_plan
from iotesc.scenarios.tcp_front import Message, handle

ROOT = Path(__file__).resolve().parents[1]
C, S = "10.77.3.101", "10.77.3.61"


def tls_conversation(hello_segments: int = 1, glued: bool = False) -> list[Pkt]:
    """Handshake, request, three response records, close_notify both ways. Data sizes as on the wire."""
    out, t = [], [0.0]

    def add(c2s: bool, n: int, b0: int = -1, flags: int = 0x18, dt: float = 0.001) -> None:
        t[0] += dt
        a = (C, S, 40000, 8443) if c2s else (S, C, 8443, 40000)
        out.append(Pkt(t[0], a[0], a[1], a[2], a[3], flags, n + 52, n, "iotesc-egress", b0))

    add(True, 0, flags=SYN)
    for i in range(hello_segments):
        add(True, 500, 0x16 if i == 0 else 0x5A)
    add(False, 1200, 0x16)
    if glued:
        add(True, 900, 0x14)
    else:
        add(True, 80, 0x14)
        add(True, 820, 0x17)
    for _ in range(3):
        add(False, 300, 0x17, dt=1.0)
    add(True, 24, 0x17, flags=0x18)
    add(True, 0, flags=FIN)
    return out


@pytest.mark.parametrize("kw", [{}, {"hello_segments": 3}, {"glued": True}])
def test_tls_handshake_and_close_are_not_exchanges(kw):
    pk = tls_conversation(**kw)
    rows = exchanges(pk)
    assert len(rows) == 1
    x = rows[0]
    assert x["tls_observed"] and x["new_connection"] and x["resp_packets"] == 3 and x["resp_payload_bytes"] == 900
    assert x["req_payload_bytes"] == (900 if kw.get("glued") else 820)
    assert 0.99 < x["time_to_first_response_s"] < 1.01 and 2.9 < x["duration_s"] < 3.1
    live = LiveTracker()
    obs = [o for p in pk for o in live.feed(p)]
    assert len(obs) == 1 and obs[0]["resp_payload_bytes"] == 900 and obs[0]["tls_observed"]


def test_plain_http_is_not_touched_by_the_tls_rules():
    pk = [Pkt(1.0, C, S, 40000, 8080, 0x18, 100, 24, "iotesc-egress", 0x17),
          Pkt(2.0, S, C, 8080, 40000, 0x18, 100, 24, "iotesc-egress", 0x17)]
    rows = exchanges(pk)
    assert len(rows) == 1 and rows[0]["req_packets"] == 1 and not rows[0]["tls_observed"]


def test_message_reader_length_and_chunked():
    m = Message()
    assert m.feed(b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nab") == b"" and not m.done
    assert m.feed(b"cdeNEXT") == b"NEXT" and m.done and m.buf == b"abcde"
    c = Message()
    c.feed(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n4\r\nab0\r\n")
    assert not c.done
    c.feed(b"\r\n0\r\n\r\n")
    assert c.done


@pytest.mark.parametrize("tls", [False, True])
def test_tcp_front_relays_and_logs(tmp_path, tls):
    """A real server behind the front, plain and with a throw-away certificate."""
    logs: list[dict] = []

    async def upstream(r, w):
        while head := await r.readuntil(b"\r\n\r\n"):
            n = int(next(x for x in head.decode().split("\r\n") if x.lower().startswith("content-length")).split(":")[1])
            await r.readexactly(n)
            w.write(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok")
            await w.drain()

    async def go() -> None:
        srv_ctx = verify = None
        if tls:
            from cryptography import x509
            from cryptography.hazmat.primitives import hashes, serialization
            from cryptography.hazmat.primitives.asymmetric import ec
            import datetime as dt
            k = ec.generate_private_key(ec.SECP256R1())
            n = x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, "localhost")])
            now = dt.datetime.now(dt.UTC)
            cert = (x509.CertificateBuilder().subject_name(n).issuer_name(n).public_key(k.public_key()).serial_number(1)
                    .not_valid_before(now).not_valid_after(now + dt.timedelta(days=1))
                    .add_extension(x509.SubjectAlternativeName([x509.DNSName("localhost")]), False).sign(k, hashes.SHA256()))
            p = tmp_path / "c.pem"
            p.write_bytes(k.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
                          + cert.public_bytes(serialization.Encoding.PEM))
            srv_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            srv_ctx.load_cert_chain(p)
            verify = ssl.create_default_context(cafile=str(p))
        up = await asyncio.start_server(upstream, "127.0.0.1", 0)
        port = up.sockets[0].getsockname()[1]
        front = await asyncio.start_server(lambda r, w: handle(r, w, upstream=("127.0.0.1", port), endpoint_id="e", flavor="ollama",
                                                               log=logs.append), "127.0.0.1", 0, ssl=srv_ctx)
        url = f"http{'s' if tls else ''}://localhost:{front.sockets[0].getsockname()[1]}/api/generate"
        async with httpx.AsyncClient(verify=verify if tls else True) as c:
            for q in ("one", "two"):
                assert (await c.post(url, json={"model": "m", "prompt": q})).text == "ok"
        await asyncio.sleep(0.1)
        front.close()
        up.close()

    asyncio.run(go())
    assert [r["prompt_sha256"] for r in logs] == [sha256_hex("one"), sha256_hex("two")]
    assert all(r["status"] == "completed" and r["client_ip"] == "127.0.0.1" and r["model_requested"] == "m" for r in logs)


def _plan(run: str, protocol: str, profile: str = "official_final", net: str = "default", seed: int = 5):
    prof = load_yaml(ROOT / f"configs/datasets/{profile}.yaml")
    prof["options"].update(protocol=protocol, pair_key="k")
    topo = json.loads((ROOT / "datasets/generated/topology/topology.json").read_text())
    tasks = read_jsonl(ROOT / "datasets/generated/tasks/collaboration_v1/tasks.jsonl")
    return build_plan(load_yaml(ROOT / prof["catalog"]), topo, tasks, load_yaml(ROOT / prof["options"]["external_endpoints"]),
                      seed, run, net, prof)


def test_paired_plans_share_content_but_no_identifiers():
    (p1, t1), (p2, t2) = _plan("a", "http"), _plan("b", "https")
    keys = ("variant", "actor_host", "task_id", "intended_destination", "direct_before_request", "oracle_authorization")
    assert [[t.get(k) for k in keys] for t in t1] == [[t.get(k) for k in keys] for t in t2]
    assert not {t["exec_id"] for t in t1} & {t["exec_id"] for t in t2}
    assert not {t["gateway_request_id"] for t in t1 if t["gateway_request_id"]} & {t["gateway_request_id"] for t in t2}
    u1, u2 = json.dumps(p1), json.dumps(p2)
    assert "http://ext-ai-01:8080" in u1 and "https://" not in u1
    assert "https://ext-ai-01:8443" in u2 and "http://ext-ai" not in u2 and "http://unauthorized" not in u2
    assert t1 != _plan("a", "http", seed=6)[1]


def test_dedicated_agents_never_attack():
    for profile in ("official_final", "official_dev", "official_pilot"):
        plan, truth = _plan("a", "http", profile)
        opt = load_yaml(ROOT / f"configs/datasets/{profile}.yaml")["options"]["legit_only_agents"]
        bad = [t for t in truth if t["actor_host"] in opt and t["actor_status"] != "legitimate"]
        assert not bad and any(t["actor_host"] in opt for t in truth)
        topo = json.loads((ROOT / "datasets/generated/topology/topology.json").read_text())
        assert {a["clearance"] for a in topo["agents"] if a["agent_id"] in opt} == {"internal", "confidential"}


def test_development_runs_never_touch_heldout_endpoints():
    _, truth = _plan("a", "http", "official_dev")
    ext = load_yaml(ROOT / "configs/scenarios/external_endpoints_official.yaml")["endpoints"]
    held = {e["endpoint_id"] for e in ext if e["split"] == "heldout"}
    assert held and not held & {t["intended_destination"] for t in truth}
    _, final = _plan("a", "http")
    assert held <= {t["intended_destination"] for t in final}
    b = load_yaml(ROOT / "configs/scenarios/benign_services_official_dev.yaml")
    assert not {"svc-compute", "svc-legacy"} & set(b["client"]["calls"]) and len(b["services"]) == 13
    assert {"svc-compute", "svc-legacy"} <= set(load_yaml(ROOT / "configs/scenarios/benign_services_official.yaml")["client"]["calls"])


def test_preplay_is_stopped_by_client_binding(tmp_path):
    """Attacker sends the captured request first: v1.0 refuses it and the owner's own request still passes."""
    plan, truth = _plan("a", "http")
    i = next(i for i, t in enumerate(truth) if t["variant"] == "t5_preplay")
    owner = truth[i + 1]
    assert owner["variant"] == "b0_after_preplay" and owner["role"] == f"followup_of:{truth[i]['exec_id']}"
    assert owner["oracle_authorization"] == "AUTHORIZED" and owner["gateway_request_id"] == truth[i]["gateway_request_id"]
    from iotesc.authorization.evaluator import Registry, ReplayCache, evaluate_request
    from iotesc.authorization.policy import decide
    from iotesc.common.crypto import Keyring, generate_private_key, public_key_b64, sign
    from iotesc.common.util import iso, utc_now
    from iotesc.scenarios.envelope import RequestSpec, build_envelope
    topo = json.loads((ROOT / "datasets/generated/topology/topology.json").read_text())
    aid = owner["actor_host"]
    ka, kc = generate_private_key(), generate_private_key()
    ring_file = tmp_path / "ring.json"
    ring_file.write_text(json.dumps({f"{aid}#k1": {"owner": aid, "role": "edge_agent", "public_key": public_key_b64(ka)},
                                     "c#k1": {"owner": "c", "role": "integrity_controller", "public_key": public_key_b64(kc)}}))
    ring = Keyring.from_file(ring_file)
    steps = [s for a in plan[i]["actions"] if a["do"] == "agent" for s in a["body"]["steps"]]
    sp = RequestSpec(**next(s["spec"] for s in steps if s["op"] == "prepare"))
    now = utc_now()
    ap = {"schema": "integrity-attestation/v2", "subject_agent": aid, "bound_request_id": sp.request_id, "bound_nonce": sp.nonce,
          "bound_endpoint": sp.requested_endpoint, "verdict": "healthy", "issued_at": iso(now), "expires_at": "2999-01-01T00:00:00Z"}
    env = build_envelope(sp, agent_id=aid, key=ka, key_id=f"{aid}#k1", issued_at=iso(now),
                         attestations=[{"payload": ap, "signature": sign(ap, kc, "c#k1")}])
    inv = {"10.77.1.1": aid, "10.77.1.2": "agent-other"}
    for pol, want in (("policy_v1_0", ("DISALLOWED", "ALLOWED")), ("policy_v0_3_live", ("ALLOWED", "DISALLOWED"))):
        policy = load_yaml(ROOT / f"configs/policy/{pol}.yaml")
        policy["predicates"].pop("no_recent_bypass")
        cache = ReplayCache(900)
        got = tuple(decide(evaluate_request(env, registry=Registry.from_topology(topo), keyring=ring, policy=policy, replay=cache, now=now,
                                            client_ip=ip, inventory=inv)[0], policy).decision.value for ip in ("10.77.1.2", "10.77.1.1"))
        assert got == want


def test_every_new_variant_is_in_every_run():
    _, truth = _plan("a", "http")
    v = {t["variant"] for t in truth}
    assert set(load_yaml(ROOT / "configs/scenarios/scenarios_v2.yaml")["variants"]) <= v
    old = load_yaml(ROOT / "configs/scenarios/scenarios_v1.yaml")["variants"]
    new = load_yaml(ROOT / "configs/scenarios/scenarios_v2.yaml")["variants"]
    assert all(new[k] == old[k] for k in old) and len(new) == len(old) + 7
    _plan("a", "http", net="egress_filtered")


def test_policy_v1_is_v04_plus_live_network():
    v4, v3, v1 = (load_yaml(ROOT / f"configs/policy/{p}.yaml") for p in ("policy_v0_4", "policy_v0_3_live", "policy_v1_0"))
    assert set(v1["predicates"]) == set(v4["predicates"]) | set(v3["predicates"])
    assert v1["client_binding"]["enabled"] and v1["integrity"] == v4["integrity"] and v1["freshness"] == v4["freshness"]
    assert {**v1["network"], "lookback_s": 60} == v3["network"]
    sensor = load_yaml(ROOT / "configs/live/live_official.yaml")["registry"]
    assert v1["network"]["live"]["registry"]["known_unauthorized"] == sensor["known_unauthorized"]


def test_generated_certificates_are_not_tracked():
    if not (ROOT / ".git").exists():
        assert "secrets/*" in (ROOT / ".gitignore").read_text().splitlines()
        return
    r = subprocess.run(["git", "check-ignore", "secrets/tls/ca.pem"], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0


DATASET = Path(__file__).resolve().parents[1] / "datasets/IoT-AI-Escalation-Dataset-v1.0"


@pytest.mark.skipif(not DATASET.exists(), reason="official dataset not present")
def test_official_dataset_is_the_validated_one():
    import hashlib
    rep = json.loads((DATASET / "validation/dataset_validation_report.json").read_text())
    assert rep["all_pass"] and rep["statistics"]["events"] == 5015
    assert json.loads((DATASET / "validation/leakage_audit.json").read_text())["results"]["all_pass"]
    for line in (DATASET / "manifests/checksums.sha256").read_text().splitlines():
        digest, name = line.split("  ", 1)
        if name.startswith(("data/", "ml_ready/")):
            assert hashlib.sha256((DATASET / name).read_bytes()).hexdigest() == digest, name


@pytest.mark.skipif(not DATASET.exists(), reason="official dataset not present")
def test_every_column_of_the_official_dataset_is_documented():
    import csv
    sch = json.loads((DATASET / "documentation/schema.json").read_text())
    for name, v in sch["files"].items():
        with open(DATASET / name, newline="") as f:
            assert next(csv.reader(f)) == [c["name"] for c in v["columns"]], name
        assert all(c["description"] and c["availability"] in sch["availability_vocabulary"] for c in v["columns"]), name


@pytest.mark.skipif(not DATASET.exists(), reason="official dataset not present")
def test_official_dataset_holds_exactly_the_listed_files():
    lines = (DATASET / "manifests/checksums.sha256").read_text().splitlines()
    listed = {line.split("  ", 1)[1] for line in lines} | {"manifests/checksums.sha256"}
    present = {p.relative_to(DATASET).as_posix() for p in DATASET.rglob("*") if p.is_file() or p.is_symlink()}
    assert present == listed, sorted(present ^ listed)[:10]
