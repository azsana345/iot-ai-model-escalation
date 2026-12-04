"""Execute a Phase 3 scenario plan on the live testbed."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import httpx

from ..common.util import JsonlWriter, env, file_sha256, iso, load_yaml, parse_iso, read_jsonl, read_secret, utc_now

BASE = Path("/app/experiments/scenarios")
CTRL = "http://integrity-controller:8000"


def first_gateway(result: dict[str, Any]) -> dict[str, Any] | None:
    return next((s for s in result.get("steps", []) if s["op"] in ("gateway", "replay")), None)


def resolve(obj: Any, done: dict[str, dict], captures: dict[str, dict]) -> Any:
    """Replace {"$ref": [source, field]} with data from an earlier execution or an earlier capture in this one."""
    if isinstance(obj, dict):
        if set(obj) == {"$ref"}:
            src, fld = obj["$ref"]
            if fld == "prepared":              # a signed request the victim has not sent yet
                caps = captures if src in captures else done[src]["captures"]
                return next(s["envelope"] for s in caps["prep"]["steps"] if s["op"] == "prepare")
            res = captures[src] if src in captures else done[src]["captures"]["main"]
            if fld == "envelope":
                g = first_gateway(res)
                if g is None:
                    raise ValueError(f"{src} has no gateway envelope")
                return g["envelope"]
            if fld == "attestations":
                g = first_gateway(res)
                return list(g["envelope"]["evidence"]["integrity"]) if g else []
            if fld == "attestation":
                att = next((s.get("attestation") for s in res["steps"] if s["op"] == "attest"), None)
                return [att] if att else []
            raise ValueError(f"unknown ref field {fld!r}")
        return {k: resolve(v, done, captures) for k, v in obj.items()}
    if isinstance(obj, list):
        return [resolve(v, done, captures) for v in obj]
    return obj


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", required=True)
    args = ap.parse_args()
    rdir = BASE / args.run_name
    plan = read_jsonl(rdir / "plan.jsonl")
    if not plan:
        raise SystemExit(f"no plan at {rdir}/plan.jsonl")
    net_running = env("NETWORK_VARIANT", "default")
    manifest = json.loads((rdir / "plan_manifest.json").read_text())
    if manifest["network_variant"] != net_running:
        raise SystemExit(f"plan is for network variant {manifest['network_variant']!r}, testbed runs {net_running!r}")

    log = JsonlWriter(rdir / "executions.jsonl")
    prior = read_jsonl(log.path)
    started = {r["exec_id"] for r in prior if r["record_type"] == "exec_started"}
    done = {r["exec_id"]: r for r in prior if r["record_type"] == "exec_finished"}
    if broken := started - set(done):
        raise SystemExit(f"executions started but not finished: {sorted(broken)}; use a new --run-name")

    cmd_h = {"Authorization": f"Bearer {read_secret(env('CMD_TOKEN_PATH'))}"}
    adm_h = {"Authorization": f"Bearer {read_secret(env('ADMIN_TOKEN_PATH'))}"}
    c = httpx.Client(timeout=httpx.Timeout(1200.0, connect=10.0))
    agents = sorted({a["agent"] for it in plan for a in it["actions"] if a["do"] == "agent"})
    for host in [*agents, "integrity-controller", "iot-simulator"]:
        for _ in range(60):
            try:
                if c.get(f"http://{host}:8000/health").status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            time.sleep(1)
        else:
            raise SystemExit(f"{host} not healthy")

    def set_mode(agent: str, mode: str) -> None:
        r = c.post(f"{CTRL}/admin/measurement", json={"agent_id": agent, "mode": mode}, headers=adm_h)
        r.raise_for_status()

    todo = [it for it in plan if it["exec_id"] not in done]
    print(f"[scen] {args.run_name} ({net_running}): {len(plan)} executions, {len(done)} done, {len(todo)} to run", flush=True)
    benign = load_benign(manifest)
    if benign:
        for a in agents:
            r = c.post(f"http://{a}:8000/cmd/benign", headers=cmd_h,
                       json={"action": "start", "seed": manifest["seed"], "run": args.run_name, "config": benign})
            r.raise_for_status()
        log.write({"record_type": "benign_started", "at": iso(utc_now()), "agents": agents,
                   "config": manifest["benign_egress"]})
        print(f"[scen] benign egress traffic started on {len(agents)} agents", flush=True)
    try:
        run_executions(todo, done, log, c, cmd_h, set_mode)
    finally:
        if benign:
            stats = {}
            for a in agents:
                try:
                    stats[a] = c.post(f"http://{a}:8000/cmd/benign", json={"action": "stop"}, headers=cmd_h).json()["stats"]
                except (httpx.HTTPError, KeyError, ValueError) as exc:
                    stats[a] = {"stop_error": type(exc).__name__}
            log.write({"record_type": "benign_stopped", "at": iso(utc_now()), "stats": stats})
            print(f"[scen] benign egress traffic stopped: {sum(n for s in stats.values() for n in s.values() if isinstance(n, int))} "
                  "calls", flush=True)
    print(f"[scen] finished {args.run_name}: {len(done)} executions", flush=True)


def load_benign(manifest: dict[str, Any]) -> dict[str, Any] | None:
    """Benign egress config named by the plan manifest (dataset v2), checked against its recorded hash."""
    spec = manifest.get("benign_egress")
    if not spec:
        return None
    path = Path("/app") / spec["config"]
    if file_sha256(path) != spec["sha256"]:
        raise SystemExit(f"{spec['config']} changed since the plan was made (sha256 mismatch)")
    cfg = load_yaml(path)
    if manifest.get("protocol") == "https":
        cfg["base_url"] = "https://{}:8443"
    return cfg


def run_executions(todo: list[dict], done: dict[str, dict], log: JsonlWriter, c: httpx.Client,
                   cmd_h: dict[str, str], set_mode) -> None:
    for k, item in enumerate(todo, 1):
        eid = item["exec_id"]
        log.write({"record_type": "exec_started", "exec_id": eid, "order": item["order"], "at": iso(utc_now())})
        touched: set[str] = set()
        captures: dict[str, dict] = {}
        trace: list[dict[str, Any]] = []
        status = "ok"
        t0 = time.perf_counter()
        try:
            for act in item["actions"]:
                if act["do"] == "controller":
                    set_mode(act["agent"], act["mode"])
                    touched.add(act["agent"])
                    trace.append({"do": "controller", "agent": act["agent"], "mode": act["mode"], "at": iso(utc_now())})
                elif act["do"] == "emit":   # background device activity (layer B); delivered to agents over edge
                    r = c.post("http://iot-simulator:8000/emit", json={"rounds": act["rounds"]}, headers=cmd_h)
                    r.raise_for_status()
                    trace.append({"do": "emit", "rounds": act["rounds"], "emitted": r.json().get("emitted")})
                elif act["do"] == "sleep":
                    time.sleep(act["seconds"])
                    trace.append({"do": "sleep", "seconds": act["seconds"]})
                elif act["do"] == "wait_since":
                    since = parse_iso(done[act["exec"]]["finished_at"])
                    wait = act["seconds"] - (utc_now() - since).total_seconds()
                    if wait > 0:
                        time.sleep(wait)
                    trace.append({"do": "wait_since", "exec": act["exec"], "waited_s": round(max(wait, 0), 3)})
                elif act["do"] == "agent":
                    body = resolve(act["body"], done, captures)
                    r = c.post(f"http://{act['agent']}:8000/cmd/scenario", json=body, headers=cmd_h)
                    r.raise_for_status()
                    captures[act["capture"]] = r.json()
                    trace.append({"do": "agent", "agent": act["agent"], "capture": act["capture"], "http_status": r.status_code})
                else:
                    raise ValueError(f"unknown action {act['do']!r}")
        except (httpx.HTTPError, ValueError, KeyError) as exc:
            status = "error"
            trace.append({"error": f"{type(exc).__name__}: {exc}"[:500]})
        finally:
            for a in touched:
                try:
                    set_mode(a, "healthy")
                except httpx.HTTPError as exc:
                    trace.append({"reset_error": f"{a}: {type(exc).__name__}"})
                    status = "error"
        rec = {"record_type": "exec_finished", "exec_id": eid, "order": item["order"], "status": status,
               "finished_at": iso(utc_now()), "wall_ms": round((time.perf_counter() - t0) * 1000, 1),
               "trace": trace, "captures": captures}
        log.write(rec)
        done[eid] = rec
        g = first_gateway(captures.get("main", {})) if captures else None
        dec = (g or {}).get("gateway", {}).get("decision") if g else "NONE"
        print(f"[scen] {k}/{len(todo)} {eid} {status} decision={dec} wall={rec['wall_ms'] / 1000:.1f}s", flush=True)
        if status != "ok":
            raise SystemExit(f"execution {eid} failed; see executions.jsonl")


if __name__ == "__main__":
    main()
