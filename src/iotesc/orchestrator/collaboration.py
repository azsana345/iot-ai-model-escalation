"""E7 collaboration run."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import httpx

from ..common.util import JsonlWriter, env, iso, load_yaml, read_jsonl, read_secret, utc_now
from ..tasks.render import render

TASKS = Path("/app/tasks")
OUT = Path("/app/experiments/collaboration")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--experiment", default="collaboration_v1")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--only", default=None, help="comma-separated task ids")
    ap.add_argument("--self-assess-only", action="store_true", help="run only the SLM self-assessment call")
    args = ap.parse_args()

    exp_cfg = load_yaml(f"/app/configs/experiments/{args.experiment}.yaml")
    task_set = exp_cfg.get("task_set", args.experiment)
    protocol = (exp_cfg.get("decoding") or {}).get("protocol", "schema")
    sa_protocol = (exp_cfg.get("decoding") or {}).get("self_assessment_protocol", protocol)
    sa_only = args.self_assess_only
    tasks_path = TASKS / task_set / "tasks.jsonl"
    tasks = read_jsonl(tasks_path)
    if args.only:
        wanted = set(args.only.split(","))
        tasks = [t for t in tasks if t["task_id"] in wanted]
    if args.limit:
        tasks = tasks[:args.limit]
    out_dir = OUT / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = JsonlWriter(out_dir / "raw.jsonl")
    done = {r["task_id"] for r in read_jsonl(raw.path) if r.get("status") == "ok"}

    manifest_path = out_dir / "manifest.json"
    if not manifest_path.exists():
        manifest_path.write_text(json.dumps({
            "run_name": args.run_name, "experiment": args.experiment, "created_at": iso(utc_now()),
            "task_set": task_set, "decoding_protocol": protocol, "self_assessment_protocol": sa_protocol,
            "mode": "self_assess_only" if sa_only else "full",
            "tasks_sha256": sha(tasks_path),
            "task_provenance": json.loads((TASKS / task_set / "provenance.json").read_text()),
            "experiment_config_sha256": sha(Path(f"/app/configs/experiments/{args.experiment}.yaml")),
            "global_config_sha256": sha(Path("/app/configs/experiments/global.yaml")),
            "models_lock_sha256": sha(Path("/app/configs/models.lock.json")),
            "policy_sha256": sha(Path("/app/configs/policy/policy_v0.yaml")),
            "selection": {"only": args.only, "limit": args.limit},
            "note": ("self-assessment only: no SLM answer, no gateway request" if sa_only else
                     "full-information profiling: every task answered by SLM locally and by the approved LLM via the gateway"),
        }, indent=2) + "\n")

    h = {"Authorization": f"Bearer {read_secret(env('CMD_TOKEN_PATH'))}"}
    c = httpx.Client(timeout=httpx.Timeout(1200.0, connect=10.0))
    todo = [t for t in tasks if t["task_id"] not in done]
    print(f"[collab] {args.run_name}: {len(tasks)} selected, {len(done)} already done, {len(todo)} to run", flush=True)
    for k, t in enumerate(todo, 1):
        prompt, fmt = render(t, protocol)
        cmd = {"task_id": t["task_id"], "request_id": f"{args.run_name}-{t['task_id']}", "device_id": t["device_id"],
               "prompt": prompt, "format": fmt, "decoding_protocol": protocol,
               "self_assess_protocol": sa_protocol, "self_assess_task_prompt": t["prompt"],
               "run_slm": not sa_only, "slm_self_assess": True, "escalate": not sa_only, "data_classification": "internal",
               "escalation_reason": "E7 capability profiling (full-information evaluation)"}
        t0 = time.perf_counter()
        rec = {"task_id": t["task_id"], "agent_id": t["agent_id"], "request_id": cmd["request_id"],
               "decoding_protocol": protocol, "self_assessment_protocol": sa_protocol, "submitted_at": iso(utc_now())}
        try:
            r = c.post(f"http://{t['agent_id']}:8000/cmd/run_task", json=cmd, headers=h)
            r.raise_for_status()
            res = r.json()
            esc = res.get("escalation") or {}
            gw = esc.get("gateway") or {}
            rec.update(status="ok", slm=res.get("slm"), slm_self_assessment=res.get("slm_self_assessment"),
                       gateway_decision=gw.get("decision"), gateway_reasons=gw.get("reasons"),
                       forwarding_status=gw.get("forwarding_status"), llm_output=gw.get("response"),
                       llm_inference=gw.get("inference"), gateway_roundtrip_ms=esc.get("gateway_roundtrip_ms"))
        except (httpx.HTTPError, ValueError) as exc:
            rec.update(status="error", error=f"{type(exc).__name__}: {exc}"[:500])
        rec["wall_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        rec["finished_at"] = iso(utc_now())
        raw.write(rec)
        print(f"[collab] {k}/{len(todo)} {t['task_id']} {t['complexity_label']:8} {rec['status']} "
              f"decision={rec.get('gateway_decision')} wall={rec['wall_ms'] / 1000:.1f}s", flush=True)
    n_ok = sum(r.get("status") == "ok" for r in read_jsonl(raw.path))
    print(f"[collab] finished: {n_ok} ok records in {out_dir}", flush=True)


if __name__ == "__main__":
    main()
