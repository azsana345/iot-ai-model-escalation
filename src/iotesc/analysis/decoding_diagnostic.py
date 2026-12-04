"""Decoding-condition diagnostic (not part of the authorization testbed)."""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import httpx

from ..common.util import JsonlWriter, load_yaml, read_jsonl
from ..tasks.render import DIAG_CONDITION, render
from ..tasks.scoring import score

OLLAMA = "http://127.0.0.1:11434"


def build(cond: str, task: dict) -> tuple[str, object]:
    protocol = {v: k for k, v in DIAG_CONDITION.items()}[cond]
    return render(task, protocol)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--types", default="threshold_check")
    ap.add_argument("--conditions", default="A_schema,B_json,C_json_cot")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    g = load_yaml("/app/configs/experiments/global.yaml")["models"]["inference"]
    opts = {"temperature": g["temperature"], "seed": g["seed"], "num_ctx": g["num_ctx"], "num_predict": g["max_tokens"]}
    tdir = Path("/app/tasks/collaboration_v1")
    types = set(args.types.split(","))
    tasks = [t for t in read_jsonl(tdir / "tasks.jsonl") if t["task_type"] in types]
    gold = {x["task_id"]: x["gold_answer"] for x in read_jsonl(tdir / "task_gold.jsonl")}
    c = httpx.Client(timeout=600)
    for _ in range(60):
        try:
            c.get(f"{OLLAMA}/api/version"); break
        except httpx.HTTPError:
            time.sleep(1)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    for cond in args.conditions.split(","):
        w = JsonlWriter(out / f"{args.model.replace(':', '_')}__{cond}.jsonl")
        done = {r["task_id"] for r in read_jsonl(w.path)}
        ok = 0
        for t in tasks:
            if t["task_id"] in done:
                continue
            prompt, fmt = build(cond, t)
            r = c.post(f"{OLLAMA}/api/generate", json={"model": args.model, "prompt": prompt, "format": fmt,
                                                        "stream": False, "options": opts}).json()
            s = score(t["task_type"], r.get("response", ""), gold[t["task_id"]])
            ok += s["correct"]
            w.write({"task_id": t["task_id"], "task_type": t["task_type"], "complexity": t["complexity_label"],
                     "condition": cond, "model": args.model, "output": r.get("response"),
                     "done_reason": r.get("done_reason"), "eval_count": r.get("eval_count"),
                     "total_duration_ns": r.get("total_duration"), **s})
        print(f"[diag] {args.model} {cond}: {ok}/{len(tasks) - len(done)} correct (new records)", flush=True)


if __name__ == "__main__":
    main()
