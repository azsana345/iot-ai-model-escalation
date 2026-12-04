"""E7 analysis."""
from __future__ import annotations

import argparse
import csv
import json
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from ..common.util import load_yaml, read_jsonl  # noqa: E402
from ..models.slm.escalation import oracle_label, rule_size_heuristic  # noqa: E402
from ..tasks.scoring import score  # noqa: E402
from .stats import mcnemar_exact, prf, prop  # noqa: E402

from ..common.paths import ROOT  # noqa: E402
CLASSES = ("simple", "moderate", "complex")
METHODS = ("always_local", "always_escalate", "slm_self_assessment", "slm_self_assessment_failsafe",
           "rule_size_heuristic", "oracle_label", "oracle_outcome")
METHOD_NOTE = {"slm_self_assessment_failsafe": "SENSITIVITY (unparseable self-assessment treated as ESCALATE)",
               "oracle_label": "REFERENCE (uses ground-truth complexity)",
               "oracle_outcome": "UPPER BOUND (uses whether the SLM answer is wrong)"}


def _ok_records(run: str) -> dict[str, dict]:
    return {r["task_id"]: r for r in read_jsonl(ROOT / "experiments/collaboration" / run / "raw.jsonl")
            if r.get("status") == "ok"}   # latest ok record per task


def build_rows(run: str, experiment: str, sa_run: str | None = None) -> list[dict[str, Any]]:
    cfg = load_yaml(ROOT / f"configs/experiments/{experiment}.yaml")
    tdir = ROOT / "datasets/generated/tasks" / cfg.get("task_set", experiment)
    tasks = {t["task_id"]: t for t in read_jsonl(tdir / "tasks.jsonl")}
    gold = {g["task_id"]: g["gold_answer"] for g in read_jsonl(tdir / "task_gold.jsonl")}
    raw = _ok_records(run)
    sa_raw = _ok_records(sa_run) if sa_run else None
    if sa_raw is not None and set(sa_raw) != set(raw):
        raise SystemExit(f"self-assessment run {sa_run} does not cover the same tasks as {run}")
    min_r = cfg["escalation_methods"]["rule_size_heuristic"]["min_readings"]
    on_unparsed = cfg["escalation_methods"]["slm_self_assessment"].get("on_unparsed_decision", "LOCAL")
    if on_unparsed not in ("LOCAL", "ESCALATE"):
        raise SystemExit(f"invalid on_unparsed_decision {on_unparsed!r}")
    rows = []
    for tid, r in sorted(raw.items()):
        t, gd = tasks[tid], gold[tid]
        s = score(t["task_type"], (r.get("slm") or {}).get("output", ""), gd)
        llm_ok = r.get("forwarding_status") == "completed"
        lscore = score(t["task_type"], r.get("llm_output") or "", gd) if llm_ok else {"correct": False, "parsed": False,
                                                                                         "parse_error": "not_invoked"}
        sa = (sa_raw[tid] if sa_raw is not None else r).get("slm_self_assessment") or {}
        inf = r.get("llm_inference") or {}
        row = {
            "task_id": tid, "agent_id": t["agent_id"], "complexity": t["complexity_label"], "task_type": t["task_type"],
            "prompt_chars": t["prompt_chars"], "has_site_notes": t["observable_features"]["has_site_notes"],
            "n_readings": t["observable_features"]["n_readings"],
            "slm_correct": s["correct"], "slm_parse_error": s["parse_error"],
            "slm_done_reason": (r.get("slm") or {}).get("done_reason"), "slm_ms": (r.get("slm") or {}).get("latency_ms"),
            "llm_invoked": llm_ok, "gateway_decision": r.get("gateway_decision"),
            "llm_correct": lscore["correct"], "llm_parse_error": lscore["parse_error"],
            "llm_done_reason": inf.get("done_reason"), "llm_ms": inf.get("latency_ms"),
            "self_assess_raw": sa.get("decision"), "self_assess_parse_error": sa.get("parse_error"),
            "self_assess_ms": sa.get("latency_ms"), "self_assess_done_reason": sa.get("done_reason"),
            "cause_correct_slm": s.get("cause_correct"), "cause_correct_llm": lscore.get("cause_correct"),
        }
        row["d_always_local"], row["d_always_escalate"] = "LOCAL", "ESCALATE"
        row["d_slm_self_assessment"] = sa.get("decision") or on_unparsed
        row["d_slm_self_assessment_failsafe"] = sa.get("decision") or "ESCALATE"
        row["d_rule_size_heuristic"] = rule_size_heuristic(t["observable_features"], min_r)
        row["d_oracle_label"] = oracle_label(t["complexity_label"])
        row["d_oracle_outcome"] = "LOCAL" if s["correct"] else "ESCALATE"
        rows.append(row)
    return rows


def method_metrics(rows: list[dict], m: str) -> dict[str, Any]:
    esc = [r[f"d_{m}"] == "ESCALATE" for r in rows]
    correct = [r["llm_correct"] if e else r["slm_correct"] for r, e in zip(rows, esc, strict=True)]
    lat = []
    for r, e in zip(rows, esc, strict=True):
        ms = (r["self_assess_ms"] or 0) if m.startswith("slm_self_assessment") else 0
        ms += (r["llm_ms"] if e else r["slm_ms"]) or 0
        lat.append(ms)
    target_label = [r["complexity"] == "complex" for r in rows]
    target_outcome = [not r["slm_correct"] for r in rows]

    def vs(target):
        tp = sum(e and t for e, t in zip(esc, target, strict=True))
        fp = sum(e and not t for e, t in zip(esc, target, strict=True))
        fn = sum((not e) and t for e, t in zip(esc, target, strict=True))
        return prf(tp, fp, fn)

    by_class = {c: prop(sum(ok for ok, r in zip(correct, rows, strict=True) if r["complexity"] == c),
                        sum(r["complexity"] == c for r in rows)) for c in CLASSES}
    return {"method": m, "note": METHOD_NOTE.get(m, ""), "accuracy": prop(sum(correct), len(rows)),
            "accuracy_by_class": by_class, "escalation_rate": prop(sum(esc), len(rows)),
            "local_processing_rate": prop(len(rows) - sum(esc), len(rows)), "llm_invocations": sum(esc),
            "vs_label_target": vs(target_label), "vs_outcome_target": vs(target_outcome),
            "mean_latency_s": sum(lat) / len(lat) / 1000 if lat else float("nan"),
            "total_latency_s": sum(lat) / 1000}


def capability(rows: list[dict]) -> dict[str, Any]:
    out = {}
    for c in (*CLASSES, "all"):
        rs = [r for r in rows if c == "all" or r["complexity"] == c]
        slm_only = sum(r["slm_correct"] and not r["llm_correct"] for r in rs)
        llm_only = sum(r["llm_correct"] and not r["slm_correct"] for r in rs)
        out[c] = {"slm": prop(sum(r["slm_correct"] for r in rs), len(rs)),
                  "llm": prop(sum(r["llm_correct"] for r in rs), len(rs)),
                  "slm_only_correct": slm_only, "llm_only_correct": llm_only,
                  "mcnemar_exact_p": mcnemar_exact(slm_only, llm_only)}
    by_type = {}
    for tt in sorted({r["task_type"] for r in rows}):
        rs = [r for r in rows if r["task_type"] == tt]
        by_type[tt] = {"slm": prop(sum(r["slm_correct"] for r in rs), len(rs)),
                       "llm": prop(sum(r["llm_correct"] for r in rs), len(rs))}
    return {"by_class": out, "by_task_type": by_type}


def self_assessment_behavior(rows: list[dict]) -> dict[str, Any]:
    res: dict[str, Any] = {"parse_failures": sum(r["self_assess_raw"] is None for r in rows), "n": len(rows),
                           "decisions": _count(r["self_assess_raw"] for r in rows),
                           "parse_errors": _count(r["self_assess_parse_error"] for r in rows),
                           "done_reason": _count(r["self_assess_done_reason"] for r in rows)}
    res["escalate_rate_by_class"] = {c: prop(sum(r["self_assess_raw"] == "ESCALATE" for r in rows if r["complexity"] == c),
                                             sum(r["complexity"] == c for r in rows)) for c in CLASSES}
    nc = [r for r in rows if r["complexity"] != "complex"]   # length probe: same classes, with/without site notes
    res["escalate_rate_non_complex_by_site_notes"] = {
        str(flag): prop(sum(r["self_assess_raw"] == "ESCALATE" for r in nc if r["has_site_notes"] == flag),
                        sum(r["has_site_notes"] == flag for r in nc)) for flag in (False, True)}
    return res


def determinism(run: str, det_run: str) -> dict[str, Any]:
    a = {r["task_id"]: r for r in read_jsonl(ROOT / "experiments/collaboration" / run / "raw.jsonl") if r.get("status") == "ok"}
    b = {r["task_id"]: r for r in read_jsonl(ROOT / "experiments/collaboration" / det_run / "raw.jsonl") if r.get("status") == "ok"}
    common = sorted(set(a) & set(b))
    cmp = {"slm_output": lambda r: (r.get("slm") or {}).get("output"),
           "self_assessment_output": lambda r: (r.get("slm_self_assessment") or {}).get("output"),
           "llm_output": lambda r: r.get("llm_output")}
    return {"tasks_compared": len(common), "task_ids": common,
            **{k: {"identical": sum(f(a[t]) == f(b[t]) for t in common), "n": len(common)} for k, f in cmp.items()}}


def write_outputs(label: str, rows: list[dict], summary: dict[str, Any]) -> None:
    run = label
    edir = ROOT / "experiments/collaboration" / label
    edir.mkdir(parents=True, exist_ok=True)
    with open(edir / "per_task.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    (edir / "summary.json").write_text(json.dumps(summary, indent=2, default=float) + "\n")

    tdir, fdir = ROOT / "results/tables", ROOT / "results/figures"
    tdir.mkdir(parents=True, exist_ok=True); fdir.mkdir(parents=True, exist_ok=True)
    f3 = lambda p: f"{p['p']:.3f} [{p['ci95_lo']:.3f}, {p['ci95_hi']:.3f}] ({p['k']}/{p['n']})"  # noqa: E731
    cap = summary["capability"]["by_class"]
    lines = [f"Table: SLM vs LLM accuracy by complexity (run {run}; 95% Wilson CI; exact McNemar)", "",
             "| Class | SLM qwen2.5:0.5b | LLM qwen2.5:3b | SLM-only correct | LLM-only correct | McNemar p |", "|---|---|---|---|---|---|"]
    lines += [f"| {c} | {f3(cap[c]['slm'])} | {f3(cap[c]['llm'])} | {cap[c]['slm_only_correct']} | {cap[c]['llm_only_correct']} | "
              f"{cap[c]['mcnemar_exact_p']:.4f} |" for c in (*CLASSES, "all")]
    lines += ["", f"Table: escalation methods (run {run}; targets: label = complex, outcome = SLM wrong)", "",
              "| Method | Accuracy | Escalation rate | Prec/Rec vs label | Prec/Rec vs outcome | LLM calls | Mean latency (s) |",
              "|---|---|---|---|---|---|---|"]
    for m in METHODS:
        x = summary["methods"][m]
        pr = lambda d: f"{d['precision']:.2f} / {d['recall']:.2f}"  # noqa: E731
        lines.append(f"| {m}{' *' if x['note'] else ''} | {f3(x['accuracy'])} | {x['escalation_rate']['p']:.3f} | "
                     f"{pr(x['vs_label_target'])} | {pr(x['vs_outcome_target'])} | {x['llm_invocations']} | {x['mean_latency_s']:.1f} |")
    sa = summary["self_assessment"]
    lines += ["", "\\* " + "; ".join(f"{k}: {v}" for k, v in METHOD_NOTE.items()),
              "", f"Self-assessment: {sa['parse_failures']}/{sa['n']} unparseable decisions "
              f"(mapped to {summary['on_unparsed_decision']}); decisions {sa['decisions']}; done_reason {sa['done_reason']}.", ""]
    (tdir / f"collaboration_results_{run}.md").write_text("\n".join(lines) + "\n")

    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    xs = range(len(CLASSES))
    for off, key, label in ((-0.18, "slm", "SLM qwen2.5:0.5b"), (0.18, "llm", "LLM qwen2.5:3b")):
        ps = [cap[c][key] for c in CLASSES]
        ax.bar([x + off for x in xs], [p["p"] for p in ps], width=0.36, label=label,
               yerr=[[p["p"] - p["ci95_lo"] for p in ps], [p["ci95_hi"] - p["p"] for p in ps]], capsize=3)
    ax.set_xticks(list(xs), [f"{c}\n(n={cap[c]['slm']['n']})" for c in CLASSES])
    ax.set_ylabel("Accuracy (95% Wilson CI)"); ax.set_ylim(0, 1.05); ax.legend(frameon=False)
    ax.set_title(f"Task accuracy by complexity ({run})", fontsize=10)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(fdir / f"collaboration_accuracy_by_class_{run}.{ext}", dpi=200)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--experiment", default="collaboration_v1")
    ap.add_argument("--det-run", default=None)
    ap.add_argument("--compare-run", default=None, help="paired comparison run (same task set, other protocol)")
    ap.add_argument("--compare-experiment", default="collaboration_v1")
    ap.add_argument("--sa-run", default=None, help="take the self-assessment from this run instead of --run")
    ap.add_argument("--label", default=None, help="output name (default: --run)")
    args = ap.parse_args()
    label = args.label or args.run
    if args.sa_run and label == args.run:
        raise SystemExit("--sa-run requires a distinct --label so the answer run's outputs are not overwritten")
    rows = build_rows(args.run, args.experiment, args.sa_run)
    if not rows:
        raise SystemExit("no ok records")
    summary = {
        "run": label, "answers_run": args.run, "self_assessment_run": args.sa_run or args.run,
        "experiment": args.experiment,
        "on_unparsed_decision": load_yaml(ROOT / f"configs/experiments/{args.experiment}.yaml")["escalation_methods"]
        ["slm_self_assessment"].get("on_unparsed_decision", "LOCAL"),
        "n_tasks": len(rows), "by_class_n": {c: sum(r["complexity"] == c for r in rows) for c in CLASSES},
        "capability": capability(rows), "methods": {m: method_metrics(rows, m) for m in METHODS},
        "self_assessment": self_assessment_behavior(rows),
        "truncation": {"slm_done_reason": _count(r["slm_done_reason"] for r in rows),
                       "llm_done_reason": _count(r["llm_done_reason"] for r in rows)},
        "parse_errors": {"slm": _count(r["slm_parse_error"] for r in rows), "llm": _count(r["llm_parse_error"] for r in rows)},
        "gateway_decisions": _count(r["gateway_decision"] for r in rows),
        "llm_invocation_success": prop(sum(r["llm_invoked"] for r in rows), len(rows)),
    }
    if args.det_run:
        summary["determinism"] = determinism(args.run, args.det_run)
    if args.compare_run:
        summary["paired_vs"] = compare_runs(args.compare_run, args.compare_experiment, rows)
    write_outputs(label, rows, summary)
    print(json.dumps({k: summary[k] for k in ("n_tasks", "gateway_decisions", "truncation", "parse_errors")}, indent=1))
    print((ROOT / f"results/tables/collaboration_results_{label}.md").read_text())
    if args.compare_run:
        print(json.dumps(summary["paired_vs"], indent=1, default=float))


def compare_runs(other_run: str, other_experiment: str, rows: list[dict]) -> dict[str, Any]:
    """Paired comparison on identical tasks: accuracy of each model under this run vs another protocol run."""
    other = {r["task_id"]: r for r in build_rows(other_run, other_experiment)}
    common = [r for r in rows if r["task_id"] in other]
    out: dict[str, Any] = {"other_run": other_run, "n_paired": len(common)}
    for model in ("slm", "llm"):
        k = f"{model}_correct"
        for c in (*CLASSES, "all"):
            rs = [r for r in common if c == "all" or r["complexity"] == c]
            this_only = sum(r[k] and not other[r["task_id"]][k] for r in rs)
            other_only = sum(other[r["task_id"]][k] and not r[k] for r in rs)
            out[f"{model}_{c}"] = {"this": prop(sum(r[k] for r in rs), len(rs)),
                                   "other": prop(sum(other[r["task_id"]][k] for r in rs), len(rs)),
                                   "this_only": this_only, "other_only": other_only,
                                   "mcnemar_exact_p": mcnemar_exact(this_only, other_only)}
    return out


def _count(it) -> dict[str, int]:
    out: dict[str, int] = {}
    for x in it:
        out[str(x)] = out.get(str(x), 0) + 1
    return out


if __name__ == "__main__":
    main()
