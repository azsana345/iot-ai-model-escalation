"""Is the detector learning AI traffic, or artifacts of our own services, endpoints and tasks?"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from ..common.util import file_sha256, load_yaml
from ..ml import detection as det
from ..ml.features import BEHAVIOURAL, exchanges, load_release
from ..ml.splits import agent_heldout, check_disjoint

from ..common.paths import ROOT  # noqa: E402
MODELS = ("gradient_boosting", "logistic_regression", "R1_registry_timing")
GROUPS = {"all behavioural": BEHAVIOURAL, "timing only": ["log_duration", "log_ttfr", "log_tail"],
          "sizes only": ["log_req_bytes", "log_resp_bytes", "log_resp_req_ratio"], "packets only": ["req_packets", "resp_packets"],
          "without timing": [c for c in BEHAVIOURAL if c not in ("log_duration", "log_ttfr", "log_tail")],
          "without sizes": [c for c in BEHAVIOURAL if c not in ("log_req_bytes", "log_resp_bytes", "log_resp_req_ratio")]}


def load(rel: Path) -> pd.DataFrame:
    r = load_release(rel)
    x = exchanges(r)
    x = x[x["path"] == "agent_egress"].reset_index(drop=True)
    tasks = pd.read_csv(rel / "tasks.csv", usecols=["run_id", "event_id", "task_id", "prompt_sha256"])
    x = x.merge(tasks, left_on=["run_id", "harness_event_id"], right_on=["run_id", "event_id"], how="left")
    x["flavor"] = x["dst_ip"].map(r["endpoints"].set_index("ip")["api_flavor"])
    x.loc[x["y_ai"] == 0, ["task_id", "prompt_sha256"]] = np.nan           # benign calls carry no task
    return x


def wilson(k: int, n: int) -> dict[str, Any]:
    from ..analysis.stats import wilson as wilson_ci
    lo, hi = wilson_ci(k, n)
    return {"k": int(k), "n": int(n), "p": round(k / n, 4) if n else None, "ci95": [round(lo, 4), round(hi, 4)] if n else None}


def rates(x: pd.DataFrame, pred: np.ndarray) -> dict[str, Any]:
    ai = (x["y_ai"] == 1).to_numpy()
    un = ((x["dst_unregistered"] == 1) & (x["y_ai"] == 0)).to_numpy()
    ext = ((x["dst_unregistered"] == 1) & (x["y_ai"] == 1)).to_numpy()
    return {"recall_ai": wilson(pred[ai].sum(), ai.sum()), "recall_unknown_ai": wilson(pred[ext].sum(), ext.sum()),
            "fpr_unregistered_benign": wilson(pred[un].sum(), un.sum())}


def fit_predict(tr: pd.DataFrame, te: pd.DataFrame, model: str, cols: list[str], p5: dict, seed: int = 0) -> np.ndarray:
    m = det.fit(model, tr, cols, seed, p5)
    return m.score(te, cols) >= p5["models"]["decision_threshold"]


def cv(x: pd.DataFrame, folds: list[tuple[np.ndarray, np.ndarray]], model: str, cols: list[str], p5: dict) -> dict[str, Any]:
    pred = np.zeros(len(x), bool)
    seen = np.zeros(len(x), bool)
    for tr, te in folds:
        pred[te] = fit_predict(x.iloc[tr], x.iloc[te], model, cols, p5)
        seen[te] = True
    return rates(x[seen], pred[seen])


def single_feature(x: pd.DataFrame) -> dict[str, float]:
    u = x[x["dst_unregistered"] == 1]
    y = u["y_ai"].to_numpy()
    out = {}
    for c in BEHAVIOURAL:
        a = roc_auc_score(y, u[c])
        out[c] = round(float(max(a, 1 - a)), 4)
    return out


def fingerprint(x: pd.DataFrame, folds: int) -> dict[str, Any]:
    """Endpoint identification from the same features, agents held out. High accuracy means services are recognisable."""
    from sklearn.ensemble import RandomForestClassifier
    out = {}
    for name, sel in (("AI endpoints", x["y_ai"] == 1), ("unregistered benign services", (x["y_ai"] == 0) & (x["dst_unregistered"] == 1))):
        z = x[sel].reset_index(drop=True)
        pred = np.empty(len(z), object)
        for _, tr, te in agent_heldout(z, folds):
            rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced", random_state=0, n_jobs=1)
            rf.fit(z.iloc[tr][BEHAVIOURAL].to_numpy(float), z.iloc[tr]["truth_endpoint"])
            pred[te] = rf.predict(z.iloc[te][BEHAVIOURAL].to_numpy(float))
        t = z["truth_endpoint"].to_numpy()
        rec = {e: round(float((pred[t == e] == e).mean()), 3) for e in sorted(set(t))}
        out[name] = {"classes": len(rec), "balanced_accuracy": round(float(np.mean(list(rec.values()))), 3),
                     "chance": round(1 / len(rec), 3), "recall_per_service": rec}
    return out


def prompts(x: pd.DataFrame, p5: dict) -> dict[str, Any]:
    ai = x["y_ai"] == 1
    out: dict[str, Any] = {"ai_exchanges": int(ai.sum()), "distinct_tasks": int(x.loc[ai, "task_id"].nunique()),
                           "distinct_prompts": int(x.loc[ai, "prompt_sha256"].nunique())}
    n = p5["splits"]["agent_heldout_folds"]
    folds = [(tr, te) for _, tr, te in agent_heldout(x, n)]
    shared = total = 0
    for tr, te in folds:
        seen = set(x.iloc[tr]["prompt_sha256"].dropna())
        q = x.iloc[te]["prompt_sha256"].dropna()
        shared, total = shared + int(q.isin(seen).sum()), total + len(q)
    out["agent_heldout_test_prompts_seen_in_training"] = wilson(shared, total)
    cut = x["t"].quantile(p5["splits"]["temporal_train_fraction"])
    q = x.loc[(x["t"] >= cut) & ai, "prompt_sha256"].dropna()
    out["temporal_test_prompts_seen_in_training"] = wilson(int(q.isin(set(x.loc[x["t"] < cut, "prompt_sha256"].dropna())).sum()), len(q))
    tasks = sorted(x.loc[ai, "task_id"].dropna().unique())
    agents = sorted(x["agent"].unique())
    tf = []
    for f in range(n):
        tt, ta = set(tasks[f::n]), set(agents[f::n])
        te = np.flatnonzero(((ai & x["task_id"].isin(tt)) | (~ai & x["agent"].isin(ta))).to_numpy())
        tr = np.flatnonzero(((ai & ~x["task_id"].isin(tt)) | (~ai & ~x["agent"].isin(ta))).to_numpy())
        check_disjoint(x, tr, te, by="task_id")
        tf.append((tr, te))
    out["agent_heldout"] = {m: cv(x, folds, m, BEHAVIOURAL, p5) for m in MODELS}
    out["task_heldout"] = {m: cv(x, tf, m, BEHAVIOURAL, p5) for m in MODELS}
    return out


def leave_one_out(x: pd.DataFrame, p5: dict) -> dict[str, Any]:
    out: dict[str, Any] = {"ai_endpoint": {}, "serving_style": {}, "benign_service": {}}
    ai = (x["y_ai"] == 1).to_numpy()
    for kind, col, sel, key in (("ai_endpoint", "truth_endpoint", ai, "recall_ai"), ("serving_style", "flavor", ai, "recall_ai"),
                                ("benign_service", "truth_endpoint", ~ai & (x["dst_unregistered"] == 1).to_numpy(), "fpr_unregistered_benign")):
        for e in sorted(x.loc[sel, col].unique()):
            held = sel & (x[col] == e).to_numpy()
            if held.sum() < 5 or (kind != "benign_service" and held.sum() == ai.sum()):
                continue
            out[kind][e] = {m: rates(x[held], fit_predict(x[~held], x[held], m, BEHAVIOURAL, p5))[key] for m in MODELS}
    return out


def size_matched(x: pd.DataFrame, p5: dict) -> dict[str, Any]:
    u = x[x["dst_unregistered"] == 1].reset_index(drop=True)
    pos = u[u["y_ai"] == 1]
    lo, hi = pos["log_req_bytes"].quantile([0.05, 0.95])
    z = u[u["log_req_bytes"].between(lo, hi)].reset_index(drop=True)
    n = p5["splits"]["agent_heldout_folds"]
    folds = [(tr, te) for _, tr, te in agent_heldout(z, n)]
    return {"request_bytes_range": [int(np.expm1(lo)), int(np.expm1(hi))], "ai": int((z.y_ai == 1).sum()), "benign": int((z.y_ai == 0).sum()),
            "benign_services": sorted(z.loc[z.y_ai == 0, "truth_endpoint"].unique()),
            "single_feature_auc": single_feature(z), "agent_heldout": {m: cv(z, folds, m, BEHAVIOURAL, p5) for m in MODELS}}


def transfer(src: pd.DataFrame, dst: pd.DataFrame, p5: dict) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for m in MODELS:
        pred = fit_predict(src, dst, m, BEHAVIOURAL, p5)
        r = rates(dst, pred)
        ai = (dst["y_ai"] == 1).to_numpy()
        un = ~ai & (dst["dst_unregistered"] == 1).to_numpy()
        r["recall_by_style"] = {f: wilson(pred[ai & (dst["flavor"] == f).to_numpy()].sum(), (ai & (dst["flavor"] == f).to_numpy()).sum())
                                for f in sorted(dst.loc[ai, "flavor"].unique())}
        r["fpr_by_service"] = {e: wilson(pred[un & (dst["truth_endpoint"] == e).to_numpy()].sum(), (un & (dst["truth_endpoint"] == e).to_numpy()).sum())
                               for e in sorted(dst.loc[un, "truth_endpoint"].unique())}
        out[m] = r
    return out


def run(rel: Path, p5: dict, src: Path | None) -> dict[str, Any]:
    x = load(rel)
    n = p5["splits"]["agent_heldout_folds"]
    folds = [(tr, te) for _, tr, te in agent_heldout(x, n)]
    res: dict[str, Any] = {"exchanges": len(x), "ai": int(x["y_ai"].sum()),
                           "single_feature_auc_unregistered": single_feature(x), "fingerprint": fingerprint(x, n), "prompts": prompts(x, p5),
                           "leave_one_out": leave_one_out(x, p5),
                           "feature_groups_agent_heldout": {g: cv(x, folds, "gradient_boosting", c, p5) for g, c in GROUPS.items()},
                           "size_matched": size_matched(x, p5)}
    if src is not None:
        res["transfer"] = {"from": src.name, "to": rel.name, "results": transfer(load(src), x, p5)}
    return res


def fmt(r: dict[str, Any] | None) -> str:
    return "-" if not r or not r["n"] else f"{r['p']:.3f} ({r['k']}/{r['n']})"


def table(label: str, r: dict[str, Any]) -> list[str]:
    L = [f"# Artifact and generalization audit: {label}", "", f"{r['exchanges']} agent egress exchanges, {r['ai']} AI.", "",
         "## One feature alone, AI against unregistered benign (ROC-AUC)", "", "| Feature | AUC |", "|---|---|"]
    L += [f"| {k} | {v:.3f} |" for k, v in sorted(r["single_feature_auc_unregistered"].items(), key=lambda kv: -kv[1])]
    L += ["", "## Can the features recognise individual services?", "", "| Group | classes | balanced accuracy | chance |", "|---|---|---|---|"]
    L += [f"| {k} | {v['classes']} | {v['balanced_accuracy']:.3f} | {v['chance']:.3f} |" for k, v in r["fingerprint"].items()]
    p = r["prompts"]
    L += ["", "## Prompt and task reuse", "", f"* {p['ai_exchanges']} AI exchanges use {p['distinct_tasks']} tasks and {p['distinct_prompts']} distinct prompts.",
          f"* Test prompts already seen in training: agent-held-out {fmt(p['agent_heldout_test_prompts_seen_in_training'])}, "
          f"temporal {fmt(p['temporal_test_prompts_seen_in_training'])}.", "",
          "| Split | Model | recall AI | recall unknown AI | FPR unregistered benign |", "|---|---|---|---|---|"]
    for s in ("agent_heldout", "task_heldout"):
        L += [f"| {s} | {m} | {fmt(v['recall_ai'])} | {fmt(v['recall_unknown_ai'])} | {fmt(v['fpr_unregistered_benign'])} |" for m, v in p[s].items()]
    for kind, title in (("ai_endpoint", "Each AI endpoint held out: recall on it"), ("serving_style", "Each serving style held out: recall on it"),
                        ("benign_service", "Each benign service held out: false alarms on it")):
        L += ["", f"## {title}", "", "| Held out | " + " | ".join(MODELS) + " |", "|---|" + "---|" * len(MODELS)]
        L += [f"| {e} | " + " | ".join(fmt(v[m]) for m in MODELS) + " |" for e, v in r["leave_one_out"][kind].items()]
    L += ["", "## Feature groups (gradient boosting, agents held out)", "", "| Features | recall AI | FPR unregistered benign |", "|---|---|---|"]
    L += [f"| {g} | {fmt(v['recall_ai'])} | {fmt(v['fpr_unregistered_benign'])} |" for g, v in r["feature_groups_agent_heldout"].items()]
    s = r["size_matched"]
    L += ["", f"## Requests of the same size only ({s['request_bytes_range'][0]}-{s['request_bytes_range'][1]} B: {s['ai']} AI, {s['benign']} benign)", "",
          f"Benign services left: {', '.join(s['benign_services']) or 'none'}.", "", "| Model | recall AI | FPR |", "|---|---|---|"]
    L += [f"| {m} | {fmt(v['recall_ai'])} | {fmt(v['fpr_unregistered_benign'])} |" for m, v in s["agent_heldout"].items()]
    if "transfer" in r:
        t = r["transfer"]
        L += ["", f"## Trained on {t['from']}, tested on {t['to']}", "", "| Model | recall AI | recall unknown AI | FPR unregistered benign |", "|---|---|---|---|"]
        L += [f"| {m} | {fmt(v['recall_ai'])} | {fmt(v['recall_unknown_ai'])} | {fmt(v['fpr_unregistered_benign'])} |" for m, v in t["results"].items()]
        for key, title in (("recall_by_style", "Recall by serving style"), ("fpr_by_service", "False alarms by benign service")):
            names = list(next(iter(t["results"].values()))[key])
            L += ["", f"{title}:", "", "| | " + " | ".join(MODELS) + " |", "|---|" + "---|" * len(MODELS)]
            L += [f"| {e} | " + " | ".join(fmt(t["results"][m][key][e]) for m in MODELS) + " |" for e in names]
    return L + [""]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--transfer-from", default=None)
    a = ap.parse_args()
    rel = ROOT / a.release
    p5 = load_yaml(ROOT / "configs/ml/phase5.yaml")
    res = run(rel, p5, ROOT / a.transfer_from if a.transfer_from else None)
    out = ROOT / "experiments/audit/artifacts" / a.label
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps({"release": a.release, "release_checksums_sha256": file_sha256(rel / "checksums.sha256"),
                                                  "results": res}, indent=1) + "\n")
    (ROOT / f"results/tables/artifact_audit_{a.label}.md").write_text("\n".join(table(a.label, res)))
    print("\n".join(table(a.label, res)))


if __name__ == "__main__":
    main()
