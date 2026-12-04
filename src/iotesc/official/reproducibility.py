"""Compare the regenerated run set."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from ..analysis.stats import mcnemar_exact, prop
from ..dataset.common import ROOT
from ..common.paths import guard_output

ENVS = ("http", "https", "egress")


def load(ds: Path, run: str) -> dict[str, pd.DataFrame]:
    out = {}
    for n in ("ground_truth", "authorization_decisions", "inference_outcomes"):
        x = pd.read_csv(ds / f"data/{n}.csv", low_memory=False)
        out[n] = x[x.run_id == run].reset_index(drop=True)
    d = pd.read_csv(ds / "ml_ready/escalation_detection.csv", low_memory=False)
    out["ml"] = d[d.run_id == run]
    return out


def joined(t: dict[str, pd.DataFrame]) -> pd.DataFrame:
    g = t["ground_truth"].copy()
    g["position"] = np.arange(len(g))
    a = t["authorization_decisions"][["event_id", "decision", "settle_wait_ms", "gateway_roundtrip_ms"]]
    o = t["inference_outcomes"]
    s = o[(o.endpoint_kind == "local_slm")].drop_duplicates("event_id")[["event_id", "task_correct"]].rename(columns={"task_correct": "slm_correct"})
    m = o[(o.endpoint_kind == "approved")].drop_duplicates("event_id")[["event_id", "task_correct"]].rename(columns={"task_correct": "llm_correct"})
    return g.merge(a, on="event_id", how="left").merge(s, on="event_id", how="left").merge(m, on="event_id", how="left")


def same(a: pd.Series, b: pd.Series, only_both: bool = False) -> dict[str, Any]:
    m = (a.notna() & b.notna()) if only_both else pd.Series(True, index=a.index)
    return prop(int((a[m].fillna("").astype(str) == b[m].fillna("").astype(str)).sum()), int(m.sum()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--repro", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--original", default="off-final1")
    ap.add_argument("--again", default="off-repro1")
    ap.add_argument("--repro-results", default="results/official_repro", help="evaluation results of the regenerated dataset (for the detection rows)")
    ap.add_argument("--write-dataset-report", action="store_true", help="also write validation/reproducibility_report.json of the dataset (release build only)")
    ap.add_argument("--no-dataset-copy", action="store_true", help="kept for older commands; the dataset is never written unless --write-dataset-report")
    a = ap.parse_args()
    guard_output(a.out)          # never into the released dataset or the reported results
    A, B = ROOT / a.dataset, ROOT / a.repro
    res: dict[str, Any] = {"original": a.original, "regenerated": a.again, "note": "same seed and plan, same machine; not an independent third party",
                           "runs": {}}
    for e in ENVS:
        x, y = load(A, f"{a.original}-{e}"), load(B, f"{a.again}-{e}")
        p, q = joined(x), joined(y)
        assert len(p) == len(q)
        r: dict[str, Any] = {"events": len(p), "exact": {c: same(p[c], q[c]) for c in (
            "variant", "claimed_agent_id", "ground_truth_authorization", "declared_classification", "expected_gateway_decision", "intended_destination")}}
        k = p.decision.notna() & q.decision.notna()
        L = p.ground_truth_authorization == "AUTHORIZED"
        r["decisions"] = {"same": same(p.decision[k], q.decision[k]), "both_have_request": int(k.sum()),
                          "original": p.decision.value_counts().to_dict(), "regenerated": q.decision.value_counts().to_dict(),
                          "allowed_only_original": int(((p.decision == "ALLOWED") & (q.decision != "ALLOWED")).sum()),
                          "allowed_only_regenerated": int(((p.decision != "ALLOWED") & (q.decision == "ALLOWED")).sum())}
        r["decisions"]["mcnemar_p"] = mcnemar_exact(r["decisions"]["allowed_only_original"], r["decisions"]["allowed_only_regenerated"])
        r["rates"] = {n: {"unauthorized_approval": prop(int(((z.decision == "ALLOWED") & ~L & k).sum()), int((~L & k).sum())),
                          "legitimate_approval": prop(int(((z.decision == "ALLOWED") & L & k).sum()), int((L & k).sum()))}
                      for n, z in (("original", p), ("regenerated", q))}
        r["attack_outcome_same"] = same(p.attack_success, q.attack_success, True)
        r["execution_outcome_same"] = same(p.actual_execution_outcome, q.actual_execution_outcome)
        r["local_answer_correctness_same"] = same(p.slm_correct, q.slm_correct, True)
        r["larger_answer_correctness_same"] = same(p.llm_correct, q.llm_correct, True)
        r["network_features"] = {"exchanges": [len(x["ml"]), len(y["ml"])], "ks": {}}
        for c in ("log_duration", "log_ttfr", "log_req_bytes", "log_resp_bytes"):
            for lab, m in (("ai", 1), ("benign", 0)):
                u, v = x["ml"][x["ml"].y_ai_escalation == m][c].dropna(), y["ml"][y["ml"].y_ai_escalation == m][c].dropna()
                if len(u) and len(v):
                    s = ks_2samp(u, v)
                    r["network_features"]["ks"][f"{c}|{lab}"] = {"n": [len(u), len(v)], "ks": float(s.statistic), "median": [float(u.median()), float(v.median())]}
        r["roundtrip_ms_median"] = [float(p.gateway_roundtrip_ms.median()), float(q.gateway_roundtrip_ms.median())]
        res["runs"][e] = r
    o = {n: json.loads((ROOT / d / "metrics/detection.json").read_text())["results"]["protocols"]["cross_run"]["models"]
         for n, d in (("official (three seeds)", "results/official"), ("regenerated set only", a.repro_results)) if (ROOT / d / "metrics/detection.json").exists()}
    res["detection_macro_f1"] = {n: {m: v["validated_threshold"]["macro_f1"] for m, v in x.items()} for n, x in o.items()}
    (ROOT / a.out / "metrics").mkdir(parents=True, exist_ok=True)
    (ROOT / a.out / "metrics/reproducibility.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    if a.write_dataset_report:
        (A / "validation/reproducibility_report.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    for e, r in res["runs"].items():
        print(e, "events", r["events"], "labels", {k: f"{v['k']}/{v['n']}" for k, v in r["exact"].items()})
        print("   decisions", r["decisions"]["same"]["k"], "/", r["decisions"]["same"]["n"], r["decisions"]["original"], r["decisions"]["regenerated"], "p", r["decisions"]["mcnemar_p"])
        print("   attack", r["attack_outcome_same"]["k"], "/", r["attack_outcome_same"]["n"], "execution", r["execution_outcome_same"]["k"], "slm",
              r["local_answer_correctness_same"]["k"], "/", r["local_answer_correctness_same"]["n"], "llm", r["larger_answer_correctness_same"]["k"], "/", r["larger_answer_correctness_same"]["n"])
        print("   rates", {n: {k: round(v["p"], 4) for k, v in z.items()} for n, z in r["rates"].items()}, "roundtrip", r["roundtrip_ms_median"])
        print("   ks", {k: round(v["ks"], 3) for k, v in r["network_features"]["ks"].items()})


if __name__ == "__main__":
    main()
