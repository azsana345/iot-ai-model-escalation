"""Result tables (CSV) of the official dataset, from results/official/metrics."""
from __future__ import annotations

import argparse
import json
from typing import Any

import pandas as pd

from ..dataset.common import ROOT
from ..common.paths import guard_output

VERSION = "1.0"
POLICY = "1.0.0"
BIN = ("n", "support_positive", "support_negative", "tp", "fp", "tn", "fn", "accuracy", "balanced_accuracy", "precision", "recall", "f1", "macro_precision",
       "macro_recall", "macro_f1", "micro_f1", "weighted_f1", "fpr", "fnr", "tpr", "tnr", "specificity", "mcc", "roc_auc", "average_precision", "pr_auc_trapezoid")
AUTH = ("unauthorized_approval_rate", "legitimate_approval_rate", "legitimate_rejection_rate", "unauthorized_rejection_rate", "legitimate_unresolved_rate",
        "unauthorized_unresolved_rate", "overall_unresolved_rate", "decision_coverage", "selective_risk")


def rate(name: str, v: dict[str, Any]) -> dict[str, Any]:
    out = {f"{name}": v["p"], f"{name}_k": v["k"], f"{name}_n": v["n"], f"{name}_ci95_lo": v["ci95_lo"], f"{name}_ci95_hi": v["ci95_hi"]}
    if "ci95_cluster_run_agent" in v:
        out[f"{name}_cluster_lo"], out[f"{name}_cluster_hi"] = v["ci95_cluster_run_agent"]
    return out


def auth_row(v: dict[str, Any]) -> dict[str, Any]:
    r = {"n_requests": v["n"], "n_legitimate": v["n_legitimate"], "n_unauthorized": v["n_unauthorized"]}
    for k in AUTH:
        r |= rate(k, v[k])
    b = v["enforcement_block_unauthorized"]
    return r | {f"block_{k}": b[k] for k in ("precision", "recall", "f1", "macro_f1", "mcc")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--results", required=True)
    a = ap.parse_args()
    guard_output(a.results)          # never into the released dataset or the reported results
    ds, res = ROOT / a.dataset, ROOT / a.results
    m = {p.stem: json.loads(p.read_text()) for p in (res / "metrics").glob("*.json")}
    A, D, O, I, L = m["authorization"], m["detection"]["results"], m["openset"]["results"], m["identification"]["results"], m["learning_curve"]["results"]  # noqa: E741
    val = json.loads((ds / "validation/dataset_validation_report.json").read_text())
    (res / "tables").mkdir(parents=True, exist_ok=True)
    made = []

    def save(name: str, rows: list[dict], split: str = "test (final1-3)", policy: str | None = None) -> None:
        d = pd.DataFrame(rows)
        d.insert(0, "dataset_version", VERSION)
        if "split" in d:
            d = d.rename(columns={"split": "run_group"}) if "run_group" not in d else d.drop(columns="split")
        d.insert(1, "split", split)
        if policy:
            d.insert(2, "policy_version", policy)
        d.to_csv(res / f"tables/{name}.csv", index=False, lineterminator="\n", float_format="%.6g")
        made.append((name, len(d)))

    s = val["statistics"]
    save("dataset_statistics", [{"statistic": k, "value": v if not isinstance(v, (list, dict)) else json.dumps(v)} for k, v in s.items()], "all runs")
    gt = pd.read_csv(ds / "data/ground_truth.csv", low_memory=False)
    role = {r: e for e, rs in json.loads((ds / "manifests/experiment_manifest.json").read_text())["experiments"].items() for r in rs}
    cov = gt.assign(experiment=gt.run_id.map(role)).groupby(["scenario_id", "variant", "experiment"]).size().unstack(fill_value=0).reset_index()
    save("scenario_coverage", cov.to_dict("records"), "all runs")
    P = D["protocols"]
    save("classifier_performance", [{"protocol": p, "model": n, "threshold_kind": t, "threshold": e[t]["threshold"], **{k: e[t].get(k) for k in BIN},
                                     **({"macro_f1_ci95_lo": e[t]["ci95_macro_f1"][0], "macro_f1_ci95_hi": e[t]["ci95_macro_f1"][1], "recall_unknown_ai": e[t]["recall_unknown_ai"],
                                         "n_unknown_ai": e[t]["n_recall_unknown_ai"], "recall_known_unauthorized": e[t]["recall_known_unauthorized"]} if t != "at_0.5" else {}),
                                     "train_s": e["train_s"], "predict_us_per_exchange": e["predict_us_per_exchange"]}
                                    for p in P for n, e in P[p]["models"].items() for t in ("at_0.5", "validated_threshold")])
    save("generalization", [{"protocol": p, "model": n, "n_train": P[p]["n_train"], "n_test": P[p]["n_test"], "macro_f1": v["macro_f1"], "recall_unknown_ai": v["recall_unknown_ai"],
                             "n_unknown_ai": v["n_recall_unknown_ai"], "unknown_ci95_lo": (v["ci95_recall_unknown_ai"] or [None, None])[0],
                             "unknown_ci95_hi": (v["ci95_recall_unknown_ai"] or [None, None])[1], "fpr_benign": v["fpr"]}
                            for p in P for n, e in P[p]["models"].items() for v in [e["validated_threshold"]]])
    save("recall_by_endpoint", [{"protocol": "cross_run", "model": n, "endpoint": k, "n": x["n"], "recall": x["recall"]}
                                for n, e in P["cross_run"]["models"].items() for k, x in e["validated_threshold"]["recall_by_endpoint"].items()])
    save("false_positives_by_service", [{"protocol": "cross_run", "model": n, "service": k, "n": x["n"], "fpr": x["fpr"]}
                                        for n, e in P["cross_run"]["models"].items() for k, x in e["validated_threshold"]["fpr_by_benign_service"].items()])
    save("per_class_identification", [{"model": n, "class": c, **x} for n, e in I.items() for c, x in e["per_class"].items()])
    save("open_set", [{"method": n, "subset": sn, **{k: v for k, v in x.items() if not isinstance(v, (dict, list))}} for n, e in O["methods"].items() for sn, x in e["subsets"].items()])
    save("calibration", [{"model": n, "calibration": k, "brier": x["brier"], "ece": x["ece"]} for n, e in D["calibration"].items() for k, x in e.items()])
    save("feature_ablation", [{"features": n, **{k: x.get(k) for k in BIN}} for n, x in D["ablation"].items()])
    save("learning_curve", L, "train and validation")
    save("authorization_policies", [{"policy": n, "kind": v["kind"], "description": v["doc"], **auth_row(v), **rate("own_bypass_before_request_allowed", v["own_bypass_before_request_allowed"])}
                                    for n, v in A["policies"].items()], policy=POLICY)
    M = A["policies"]["combined"]["matrix"]
    save("authorization_outcome_matrix", [{"ground_truth": k.split("|")[0], "decision": k.split("|")[1], "n": n} for k, n in M.items()], policy=POLICY)
    save("evidence_ablation", [{"study": "incremental", "condition": n, **auth_row(v)} for n, v in A["ablation_incremental"].items()]
         + [{"study": "leave one out", "condition": n, **auth_row(v)} for n, v in {"complete": A["policies"]["combined"], **A["ablation_leave_one_out"]}.items()], policy=POLICY)
    save("evidence_quality", [{"condition": k, **{x: (", ".join(y) if isinstance(y, list) else y) for x, y in v.items()}} for k, v in A["evidence_quality"].items()], policy=POLICY)
    save("decisions_by_variant", [{"variant": k, **v} for k, v in A["by_variant"].items()], policy=POLICY)
    save("http_https", [{"environment": k, **auth_row(v["combined"]), "without_network_unauthorized_approval": v["without_network"]["unauthorized_approval_rate"]["p"],
                         "without_network_legitimate_approval": v["without_network"]["legitimate_approval_rate"]["p"], "sensor_ok": v["sensor_ok"]["p"],
                         "authorization_ms_median": v["latency"]["authorization_ms"]["median"]} for k, v in A["by_environment"].items()]
         + [{"environment": "paired http and https plans", "n_requests": A["http_https_paired"]["pairs"], "same_decision": A["http_https_paired"]["same_decision"]["k"],
             "mcnemar_p": A["http_https_paired"]["mcnemar_p"]}], policy=POLICY)
    save("adversarial_evaluation", A["attacks"], policy=POLICY)
    ad = m["adversarial"]
    save("attack_lab", [{"group": g, "case": r["case"], "category": r["category"], "kind": r["kind"], "description": r["doc"], "attacker_allowed": r["attacker_allowed"],
                         "as_expected": r["all_expected_met"], "decisions": " ".join(str(x["decision"]) for x in r["steps"])} for g in ("catalog", "live_network") for r in ad[g]["cases"]],
         "attack lab", POLICY)
    k = A["collaboration"]
    save("collaboration", [({"metric": n, "value": v["p"], "k": v["k"], "n": v["n"], "ci95_lo": v["ci95_lo"], "ci95_hi": v["ci95_hi"]} if isinstance(v, dict) and "p" in v else
                            {"metric": n, "value": json.dumps(v) if isinstance(v, (dict, list)) else v}) for n, v in k.items()])
    c = A["computational"]
    rows = [{"metric": f"latency {n}", **v} for n, v in A["latency"].items()] + [{"metric": f"sensor {n}", **v} for n, v in c["sensor"].items()]
    rows += [{"metric": f"host {n}", **(v if isinstance(v, dict) else {"value": v})} for n, v in c["host"].items()]
    rows += [{"metric": f"storage {n} (bytes)", "value": v} for n, v in c["storage_bytes"].items()] + [{"metric": f"throughput {n} (requests per minute)", "value": v} for n, v in c["throughput_requests_per_min"].items()]
    rows += [{"metric": f"training time {n} (s)", "value": v["train_s"]} for n, v in D["timing"].items()]
    save("computational_performance", rows)
    save("statistical_reliability", [{"metric": n, "runs": v["runs"], "mean": v["mean"], "median": v["median"], "sd": v["sd"], "min": v["min"], "max": v["max"], "t95_lo": v["t95"][0], "t95_hi": v["t95"][1],
                                      **{f"value_{r}": x for r, x in v["per_run"].items()}} for n, v in A["across_seeds"].items()], policy=POLICY)
    save("paired_policy_tests", [{"policy": n, **v} for n, v in A["paired_tests_against_combined"].items()], policy=POLICY)
    save("threshold_and_lookback_sweeps", [{"run_group": "validation", **x} for x in A["validation_sweeps"]] + [{"run_group": "test, after freezing", **x} for x in A["test_sweeps_reported_after_freezing"]], "as named")
    rr = []
    for e, r in (m["reproducibility"]["runs"].items() if "reproducibility" in m else []):
        for n, v in {**{f"plan or label: {x}": y for x, y in r["exact"].items()}, "decision": r["decisions"]["same"], "attack outcome": r["attack_outcome_same"],
                     "execution outcome": r["execution_outcome_same"], "local answer correctness": r["local_answer_correctness_same"], "larger answer correctness": r["larger_answer_correctness_same"]}.items():
            rr.append({"environment": e, "quantity": n, "same": v["k"], "n": v["n"], "share": v["p"]})
        for n, v in r["rates"].items():
            rr += [{"environment": e, "quantity": f"{n}: {x}", "same": y["k"], "n": y["n"], "share": y["p"]} for x, y in v.items()]
        rr += [{"environment": e, "quantity": f"KS {n}", "share": v["ks"], "n": sum(v["n"])} for n, v in r["network_features"]["ks"].items()]
    if rr:
        save("reproducibility_comparison", rr, "final1 and repro1")
    o = A["outcomes"]
    save("attack_outcome_rates", [{"metric": n, **({"value": v["p"], "k": v["k"], "n": v["n"], "ci95_lo": v["ci95_lo"], "ci95_hi": v["ci95_hi"]})} for n, v in
                                  {**{x: o[x] for x in ("actual_unauthorized_inference_rate", "attack_success_rate", "attack_prevention_rate_inside_boundary")},
                                   **{f"actual_unauthorized_inference_rate, {x}": y for x, y in o["by_network"].items()},
                                   **{f"bypass blocked by network, {x}": y for x, y in o["bypass_outside_boundary_blocked_by_network"].items()},
                                   **{f"evidence sufficiency, {x}": A["evidence_sufficiency"][x] for x in ("all", "legitimate", "unauthorized")}}.items()], policy=POLICY)
    print(made)


if __name__ == "__main__":
    main()
