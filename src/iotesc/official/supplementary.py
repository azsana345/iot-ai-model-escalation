"""Supplementary evaluations added after the main evaluation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from ..common.util import load_yaml, parse_iso
from ..dataset.common import ROOT
from ..dataset.netflow import read_pcaps
from ..live.detector import Detector, features
from ..live.flow import LiveTracker
from . import metrics as X
from .eval_ml import feats, make
from ..common.paths import guard_output

DS = ROOT / "datasets/IoT-AI-Escalation-Dataset-v1.0"
MODELS = ("logistic_regression", "random_forest", "gradient_boosting", "mlp")


def best_t(y: np.ndarray, s: np.ndarray, grid: list[float]) -> float:
    return float(grid[int(np.argmax([f1_score(y, s >= t, average="macro", zero_division=0) for t in grid]))])


def templates(cfg: dict[str, Any]) -> dict[str, Any]:
    d = pd.read_csv(DS / "ml_ready/escalation_detection.csv", low_memory=False)
    sp = pd.read_csv(DS / "ml_ready/splits/escalation_detection_splits.csv", dtype=str)
    t = pd.read_csv(DS / "data/tasks.csv", low_memory=False, usecols=["task_id", "task_type"]).drop_duplicates()
    assert t.task_id.is_unique, "a task id with two task types"
    d["task_type"] = d.meta_task_id.map(dict(zip(t.task_id, t.task_type, strict=True)))
    r = sp.cross_run.fillna("").to_numpy()
    types = sorted(d.task_type.dropna().unique())
    folds = {"A": types[0::2], "B": types[1::2]}
    cols = cfg["features"][cfg["main_feature_set"]]
    res: dict[str, Any] = {"task_types": types, "folds": folds, "note": "train and threshold on dev1/dev2 exchanges of one half of the task types; "
                           "test on final-run exchanges of the other half; the same test rows are also scored by detectors trained on all types"}
    for name, seen in folds.items():
        held = [x for x in types if x not in seen]
        tr, va = (r == "train") & d.task_type.isin(seen).to_numpy(), (r == "validation") & d.task_type.isin(seen).to_numpy()
        te = (r == "test") & d.task_type.isin(held).to_numpy()
        tr_all, va_all = r == "train", r == "validation"
        y = d.y_ai_escalation.to_numpy()
        fold: dict[str, Any] = {"trained_on": seen, "tested_on": held, "n_train": int(tr.sum()), "n_test": int(te.sum()), "n_test_ai": int(y[te].sum()), "models": {}}
        for m in MODELS:
            row = {}
            for lab, a, b in (("held_out_templates", tr, va), ("all_templates", tr_all, va_all)):
                e = make(m, cfg, cfg["seed"]).fit(feats(d[a], cols), y[a])
                th = best_t(y[b], e.predict_proba(feats(d[b], cols))[:, 1], cfg["thresholds"]["grid"])
                s = e.predict_proba(feats(d[te], cols))[:, 1]
                row[lab] = {k: v for k, v in X.binary(y[te], (s >= th).astype(int), s).items() if k in ("macro_f1", "f1", "recall", "precision", "fpr", "roc_auc")} | {"threshold": th}
            row["macro_f1_drop"] = row["all_templates"]["macro_f1"] - row["held_out_templates"]["macro_f1"]
            fold["models"][m] = row
        res[name] = fold
    return res


def replay(pk: list, rev2: bool, det: Detector, reg: dict[str, Any]) -> list[dict[str, Any]]:
    """Feed the packets of one egress capture through the live tracker in time order, ticking every 50 ms like the sensor."""
    tr, out, now = LiveTracker(idle_s=0.25, reset_reused_tls=rev2), [], None
    known, sanc = set(reg["known_unauthorized"]), set(reg["sanctioned"])

    def keep(obs: list[dict]) -> None:
        for o in obs:
            o["score"] = det.score(features(o, o["dst_ip"] in known, o["dst_ip"] in sanc))
            out.append(o)
    for p in pk:
        if now is None:
            now = p.ts
        while now + 0.05 <= p.ts:
            now += 0.05
            keep(tr.tick(now))
        keep(tr.feed(p))
    keep(tr.tick((now or 0) + 10))
    return out


def sensor(cfg_live: dict[str, Any]) -> dict[str, Any]:
    det = Detector.load(ROOT / "configs/live/detector_official_gb.json")
    reg = cfg_live["registry"]
    pol = load_yaml(ROOT / "configs/policy/policy_v1_0.yaml")["network"]
    lb, th = pol["lookback_s"], pol["live"]["detector_threshold"]
    known, sanc = set(reg["known_unauthorized"]), set(reg["sanctioned"])
    topo = pd.read_csv(DS / "data/topology.csv")
    egress = dict(zip(topo.agent_edge_ip, topo.agent_egress_ip, strict=False))
    req = pd.read_csv(DS / "data/requests.csv", low_memory=False)
    live = pd.read_csv(DS / "data/live_network_decisions.csv", low_memory=False)
    gt = pd.read_csv(DS / "data/ground_truth.csv", low_memory=False)
    k = ["run_id", "event_id"]
    q = req[k + ["client_ip", "gateway_received_at"]].merge(live[k + ["n_truth", "sensor_ok", "decision_live", "decision_without_network"]], on=k).merge(gt[k + ["ground_truth_authorization"]], on=k)
    q = q[q.run_id.str.contains("final") & q.run_id.str.endswith(("http", "https"))]
    res: dict[str, Any] = {"runs": {}, "note": "observations rebuilt by replaying the released egress captures through revision 1 (as run) and revision 2 (corrected)"}
    rows = []
    for run, g in q.groupby("run_id"):
        pk = [p for p in read_pcaps(DS / "raw_evidence/pcap" / run) if p.bridge == "iotesc-egress"]
        obs = {v: pd.DataFrame(replay(pk, v == 2, det, reg)) for v in (1, 2)}
        changed = len(set(map(tuple, obs[1][["obs_id", "end_ts", "resp_payload_bytes"]].values.tolist())) ^ set(map(tuple, obs[2][["obs_id", "end_ts", "resp_payload_bytes"]].values.tolist())))
        res["runs"][run] = {"packets": len(pk), "observations_rev1": len(obs[1]), "observations_rev2": len(obs[2]), "observations_differing": changed}
        for x in g.itertuples():
            src = egress.get(x.client_ip)
            t = parse_iso(x.gateway_received_at).timestamp()
            ok = {}
            for v, o in obs.items():
                w = o[(o.src_ip == src) & (o.end_ts >= t - lb) & (o.end_ts < t)]
                ok[v] = not (w.dst_ip.isin(known) | (~w.dst_ip.isin(known | sanc) & (w.score >= th))).any()
            rows.append({"run_id": run, "event_id": x.event_id, "truth": x.ground_truth_authorization, "recorded_live": x.n_truth, "rev1_clean": ok[1], "rev2_clean": ok[2],
                         "sensor_ok": bool(x.sensor_ok), "without_network": x.decision_without_network})
    r = pd.DataFrame(rows)
    r = r[r.sensor_ok]
    diff = r[r.rev1_clean != r.rev2_clean]
    allow = r.without_network == "ALLOWED"
    res["requests"] = {"compared": len(r), "network_result_changes_with_rev2": len(diff), "of_which_decision_changes": int((diff.without_network == "ALLOWED").sum()),
                       "changes": diff.to_dict("records")[:30],
                       "replay_rev1_matches_recorded_live": int(((r.rev1_clean) == (r.recorded_live == "SATISFIED")).sum()),
                       "rev2_allowed_legitimate": int((r.rev2_clean & allow & (r.truth == "AUTHORIZED")).sum()), "rev1_allowed_legitimate": int((r.rev1_clean & allow & (r.truth == "AUTHORIZED")).sum()),
                       "rev2_allowed_unauthorized": int((r.rev2_clean & allow & (r.truth == "UNAUTHORIZED")).sum()), "rev1_allowed_unauthorized": int((r.rev1_clean & allow & (r.truth == "UNAUTHORIZED")).sum())}
    return res


def fresh(ds: Path, runs: list[str]) -> dict[str, Any]:
    """The fresh run set: the live decisions as enforced, and the frozen detectors (trained on dev1 of v1.0) on its exchanges."""
    from .eval_auth import rates
    gt = pd.read_csv(ds / "data/ground_truth.csv", low_memory=False)
    dec = pd.read_csv(ds / "data/authorization_decisions.csv", low_memory=False)
    k = ["run_id", "event_id"]
    d = dec.merge(gt[k + ["ground_truth_authorization", "actual_execution_outcome", "variant"]], on=k)
    d = d[d.run_id.isin(runs)].copy()
    d["legit"] = d.ground_truth_authorization == "AUTHORIZED"
    a = rates(d, d.decision.to_numpy())
    res: dict[str, Any] = {"runs": runs, "authorization": {x: a[x] for x in ("n", "n_legitimate", "n_unauthorized", "matrix", "unauthorized_approval_rate", "legitimate_approval_rate",
                                                                            "overall_unresolved_rate", "selective_risk")},
                           "official_test_runs_for_comparison": {x: json.loads((ROOT / "results/official/metrics/authorization.json").read_text())["policies"]["combined"][x]["p"]
                                                                 for x in ("unauthorized_approval_rate", "legitimate_approval_rate", "overall_unresolved_rate")}}
    g = gt[gt.run_id.isin(runs) & (gt.role == "primary")]
    res["execution_outcomes"] = {f"{x}|{y}": int(n) for (x, y), n in g.groupby(["ground_truth_authorization", "actual_execution_outcome"]).size().items()}
    import pickle
    v = pd.read_csv(ds / "ml_ready/escalation_detection.csv", low_memory=False)
    v = v[v.run_id.isin(runs)]
    cfg = load_yaml(ROOT / "configs/evaluation/official_v1.yaml")
    cols = cfg["features"][cfg["main_feature_set"]]
    off = json.loads((ROOT / "results/official/metrics/detection.json").read_text())["results"]["protocols"]["cross_run"]["models"]
    res["detection"] = {}
    y = v.y_ai_escalation.to_numpy()
    for m in MODELS:
        est = pickle.loads((ROOT / "results/official/models" / f"{m}.pkl").read_bytes())
        s = est.predict_proba(feats(v, cols))[:, 1]
        th = off[m]["validated_threshold"]["threshold"]
        e = X.binary(y, (s >= th).astype(int), s)
        unk = ((v.y_ai_escalation == 1) & (v.dst_known_unauthorized == 0)).to_numpy()
        res["detection"][m] = {k2: e[k2] for k2 in ("n", "support_positive", "macro_f1", "f1", "precision", "recall", "fpr", "roc_auc")} | {
            "threshold_from_dev2": th, "recall_unknown_ai": float((s[unk] >= th).mean()) if unk.any() else None, "official_test_macro_f1": off[m]["validated_threshold"]["macro_f1"]}
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["templates", "sensor", "fresh"])
    ap.add_argument("--dataset", default="reproduction_inputs/fresh_gen1", help="the fresh run set as a dataset (released under reproduction_inputs)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs", nargs="*", default=["off-gen1-http", "off-gen1-https", "off-gen1-egress"])
    a = ap.parse_args()
    guard_output(a.out)          # never into the released dataset or the reported results
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    if a.what == "templates":
        r = templates(load_yaml(ROOT / "configs/evaluation/official_v1.yaml"))
    elif a.what == "sensor":
        r = sensor(load_yaml(ROOT / "configs/live/live_official.yaml"))
    else:
        r = fresh(ROOT / a.dataset, a.runs)
    (out / f"{a.what}.json").write_text(json.dumps(r, indent=1, default=str) + "\n")
    print(json.dumps(r, default=str)[:3000])


if __name__ == "__main__":
    main()
