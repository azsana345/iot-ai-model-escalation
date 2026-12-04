"""Classifier evaluation on the official dataset."""
from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_recall_curve, roc_curve
from sklearn.neighbors import NearestNeighbors
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from ..common.util import file_sha256, load_yaml
from ..common.paths import project_path
from ..dataset.common import ROOT
from . import metrics as X
from ..common.paths import guard_output

PROTOCOLS = ["cross_run", "heldout_agents", "heldout_model_family", "heldout_endpoint_family", "heldout_serving",
             "cross_run_http_to_other", "cross_run_https_to_other"]
FORBIDDEN = {"run_id", "event_id", "request_id", "exchange_id", "src_ip", "dst_ip", "src_port", "dst_port", "protocol", "random_seed",
             "environment_id", "experiment_id", "start_time", "end_time", "tls_observed"}


def make(name: str, cfg: dict[str, Any], seed: int) -> Any:
    m = cfg["models"].get(name, {})
    if name == "logistic_regression":
        return make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", **m))
    if name == "decision_tree":
        return DecisionTreeClassifier(class_weight="balanced", random_state=seed, **m)
    if name == "random_forest":
        return RandomForestClassifier(class_weight="balanced", random_state=seed, n_jobs=-1, **m)
    if name == "gradient_boosting":
        return HistGradientBoostingClassifier(class_weight="balanced", random_state=seed, **m)
    if name == "svm_rbf":
        return make_pipeline(StandardScaler(), SVC(class_weight="balanced", probability=True, random_state=seed, **m))
    if name == "mlp":
        return make_pipeline(StandardScaler(), MLPClassifier(random_state=seed, **m))
    raise ValueError(name)


def feats(d: pd.DataFrame, cols: list[str]) -> np.ndarray:
    return d[cols].astype(float).fillna(0.0).to_numpy()


def best_threshold(y: np.ndarray, s: np.ndarray, grid: list[float]) -> float:
    f = [f1_score(y, s >= t, average="macro", zero_division=0) for t in grid]
    return float(grid[int(np.argmax(f))])


def fit_all(tr: pd.DataFrame, va: pd.DataFrame, cols: list[str], cfg: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """name -> {scores(df), threshold, train_s}. Thresholds come from validation, never from test."""
    out: dict[str, dict[str, Any]] = {}
    y = tr.y_ai_escalation.to_numpy()
    out["majority"] = {"score": lambda d: np.full(len(d), float(y.mean() >= 0.5)), "t": 0.5, "train_s": 0.0}
    out["allowlist_known_bad"] = {"score": lambda d: d.dst_known_unauthorized.to_numpy(float), "t": 0.5, "train_s": 0.0}
    out["allowlist_not_sanctioned"] = {"score": lambda d: 1 - d.dst_sanctioned.to_numpy(float), "t": 0.5, "train_s": 0.0}
    u = tr[tr.dst_sanctioned == 0]
    w = np.expm1(u.log_ttfr.to_numpy())
    j = [(w[u.y_ai_escalation == 1] >= g).mean() - (w[u.y_ai_escalation == 0] >= g).mean() for g in cfg["rule_ttfr_grid_s"]]
    tau = cfg["rule_ttfr_grid_s"][int(np.argmax(j))]
    out["rule_registry_timing"] = {"t": 0.5, "train_s": 0.0, "tau_s": tau, "score": lambda d, tau=tau: np.maximum(
        d.dst_known_unauthorized.to_numpy(float), ((d.dst_sanctioned == 0) & (np.expm1(d.log_ttfr) >= tau)).to_numpy(float))}
    for name in cfg["models"]:
        t0 = time.perf_counter()
        est = make(name, cfg, cfg["seed"])
        est.fit(feats(tr, cols), y)
        dt = time.perf_counter() - t0
        if isinstance(est, RandomForestClassifier):
            est.n_jobs = 1
        sc = lambda d, est=est: est.predict_proba(feats(d, cols))[:, 1]  # noqa: E731
        out[name] = {"score": sc, "est": est, "t": best_threshold(va.y_ai_escalation.to_numpy(), sc(va), cfg["thresholds"]["grid"]), "train_s": dt}
    return out


def detection(d: pd.DataFrame, sp: pd.DataFrame, cfg: dict[str, Any], out: Path) -> dict[str, Any]:
    cols = cfg["features"][cfg["main_feature_set"]]
    res: dict[str, Any] = {"feature_set": cols, "protocols": {}}
    preds, curves, timing = [], {}, {}
    B = cfg["bootstrap"]
    for proto in PROTOCOLS:
        r = sp[proto].fillna("")
        tr, va, te = d[r == "train"], d[r == "validation"], d[r == "test"]
        if not (len(tr) and len(va) and len(te)):           # happens only on partial data
            res["protocols"][proto] = {"n_train": len(tr), "n_validation": len(va), "n_test": len(te), "skipped": "a part is empty", "models": {}}
            continue
        ms = fit_all(tr, va, cols, cfg)
        y = te.y_ai_escalation.to_numpy()
        cl = (te.run_id + "|" + te.meta_event.fillna("none").astype(str)).to_numpy()
        res["protocols"][proto] = {"n_train": len(tr), "n_validation": len(va), "n_test": len(te), "models": {}}
        for name, m in ms.items():
            t0 = time.perf_counter()
            s = m["score"](te)
            pt = time.perf_counter() - t0
            entry = {}
            for kind, th in (("at_0.5", 0.5), ("validated_threshold", m["t"])):
                p = (s >= th).astype(int)
                e = X.binary(y, p, s)
                e["threshold"] = th
                if kind == "validated_threshold":
                    e["ci95_macro_f1"] = X.cluster_ci(cl, lambda ix, y=y, p=p: f1_score(y[ix], p[ix], average="macro", zero_division=0), B["reps"], B["seed"])
                    for lab, mask in (("recall_unknown_ai", te.endpoint_class == "unknown"), ("recall_known_unauthorized", te.endpoint_class == "known_unauthorized")):
                        mk = mask.to_numpy()
                        e[lab] = float(p[mk].mean()) if mk.any() else None
                        e["n_" + lab] = int(mk.sum())
                        e["ci95_" + lab] = X.cluster_ci(cl[mk], lambda ix, q=p[mk]: q[ix].mean(), B["reps"], B["seed"]) if mk.any() else None
                    e["fpr_by_benign_service"] = {k: {"n": len(g), "fpr": float(g.mean())} for k, g in
                                                  pd.Series(p[y == 0]).groupby(te.meta_endpoint_id.to_numpy()[y == 0])}
                    e["recall_by_endpoint"] = {k: {"n": len(g), "recall": float(g.mean())} for k, g in
                                               pd.Series(p[y == 1]).groupby(te.meta_endpoint_id.to_numpy()[y == 1])}
                    for by in ("run_id", "environment_id", "meta_agent"):
                        e["by_" + by] = {k: X.binary(y[ix], p[ix], s[ix]) for k, ix in
                                         ((k, np.flatnonzero((te[by] == k).to_numpy())) for k in sorted(te[by].unique()))}
                entry[kind] = e
            entry["train_s"], entry["predict_us_per_exchange"] = m["train_s"], 1e6 * pt / max(1, len(te))
            if "tau_s" in m:
                entry["tau_s"] = m["tau_s"]
            res["protocols"][proto]["models"][name] = entry
            preds.append(pd.DataFrame({"protocol_name": proto, "model": name, "exchange_id": te.exchange_id.to_numpy(), "run_id": te.run_id.to_numpy(),
                                       "y_true": y, "score": np.round(s, 6), "y_pred": (s >= m["t"]).astype(int)}))
            if proto == "cross_run" and "est" in m:
                fpr, tpr, _ = roc_curve(y, s)
                pr, rc, _ = precision_recall_curve(y, s)
                a, b = np.linspace(0, len(fpr) - 1, min(300, len(fpr))).astype(int), np.linspace(0, len(pr) - 1, min(300, len(pr))).astype(int)
                curves[name] = {"fpr": fpr[a].tolist(), "tpr": tpr[a].tolist(), "precision": pr[b].tolist(), "recall": rc[b].tolist()}
                (out / "models").mkdir(exist_ok=True)
                (out / "models" / f"{name}.pkl").write_bytes(pickle.dumps(m["est"]))
        if proto == "cross_run":
            res["calibration"] = calibration(ms, va, te, cols)
            timing = {n: {"train_s": m["train_s"]} for n, m in ms.items()}
    res["ablation"] = feature_ablation(d, sp, cfg)
    pd.concat(preds).to_csv(out / "predictions/detection_predictions.csv.gz", index=False)
    res["curves"], res["timing"] = curves, timing
    return res


def feature_ablation(d: pd.DataFrame, sp: pd.DataFrame, cfg: dict[str, Any]) -> dict[str, Any]:
    r = sp["cross_run"].fillna("")
    tr, te, y = d[r == "train"], d[r == "test"], d.y_ai_escalation[r == "test"].to_numpy()
    base = cfg["features"]["behavioural"]
    sets = {"behavioural": base, "behavioural_iat": cfg["features"]["behavioural_iat"], "behavioural+registry": base + cfg["registry"],
            "registry_only": cfg["registry"], "sizes_only": ["log_req_bytes", "log_resp_bytes", "log_resp_req_ratio", "req_packets", "resp_packets"],
            "timing_only": ["log_duration", "log_ttfr", "log_tail"], **{f"without_{c}": [x for x in base if x != c] for c in base}}
    out = {}
    for n, cols in sets.items():
        e = make("gradient_boosting", cfg, cfg["seed"]).fit(feats(tr, cols), tr.y_ai_escalation)
        s = e.predict_proba(feats(te, cols))[:, 1]
        out[n] = X.binary(y, (s >= 0.5).astype(int), s)
    return out


def calibration(ms: dict[str, Any], va: pd.DataFrame, te: pd.DataFrame, cols: list[str]) -> dict[str, Any]:
    out = {}
    y, yv = te.y_ai_escalation.to_numpy(), va.y_ai_escalation.to_numpy()
    for n, m in ms.items():
        if "est" not in m:
            continue
        s = m["score"](te)
        row = {}
        for kind, p in (("before", s), *((k, CalibratedClassifierCV(FrozenEstimator(m["est"]), method=k).fit(feats(va, cols), yv)
                                          .predict_proba(feats(te, cols))[:, 1]) for k in ("sigmoid", "isotonic"))):
            e, bins = X.ece(y, p)
            row[kind] = {"brier": float(np.mean((p - y) ** 2)), "ece": e, "reliability": bins, "confidence_hist": np.histogram(p, 10, (0, 1))[0].tolist()}
        out[n] = row
    return out


def openset(d: pd.DataFrame, sp: pd.DataFrame, cfg: dict[str, Any], out: Path) -> dict[str, Any]:
    oc = cfg["open_set"]
    cols = cfg["features"]["behavioural"]
    r = sp["cross_run"].fillna("")
    known = d.endpoint_class.isin(oc["known_classes"])
    lab = np.where(known, d.endpoint_class, "unknown").astype(object)
    tr, va = (r == "train") & known, (r == "validation") & known
    res: dict[str, Any] = {"known_classes": oc["known_classes"], "features": cols, "methods": {}, "note": "unknown AI endpoints are never in training or in the "
                           "threshold data; unknown means not recognised, it does not by itself mean unauthorized"}
    rows = []
    sc = StandardScaler().fit(feats(d[tr], cols))
    subsets = {"all_test": r == "test", "http": (r == "test") & (d.protocol == "http"), "https": (r == "test") & (d.protocol == "https"),
               "heldout_agents": (r == "test") & (sp.heldout_agents.fillna("") == "test"),
               **{n: (r == "test") & ((d.endpoint_class != "unknown") | (sp[n].fillna("") == "test")) for n in
                  ("heldout_model_family", "heldout_endpoint_family", "heldout_serving")},
               "challenging_benign": (r == "test") & ((d.endpoint_class == "unknown") | d.meta_endpoint_id.isin(
                   ["svc-compute", "svc-legacy", "svc-poll", "svc-events", "svc-reports", "svc-vision"])),
               **{f"run_{x}": (r == "test") & (d.run_id == x) for x in sorted(d.run_id[r == "test"].unique())}}
    for method in ("majority_known", "random_forest_msp", "gradient_boosting_msp", "logistic_regression_msp", "knn_distance"):
        if method == "majority_known":
            c0 = pd.Series(lab[tr]).mode()[0]
            pred_conf = lambda f, c0=c0: (np.full(len(f), c0, dtype=object), np.ones(len(f)))  # noqa: E731
        elif method == "knn_distance":
            nn = NearestNeighbors(n_neighbors=oc["knn_k"]).fit(sc.transform(feats(d[tr], cols)))
            yt = lab[tr]

            def pred_conf(f, nn=nn, yt=yt):
                dd, ix = nn.kneighbors(sc.transform(f))
                return np.array([pd.Series(q).mode().sort_values().iloc[0] for q in yt[ix]], dtype=object), -dd.mean(1)
        else:
            est = make(method.removesuffix("_msp"), cfg, cfg["seed"]).fit(feats(d[tr], cols), lab[tr].astype(str))
            if isinstance(est, RandomForestClassifier):
                est.n_jobs = 1
            pred_conf = lambda f, est=est: (est.classes_[est.predict_proba(f).argmax(1)].astype(object), est.predict_proba(f).max(1))  # noqa: E731
        tau = float(np.quantile(pred_conf(feats(d[va], cols))[1], 1 - oc["known_acceptance_target"]))
        entry: dict[str, Any] = {"tau": tau, "subsets": {}}
        for sn, mk in subsets.items():
            mk = mk.to_numpy()
            if not mk.any():
                continue
            c, conf = pred_conf(feats(d[mk], cols))
            p = np.where(conf >= tau, c, "unknown").astype(object)
            entry["subsets"][sn] = X.open_set(lab[mk], known[mk].to_numpy(), c, conf, p)
            if sn == "all_test":
                entry["multiclass"] = X.multiclass(lab[mk].astype(str), p.astype(str), [*oc["known_classes"], "unknown"])
                rows.append(pd.DataFrame({"method": method, "exchange_id": d.exchange_id[mk], "run_id": d.run_id[mk], "y_true": lab[mk], "closed_pred": c,
                                          "confidence": np.round(conf, 6), "y_pred": p}))
        res["methods"][method] = entry
    pd.concat(rows).to_csv(out / "predictions/openset_predictions.csv.gz", index=False)
    return res


def identification(d: pd.DataFrame, sp: pd.DataFrame, cfg: dict[str, Any], out: Path) -> dict[str, Any]:
    """Closed-set endpoint class, unknown AI included in training (upper reference for the open-set numbers)."""
    cols = cfg["features"]["behavioural"]
    r = sp["cross_run"].fillna("")
    labels = sorted(d.endpoint_class.unique())
    res, rows = {}, []
    y = d.endpoint_class[r == "test"].to_numpy(dtype=str)
    for n in cfg["models"]:
        e = make(n, cfg, cfg["seed"]).fit(feats(d[r == "train"], cols), d.endpoint_class[r == "train"].astype(str))
        p = e.predict(feats(d[r == "test"], cols)).astype(str)
        res[n] = X.multiclass(y, p, labels)
        rows.append(pd.DataFrame({"model": n, "exchange_id": d.exchange_id[r == "test"], "y_true": y, "y_pred": p}))
    pd.concat(rows).to_csv(out / "predictions/identification_predictions.csv.gz", index=False)
    return res


def learning_curve(d: pd.DataFrame, sp: pd.DataFrame, cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Training data grows by whole events. Scored on training and validation only; the test runs are not touched."""
    cols = cfg["features"]["behavioural"]
    r = sp["cross_run"].fillna("")
    tr, va = d[r == "train"], d[r == "validation"]
    ev = (tr.run_id + "|" + tr.meta_event.fillna("none").astype(str)).to_numpy()
    rows = []
    for rep in range(5):
        order = np.random.default_rng(cfg["seed"] + rep).permutation(np.unique(ev))
        for f in cfg["learning_curve_fractions"]:
            sub = tr[np.isin(ev, order[:max(4, int(len(order) * f))])]
            if sub.y_ai_escalation.nunique() < 2:
                continue
            for n in ("logistic_regression", "random_forest", "gradient_boosting"):
                e = make(n, cfg, cfg["seed"]).fit(feats(sub, cols), sub.y_ai_escalation)
                for part, q in (("train", sub), ("validation", va)):
                    yy, p = q.y_ai_escalation.to_numpy(), e.predict(feats(q, cols))
                    rows.append({"rep": rep, "fraction": f, "n_events": int(len(order) * f), "n_exchanges": len(sub), "model": n, "part": part,
                                 "macro_f1": float(f1_score(yy, p, average="macro", zero_division=0)),
                                 "unknown_recall": float(p[(q.endpoint_class == "unknown").to_numpy()].mean()),
                                 "n_endpoints_seen": int(sub.meta_endpoint_id.nunique())})
    return rows


def leakage(d: pd.DataFrame, sp: pd.DataFrame, cfg: dict[str, Any], ds: Path) -> dict[str, Any]:
    """Automatic leakage checks. Every check states what it looked at; `pass` false is reported, not hidden."""
    c: dict[str, dict[str, Any]] = {}
    cols = sorted({x for v in cfg["features"].values() for x in v})
    c["no forbidden or identifying column among the features"] = {"pass": not set(cols) & FORBIDDEN, "features": cols}
    r = sp["cross_run"].fillna("")
    runs = {k: set(d.run_id[r == k]) for k in ("train", "validation", "test")}
    c["train, validation and test runs are disjoint"] = {"pass": not (runs["train"] & runs["test"] or runs["train"] & runs["validation"] or
                                                                    runs["validation"] & runs["test"])}
    f = pd.util.hash_pandas_object(d[[*cols]].round(9), index=False)
    dup = set(f[r == "train"]) & set(f[r == "test"])
    c["identical feature vectors in train and test"] = {"pass": len(dup) == 0, "distinct_vectors_shared": len(dup),
                                                        "test_rows_affected": int(f[r == "test"].isin(dup).sum()), "n_test": int((r == "test").sum())}
    for n, col in (("heldout_model_family", "meta_model_family"), ("heldout_endpoint_family", "meta_api_flavor"), ("heldout_serving", "meta_serving_implementation")):
        q = sp[n].fillna("")
        ai = d.endpoint_class == "unknown"
        a, b = set(d[col][(q == "train") & ai].dropna()), set(d[col][(q == "test") & ai].dropna())
        v = set(d[col][(q == "validation") & ai].dropna())
        c[f"{n}: tested values never in training or validation"] = {"pass": not b & (a | v), "train": sorted(a), "test": sorted(b)}
    q = sp["heldout_agents"].fillna("")
    c["heldout_agents: tested agents never in training"] = {"pass": not set(d.meta_agent[q == "test"]) & set(d.meta_agent[q == "train"])}
    share = set(d.meta_task_id[r == "train"].dropna()) & set(d.meta_task_id[r == "test"].dropna())
    c["task ids shared between train and test"] = {"pass": True, "shared": len(share), "note": "the 120 tasks repeat in every run by design; prompt text is not "
                                                  "captured and never a feature, but request size repeats with the task"}
    single = {x: float(abs(np.corrcoef(d[x].astype(float).fillna(0), d.y_ai_escalation)[0, 1])) for x in cols}
    c["no single feature determines the label"] = {"pass": max(single.values()) < 0.99, "largest_abs_correlation": max(single, key=single.get), "value": max(single.values())}
    a = pd.read_csv(ds / "ml_ready/authorization_features.csv", nrows=5)
    bad = [x for x in a.columns if x in ("decision", "forwarded", "forwarding_status", "actual_execution_outcome") or x.startswith("forensic_")]
    c["authorization view has no decision, outcome or forensic column"] = {"pass": not bad, "found": bad}
    tl = pd.read_csv(ds / "data/evidence_timeline.csv", low_memory=False)
    used = tl[tl.used_in_decision]
    late = used[~used.available_before_decision]
    c["every evidence item used existed before the decision"] = {"pass": len(late) == 0, "items": len(used), "late": len(late)}
    post = tl[tl.category == "post_execution"]
    c["post-execution items were never used"] = {"pass": not post.used_in_decision.any(), "items": len(post)}
    return {"checks": c, "all_pass": all(x["pass"] for x in c.values())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default="configs/evaluation/official_v1.yaml")
    a = ap.parse_args()
    guard_output(a.out)          # never into the released dataset or the reported results
    if (ROOT / a.out).resolve().is_relative_to((ROOT / "datasets/IoT-AI-Escalation-Dataset-v1.0").resolve()):
        raise SystemExit("results are never written into the official dataset")
    ds, out, cfg = project_path(a.dataset, "dataset"), ROOT / a.out, load_yaml(project_path(a.config, "configuration file"))
    for p in ("metrics", "predictions", "tables"):
        (out / p).mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(ds / "ml_ready/escalation_detection.csv", low_memory=False)
    e = pd.read_csv(ds / "ml_ready/endpoint_identification.csv", usecols=["exchange_id", "endpoint_class"])
    d = d.merge(e, on="exchange_id", validate="one_to_one")
    sp = pd.read_csv(ds / "ml_ready/splits/escalation_detection_splits.csv", dtype=str)
    assert (sp.exchange_id == d.exchange_id).all()
    head = {"dataset": a.dataset, "dataset_manifest_sha256": file_sha256(ds / "manifests/dataset_manifest.json"),
            "config_sha256": file_sha256(project_path(a.config, "configuration file"))}
    for name, fn in (("detection", lambda: detection(d, sp, cfg, out)), ("openset", lambda: openset(d, sp, cfg, out)),
                     ("identification", lambda: identification(d, sp, cfg, out)), ("learning_curve", lambda: learning_curve(d, sp, cfg)),
                     ("leakage_audit", lambda: leakage(d, sp, cfg, ds))):
        t0 = time.perf_counter()
        (out / "metrics" / f"{name}.json").write_text(json.dumps({**head, "results": fn()}, indent=1) + "\n")
        print(f"[ml] {name} {time.perf_counter() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
