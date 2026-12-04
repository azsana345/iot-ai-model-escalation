"""Extension experiments E1-E8 (E0 is extval.baseline; E3 and E9 are recorded as not applicable).

Rules enforced in code: the original test runs never enter a training or threshold set; external test prompts never enter a training or
threshold set; thresholds come from development data only; every model input is one of the original eight features.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from iotesc.official import metrics as M
from iotesc.official.eval_ml import best_threshold, make

from .common import BASELINE, CONFIG, DATA_OUT, EXTERNAL, checksum_dir, load_cfg, load_orig_cfg, out_dir, run_record, sha256, write_json
from .data import FEATURES, X, load_external, load_original, smoke_tag

CFG, OC = load_cfg(), load_orig_cfg()
QUICK = False
MODELS = list(OC["models"])
GRID = OC["thresholds"]["grid"]


def seeds() -> list[int]:
    return CFG["seeds"][:1] if QUICK else CFG["seeds"]


def reps() -> int:
    return 100 if QUICK else CFG["bootstrap"]["reps"]


def ci(cluster: np.ndarray, fn) -> list:
    return M.cluster_ci(np.asarray(cluster), fn, reps(), CFG["bootstrap"]["seed"])


def lab(s: pd.Series) -> np.ndarray:
    """String labels as a plain object array (pandas 3 would otherwise hand numpy's variable-width string type to scikit-learn)."""
    return np.array([str(v) for v in s], dtype=object)


def rate(p: np.ndarray, cluster: np.ndarray) -> dict[str, Any]:
    p = np.asarray(p, dtype=float)
    return {"n": int(len(p)), "k": int(p.sum()), "rate": float(p.mean()) if len(p) else None, "ci95": ci(cluster, lambda ix: p[ix].mean()) if len(p) else [None, None]}


def mcnemar(a_correct: np.ndarray, b_correct: np.ndarray) -> dict[str, Any]:
    b = int((a_correct & ~b_correct).sum()); c = int((~a_correct & b_correct).sum())
    p = float(stats.binomtest(min(b, c), b + c, 0.5).pvalue) if b + c else 1.0
    return {"a_only_correct": b, "b_only_correct": c, "exact_p": p}


def fit(name: str, seed: int, Xtr: np.ndarray, ytr: np.ndarray, strata: np.ndarray | None = None) -> tuple[Any, float, int]:
    """Original estimator definition; SVM on a seeded stratified sample above the configured size (documented rule)."""
    cap = CFG["compute"]["svm_max_train_rows"]
    if name == "svm_rbf" and len(ytr) > cap:
        rng = np.random.default_rng(seed)
        st = strata if strata is not None else ytr
        ix = np.concatenate([rng.choice(np.flatnonzero(st == s), size=max(1, round(cap * (st == s).mean())), replace=False) for s in np.unique(st)])
        Xtr, ytr = Xtr[np.sort(ix)], ytr[np.sort(ix)]
    est = make(name, OC, seed)
    t0 = time.perf_counter()
    est.fit(Xtr, ytr)
    dt = time.perf_counter() - t0
    if isinstance(est, RandomForestClassifier):
        est.n_jobs = 1
    return est, dt, int(len(ytr))


def par(jobs):
    return Parallel(n_jobs=1 if QUICK else CFG["compute"]["n_jobs"], backend="loky")(jobs)


def save(od: Path, name: str, metrics: dict, extra_files: dict[str, pd.DataFrame] | None = None, command: str = "") -> None:
    write_json(od / "metrics.json", metrics)
    for fn, df in (extra_files or {}).items():
        df.to_csv(od / fn, index=False, float_format="%.6g")
    write_json(od / "config.json", {"extension_config": CFG, "extension_config_sha256": sha256(CONFIG), "original_config_sha256": sha256(BASELINE / "configs/evaluation/official_v1.yaml"),
                                    "split_manifest_sha256": sha256(DATA_OUT / "splits" / f"external_split_manifest{smoke_tag()}.csv.gz"),
                                    "features": FEATURES, "seeds": seeds(), "bootstrap_reps": reps(), "quick": QUICK})
    write_json(od / "run_record.json", run_record(f"experiments {name}"))
    checksum_dir(od)


# ------------------------------------------------------------------------------------------------------------------ data
class Data:
    def __init__(self) -> None:
        self.d, self.r = load_original()
        self.h = load_external()
        d, r, h = self.d, self.r, self.h
        self.otr, self.ova, self.ote = d[r == "train"], d[r == "validation"], d[r == "test"]
        assert set(self.ote.run_id).isdisjoint(set(self.otr.run_id) | set(self.ova.run_id))
        post, main = h.method == "POST", h.condition == "main"
        self.etr, self.eva, self.ete = (h[post & main & (h.partition == k)] for k in ("train", "validation", "test"))
        self.e_all = h[post & main]
        self.e_get_te = h[(h.method == "GET") & main & (h.partition == "test")]
        self.e_get_all = h[(h.method == "GET") & main]
        self.rob = {c: h[post & (h.condition == c)] for c in ("temp03", "temp05", "temp07", "delay", "crafted")}
        # scalability: only the models that are not in the main set are new traffic; the others are byte-identical copies of main captures
        self.names = model_names()
        sca = h[post & (h.condition == "scalability")].copy()
        sca["name"] = sca.model_id.map(self.names["scalability"])
        self.sca_new = sca[~sca.name.isin(set(self.names["main"].values()))]
        self.sca_copies = sca[sca.name.isin(set(self.names["main"].values()))]
        self.rob["scalability_new_models"] = self.sca_new
        assert set(self.ete.prompt).isdisjoint(set(self.etr.prompt) | set(self.eva.prompt))


def frozen_models() -> tuple[dict[str, Any], dict[str, float]]:
    ms = {n: pickle.loads((BASELINE / "results/official/models" / f"{n}.pkl").read_bytes()) for n in MODELS}
    cp = pd.read_csv(BASELINE / "results/official/tables/classifier_performance.csv")
    cp = cp[(cp.protocol == "cross_run") & (cp.threshold_kind == "validated_threshold")].set_index("model")
    return ms, {n: float(cp.loc[n, "threshold"]) for n in MODELS}


# ------------------------------------------------------------------------------------------------------------------ E1
def e1(D: Data) -> dict[str, Any]:
    od = out_dir("original_to_external" + smoke_tag())
    ms, th = frozen_models()
    # check that the frozen models still give the official test scores
    off = pd.read_csv(BASELINE / "results/official/predictions/detection_predictions.csv.gz")
    off = off[off.protocol_name == "cross_run"]
    check = {}
    for n, est in ms.items():
        s = est.predict_proba(X(D.ote))[:, 1]
        o = off[off.model == n].set_index("exchange_id").reindex(D.ote.exchange_id)
        check[n] = {"max_abs_score_diff_vs_official": float(np.max(np.abs(np.round(s, 6) - o.score.to_numpy()))),
                    "prediction_mismatches": int(((s >= th[n]).astype(int) != o.y_pred.to_numpy()).sum()), "threshold": th[n]}
    # original baselines rebuilt exactly as in eval_ml.fit_all
    tr = D.otr
    u = tr[tr.dst_sanctioned == 0]
    w = np.expm1(u.log_ttfr.to_numpy())
    j = [(w[u.y_ai_escalation == 1] >= g).mean() - (w[u.y_ai_escalation == 0] >= g).mean() for g in OC["rule_ttfr_grid_s"]]
    tau = OC["rule_ttfr_grid_s"][int(np.argmax(j))]
    subsets = {"main_all_POST": D.e_all, "main_test_POST": D.ete, "main_all_GET": D.e_get_all}
    res: dict[str, Any] = {"frozen_model_check": check, "rule_tau_s": tau, "label": "synthetic policy assignment: every external exchange is an exchange with "
                           "an AI endpoint the organisation never registered, i.e. an unknown AI endpoint (positive) under the original policy", "subsets": {}}
    preds = []
    for sn, q in subsets.items():
        cl = q.cluster.to_numpy()
        row = {}
        scores = {n: ms[n].predict_proba(X(q))[:, 1] for n in MODELS}
        decisions = {n: (scores[n] >= th[n]).astype(int) for n in MODELS}
        # registry semantics for an external endpoint: not known-bad, not sanctioned, unregistered
        decisions["majority"] = np.zeros(len(q), int)
        decisions["allowlist_known_bad"] = np.zeros(len(q), int)
        decisions["allowlist_not_sanctioned"] = np.ones(len(q), int)
        decisions["rule_registry_timing"] = (np.expm1(q.log_ttfr.to_numpy()) >= tau).astype(int)
        for n, p in decisions.items():
            e = rate(p, cl)
            e["by_model_id"] = {int(k): float(g.mean()) for k, g in pd.Series(p).groupby(q.model_id.to_numpy())}
            e["by_category"] = {int(k): float(g.mean()) for k, g in pd.Series(p).groupby(q.category.to_numpy())}
            if n in scores:
                e["score_quantiles"] = {str(a): float(np.quantile(scores[n], a)) for a in (0.05, 0.25, 0.5, 0.75, 0.95)}
                e["threshold"] = th[n]
            row[n] = e
        res["subsets"][sn] = row
        if sn != "main_test_POST":
            for n in MODELS:
                preds.append(pd.DataFrame({"subset": sn, "model": n, "source_id": q.source_id.to_numpy(), "score": np.round(scores[n], 6), "y_pred": decisions[n]}))
    cp = pd.read_csv(BASELINE / "results/official/tables/classifier_performance.csv")
    ref = cp[(cp.threshold_kind == "validated_threshold") & (cp.model == "gradient_boosting")].set_index("protocol")
    res["in_distribution_reference_gradient_boosting"] = {p: {"recall": float(ref.loc[p, "recall"]), "recall_unknown_ai": float(ref.loc[p, "recall_unknown_ai"])
                                                               if "recall_unknown_ai" in ref.columns and pd.notna(ref.loc[p, "recall_unknown_ai"]) else None} for p in ref.index}
    save(od, "e1", res, {"predictions.csv.gz": pd.concat(preds)})
    return res


# ------------------------------------------------------------------------------------------------------------------ E2
def _e2_job(name, seed, D):
    # integer model ids for fitting (scikit-learn 1.9.1 rejects numeric-looking string labels with class_weight="balanced"); strings for metrics
    est, dt, n = fit(name, seed, X(D.etr), D.etr.model_id.to_numpy(int), lab(D.etr.model_id.astype(str) + "|" + D.etr.prompt.astype(str)))
    out = {"model": name, "seed": seed, "train_s": dt, "n_train_used": n, "est": est}
    labels = [str(i) for i in sorted(D.etr.model_id.unique())]
    for part, q in (("validation", D.eva), ("test", D.ete)):
        y = lab(q.model_id)
        t0 = time.perf_counter()
        pr = est.predict_proba(X(q))
        pt = time.perf_counter() - t0
        p = lab(pd.Series(est.classes_[pr.argmax(1)]))
        mm = M.multiclass(y, p, labels)
        conf, correct = pr.max(1), (p == y).astype(int)
        mm["ece_top1"] = M.ece(correct, conf)[0]
        if part == "test":
            cl = q.cluster.to_numpy()
            from sklearn.metrics import f1_score
            mm["ci95_macro_f1"] = ci(cl, lambda ix: f1_score(y[ix], p[ix], average="macro", labels=labels, zero_division=0))
            mm["ci95_accuracy"] = ci(cl, lambda ix: (y[ix] == p[ix]).mean())
            mm["predict_us_per_exchange"] = 1e6 * pt / len(q)
            out["pred_test"] = p
        out[part] = mm
    return out


def e2(D: Data) -> dict[str, Any]:
    od = out_dir("external_within_dataset" + smoke_tag())
    jobs = [delayed(_e2_job)(n, s, D) for n in MODELS for s in seeds()]
    rs = par(jobs)
    res = {"task": "T2: identify the model (10 classes) from the eight features of the POST /generate exchange", "partition": "whole prompts: 36/12/12",
           "n": {"train": len(D.etr), "validation": len(D.eva), "test": len(D.ete)}, "models": {}}
    y = lab(D.ete.model_id)
    maj = pd.Series(D.etr.model_id.astype(str)).mode()[0]
    res["majority"] = M.multiclass(y, np.full(len(y), maj, dtype=object).astype(str), sorted(set(y)))
    (od / "models").mkdir(exist_ok=True)
    preds = []
    for n in MODELS:
        runs = [x for x in rs if x["model"] == n]
        res["models"][n] = {"per_seed": [{k: v for k, v in x.items() if k not in ("est", "pred_test")} for x in runs],
                            "test_macro_f1_mean": float(np.mean([x["test"]["macro_f1"] for x in runs])),
                            "test_macro_f1_sd": float(np.std([x["test"]["macro_f1"] for x in runs], ddof=1)) if len(runs) > 1 else None,
                            "test_accuracy_mean": float(np.mean([x["test"]["accuracy"] for x in runs]))}
        for x in runs:
            (od / "models" / f"{n}_seed{x['seed']}.pkl").write_bytes(pickle.dumps(x["est"]))
            preds.append(pd.DataFrame({"model": n, "seed": x["seed"], "source_id": D.ete.source_id.to_numpy(), "y_true": y, "y_pred": x["pred_test"]}))
    save(od, "e2", res, {"predictions.csv.gz": pd.concat(preds)})
    return res


# ------------------------------------------------------------------------------------------------------------------ E4
def t1_sets(D: Data, seed: int) -> dict[str, tuple[pd.DataFrame, pd.DataFrame]]:
    """Training and validation frames for the shared task T1 (label column y)."""
    o_tr, o_va = D.otr.assign(y=D.otr.t1, src="original"), D.ova.assign(y=D.ova.t1, src="original")
    e_tr, e_va = D.etr.assign(y=1, src="external"), D.eva.assign(y=1, src="external")
    n_pos = int(o_tr.y.sum())
    rng = np.random.default_rng(seed)
    per = max(1, n_pos // e_tr.model_id.nunique())
    e_small = pd.concat([g.iloc[rng.choice(len(g), size=min(per, len(g)), replace=False)] for _, g in e_tr.groupby("model_id")])
    dup = o_tr[o_tr.y == 1]
    o_dup = dup.iloc[rng.integers(0, len(dup), len(e_small))]
    both_va = pd.concat([o_va, e_va])
    return {"A_original_only": (o_tr, o_va), "B_combined": (pd.concat([o_tr, e_tr]), both_va),
            "C_combined_size_matched": (pd.concat([o_tr, e_small]), both_va), "D_original_duplicated_size_matched": (pd.concat([o_tr, o_dup]), o_va)}


def _e4_job(cond, name, seed, D):
    tr, va = t1_sets(D, seed)[cond]
    strata = (tr.src + "|" + tr.y.astype(str)).to_numpy()
    est, dt, n = fit(name, seed, X(tr), tr.y.to_numpy(), strata)
    sv = est.predict_proba(X(va))[:, 1]
    t = best_threshold(va.y.to_numpy(), sv, GRID)
    out = {"condition": cond, "model": name, "seed": seed, "threshold": t, "train_s": dt, "n_train": len(tr), "n_train_used": n,
           "n_train_external": int((tr.src == "external").sum()), "est": est}
    s = est.predict_proba(X(D.ote))[:, 1]
    p = (s >= t).astype(int)
    y = D.ote.t1.to_numpy()
    e = M.binary(y, p, s)
    from sklearn.metrics import f1_score
    e["ci95_macro_f1"] = ci(D.ote.cluster.to_numpy(), lambda ix: f1_score(y[ix], p[ix], average="macro", zero_division=0))
    e["recall_by_endpoint_class"] = {k: float(g.mean()) for k, g in pd.Series(p[y == 1]).groupby(D.ote.endpoint_class.to_numpy()[y == 1])}
    e["ece"] = M.ece(y, s)[0]
    out["original_test"] = e
    out["original_test_pred"] = p
    for nm, q in (("external_test_POST", D.ete), ("external_test_GET", D.e_get_te)):
        sq = est.predict_proba(X(q))[:, 1]
        pq = (sq >= t).astype(int)
        out[nm] = rate(pq, q.cluster.to_numpy())
        out[nm]["mean_score"] = float(sq.mean())
        out[nm]["by_model_id"] = {int(k): float(g.mean()) for k, g in pd.Series(pq).groupby(q.model_id.to_numpy())}
        out[nm + "_pred"] = pq
    return out


def e4(D: Data) -> dict[str, Any]:
    od = out_dir("combined_training" + smoke_tag())
    conds = ["A_original_only", "B_combined", "C_combined_size_matched", "D_original_duplicated_size_matched"]
    rs = par([delayed(_e4_job)(c, n, s, D) for c in conds for n in MODELS for s in seeds()])
    res = {"task": "T1: AI-service exchange vs non-AI service exchange", "conditions": {
        "A_original_only": "original dev1 only; threshold on dev2",
        "B_combined": "dev1 + all external training prompts (POST); threshold on dev2 + external validation",
        "C_combined_size_matched": "dev1 + external training POST sampled to the number of dev1 AI exchanges (balanced over models); threshold on dev2 + external validation",
        "D_original_duplicated_size_matched": "dev1 + the same number of resampled dev1 AI exchanges (more rows, no new diversity); threshold on dev2"},
        "results": {}}
    (od / "models").mkdir(exist_ok=True)
    preds = []
    for c in conds:
        res["results"][c] = {}
        for n in MODELS:
            runs = [x for x in rs if x["condition"] == c and x["model"] == n]
            agg = lambda f: [f(x) for x in runs]  # noqa: E731
            res["results"][c][n] = {
                "per_seed": [{k: v for k, v in x.items() if k not in ("est",) and not k.endswith("_pred")} for x in runs],
                "original_macro_f1_mean": float(np.mean(agg(lambda x: x["original_test"]["macro_f1"]))),
                "original_macro_f1_sd": float(np.std(agg(lambda x: x["original_test"]["macro_f1"]), ddof=1)) if len(runs) > 1 else None,
                "original_fpr_mean": float(np.mean(agg(lambda x: x["original_test"]["fpr"]))),
                "external_recall_mean": float(np.mean(agg(lambda x: x["external_test_POST"]["rate"]))),
                "external_recall_sd": float(np.std(agg(lambda x: x["external_test_POST"]["rate"]), ddof=1)) if len(runs) > 1 else None,
                "external_get_recall_mean": float(np.mean(agg(lambda x: x["external_test_GET"]["rate"]))) if len(D.e_get_te) else None}
            for x in runs:
                (od / "models" / f"{c}_{n}_seed{x['seed']}.pkl").write_bytes(pickle.dumps(x["est"]))
                preds.append(pd.DataFrame({"condition": c, "model": n, "seed": x["seed"], "set": "original_test", "id": D.ote.exchange_id.to_numpy(),
                                           "y_true": D.ote.t1.to_numpy(), "y_pred": x["original_test_pred"]}))
                preds.append(pd.DataFrame({"condition": c, "model": n, "seed": x["seed"], "set": "external_test_POST", "id": D.ete.source_id.to_numpy(),
                                           "y_true": 1, "y_pred": x["external_test_POST_pred"]}))
    # paired comparisons on identical observations (gradient boosting, first seed)
    g = {c: next(x for x in rs if x["condition"] == c and x["model"] == "gradient_boosting" and x["seed"] == seeds()[0]) for c in conds}
    yt = D.ote.t1.to_numpy()
    res["paired_gradient_boosting_first_seed"] = {
        f"{a}_vs_{b}": {"original_test": mcnemar(g[a]["original_test_pred"] == yt, g[b]["original_test_pred"] == yt),
                        "external_test_POST": mcnemar(g[a]["external_test_POST_pred"] == 1, g[b]["external_test_POST_pred"] == 1)}
        for a, b in (("A_original_only", "B_combined"), ("C_combined_size_matched", "D_original_duplicated_size_matched"), ("A_original_only", "C_combined_size_matched"))}
    # dataset-source diagnostic: can AI exchanges of the two datasets be told apart?
    diag = {}
    for s in seeds():
        tr = pd.concat([D.otr[D.otr.t1 == 1].assign(z=0), D.etr.assign(z=1)])
        va = pd.concat([D.ova[D.ova.t1 == 1].assign(z=0), D.eva.assign(z=1)])
        est = make("gradient_boosting", OC, s).fit(X(tr), tr.z)
        sc = est.predict_proba(X(va))[:, 1]
        diag[s] = {"auc": float(roc_auc_score(va.z, sc)), "balanced_accuracy": float(((sc >= 0.5) == va.z).groupby(va.z).mean().mean())}
    res["dataset_source_classifier_AI_only"] = {"per_seed": diag, "auc_mean": float(np.mean([v["auc"] for v in diag.values()])),
                                                 "note": "trained on dev1 AI vs external training POST, scored on dev2 AI vs external validation POST"}
    save(od, "e4", res, {"predictions.csv.gz": pd.concat(preds)})
    return res


# ------------------------------------------------------------------------------------------------------------------ E5
def _e5_job(kind, held, seed, D):
    col = "model_id" if kind == "model" else "category"
    o_tr, o_va = D.otr.assign(y=D.otr.t1), D.ova.assign(y=D.ova.t1)
    tr = pd.concat([o_tr, D.etr[D.etr[col] != held].assign(y=1)])
    va = pd.concat([o_va, D.eva[D.eva[col] != held].assign(y=1)])
    est = make("gradient_boosting", OC, seed).fit(X(tr), tr.y)
    t = best_threshold(va.y.to_numpy(), est.predict_proba(X(va))[:, 1], GRID)
    q = D.ete[D.ete[col] == held]
    p = (est.predict_proba(X(q))[:, 1] >= t).astype(int)
    from sklearn.metrics import f1_score
    po = (est.predict_proba(X(D.ote))[:, 1] >= t).astype(int)
    return {"kind": kind, "held_out": int(held), "seed": seed, "threshold": t, "recall_unseen": rate(p, q.cluster.to_numpy()),
            "original_test_macro_f1": float(f1_score(D.ote.t1, po, average="macro"))}


def e5(D: Data, e4res: dict | None) -> dict[str, Any]:
    od = out_dir("domain_generalization" + smoke_tag())
    jobs = [delayed(_e5_job)("model", m, s, D) for m in sorted(D.etr.model_id.unique()) for s in seeds()]
    jobs += [delayed(_e5_job)("category", c, s, D) for c in sorted(D.etr.category.unique()) for s in seeds()]
    rs = par(jobs)
    res = {"task": "T1 with one external model (or prompt category) removed from training and validation, tested on it", "folds": [], "in_domain_reference": {}}
    for x in rs:
        res["folds"].append(x)
    if e4res:
        b = e4res["results"]["B_combined"]["gradient_boosting"]["per_seed"]
        res["in_domain_reference"]["B_combined_recall_by_model_mean"] = {
            str(m): float(np.mean([s["external_test_POST"]["by_model_id"].get(m, np.nan) for s in b])) for m in sorted(D.ete.model_id.unique())}
    summ = {}
    for kind in ("model", "category"):
        f = [x for x in rs if x["kind"] == kind]
        by = {}
        for h in sorted({x["held_out"] for x in f}):
            v = [x["recall_unseen"]["rate"] for x in f if x["held_out"] == h]
            by[h] = {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)) if len(v) > 1 else None}
        summ[kind] = {"by_held_out": by, "macro_mean_recall": float(np.mean([v["mean"] for v in by.values()])),
                      "min_recall": float(min(v["mean"] for v in by.values()))}
    res["summary"] = summ
    res["not_applicable"] = {"serving_implementation": "one serving implementation in the external data", "protocol": "plaintext HTTP only",
                             "collection_session": "one collection environment"}
    save(od, "e5", res)
    return res


# ------------------------------------------------------------------------------------------------------------------ E6
def _os_methods(Xtr, ytr, scaler, seed):
    """Open-set scorers as in the original eval_ml.openset: classifier maximum probability, or negative mean kNN distance."""
    out = {}
    for method in ("gradient_boosting_msp", "random_forest_msp", "logistic_regression_msp"):
        est = make(method.removesuffix("_msp"), OC, seed).fit(Xtr, ytr)
        if isinstance(est, RandomForestClassifier):
            est.n_jobs = 1
        out[method] = lambda f, est=est: (lab(pd.Series(est.classes_[est.predict_proba(f).argmax(1)])), est.predict_proba(f).max(1))
    nn = NearestNeighbors(n_neighbors=OC["open_set"]["knn_k"]).fit(scaler.transform(Xtr))

    def knn(f, nn=nn, yt=ytr):
        dd, ix = nn.kneighbors(scaler.transform(f))
        return np.array([str(pd.Series(q).mode().sort_values().iloc[0]) for q in yt[ix]], dtype=object), -dd.mean(1)
    out["knn_distance"] = knn
    return out


def model_names() -> dict[str, dict[int, str]]:
    """model number -> name per archive, from the creators' feature JSON (labels only)."""
    names = {}
    for arc, cond in (("features-complete.zip", "main"), ("features-scalability.zip", "scalability")):
        z = zipfile.ZipFile(EXTERNAL / "raw" / arc)
        m: dict[int, str] = {}
        for n in z.namelist():
            if not n.endswith(".json"):
                continue
            k = int(n.split("/")[-1].split("-")[0][1:])
            if k in m:
                continue
            m[k] = json.loads(z.read(n))[0]["model"]
            if cond == "main" and len(m) == 10:
                break
        names[cond] = dict(sorted(m.items()))
    return names


def e6(D: Data) -> dict[str, Any]:
    od = out_dir("open_set" + smoke_tag())
    oc = OC["open_set"]
    d, r = D.d, D.r
    res: dict[str, Any] = {}
    # (a) the original open-set method rebuilt exactly, checked against the official predictions, then shown the external traffic
    known = d.endpoint_class.isin(oc["known_classes"]).to_numpy()
    olab = np.where(known, d.endpoint_class, "unknown").astype(object)
    tr, va = (r == "train").to_numpy() & known, (r == "validation").to_numpy() & known
    sc = StandardScaler().fit(X(d[tr]))
    seed0 = OC["seed"]
    meths = _os_methods(X(d[tr]), olab[tr].astype(str), sc, seed0)     # exactly as the original call
    off = pd.read_csv(BASELINE / "results/official/predictions/openset_predictions.csv.gz")
    te = (r == "test").to_numpy()
    a: dict[str, Any] = {"known_classes": oc["known_classes"], "methods": {}}
    for mname, pc in meths.items():
        tau = float(np.quantile(pc(X(d[va]))[1], 1 - oc["known_acceptance_target"]))
        c, conf = pc(X(d[te]))
        p = np.where(conf >= tau, c, "unknown").astype(object)
        o = off[off.method == mname].set_index("exchange_id").reindex(d.exchange_id[te])
        entry = {"tau": tau, "reproduces_official_predictions": float((o.y_pred.to_numpy() == p).mean()),
                 "original_all_test": {k: v for k, v in M.open_set(olab[te], known[te], c, conf, p).items() if k not in ("oscr_curve", "risk_coverage")}}
        for sn, q in (("external_main_all_POST", D.e_all), ("external_main_test_POST", D.ete), ("external_main_all_GET", D.e_get_all)):
            cq, fq = pc(X(q))
            rej = (fq < tau).astype(int)
            entry[sn] = {"rejected_as_unknown": rate(rej, q.cluster.to_numpy()), "closed_set_class_if_accepted": pd.Series(cq[rej == 0]).value_counts().to_dict(),
                         "confidence_quantiles": {str(x): float(np.quantile(fq, x)) for x in (0.05, 0.5, 0.95)}}
        a["methods"][mname] = entry
    res["a_original_open_set_on_external"] = a
    res["a_note"] = "the external endpoints are AI endpoints the original model never saw; rejection as unknown is the desired behaviour; not-unknown is not an authorization verdict"
    # (b) within the external data: known = models 1-10 trained on the main training prompts; unknown = the scalability models that are not
    # in the main set (new traffic). Known test traffic = main test prompts of the same category as the scalability set (and, as a second view,
    # all main test prompts). The scalability captures of main models are copies of main captures and are not used.
    nm = D.names
    ytr = D.etr.model_id.to_numpy(int)
    scx = StandardScaler().fit(X(D.etr))
    cats = sorted(D.sca_new.category.unique())
    b = {"model_names_main": nm["main"], "model_names_scalability": nm["scalability"], "new_models": sorted(D.sca_new.name.unique()),
         "n_scalability_copies_excluded": int(len(D.sca_copies)), "unknown_categories": cats, "views": {}}
    for view, known_q in (("same_category", D.ete[D.ete.category.isin(cats)]), ("all_categories", D.ete)):
        q = pd.concat([known_q.assign(lab=known_q.model_id.astype(str)), D.sca_new.assign(lab="unknown")])
        kn = (q.lab != "unknown").to_numpy()
        ylab = q.lab.to_numpy(dtype=object)
        v = {"n_known": int(kn.sum()), "n_unknown": int((~kn).sum()), "per_seed": {}}
        for s in seeds():
            ms = _os_methods(X(D.etr), ytr, scx, s)
            v["per_seed"][s] = {}
            for mname, pc in ms.items():
                if mname in ("logistic_regression_msp", "knn_distance") and s != seeds()[0]:
                    continue                           # deterministic; one run
                tau = float(np.quantile(pc(X(D.eva))[1], 1 - CFG["known_acceptance_target"]))
                c, conf = pc(X(q))
                p = np.where(conf >= tau, c, "unknown").astype(object)
                mm = M.open_set(ylab, kn, c, conf, p)
                v["per_seed"][s][mname] = {k: x for k, x in mm.items() if k not in ("oscr_curve",)} | {"tau": tau}
        b["views"][view] = v
    res["b_external_open_set_new_models"] = b
    # (c) leave-one-model-out open set inside the main set (gradient boosting, first seed)
    cfold = []
    for m in sorted(D.etr.model_id.unique())[: (2 if QUICK else None)]:
        trm, vam = D.etr[D.etr.model_id != m], D.eva[D.eva.model_id != m]
        est = make("gradient_boosting", OC, seeds()[0]).fit(X(trm), trm.model_id.to_numpy(int))
        tau = float(np.quantile(est.predict_proba(X(vam)).max(1), 1 - CFG["known_acceptance_target"]))
        pr = est.predict_proba(X(D.ete))
        c, conf = lab(pd.Series(est.classes_[pr.argmax(1)])), pr.max(1)
        y = np.where(D.ete.model_id == m, "unknown", D.ete.model_id.astype(str)).astype(object)
        k = (D.ete.model_id != m).to_numpy()
        p = np.where(conf >= tau, c, "unknown").astype(object)
        mm = M.open_set(y, k, c, conf, p)
        cfold.append({"held_out_model": int(m), **{x: mm[x] for x in ("unknown_recall", "unknown_precision", "known_false_rejection_rate",
                                                                      "auroc_known_vs_unknown", "known_accuracy", "fpr_at_95_tpr") if x in mm}})
    res["c_leave_one_model_out"] = {"folds": cfold, "mean_unknown_recall": float(np.mean([f["unknown_recall"] for f in cfold])),
                                    "mean_auroc": float(np.mean([f["auroc_known_vs_unknown"] for f in cfold]))}
    save(od, "e6", res)
    return res


# ------------------------------------------------------------------------------------------------------------------ E7
def _e7_job(set_name, cols, task, seed, D):
    from sklearn.metrics import f1_score
    if task == "T0":
        est = make("gradient_boosting", OC, seed).fit(X(D.otr, cols), D.otr.y_ai_escalation)
        po = est.predict(X(D.ote, cols))
        pe = est.predict(X(D.ete, cols))
        return {"set": set_name, "task": task, "seed": seed, "original_macro_f1": float(f1_score(D.ote.y_ai_escalation, po, average="macro")),
                "external_recall": float(pe.mean())}
    if task in ("T1_A", "T1_B"):
        tr = D.otr.assign(y=D.otr.t1) if task == "T1_A" else pd.concat([D.otr.assign(y=D.otr.t1), D.etr.assign(y=1)])
        va = D.ova.assign(y=D.ova.t1) if task == "T1_A" else pd.concat([D.ova.assign(y=D.ova.t1), D.eva.assign(y=1)])
        est = make("gradient_boosting", OC, seed).fit(X(tr, cols), tr.y)
        t = best_threshold(va.y.to_numpy(), est.predict_proba(X(va, cols))[:, 1], GRID)
        po = (est.predict_proba(X(D.ote, cols))[:, 1] >= t).astype(int)
        pe = (est.predict_proba(X(D.ete, cols))[:, 1] >= t).astype(int)
        return {"set": set_name, "task": task, "seed": seed, "original_macro_f1": float(f1_score(D.ote.t1, po, average="macro")),
                "original_fpr": float(po[D.ote.t1.to_numpy() == 0].mean()), "external_recall": float(pe.mean())}
    est = make("gradient_boosting", OC, seed).fit(X(D.etr, cols), D.etr.model_id.to_numpy(int))
    p = lab(pd.Series(est.predict(X(D.ete, cols))))
    return {"set": set_name, "task": task, "seed": seed, "external_id_macro_f1": float(f1_score(lab(D.ete.model_id), p, average="macro"))}


def e7(D: Data) -> dict[str, Any]:
    od = out_dir("feature_ablation" + smoke_tag())
    sets = {"all_eight": FEATURES, **CFG["feature_groups"], **{f"without_{c}": [x for x in FEATURES if x != c] for c in FEATURES}}
    jobs = []
    for sn, cols in sets.items():
        for task in ("T0", "T1_A", "T1_B"):
            jobs += [delayed(_e7_job)(sn, cols, task, s, D) for s in seeds()]
        jobs.append(delayed(_e7_job)(sn, cols, "T2", seeds()[0], D))
    rs = par(jobs)
    tab = pd.DataFrame(rs)
    summ = tab.groupby(["task", "set"]).mean(numeric_only=True).drop(columns="seed").reset_index()
    res = {"note": "gradient boosting only; T0/T1 five seeds, T2 first seed; T0 uses threshold 0.5 as the original ablation; T1 thresholds from development data",
           "summary": summ.to_dict(orient="records")}
    # permutation importance on both test sets
    ms, th = frozen_models()
    pi = {}
    rs0 = np.random.RandomState(CFG["seeds"][0])
    from sklearn.metrics import make_scorer, recall_score, f1_score
    rec = make_scorer(lambda y, p: recall_score(y, p, zero_division=0))
    sub_o = D.ote; sub_e = D.ete.sample(n=min(len(D.ete), 4000), random_state=rs0) if not QUICK else D.ete
    f0 = ms["gradient_boosting"]
    pi["T0_frozen_original_test_macro_f1"] = permutation_importance(f0, X(sub_o), sub_o.y_ai_escalation, scoring=make_scorer(f1_score, average="macro"),
                                                                   n_repeats=10, random_state=CFG["seeds"][0]).importances_mean
    pi["T0_frozen_external_test_recall"] = permutation_importance(f0, X(sub_e), np.ones(len(sub_e), int), scoring=rec, n_repeats=10,
                                                                 random_state=CFG["seeds"][0]).importances_mean
    trb = pd.concat([D.otr.assign(y=D.otr.t1), D.etr.assign(y=1)])
    gb = make("gradient_boosting", OC, CFG["seeds"][0]).fit(X(trb), trb.y)
    pi["T1_B_original_test_macro_f1"] = permutation_importance(gb, X(sub_o), sub_o.t1, scoring=make_scorer(f1_score, average="macro"), n_repeats=10,
                                                              random_state=CFG["seeds"][0]).importances_mean
    pi["T1_B_external_test_recall"] = permutation_importance(gb, X(sub_e), np.ones(len(sub_e), int), scoring=rec, n_repeats=10,
                                                            random_state=CFG["seeds"][0]).importances_mean
    res["permutation_importance"] = {k: dict(zip(FEATURES, map(float, v))) for k, v in pi.items()}
    res["permutation_importance_note"] = "threshold 0.5 (predict); external test subsampled to 4,000 rows with a fixed seed"
    # domain shift per feature
    groups = {"original_AI": D.d[D.d.t1 == 1], "original_nonAI": D.d[D.d.t1 == 0], "external_POST": D.e_all, "external_GET": D.e_get_all}
    shift = []
    for a_, b_ in (("original_AI", "external_POST"), ("original_nonAI", "external_POST"), ("original_AI", "original_nonAI"), ("original_AI", "external_GET")):
        for f in FEATURES:
            u, v = groups[a_][f].astype(float).fillna(0).to_numpy(), groups[b_][f].astype(float).fillna(0).to_numpy()
            sd = np.sqrt((u.var(ddof=1) + v.var(ddof=1)) / 2)
            shift.append({"a": a_, "b": b_, "feature": f, "ks": float(stats.ks_2samp(u, v).statistic), "wasserstein": float(stats.wasserstein_distance(u, v)),
                          "smd": float((v.mean() - u.mean()) / sd) if sd > 0 else None, "median_a": float(np.median(u)), "median_b": float(np.median(v))})
    res["domain_shift"] = shift
    rng = np.random.default_rng(CFG["seeds"][0])
    samp = pd.concat([g.iloc[rng.choice(len(g), size=min(len(g), 3000), replace=False)].assign(group=k) for k, g in groups.items()])
    z = StandardScaler().fit_transform(X(samp))
    pca = PCA(n_components=2, random_state=CFG["seeds"][0]).fit(z)
    pc = pca.transform(z)
    pcdf = pd.DataFrame({"group": samp.group.to_numpy(), "pc1": pc[:, 0], "pc2": pc[:, 1]})
    res["pca_explained_variance"] = pca.explained_variance_ratio_.tolist()
    save(od, "e7", res, {"ablation_runs.csv": tab, "domain_shift.csv": pd.DataFrame(shift), "pca_points.csv": pcdf})
    return res


# ------------------------------------------------------------------------------------------------------------------ E8
def e8(D: Data) -> dict[str, Any]:
    od = out_dir("robustness" + smoke_tag())
    ms, th = frozen_models()
    from .common import RESULTS
    e4dir, e2dir = RESULTS / ("combined_training" + smoke_tag()) / "models", RESULTS / ("external_within_dataset" + smoke_tag()) / "models"
    b_models = {s: pickle.loads((e4dir / f"B_combined_gradient_boosting_seed{s}.pkl").read_bytes()) for s in seeds()}
    e4m = json.loads((RESULTS / ("combined_training" + smoke_tag()) / "metrics.json").read_text())
    b_th = {x["seed"]: x["threshold"] for x in e4m["results"]["B_combined"]["gradient_boosting"]["per_seed"]}
    id_models = {s: pickle.loads((e2dir / f"gradient_boosting_seed{s}.pkl").read_bytes()) for s in seeds()}
    conds = {"reference_main_test": D.ete, **D.rob}
    res: dict[str, Any] = {"note": "each condition evaluated separately; 'unseen prompts' keeps only prompts that are in the main test partition or not in the main set "
                           "(prompts seen in training or validation are excluded for trained models)", "conditions": {}}
    for cn, q in conds.items():
        q = q.copy()
        q["main_id"] = np.nan if cn == "scalability_new_models" else q.model_id     # new models have no identity in the main set
        unseen = ~q.prompt_partition.isin(["train", "validation"]).to_numpy() if cn != "reference_main_test" else np.ones(len(q), bool)
        cl = q.cluster.to_numpy()
        e: dict[str, Any] = {"n": len(q), "n_unseen_prompts": int(unseen.sum()), "prompt_partition": q.drop_duplicates("prompt").prompt_partition.value_counts().to_dict()}
        p0 = (ms["gradient_boosting"].predict_proba(X(q))[:, 1] >= th["gradient_boosting"]).astype(int)
        e["E1_frozen_gradient_boosting_recall"] = rate(p0, cl)
        rb = []
        for s, m in b_models.items():
            pb = (m.predict_proba(X(q))[:, 1] >= b_th[s]).astype(int)
            rb.append({"all": float(pb.mean()), "unseen_prompts": float(pb[unseen].mean()) if unseen.any() else None})
        e["E4_B_combined_gradient_boosting_recall"] = {"per_seed": rb, "mean_all": float(np.mean([x["all"] for x in rb])),
                                                       "mean_unseen_prompts": float(np.mean([x["unseen_prompts"] for x in rb])) if unseen.any() else None}
        known = q.main_id.notna().to_numpy()
        ok = known & unseen
        if ok.any():
            acc = []
            for s, m in id_models.items():
                p = lab(pd.Series(m.predict(X(q[ok]))))
                acc.append(float((p == lab(q.main_id[ok].astype(int))).mean()))
            e["E2_identification_accuracy_unseen_prompts_known_models"] = {"per_seed": acc, "mean": float(np.mean(acc)), "n": int(ok.sum())}
        e["feature_medians"] = {f: float(q[f].median()) for f in FEATURES}
        res["conditions"][cn] = e
    save(od, "e8", res)
    return res


# ------------------------------------------------------------------------------------------------------------------ registry
def registry() -> None:
    from .common import RESULTS
    rows = [
        ("E0", "baseline reproduction", "see results/baseline_verification", "original analysis recalculated with the original pipeline in a writable copy"),
        ("E1", "original -> external, frozen models", "done", "recall only: the external data has one class; label is a synthetic policy assignment"),
        ("E2", "external within-dataset (model identification)", "done", "binary task invalid (no negative class)"),
        ("E3", "external -> original", "NOT APPLICABLE", "a binary detector cannot be trained from external data, which contains positives only"),
        ("E4", "combined training, shared task T1", "done", "with size-matched controls and a dataset-source diagnostic"),
        ("E5", "leave-one-domain-out", "done for model and prompt category", "serving implementation, protocol and session: one value each in the external data"),
        ("E6", "open set", "done", "original method on external traffic; external scalability models; leave-one-model-out"),
        ("E7", "feature ablation and domain shift", "done", "gradient boosting; permutation importance; KS/Wasserstein/SMD; PCA"),
        ("E8", "robustness", "done", "temperature 0.3/0.5/0.7, delay, crafted prompts, scalability"),
        ("E9", "authorization integration", "NOT APPLICABLE", "no identity, policy, integrity evidence or decision ground truth in the external data; UAR/LAR cannot be validated"),
    ]
    p = RESULTS / f"experiment_registry{smoke_tag()}.csv"
    pd.DataFrame(rows, columns=["experiment", "name", "status", "reason"]).to_csv(p, index=False)


def main() -> None:
    global QUICK
    ap = argparse.ArgumentParser()
    ap.add_argument("which", nargs="*", default=["all"])
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    QUICK = a.quick
    which = ["e1", "e2", "e4", "e5", "e6", "e7", "e8"] if "all" in a.which else a.which
    t0 = time.time()
    D = Data()
    print(f"[experiments] data: original train/val/test {len(D.otr)}/{len(D.ova)}/{len(D.ote)}, external POST train/val/test {len(D.etr)}/{len(D.eva)}/{len(D.ete)}", flush=True)
    e4res = None
    for w in which:
        t = time.time()
        r = {"e1": e1, "e2": e2, "e4": e4, "e6": e6, "e7": e7, "e8": e8}.get(w)
        if w == "e5":
            from .common import RESULTS
            mp = RESULTS / ("combined_training" + smoke_tag()) / "metrics.json"
            e4res = e4res or (json.loads(mp.read_text()) if mp.exists() else None)
            e5(D, e4res)
        else:
            out = r(D)
            if w == "e4":
                e4res = out
        print(f"[experiments] {w} done in {time.time() - t:.0f} s", flush=True)
    registry()
    print(f"[experiments] all requested experiments done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
