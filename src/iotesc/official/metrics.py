"""Metric definitions of the official evaluation."""
from __future__ import annotations

from typing import Any

import numpy as np
from sklearn import metrics as M

NA = None


def binary(y: np.ndarray, p: np.ndarray, score: np.ndarray | None = None) -> dict[str, Any]:
    tn, fp, fn, tp = M.confusion_matrix(y, p, labels=[0, 1]).ravel()
    r = lambda a, b: float(a / b) if b else NA  # noqa: E731
    both = 0 < int(y.sum()) < len(y)
    out = {"n": len(y), "support_positive": int(y.sum()), "support_negative": int((1 - y).sum()), "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
           "accuracy": r(tp + tn, len(y)), "balanced_accuracy": float(M.balanced_accuracy_score(y, p)) if both else NA,
           "precision": r(tp, tp + fp), "recall": r(tp, tp + fn), "f1": r(2 * tp, 2 * tp + fp + fn),
           "macro_precision": float(M.precision_score(y, p, average="macro", zero_division=0)),
           "macro_recall": float(M.recall_score(y, p, average="macro", zero_division=0)) if both else NA,
           "macro_f1": float(M.f1_score(y, p, average="macro", zero_division=0)) if both else NA,
           "micro_f1": float(M.f1_score(y, p, average="micro", zero_division=0)),
           "weighted_f1": float(M.f1_score(y, p, average="weighted", zero_division=0)),
           "fpr": r(fp, fp + tn), "fnr": r(fn, fn + tp), "tpr": r(tp, tp + fn), "tnr": r(tn, tn + fp), "specificity": r(tn, tn + fp),
           "mcc": float(M.matthews_corrcoef(y, p)) if both else NA, "roc_auc": NA, "average_precision": NA, "pr_auc_trapezoid": NA}
    if score is not None and both and len(np.unique(score)) > 2:            # no AUC from hard labels
        pr, rc, _ = M.precision_recall_curve(y, score)
        out.update(roc_auc=float(M.roc_auc_score(y, score)), average_precision=float(M.average_precision_score(y, score)),
                   pr_auc_trapezoid=float(M.auc(rc, pr)))
    return out


def multiclass(y: np.ndarray, p: np.ndarray, labels: list[str]) -> dict[str, Any]:
    pr, rc, f1, sup = M.precision_recall_fscore_support(y, p, labels=labels, zero_division=0)
    agg = {}
    for a in ("macro", "micro", "weighted"):
        x = M.precision_recall_fscore_support(y, p, labels=labels, average=a, zero_division=0)
        agg |= {f"{a}_precision": float(x[0]), f"{a}_recall": float(x[1]), f"{a}_f1": float(x[2])}
    return {"n": len(y), "accuracy": float((y == p).mean()), "balanced_accuracy": float(np.mean([r for r, s in zip(rc, sup, strict=True) if s])),
            "mcc": float(M.matthews_corrcoef(y, p)), **agg, "labels": labels, "confusion": M.confusion_matrix(y, p, labels=labels).tolist(),
            "per_class": {c: {"precision": float(a), "recall": float(b), "f1": float(d), "support": int(s)}
                          for c, a, b, d, s in zip(labels, pr, rc, f1, sup, strict=True)}}


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> tuple[float, list[dict[str, float]]]:
    """Expected calibration error of the positive-class probability, equal-width bins."""
    idx = np.minimum((p * bins).astype(int), bins - 1)
    rows, e = [], 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            conf, acc = float(p[m].mean()), float(y[m].mean())
            e += m.mean() * abs(conf - acc)
            rows.append({"bin": b, "n": int(m.sum()), "mean_probability": conf, "observed_rate": acc})
    return float(e), rows


def cluster_ci(cluster: np.ndarray, fn, reps: int, seed: int) -> list[float | None]:
    """Percentile interval of fn(row indices), resampling whole clusters."""
    u, inv = np.unique(cluster, return_inverse=True)
    members = np.split(np.argsort(inv, kind="stable"), np.cumsum(np.bincount(inv))[:-1])
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(reps):
        ix = np.concatenate([members[i] for i in rng.integers(0, len(u), len(u))])
        v = fn(ix)
        if v is not None and np.isfinite(v):
            vals.append(v)
    return [float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))] if vals else [NA, NA]


def open_set(y: np.ndarray, known: np.ndarray, closed_pred: np.ndarray, conf: np.ndarray, pred: np.ndarray) -> dict[str, Any]:
    """y: class or 'unknown'. closed_pred: best known class. conf: higher = more known. pred: class or 'unknown'."""
    k, u = known, ~known
    ok = closed_pred == y
    out = {"n_known": int(k.sum()), "n_unknown": int(u.sum()), "known_accuracy": float((pred[k] == y[k]).mean()),
           "known_accuracy_closed_set": float(ok[k].mean()),
           "known_macro_f1": float(M.f1_score(y[k], pred[k], labels=sorted(set(y[k])), average="macro", zero_division=0)),
           "open_set_accuracy": float((pred == y).mean())}
    pu = pred == "unknown"
    tp, fp, fn = int((pu & u).sum()), int((pu & k).sum()), int((~pu & u).sum())
    out.update(unknown_precision=tp / (tp + fp) if tp + fp else NA, unknown_recall=tp / (tp + fn) if tp + fn else NA,
               unknown_f1=2 * tp / (2 * tp + fp + fn) if tp + fp + fn else NA, unknown_rejection_rate=tp / (tp + fn) if tp + fn else NA,
               unknown_false_acceptance_rate=fn / (tp + fn) if tp + fn else NA, known_false_rejection_rate=fp / int(k.sum()) if k.any() else NA)
    if k.any() and u.any():
        fpr, tpr, _ = M.roc_curve(k.astype(int), conf)
        out["auroc_known_vs_unknown"] = float(M.auc(fpr, tpr))
        out["fpr_at_95_tpr"] = float(fpr[np.argmax(tpr >= 0.95)])
        ths = np.unique(conf)[::-1]
        ccr = np.array([((conf[k] >= t) & ok[k]).mean() for t in ths])
        fa = np.array([(conf[u] >= t).mean() for t in ths])
        out["oscr_area"] = float(np.trapezoid(np.r_[0, ccr], np.r_[0, fa]))
        pick = np.linspace(0, len(ths) - 1, min(200, len(ths))).astype(int)
        out["oscr_curve"] = {"fpr_unknown": fa[pick].tolist(), "correct_known": ccr[pick].tolist()}
    order = np.argsort(-conf, kind="stable")
    wrong = ~(closed_pred == y)
    cov = np.arange(1, len(y) + 1) / len(y)
    risk = np.cumsum(wrong[order]) / np.arange(1, len(y) + 1)
    pick = np.linspace(0, len(y) - 1, min(200, len(y))).astype(int)
    out["risk_coverage"] = {"coverage": cov[pick].tolist(), "risk": risk[pick].tolist()}
    return out


def dist(v: Any) -> dict[str, Any]:
    a = np.asarray([float(x) for x in v if x is not None and np.isfinite(float(x))])
    if not len(a):
        return {"n": 0}
    q = lambda p: float(np.quantile(a, p))  # noqa: E731
    return {"n": len(a), "mean": float(a.mean()), "median": q(0.5), "sd": float(a.std(ddof=1)) if len(a) > 1 else NA, "min": float(a.min()),
            "max": float(a.max()), "p95": q(0.95), "p99": q(0.99) if len(a) >= 100 else NA}
