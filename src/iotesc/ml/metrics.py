"""Detection and open-set metrics with exact denominators, Wilson intervals and a cluster bootstrap."""
from __future__ import annotations

from typing import Any, Callable

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from ..analysis.stats import prop

UNKNOWN = "unknown"


def _f1(tp: int, fp: int, fn: int) -> float:
    return 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else float("nan")


def binary(y: np.ndarray, pred: np.ndarray, score: np.ndarray | None = None) -> dict[str, Any]:
    """Positive class = AI inference outside the gateway. Rates carry k, n and a 95% Wilson interval."""
    y, pred = np.asarray(y).astype(int), np.asarray(pred).astype(int)
    tp = int(((y == 1) & (pred == 1)).sum()); fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum()); tn = int(((y == 0) & (pred == 0)).sum())
    out: dict[str, Any] = {
        "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "precision": prop(tp, tp + fp), "recall": prop(tp, tp + fn),
        "fpr": prop(fp, fp + tn), "fnr": prop(fn, tp + fn),
        "f1_pos": _f1(tp, fp, fn), "f1_neg": _f1(tn, fn, fp)}
    out["macro_f1"] = float(np.nanmean([out["f1_pos"], out["f1_neg"]])) if (tp + fn) and (tn + fp) else float("nan")
    if score is not None and len(set(y)) == 2:
        out["pr_auc"] = float(average_precision_score(y, score))
        out["roc_auc"] = float(roc_auc_score(y, score))
    return out


def cluster_bootstrap(counts: np.ndarray, clusters: np.ndarray, stat: Callable[[np.ndarray], float], reps: int,
                      seed: int) -> dict[str, float]:
    """Percentile 95% CI of stat(summed counts) when whole clusters (executions) are resampled with replacement."""
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(clusters, return_inverse=True)
    per = np.zeros((len(uniq), counts.shape[1]))
    np.add.at(per, inv, counts)
    vals = []
    for _ in range(reps):
        w = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))
        v = stat(w @ per)
        if not np.isnan(v):
            vals.append(v)
    if not vals:
        return {"ci95_lo": float("nan"), "ci95_hi": float("nan"), "reps_used": 0, "n_clusters": int(len(uniq))}
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return {"ci95_lo": float(lo), "ci95_hi": float(hi), "reps_used": len(vals), "n_clusters": int(len(uniq))}


def confusion_onehot(y: np.ndarray, pred: np.ndarray) -> np.ndarray:
    y, pred = np.asarray(y).astype(int), np.asarray(pred).astype(int)
    return np.stack([(y == 1) & (pred == 1), (y == 0) & (pred == 1), (y == 1) & (pred == 0), (y == 0) & (pred == 0)],
                    axis=1).astype(float)


def macro_f1_from_counts(c: np.ndarray) -> float:
    tp, fp, fn, tn = c
    if tp + fn == 0 or tn + fp == 0:
        return float("nan")
    return float((_f1(tp, fp, fn) + _f1(tn, fn, fp)) / 2)


def macro_f1_ci(y: np.ndarray, pred: np.ndarray, clusters: np.ndarray, reps: int, seed: int) -> dict[str, float]:
    return cluster_bootstrap(confusion_onehot(y, pred), clusters, macro_f1_from_counts, reps, seed)


def open_set(truth: np.ndarray, pred: np.ndarray, known: list[str]) -> dict[str, Any]:
    """truth: true identity class, with every class outside `known` mapped to UNKNOWN; pred: a known class or UNKNOWN."""
    truth, pred = np.asarray(truth, dtype=object), np.asarray(pred, dtype=object)
    is_k, is_u = np.isin(truth, known), truth == UNKNOWN
    acc_k = int(((pred == truth) & is_k).sum())
    rej_u = int(((pred == UNKNOWN) & is_u).sum())
    fa = int(((pred != UNKNOWN) & is_u).sum())
    rej_k = int(((pred == UNKNOWN) & is_k).sum())
    confusion = {t: {p: int(((truth == t) & (pred == p)).sum()) for p in [*known, UNKNOWN]} for t in [*known, UNKNOWN]}
    return {"known_class_accuracy": prop(acc_k, int(is_k.sum())),        # correct known label among known samples
            "unknown_recall": prop(rej_u, int(is_u.sum())),              # unknown samples rejected as unknown
            "open_set_false_acceptance": prop(fa, int(is_u.sum())),      # unknown samples accepted as a known class
            "known_rejection_rate": prop(rej_k, int(is_k.sum())),        # known samples wrongly rejected
            "rejection_rate": prop(int((pred == UNKNOWN).sum()), len(pred)),
            "confusion": confusion}


def risk_coverage(correct: np.ndarray, confidence: np.ndarray) -> dict[str, Any]:
    """Selective-classification curve on known samples."""
    order = np.argsort(-np.asarray(confidence), kind="stable")
    err = 1 - np.asarray(correct, dtype=float)[order]
    k = np.arange(1, len(err) + 1)
    risk = np.cumsum(err) / k
    cov = k / len(err)
    return {"coverage": cov.tolist(), "risk": risk.tolist(), "aurc": float(np.trapezoid(risk, cov)) if len(err) > 1 else float("nan")}
