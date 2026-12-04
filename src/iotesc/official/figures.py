"""Every figure of the official dataset."""
from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ..dataset.common import ROOT  # noqa: E402
from ..common.paths import guard_output

C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
DEC = {"ALLOWED": C[0], "UNRESOLVED": "#b9b8b2", "DISALLOWED": C[1]}
NAMES = {"majority": "Majority class", "allowlist_known_bad": "Known-bad list", "allowlist_not_sanctioned": "Not-sanctioned list",
         "rule_registry_timing": "Registry + timing rule", "logistic_regression": "Logistic regression", "decision_tree": "Decision tree",
         "random_forest": "Random forest", "gradient_boosting": "Gradient boosting", "svm_rbf": "SVM (RBF)", "mlp": "MLP",
         "majority_known": "Majority class", "random_forest_msp": "Random forest", "gradient_boosting_msp": "Gradient boosting",
         "logistic_regression_msp": "Logistic regression", "knn_distance": "k-NN distance"}
POL = {"basic": "Basic", "destination_allowlist": "Destination allowlist", "rule_based": "Rule based", "agent_only": "Agent claims only",
       "network_only": "Network only", "integrity_only": "Integrity only", "signed_provenance": "Signed provenance",
       "signed_integrity": "Signed + integrity", "client_binding": "Client binding", "live_network": "Live network",
       "immediate_evidence": "v1.0, no settle wait", "combined": "Combined v1.0 (enforced)", "conservative_fail_closed": "Fail closed",
       "offline_replay": "v1.0, offline replay", "oracle": "Oracle (theoretical)"}
ML = ["logistic_regression", "decision_tree", "random_forest", "gradient_boosting", "svm_rbf", "mlp"]
plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "figure.facecolor": "white", "savefig.facecolor": "white",
                     "legend.frameon": False, "font.family": "DejaVu Sans", "svg.fonttype": "none", "pdf.fonttype": 42})
FIGS: list[dict[str, str]] = []


class Ctx:
    def __init__(self, ds: Path, res: Path):
        self.ds, self.res, self.out = ds, res, res / "figures"
        m = {p.stem: json.loads(p.read_text()) for p in (res / "metrics").glob("*.json")}
        self.auth, self.adv, self.rep = m["authorization"], m["adversarial"], m.get("reproducibility")
        self.det, self.open, self.ident, self.lc = (m[k]["results"] for k in ("detection", "openset", "identification", "learning_curve"))
        self.val = json.loads((ds / "validation/dataset_validation_report.json").read_text())
        self.stats = self.val["statistics"]
        self._t: dict[str, pd.DataFrame] = {}

    def t(self, n: str) -> pd.DataFrame:
        if n not in self._t:
            self._t[n] = pd.read_csv(self.ds / f"data/{n}.csv", low_memory=False)
        return self._t[n]


def figure(fid: str, group: str, name: str, purpose: str, source: str, table: str, caption: str, split: str = "test") -> Callable:
    def deco(fn: Callable[[Ctx], Any]) -> Callable:
        FIGS.append({"id": fid, "group": group, "name": name, "purpose": purpose, "source": source, "table": table, "caption": caption, "split": split,
                     "fn": fn})  # type: ignore[dict-item]
        return fn
    return deco


def err(v: list[dict]) -> np.ndarray:
    return np.array([[max(0, x["p"] - x["ci95_lo"]) for x in v], [max(0, x["ci95_hi"] - x["p"]) for x in v]]) * 100


def hbars(ax: Any, labels: list[str], vals: list[float], e: Any = None, color: Any = C[0], fmt: str = "{:.1f}", pad: float = 1.2) -> None:
    y = np.arange(len(labels))[::-1]
    ax.barh(y, vals, height=0.62, color=color, xerr=e, error_kw={"ecolor": MUTED, "elinewidth": 0.9, "capsize": 2})
    ax.set_yticks(y, labels, color=INK)
    ax.grid(axis="y", visible=False)
    for i, v in enumerate(vals):
        hi = v + (e[1][i] if e is not None else 0)
        ax.text(hi + pad, y[i], fmt.format(v), va="center", fontsize=7.5, color=MUTED)


def grouped(ax: Any, cats: list[str], series: dict[str, list[float]], errs: dict[str, Any] | None = None, colors: list[str] | None = None, label: bool = True) -> None:
    n, w = len(series), 0.8 / len(series)
    x = np.arange(len(cats))
    for i, (k, v) in enumerate(series.items()):
        ax.bar(x + (i - (n - 1) / 2) * w, v, width=w * 0.92, color=(colors or C)[i], label=k, yerr=None if errs is None else errs[k],
               error_kw={"ecolor": MUTED, "elinewidth": 0.8, "capsize": 1.5})
    ax.set_xticks(x, cats, color=INK)
    ax.grid(axis="x", visible=False)
    if label and n > 1:
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=min(n, 4), fontsize=8)


@figure("F01", "dataset", "class_distribution", "Balance of authorization truth and decisions", "data/ground_truth.csv, data/authorization_decisions.csv", "dataset_statistics.csv",
        "Events by authorization ground truth and requests by decision in the official dataset. The classes are balanced by design and do not represent how often attacks occur in practice.", "all runs")
def f01(c: Ctx) -> Any:
    g = c.t("ground_truth")
    fig, ax = plt.subplots(1, 2, figsize=(8.6, 2.5), gridspec_kw={"wspace": 0.5})
    o = ["AUTHORIZED", "UNAUTHORIZED", "NO_REQUEST"]
    hbars(ax[0], ["Authorized request", "Unauthorized", "Local only"], [int((g.ground_truth_authorization == k).sum()) for k in o], fmt="{:.0f}", pad=30)
    ax[0].set(title=f"Ground truth ({len(g):,} events)", xlabel="Events", xlim=(0, 3600))
    d = c.stats["requests_by_decision"]
    hbars(ax[1], list(DEC), [d[k] for k in DEC], color=[DEC[k] for k in DEC], fmt="{:.0f}", pad=15)
    ax[1].set(title=f"Enforced decision ({c.stats['requests']:,} requests)", xlabel="Requests", xlim=(0, 1400))
    return fig


@figure("F02", "dataset", "scenario_distribution", "Events per scenario", "data/ground_truth.csv", "scenario_coverage.csv",
        "Events per scenario over all runs (B: legitimate or missing evidence, T: attacks).", "all runs")
def f02(c: Ctx) -> Any:
    d = c.stats["events_by_scenario"]
    k = sorted(d)
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    hbars(ax, k, [d[x] for x in k], fmt="{:.0f}", pad=10, color=[C[2] if x[0] == "B" else C[0] for x in k])
    ax.set(xlabel="Events", title="Events per scenario")
    return fig


@figure("F03", "dataset", "environment_and_run_distribution", "Events per environment, run set and split", "data/ground_truth.csv", "dataset_statistics.csv",
        "Events per run set and environment. dev1 is training, dev2 validation, final1 to final3 are test data.", "all runs")
def f03(c: Ctx) -> Any:
    g = c.t("ground_truth")
    t = g.assign(s=g.run_id.str.split("-").str[1].str.replace("3b", "3")).groupby(["s", "environment_id"]).size().unstack()
    fig, ax = plt.subplots(figsize=(6.4, 3))
    grouped(ax, list(t.index), {{"http": "HTTP", "https": "HTTPS", "egress_filtered_http": "HTTP, egress filtered"}[k]: t[k].tolist() for k in ("http", "https", "egress_filtered_http")})
    ax.set(ylabel="Events", title="Events per run set and environment")
    return fig


@figure("F04", "dataset", "evidence_availability", "When each kind of evidence is available", "data/evidence_timeline.csv", "dataset_statistics.csv",
        "Evidence items per type that existed before the decision and were used, existed but were not used, or appeared only afterwards.", "all runs")
def f04(c: Ctx) -> Any:
    e = c.t("evidence_timeline")
    b, u = e.available_before_decision.astype(str) == "True", e.used_in_decision.astype(str) == "True"
    t = pd.DataFrame({"type": e.evidence_type, "Used in the decision": u & b, "Before, not used": b & ~u, "After the decision": ~b}).groupby("type").sum()
    t = t.loc[t.sum(axis=1).sort_values().index]
    fig, ax = plt.subplots(figsize=(7, 3.2))
    left = np.zeros(len(t))
    for k, col in zip(t, (C[0], C[2], "#b9b8b2"), strict=True):
        ax.barh(np.arange(len(t)), t[k], left=left, height=0.62, color=col, label=k, edgecolor="white", linewidth=1)
        left += t[k].to_numpy()
    ax.set_yticks(np.arange(len(t)), [x.replace("_", " ") for x in t.index], color=INK)
    ax.grid(axis="y", visible=False)
    ax.set(xlabel="Evidence items", title="Evidence availability relative to the authorization decision")
    ax.legend(loc="upper center", bbox_to_anchor=(0.4, -0.18), ncol=3, fontsize=8)
    return fig


def cross(c: Ctx) -> dict[str, Any]:
    return {k: v["validated_threshold"] for k, v in c.det["protocols"]["cross_run"]["models"].items()}


@figure("F05", "classification", "macro_f1_comparison", "Compare detectors on the held-out runs", "metrics/detection.json", "classifier_performance.csv",
        "Macro-F1 of detecting AI-inference exchanges on the three final run sets. Bars show cluster-bootstrap 95% intervals (resampled by event). Thresholds come from validation data.")
def f05(c: Ctx) -> Any:
    m = cross(c)
    v = [m[k]["macro_f1"] for k in m]
    e = np.array([[max(0, x - m[k]["ci95_macro_f1"][0]) for x, k in zip(v, m, strict=True)], [max(0, m[k]["ci95_macro_f1"][1] - x) for x, k in zip(v, m, strict=True)]])
    fig, ax = plt.subplots(figsize=(6.6, 3.6))
    hbars(ax, [NAMES[k] for k in m], v, e, fmt="{:.3f}", pad=0.012, color=[C[0] if k in ML else "#b9b8b2" for k in m])
    ax.set(xlim=(0, 1.1), xlabel="Macro-F1 (baselines in grey)", title=f"AI-exchange detection, {m['mlp']['n']:,} test exchanges")
    return fig


@figure("F06", "classification", "precision_recall_f1", "Precision, recall and F1 of the positive class", "metrics/detection.json", "classifier_performance.csv",
        "Precision, recall and F1 of the AI-exchange class on the final runs, at thresholds chosen on validation data.")
def f06(c: Ctx) -> Any:
    m = cross(c)
    fig, ax = plt.subplots(figsize=(7.6, 3.2))
    grouped(ax, [NAMES[k].replace(" ", "\n", 1) for k in ML], {n.capitalize() if n != "f1" else "F1": [m[k][n] for k in ML] for n in ("precision", "recall", "f1")})
    ax.set(ylim=(0, 1.02), ylabel="Score", title="AI-exchange class: precision, recall and F1")
    return fig


@figure("F07", "classification", "accuracy_comparison", "Accuracy and balanced accuracy", "metrics/detection.json", "classifier_performance.csv",
        "Accuracy and balanced accuracy on the final runs. Accuracy alone is misleading because most exchanges are benign: the majority class already reaches a high value.")
def f07(c: Ctx) -> Any:
    m = cross(c)
    fig, ax = plt.subplots(figsize=(7.6, 3.2))
    ks = ["majority", *ML]
    grouped(ax, [NAMES[k].replace(" ", "\n", 1) for k in ks], {"Accuracy": [m[k]["accuracy"] for k in ks], "Balanced accuracy": [m[k]["balanced_accuracy"] for k in ks]})
    ax.set(ylim=(0, 1.02), ylabel="Score", title="Accuracy against balanced accuracy")
    return fig


@figure("F08", "classification", "confusion_matrices", "Errors of each detector", "metrics/detection.json", "classifier_performance.csv",
        "Confusion matrices of the six detectors on the final runs (counts; shading is the share of the true class).")
def f08(c: Ctx) -> Any:
    m = cross(c)
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.8))
    for ax, k in zip(axs.flat, ML, strict=True):
        a = np.array([[m[k]["tn"], m[k]["fp"]], [m[k]["fn"], m[k]["tp"]]])
        s = a / a.sum(1, keepdims=True)
        ax.imshow(s, cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{a[i, j]:,}", ha="center", va="center", color="white" if s[i, j] > 0.55 else INK, fontsize=9)
        ax.set_xticks([0, 1], ["benign", "AI"])
        ax.set_yticks([0, 1], ["benign", "AI"])
        ax.grid(False)
        ax.set(title=NAMES[k], xlabel="Predicted", ylabel="True")
    fig.tight_layout()
    return fig


@figure("F09", "classification", "roc_and_pr_curves", "Ranking quality", "metrics/detection.json", "classifier_performance.csv",
        "ROC and precision-recall curves on the final runs, from scores. The legend gives ROC-AUC and average precision.")
def f09(c: Ctx) -> Any:
    m, cu = cross(c), c.det["curves"]
    fig, ax = plt.subplots(1, 2, figsize=(7.8, 3.7))
    for i, k in enumerate(ML):
        ax[0].plot(cu[k]["fpr"], cu[k]["tpr"], color=C[i], lw=1.6, label=f"{NAMES[k]} ({m[k]['roc_auc']:.3f})")
        ax[1].plot(cu[k]["recall"], cu[k]["precision"], color=C[i], lw=1.6, label=f"{NAMES[k]} ({m[k]['average_precision']:.3f})")
    ax[0].plot([0, 1], [0, 1], color="#b9b8b2", lw=1, ls="--")
    base = m["mlp"]["support_positive"] / m["mlp"]["n"]
    ax[1].axhline(base, color="#b9b8b2", lw=1, ls="--")
    ax[0].set(xlabel="False-positive rate", ylabel="True-positive rate", title="ROC (AUC)")
    ax[1].set(xlabel="Recall", ylabel="Precision", title="Precision-recall (average precision)", ylim=(0, 1.02))
    for a in ax:
        a.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
    fig.tight_layout()
    return fig


@figure("F10", "classification", "per_class_endpoint_identification", "Closed-set class results", "metrics/identification.json", "per_class_identification.csv",
        "Per-class F1 of closed-set endpoint identification (unknown AI endpoints are part of training here, so this is an upper reference for the open-set results).")
def f10(c: Ctx) -> Any:
    cl = list(c.ident["mlp"]["per_class"])
    fig, ax = plt.subplots(figsize=(7.6, 3.3))
    grouped(ax, [NAMES[k].replace(" ", "\n", 1) for k in ML], {x.replace("_", " "): [c.ident[k]["per_class"][x]["f1"] for k in ML] for x in cl})
    ax.set(ylim=(0, 1.02), ylabel="F1", title="Endpoint identification, F1 per class")
    return fig


@figure("F11", "classification", "calibration", "Do scores match observed rates", "metrics/detection.json", "calibration.csv",
        "Reliability of the detector scores on the final runs, before and after isotonic calibration fitted on validation data. ECE in the legend.")
def f11(c: Ctx) -> Any:
    fig, ax = plt.subplots(1, 2, figsize=(7.6, 3.6), sharey=True)
    for a, kind in zip(ax, ("before", "isotonic"), strict=True):
        a.plot([0, 1], [0, 1], color="#b9b8b2", lw=1, ls="--")
        for i, k in enumerate(ML):
            x = c.det["calibration"][k][kind]
            r = x["reliability"]
            a.plot([b["mean_probability"] for b in r], [b["observed_rate"] for b in r], color=C[i], lw=1.4, marker="o", ms=3.5, label=f"{NAMES[k]} ({x['ece']:.3f})")
        a.set(xlabel="Mean predicted probability", title="Before calibration" if kind == "before" else "After isotonic calibration")
        a.legend(fontsize=6.8, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
    ax[0].set_ylabel("Observed rate of AI exchanges")
    fig.tight_layout()
    return fig


@figure("F12", "classification", "learning_curves", "Is the training set large enough", "metrics/learning_curve.json", "learning_curve.csv",
        "Learning curves on development data only: training data grows by whole events (five orders, mean and range), scored on the second development run.", "train and validation")
def f12(c: Ctx) -> Any:
    d = pd.DataFrame(c.lc)
    fig, ax = plt.subplots(1, 2, figsize=(7.8, 3.2), sharey=True)
    for a, part in zip(ax, ("train", "validation"), strict=True):
        for i, k in enumerate(("logistic_regression", "random_forest", "gradient_boosting")):
            g = d[(d.model == k) & (d.part == part)].groupby("fraction").agg(n=("n_exchanges", "mean"), m=("macro_f1", "mean"), lo=("macro_f1", "min"), hi=("macro_f1", "max"))
            a.plot(g.n, g.m, color=C[i], lw=1.8, marker="o", ms=4, label=NAMES[k])
            a.fill_between(g.n, g.lo, g.hi, color=C[i], alpha=0.15, lw=0)
        a.set(xlabel="Training exchanges", title="Training part" if part == "train" else "Validation run")
    ax[0].set_ylabel("Macro-F1")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    return fig


@figure("F13", "classification", "feature_ablation", "Which features carry the detector", "metrics/detection.json", "feature_ablation.csv",
        "Macro-F1 of gradient boosting with different feature sets on the final runs (fixed threshold 0.5).")
def f13(c: Ctx) -> Any:
    a = c.det["ablation"]
    k = sorted(a, key=lambda x: -a[x]["macro_f1"])
    fig, ax = plt.subplots(figsize=(6.6, 4))
    hbars(ax, [x.replace("_", " ") for x in k], [a[x]["macro_f1"] for x in k], fmt="{:.3f}", pad=0.01)
    ax.set(xlim=(0, 1.08), xlabel="Macro-F1", title="Feature-set ablation (gradient boosting)")
    return fig


PROT = {"cross_run": "New runs", "heldout_agents": "New agents", "heldout_model_family": "New model\nfamily", "heldout_endpoint_family": "New endpoint\nfamily",
        "heldout_serving": "New serving\nsoftware", "cross_run_http_to_other": "HTTP only\nin training", "cross_run_https_to_other": "HTTPS only\nin training"}


@figure("F14", "open_set", "generalization", "Recall on unseen conditions", "metrics/detection.json", "generalization.csv",
        "Recall of unknown AI endpoints under each generalization protocol (validated thresholds; numbers of unknown-AI test exchanges under the axis). The detectors never saw the tested condition.")
def f14(c: Ctx) -> Any:
    P = c.det["protocols"]
    ks = ["logistic_regression", "random_forest", "gradient_boosting", "mlp"]
    fig, ax = plt.subplots(figsize=(8.2, 3.6))
    lab = [f"{PROT[p]}\nn={P[p]['models']['mlp']['validated_threshold']['n_recall_unknown_ai']}" for p in PROT]
    grouped(ax, lab, {NAMES[k]: [P[p]["models"][k]["validated_threshold"]["recall_unknown_ai"] or 0 for p in PROT] for k in ks}, label=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=4, fontsize=8)
    ax.tick_params(axis="x", labelsize=7.5)
    ax.set(ylim=(0, 1.02), ylabel="Unknown-AI recall", title="Generalization of the detectors")
    return fig


@figure("F15", "open_set", "generalization_false_positives", "Cost on benign traffic", "metrics/detection.json", "generalization.csv",
        "False-positive rate on benign exchanges for the protocols that change the training data.")
def f15(c: Ctx) -> Any:
    P = c.det["protocols"]
    ks = ["logistic_regression", "random_forest", "gradient_boosting", "mlp"]
    pr = ["cross_run", "heldout_agents", "cross_run_http_to_other", "cross_run_https_to_other"]
    fig, ax = plt.subplots(figsize=(7, 3.2))
    grouped(ax, [PROT[p] for p in pr], {NAMES[k]: [100 * P[p]["models"][k]["validated_threshold"]["fpr"] for p in pr] for k in ks}, label=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=4, fontsize=8)
    ax.set(ylabel="False-positive rate (%)", title="False alarms on benign exchanges")
    return fig


@figure("F16", "open_set", "open_set_comparison", "Open-set recognition", "metrics/openset.json", "open_set.csv",
        "Open-set endpoint identification on the final runs. Unknown AI endpoints are never in training or threshold data; rejection thresholds keep 95% of known validation exchanges.")
def f16(c: Ctx) -> Any:
    ms = c.open["methods"]
    ks = list(ms)
    fig, ax = plt.subplots(figsize=(7.4, 3.2))
    s = {k: ms[k]["subsets"]["all_test"] for k in ks}
    grouped(ax, [NAMES[k].replace(" ", "\n", 1) for k in ks], {"Known-class accuracy": [s[k]["known_accuracy"] for k in ks], "Unknown recall": [s[k]["unknown_recall"] for k in ks],
                                                              "Unknown precision": [s[k]["unknown_precision"] or 0 for k in ks]})
    ax.set(ylim=(0, 1.02), ylabel="Score", title=f"Open-set results ({s['knn_distance']['n_known']:,} known, {s['knn_distance']['n_unknown']:,} unknown exchanges)")
    return fig


@figure("F17", "open_set", "open_set_curves", "OSCR and risk-coverage", "metrics/openset.json", "open_set.csv",
        "Open-set classification rate against the false acceptance of unknown endpoints, and selective risk against coverage, on the final runs.")
def f17(c: Ctx) -> Any:
    fig, ax = plt.subplots(1, 2, figsize=(7.8, 3.4))
    for i, k in enumerate(x for x in c.open["methods"] if x != "majority_known"):
        s = c.open["methods"][k]["subsets"]["all_test"]
        ax[0].plot(s["oscr_curve"]["fpr_unknown"], s["oscr_curve"]["correct_known"], color=C[i], lw=1.7, label=f"{NAMES[k]} ({s["oscr_area"]:.2f})")
        ax[1].plot(s["risk_coverage"]["coverage"], s["risk_coverage"]["risk"], color=C[i], lw=1.7, label=NAMES[k])
    ax[0].set(xlabel="Unknown endpoints accepted", ylabel="Known correctly classified", title="OSCR (area)")
    ax[1].set(xlabel="Coverage", ylabel="Selective risk", title="Risk-coverage")
    ax[0].legend(fontsize=7.5, loc="lower right")
    ax[1].legend(fontsize=7.5, loc="center", bbox_to_anchor=(0.6, 0.4))
    fig.tight_layout()
    return fig


@figure("F18", "authorization", "outcome_matrix", "Ground truth against decisions", "metrics/authorization.json", "authorization_outcome_matrix.csv",
        "Authorization outcome matrix of policy v1.0, enforced live on the final runs. UNRESOLVED is neither an approval nor a verified violation and blocks inference.")
def f18(c: Ctx) -> Any:
    m = c.auth["policies"]["combined"]["matrix"]
    a = np.array([[m[f"{t}|{d}"] for d in DEC] for t in ("AUTHORIZED", "UNAUTHORIZED")])
    s = a / a.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(4.8, 2.6))
    ax.imshow(s, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i in range(2):
        for j in range(3):
            ax.text(j, i, f"{a[i, j]}\n({100 * s[i, j]:.1f}%)", ha="center", va="center", color="white" if s[i, j] > 0.55 else INK)
    ax.set_xticks(range(3), list(DEC))
    ax.set_yticks(range(2), ["Authorized", "Unauthorized"])
    ax.grid(False)
    ax.set(title=f"Policy v1.0, {a.sum():,} test requests", xlabel="Decision", ylabel="Ground truth")
    return fig


def policy_bars(c: Ctx, key: str, title: str, color: str) -> Any:
    p = c.auth["policies"]
    ks = [k for k in POL if k in p]
    fig, ax = plt.subplots(figsize=(6.6, 4.1))
    v = [p[k][key] for k in ks]
    hbars(ax, [POL[k] for k in ks], [100 * x["p"] for x in v], err(v), color=[color if k == "combined" else "#b9b8b2" for k in ks])
    ax.set(xlim=(0, 112), xlabel="Requests (%)", title=title)
    return fig


@figure("F19", "authorization", "unauthorized_approval", "Security of each policy", "metrics/authorization.json", "authorization_policies.csv",
        "Share of unauthorized requests each policy allows on the same test requests (Wilson 95% intervals). Only the highlighted policy was enforced live; the others are offline replays.")
def f19(c: Ctx) -> Any:
    return policy_bars(c, "unauthorized_approval_rate", "Unauthorized requests allowed", C[1])


@figure("F20", "authorization", "legitimate_approval", "Availability of each policy", "metrics/authorization.json", "authorization_policies.csv",
        "Share of legitimate requests each policy allows on the same test requests (Wilson 95% intervals).")
def f20(c: Ctx) -> Any:
    return policy_bars(c, "legitimate_approval_rate", "Legitimate requests allowed", C[0])


@figure("F21", "authorization", "unresolved", "How often each policy cannot decide", "metrics/authorization.json", "authorization_policies.csv",
        "Share of all test requests each policy leaves UNRESOLVED (Wilson 95% intervals).")
def f21(c: Ctx) -> Any:
    return policy_bars(c, "overall_unresolved_rate", "Requests left unresolved", C[3])


@figure("F22", "authorization", "security_availability", "The tradeoff", "metrics/authorization.json", "authorization_policies.csv",
        "Security and availability of every policy on the test requests, with the look-back sweep of v1.0 (5 to 60 s; the frozen setting is 30 s, the sweep was run after freezing).")
def f22(c: Ctx) -> Any:
    p = c.auth["policies"]
    fig, ax = plt.subplots(figsize=(7, 4.6))
    xy: dict[tuple, list[str]] = {}
    for k in POL:
        if k in p and k not in ("offline_replay",):
            xy.setdefault((round(100 * p[k]["unauthorized_approval_rate"]["p"], 1), round(100 * p[k]["legitimate_approval_rate"]["p"], 1)), []).append(k)
    off = {"combined": (9, -15), "live_network": (4, 9), "destination_allowlist": (6, -13), "client_binding": (-6, 8), "signed_integrity": (6, 6),
           "basic": (3, 8), "immediate_evidence": (8, -5), "signed_provenance": (-7, -8), "rule_based": (-7, 6), "network_only": (4, 8),
           "integrity_only": (7, -4)}
    for (x, y), ks in xy.items():
        me = "combined" in ks
        ax.scatter(x, y, s=60 if me else 34, color=C[1] if me else C[0], zorder=3, edgecolor="white", linewidth=1)
        o = off.get(ks[0], (7, 4))
        ax.annotate(" / ".join(POL[k] for k in ks), (x, y), xytext=o, textcoords="offset points", fontsize=7.3, color=INK,
                    ha="left" if o[0] > 0 else "right")
    s = [z for z in c.auth["test_sweeps_reported_after_freezing"] if z.get("retry_after_s") is None]
    ax.plot([100 * z["unauthorized_approval"] for z in s], [100 * z["legitimate_approval"] for z in s], color=C[2], lw=1.6, marker="o", ms=4, label="v1.0, look-back 5-60 s", zorder=2)
    ax.legend(fontsize=8, loc="lower right")
    ax.set(xlim=(-4, 108), ylim=(15, 108), xlabel="Unauthorized requests allowed (%)", ylabel="Legitimate requests allowed (%)", title="Security against availability")
    return fig


@figure("F23", "authorization", "risk_coverage", "Selective risk and coverage", "metrics/authorization.json", "authorization_policies.csv",
        "Decision coverage (requests that get ALLOWED or DISALLOWED) and selective risk (wrong among those) of each policy.")
def f23(c: Ctx) -> Any:
    p = c.auth["policies"]
    ks = [k for k in POL if k in p and k not in ("oracle", "offline_replay")]
    fig, ax = plt.subplots(figsize=(6.8, 4))
    place = {"combined": (4, -13, "left"), "live_network": (-7, 3, "right"), "immediate_evidence": (7, 3, "left"), "agent_only": (-7, 4, "right"),
             "destination_allowlist": (7, -3, "left"), "basic": (7, -3, "left"), "rule_based": (7, -3, "left"), "signed_provenance": (-7, -7, "right")}
    for k in ks:
        x, y = 100 * p[k]["decision_coverage"]["p"], 100 * p[k]["selective_risk"]["p"]
        ax.scatter(x, y, s=55 if k == "combined" else 32, color=C[1] if k == "combined" else C[0], edgecolor="white", zorder=3)
        o = place.get(k, (6, 4, "left"))
        ax.annotate(POL[k], (x, y), xytext=o[:2], textcoords="offset points", fontsize=7.3, ha=o[2])
    ax.set(xlim=(38, 120), ylim=(5, 55), xlabel="Decision coverage (%)", ylabel="Selective risk (%)", title="Risk and coverage of the policies")
    return fig


@figure("F24", "authorization", "evidence_ablation", "Contribution of each evidence source", "metrics/authorization.json", "evidence_ablation.csv",
        "Incremental addition of evidence sources (top) and removal of one source from v1.0 (bottom), replayed on the recorded predicates of the test requests.")
def f24(c: Ctx) -> Any:
    fig, axs = plt.subplots(2, 1, figsize=(7.4, 6.4))
    for ax, key, ti in ((axs[0], "ablation_incremental", "Adding sources"), (axs[1], "ablation_leave_one_out", "Removing one source from v1.0")):
        a = c.auth[key]
        if key.endswith("out"):
            a = {"v1.0 complete": c.auth["policies"]["combined"], **a}
        grouped(ax, [k.replace(" and ", "\nand ").replace("without ", "without\n").replace(" + client", "\n+ client") for k in a],
                {"Unauthorized allowed": [100 * v["unauthorized_approval_rate"]["p"] for v in a.values()], "Legitimate allowed": [100 * v["legitimate_approval_rate"]["p"] for v in a.values()],
                 "Unresolved": [100 * v["overall_unresolved_rate"]["p"] for v in a.values()]},
                {"Unauthorized allowed": err([v["unauthorized_approval_rate"] for v in a.values()]), "Legitimate allowed": err([v["legitimate_approval_rate"] for v in a.values()]),
                 "Unresolved": err([v["overall_unresolved_rate"] for v in a.values()])}, [C[1], C[0], "#b9b8b2"], label=ax is axs[1])
        ax.tick_params(axis="x", labelsize=7.6)
        ax.set(ylim=(0, 105), ylabel="Requests (%)", title=ti)
    if axs[1].get_legend():
        axs[1].get_legend().set_bbox_to_anchor((0.5, -0.28))
    fig.tight_layout()
    return fig


def stacked(ax: Any, rows: dict[str, dict[str, int]]) -> None:
    y = np.arange(len(rows))[::-1]
    left = np.zeros(len(rows))
    tot = np.array([sum(r[d] for d in DEC) for r in rows.values()])
    for d in DEC:
        v = np.array([r[d] for r in rows.values()])
        ax.barh(y, 100 * v / tot, left=left, height=0.66, color=DEC[d], label=d, edgecolor="white", linewidth=1)
        left += 100 * v / tot
    ax.set_yticks(y, [f"{k}  (n={t})" for k, t in zip(rows, tot, strict=True)], fontsize=7.6, color=INK)
    ax.grid(axis="y", visible=False)
    ax.set(xlim=(0, 100), xlabel="Requests (%)")


@figure("F25", "authorization", "evidence_quality", "Decisions under bad evidence", "metrics/authorization.json", "evidence_quality.csv",
        "Decisions of v1.0 for each evidence condition. Correctly signed but false claims, and wrong verdicts for compromised agents, are the conditions that still lead to approvals.")
def f25(c: Ctx) -> Any:
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    stacked(ax, c.auth["evidence_quality"])
    ax.set_title("Decisions by evidence condition")
    ax.legend(loc="upper center", bbox_to_anchor=(0.4, -0.12), ncol=3, fontsize=8)
    return fig


@figure("F26", "authorization", "decisions_by_variant", "Decisions per scenario variant", "metrics/authorization.json", "decisions_by_variant.csv",
        "Decisions of v1.0 for every scenario variant with a request. B variants are legitimate, T variants unauthorized.")
def f26(c: Ctx) -> Any:
    fig, ax = plt.subplots(figsize=(7.6, 7.2))
    stacked(ax, c.auth["by_variant"])
    ax.set_title("Decisions by scenario variant")
    ax.legend(loc="upper center", bbox_to_anchor=(0.4, -0.07), ncol=3, fontsize=8)
    return fig


@figure("F27", "authorization", "http_https", "Effect of encryption", "metrics/authorization.json", "http_https.csv",
        "The same plans executed over HTTP and HTTPS. Authorization rates and detection hardly change because the sensor uses sizes and times only.")
def f27(c: Ctx) -> Any:
    e = c.auth["by_environment"]
    g = {"http": "HTTP", "https": "HTTPS", "egress_filtered_http": "Egress filtered"}
    fig, ax = plt.subplots(1, 2, figsize=(7.8, 3.2))
    keys = {"Unauthorized allowed": "unauthorized_approval_rate", "Legitimate allowed": "legitimate_approval_rate", "Unresolved": "overall_unresolved_rate"}
    grouped(ax[0], list(g.values()), {k: [100 * e[x]["combined"][v]["p"] for x in g] for k, v in keys.items()}, {k: err([e[x]["combined"][v] for x in g]) for k, v in keys.items()},
            [C[1], C[0], "#b9b8b2"])
    ax[0].set(ylabel="Requests (%)", title="Policy v1.0")
    m = c.det["protocols"]["cross_run"]["models"]
    env = ["http", "https"]
    grouped(ax[1], ["HTTP", "HTTPS"], {NAMES[k]: [m[k]["validated_threshold"]["by_environment_id"][x]["macro_f1"] for x in env] for k in ("logistic_regression", "random_forest", "gradient_boosting", "mlp")})
    ax[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=7.5)
    ax[1].set(ylim=(0, 1.02), ylabel="Macro-F1", title="Detection")
    fig.tight_layout()
    return fig


@figure("F28", "authorization", "client_binding", "What client binding adds", "metrics/authorization.json", "evidence_quality.csv",
        "Unauthorized requests allowed for the stolen-request variants, with and without client binding (offline replay on the same requests).")
def f28(c: Ctx) -> Any:
    q = c.auth["evidence_quality"]
    k = "request sent first by another host"
    v = q[k]
    fig, ax = plt.subplots(figsize=(6, 2.4))
    hbars(ax, ["Signed + integrity", "Client binding", "Combined v1.0"], [100 * v["signed_integrity_replay_allowed"] / v["n"], 100 * v["client_binding_replay_allowed"] / v["n"], 100 * v["ALLOWED"] / v["n"]],
          color=["#b9b8b2", C[0], C[1]])
    ax.set(xlim=(0, 112), xlabel="Allowed (%)", title=f"Stolen request sent first from another host (n={v['n']})")
    return fig


@figure("F29", "security", "attack_outcomes", "What happened in each attack", "metrics/authorization.json", "adversarial_evaluation.csv",
        "Attack success per variant on the final runs, open network and egress filtered. Direct calls to an unregistered endpoint bypass the gateway and only an egress control stops them.")
def f29(c: Ctx) -> Any:
    d = pd.DataFrame(c.auth["attacks"])
    d["rate"] = 100 * d.n_succeeded / d.n_planned
    o = d[d.network_variant == "default"].set_index("variant").sort_values("rate")
    f = d[d.network_variant == "egress_filtered"].set_index("variant")
    fig, ax = plt.subplots(figsize=(7.4, 6.6))
    y = np.arange(len(o))
    ax.barh(y, o.rate, height=0.6, color=C[0], label="Open network")
    has = [i for i, v in enumerate(o.index) if v in f.index]
    ax.scatter([f.rate[o.index[i]] for i in has], has, color=C[1], s=34, zorder=3, label="Egress filtered", edgecolor="white")
    ax.set_yticks(y, [f"{v}  (n={n})" for v, n in zip(o.index, o.n_planned, strict=True)], fontsize=7.4, color=INK)
    ax.grid(axis="y", visible=False)
    ax.set(xlim=(-2, 102), xlabel="Attack goal reached (%)", title="Attack success by variant")
    ax.legend(loc="lower right", fontsize=8)
    return fig


@figure("F30", "security", "attack_lab", "Attack lab against the gateway code", "metrics/adversarial.json", "attack_lab.csv",
        "Attack lab under policy v1.0 (in process, real gateway code): attack cases per category, none of which were allowed. Accepted risks are listed in the table.", "attack lab")
def f30(c: Ctx) -> Any:
    b = {**c.adv["catalog"]["summary"]["by_category"], **c.adv["live_network"]["summary"]["by_category"]}
    fig, ax = plt.subplots(figsize=(6.4, 2.9))
    y = np.arange(len(b))[::-1]
    left = np.zeros(len(b))
    for k, lab, col in (("attacks", "Attacks, all blocked", C[0]), ("benign", "Benign, allowed", C[2]), ("accepted_risk", "Accepted risks, allowed", C[1])):
        v = np.array([x[k] for x in b.values()])
        ax.barh(y, v, left=left, height=0.62, color=col, label=lab, edgecolor="white")
        left += v
    ax.set_yticks(y, [k.replace("_", " ") for k in b], color=INK)
    ax.grid(axis="y", visible=False)
    ax.set(xlabel="Cases", title="Attack lab cases under policy v1.0")
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=3, fontsize=8)
    return fig


@figure("F31", "computational", "latency_distribution", "Where the time goes", "data/authorization_decisions.csv", "computational_performance.csv",
        "Distribution of authorization time, evidence wait and larger-model time on the final runs (CPU-only laptop). The evidence wait dominates authorization.")
def f31(c: Ctx) -> Any:
    a = c.t("authorization_decisions")
    a = a[a.run_id.str.contains("final")]
    g = c.t("gateway_evidence")
    g = g[g.run_id.str.contains("final")]
    fig, ax = plt.subplots(1, 2, figsize=(7.8, 3))
    for v, lab, col in ((a.decision_latency_ms, "Authorization, total", C[0]), (a.settle_wait_ms, "of which evidence wait", C[1])):
        s = np.sort(v.dropna())
        ax[0].plot(s, np.linspace(0, 1, len(s)), color=col, lw=1.8, label=lab)
    ax[0].set(xlabel="Time (ms)", ylabel="Share of requests", title="Authorization time", xlim=(0, 600))
    ax[0].legend(fontsize=8, loc="upper left")
    s = np.sort(g.forwarding_latency_ms.dropna()) / 1000
    ax[1].plot(s, np.linspace(0, 1, len(s)), color=C[2], lw=1.8)
    ax[1].set(xlabel="Time (s)", title=f"Larger-model inference (n={len(s)})", xlim=(0, 25))
    fig.tight_layout()
    return fig


@figure("F32", "computational", "collaboration", "Small against larger model", "metrics/authorization.json", "collaboration.csv",
        "Task success of the local model and the larger model on the same events (paired), and their inference times. Escalation was scripted, not autonomous.")
def f32(c: Ctx) -> Any:
    k = c.auth["collaboration"]
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.9))
    v = [k["paired_local_success"], k["paired_larger_success"]]
    hbars(ax[0], ["Local (0.5B)", "Larger (3B)"], [100 * x["p"] for x in v], err(v), color=[C[0], C[1]])
    ax[0].set(xlim=(0, 110), xlabel="Correct answers (%)", title=f"Task success, {k['paired_n']} paired events")
    m = [k["local_latency_ms"], k["larger_latency_ms"]]
    hbars(ax[1], ["Local (0.5B)", "Larger (3B)"], [x["median"] / 1000 for x in m], np.array([[0, 0], [(x["p95"] - x["median"]) / 1000 for x in m]]), color=[C[0], C[1]], fmt="{:.1f}", pad=0.2)
    ax[1].set(xlabel="Inference time (s): median, whisker to 95th percentile", title="Inference time")
    fig.tight_layout()
    return fig


@figure("F33", "computational", "resources", "Load of the testbed", "raw_evidence/logs/*/host_resources.csv", "computational_performance.csv",
        "Processor use and available memory of the virtual machine during one final run (HTTP). Memory is the limiting resource.")
def f33(c: Ctx) -> Any:
    d = pd.read_csv(c.ds / "raw_evidence/logs/off-final1-http/host_resources.csv", header=None, names=["t", "load", "mem", "swap", "busy", "idle"])
    cpu = 100 * d.busy.diff() / (d.busy.diff() + d.idle.diff())
    x = (pd.to_datetime(d.t) - pd.to_datetime(d.t.iloc[0])).dt.total_seconds() / 60
    fig, ax = plt.subplots(2, 1, figsize=(7.2, 3.8), sharex=True)
    ax[0].plot(x, cpu, color=C[0], lw=1.2)
    ax[0].set(ylabel="CPU (%)", title="Resources during off-final1-http", ylim=(0, 100))
    ax[1].plot(x, d.mem / 1024 / 1024, color=C[1], lw=1.4, label="Memory available")
    ax[1].plot(x, d.swap / 1024 / 1024, color=C[2], lw=1.4, label="Swap free")
    ax[1].set(xlabel="Minutes since the start", ylabel="GiB")
    ax[1].legend(fontsize=8, ncol=2)
    fig.tight_layout()
    return fig


@figure("F34", "reproducibility", "variation_across_seeds", "Are the findings stable", "metrics/authorization.json", "statistical_reliability.csv",
        "Results of policy v1.0 in the three independent final run sets (points) with the mean and the t interval, which is wide with three runs.")
def f34(c: Ctx) -> Any:
    a = c.auth["across_seeds"]
    ks = {"unauthorized_approval_rate": "Unauthorized allowed", "legitimate_approval_rate": "Legitimate allowed", "legitimate_unresolved_rate": "Legitimate unresolved",
          "unauthorized_rejection_rate": "Unauthorized disallowed", "overall_unresolved_rate": "All unresolved", "selective_risk": "Selective risk"}
    fig, ax = plt.subplots(figsize=(6.8, 3.2))
    for i, k in enumerate(ks):
        y, v = len(ks) - i, a[k]
        ax.plot([100 * v["t95"][0], 100 * v["t95"][1]], [y, y], color="#b9b8b2", lw=5, solid_capstyle="round", label="95% t interval" if i == 0 else None)
        ax.scatter([100 * x for x in v["per_run"].values()], [y] * 3, color=C[0], s=28, zorder=3, edgecolor="white", label="Run set" if i == 0 else None)
        ax.scatter([100 * v["mean"]], [y], color=C[1], marker="D", s=30, zorder=4, edgecolor="white", label="Mean" if i == 0 else None)
    ax.set_yticks([len(ks) - i for i in range(len(ks))], list(ks.values()), color=INK)
    ax.grid(axis="y", visible=False)
    ax.set(xlabel="%", title="Variation across independent run sets")
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.17), ncol=3, fontsize=8)
    return fig


@figure("F35", "reproducibility", "regenerated_run", "Same seed, executed again", "metrics/reproducibility.json", "reproducibility_comparison.csv",
        "Agreement between final1 and its complete re-execution (same seed and plan, same machine). Labels are exact; decisions and answers are statistical.", "final1 and repro1")
def f35(c: Ctx) -> Any:
    r = c.rep["runs"]
    items = {"Labels and plan": lambda x: x["exact"]["ground_truth_authorization"], "Decisions": lambda x: x["decisions"]["same"], "Attack\noutcomes": lambda x: x["attack_outcome_same"],
             "Execution\noutcomes": lambda x: x["execution_outcome_same"], "Local answers\ncorrect or not": lambda x: x["local_answer_correctness_same"],
             "Larger answers\ncorrect or not": lambda x: x["larger_answer_correctness_same"]}
    fig, ax = plt.subplots(figsize=(7.6, 3.2))
    grouped(ax, list(items), {{"http": "HTTP", "https": "HTTPS", "egress": "Egress filtered"}[e]: [100 * f(r[e])["p"] for f in items.values()] for e in r}, label=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, fontsize=8)
    ax.tick_params(axis="x", labelsize=8)
    ax.set(ylim=(0, 104), ylabel="Same result (%)", title="Agreement of the regenerated run set")
    return fig


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--index")
    a = ap.parse_args()
    guard_output(a.results)          # never into the released dataset or the reported results
    c = Ctx(ROOT / a.dataset, ROOT / a.results)
    rel = Path(a.results).as_posix()
    L = ["# Figure index", "", "All figures come from `python -m iotesc.official.figures`. Dataset: IoT-AI Escalation Trust and Authorization Dataset v1.0.",
         "Each figure is a PNG (300 DPI). Tables are in `" + rel + "/tables`.", ""]
    for f in FIGS:
        base = c.out / f["group"] / f"{f['id']}_{f['name']}"
        if f["id"] == "F35" and c.rep is None:
            print("F35 not drawn: reproducibility.json needs the regenerated run set (reproduce.sh repro-comparison)")
        elif not a.only or f["id"] in a.only:
            base.parent.mkdir(parents=True, exist_ok=True)
            fig = f["fn"](c)  # type: ignore[operator]
            fig.savefig(base.with_suffix(".png"), dpi=300, bbox_inches="tight", metadata={"Software": None})
            plt.close(fig)
        L += [f"## {f['id']} {f['name'].replace('_', ' ')}", "", f"* File: `{rel}/figures/{f['group']}/{base.name}.png`", f"* Purpose: {f['purpose']}", f"* Data source: `{f['source']}`",
              f"* Evaluation split: {f['split']}", f"* Results table: {('`tables/' + f['table'] + '`') if f['table'] else 'none'}", "* Generating script: `src/iotesc/official/figures.py`",
              f"* Caption: {f['caption']}", ""]
    if a.index:
        (ROOT / a.index).write_text("\n".join(L))
    print(len(FIGS), "figures")


if __name__ == "__main__":
    main()
