"""Figures of the extension, generated only from result files (and, for distributions, from the processed data). PNG (300 dpi) + PDF,
with the numbers behind each figure saved as CSV next to it."""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .common import RESULTS, checksum_dir, guard  # noqa: E402
from .data import FEATURES, load_external, load_original, smoke_tag  # noqa: E402

# colour-blind-safe categorical order (Okabe-Ito), fixed per entity
C = {"original_AI": "#0072B2", "original_nonAI": "#999999", "external_POST": "#D55E00", "external_GET": "#E69F00", "A": "#0072B2", "B": "#D55E00",
     "C": "#009E73", "D": "#CC79A7", "ref": "#555555"}
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
                     "grid.linewidth": 0.5, "lines.linewidth": 1.2, "savefig.bbox": "tight"})
W1, W2 = 3.45, 7.0


def m(name: str) -> dict:
    return json.loads((RESULTS / (name + smoke_tag()) / "metrics.json").read_text())


def save(fig, out, name, data: pd.DataFrame) -> None:
    fig.savefig(out / f"{name}.png", dpi=300)
    fig.savefig(out / f"{name}.pdf")
    plt.close(fig)
    data.to_csv(out / f"{name}.csv", index=False)


def errbar(ax, x, rates, cis, color, label=None, width=0.6):
    lo = [r - c[0] if c[0] is not None else 0 for r, c in zip(rates, cis)]
    hi = [c[1] - r if c[1] is not None else 0 for r, c in zip(rates, cis)]
    ax.bar(x, rates, width, color=color, label=label, edgecolor="white", linewidth=0.5)
    ax.errorbar(x, rates, yerr=[lo, hi], fmt="none", ecolor="black", elinewidth=0.6, capsize=1.5)


def main() -> None:
    out = guard(RESULTS / ("figures" + smoke_tag())); out.mkdir(parents=True, exist_ok=True)
    d, _ = load_original(); h = load_external()
    groups = {"original_AI": d[d.t1 == 1], "original_nonAI": d[d.t1 == 0], "external_POST": h[(h.condition == "main") & (h.method == "POST")],
              "external_GET": h[(h.condition == "main") & (h.method == "GET")]}
    labels = {"original_AI": "original, AI services", "original_nonAI": "original, non-AI services", "external_POST": "external, /generate", "external_GET": "external, /health"}

    # X1 feature distributions
    fig, axes = plt.subplots(2, 4, figsize=(W2, 3.2))
    rows = []
    for ax, f in zip(axes.ravel(), FEATURES):
        allv = pd.concat([g[f] for g in groups.values()]).astype(float)
        bins = np.linspace(np.nanquantile(allv, 0.001), np.nanquantile(allv, 0.999), 40)
        for k, g in groups.items():
            v = g[f].astype(float).dropna().to_numpy()
            hist, _ = np.histogram(v, bins=bins, density=True)
            ax.step(bins[:-1], hist, where="post", color=C[k], label=labels[k], linewidth=0.9)
            rows += [{"feature": f, "group": k, "bin_left": b, "density": y} for b, y in zip(bins[:-1], hist)]
        ax.set_title(f); ax.set_yticks([])
    axes[0, 0].legend(frameon=False, loc="upper right", fontsize=6)
    fig.tight_layout()
    save(fig, out, "X1_feature_distributions", pd.DataFrame(rows))

    # X2 E1: share of external /generate exchanges flagged by each frozen model, against in-distribution recall
    e1 = m("original_to_external")
    s = e1["subsets"]["main_all_POST"]
    names = ["logistic_regression", "decision_tree", "random_forest", "gradient_boosting", "svm_rbf", "mlp", "rule_registry_timing", "allowlist_known_bad"]
    cp = pd.read_csv(__import__("extval.common", fromlist=["BASELINE"]).BASELINE / "results/official/tables/classifier_performance.csv")
    cp = cp[(cp.protocol == "cross_run") & (cp.threshold_kind == "validated_threshold")].set_index("model")
    data = pd.DataFrame([{"model": n, "external_flagged": s[n]["rate"], "ci_low": s[n]["ci95"][0], "ci_high": s[n]["ci95"][1], "n": s[n]["n"], "k": s[n]["k"],
                          "original_test_recall": float(cp.loc[n, "recall"]) if n in cp.index else None} for n in names])
    fig, ax = plt.subplots(figsize=(W1, 2.2))
    x = np.arange(len(names))
    errbar(ax, x - 0.2, data.external_flagged, list(zip(data.ci_low, data.ci_high)), C["external_POST"], "external /generate (flagged share)", 0.38)
    ax.bar(x + 0.2, data.original_test_recall.fillna(0), 0.38, color=C["original_AI"], label="original test recall", edgecolor="white", linewidth=0.5)
    short = {"logistic_regression": "LR", "decision_tree": "DT", "random_forest": "RF", "gradient_boosting": "GB", "svm_rbf": "SVM", "mlp": "MLP",
             "rule_registry_timing": "Rule", "allowlist_known_bad": "Known\nbad"}
    ax.set_xticks(x, [short[n] for n in names]); ax.set_ylim(0, 1.05); ax.set_ylabel("share flagged as unapproved AI")
    ax.legend(frameon=False, fontsize=6, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    save(fig, out, "X2_E1_frozen_models", data)

    # X3 E1 by external model (frozen gradient boosting)
    bm = s["gradient_boosting"]["by_model_id"]
    data = pd.DataFrame([{"model_id": int(k), "flagged": v} for k, v in sorted(bm.items(), key=lambda t: int(t[0]))])
    fig, ax = plt.subplots(figsize=(W1, 1.9))
    ax.bar(data.model_id.astype(str), data.flagged, color=C["external_POST"], edgecolor="white", linewidth=0.5)
    ax.set_xlabel("external model id"); ax.set_ylabel("flagged share"); ax.set_ylim(0, 1.05)
    save(fig, out, "X3_E1_by_external_model", data)

    # X4 E2 confusion matrix (gradient boosting, first seed) and macro-F1 by classifier
    e2 = m("external_within_dataset")
    gb = e2["models"]["gradient_boosting"]["per_seed"][0]["test"]
    cm = np.array(gb["confusion"], float); cmn = cm / cm.sum(1, keepdims=True)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(W2, 2.6), gridspec_kw={"width_ratios": [1, 1.2]})
    im = a1.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    a1.set_xticks(range(len(gb["labels"])), gb["labels"]); a1.set_yticks(range(len(gb["labels"])), gb["labels"])
    a1.set_xlabel("predicted model"); a1.set_ylabel("true model"); a1.grid(False)
    for i in range(len(cmn)):
        for j in range(len(cmn)):
            if cmn[i, j] >= 0.05:
                a1.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", fontsize=4.5, color="white" if cmn[i, j] > 0.5 else "black")
    fig.colorbar(im, ax=a1, fraction=0.046, pad=0.02)
    mf = pd.DataFrame([{"classifier": n, "macro_f1_mean": v["test_macro_f1_mean"], "macro_f1_sd": v["test_macro_f1_sd"] or 0} for n, v in e2["models"].items()])
    a2.bar(mf.classifier.str.replace("_", "\n"), mf.macro_f1_mean, yerr=mf.macro_f1_sd, color=C["external_POST"], capsize=2, error_kw={"elinewidth": 0.6})
    a2.axhline(e2["majority"]["macro_f1"], color=C["ref"], linestyle="--", linewidth=0.8, label="majority class")
    a2.set_ylabel("test macro-F1 (10 models)"); a2.set_ylim(0, 1.05); a2.legend(frameon=False); a2.tick_params(axis="x", labelsize=5.5)
    fig.tight_layout()
    save(fig, out, "X4_E2_model_identification", pd.concat([pd.DataFrame(cmn, index=gb["labels"], columns=gb["labels"]).reset_index().rename(columns={"index": "true"}),
                                                            mf.rename(columns={"classifier": "true"})], ignore_index=True))

    # X5 E4 conditions (gradient boosting, mean +- sd over seeds)
    e4 = m("combined_training")
    rows = []
    for c, v in e4["results"].items():
        g = v["gradient_boosting"]
        rows.append({"condition": c, "original_macro_f1": g["original_macro_f1_mean"], "original_macro_f1_sd": g["original_macro_f1_sd"] or 0,
                     "original_fpr": g["original_fpr_mean"], "external_recall": g["external_recall_mean"], "external_recall_sd": g["external_recall_sd"] or 0})
    data = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 3, figsize=(W2, 2.0))
    lab = [c.split("_")[0] for c in data.condition]
    cols = [C[k] for k in lab]
    axes[0].bar(lab, data.original_macro_f1, yerr=data.original_macro_f1_sd, color=cols, capsize=2); axes[0].set_title("original test macro-F1 (T1)"); axes[0].set_ylim(0, 1.05)
    axes[1].bar(lab, data.original_fpr, color=cols); axes[1].set_title("original test FPR (T1)")
    axes[2].bar(lab, data.external_recall, yerr=data.external_recall_sd, color=cols, capsize=2); axes[2].set_title("external test recall"); axes[2].set_ylim(0, 1.05)
    fig.text(0.5, -0.04, "A original only; B combined; C combined, size-matched; D original duplicated, size-matched", ha="center", fontsize=6.5)
    fig.tight_layout()
    save(fig, out, "X5_E4_combined_training", data)

    # X6 E5 leave-one-model-out
    e5 = m("domain_generalization")
    lomo = pd.DataFrame([{"held_out": int(k), "recall_unseen": v["mean"], "sd": v["sd"] or 0} for k, v in e5["summary"]["model"]["by_held_out"].items()])
    ref = e5.get("in_domain_reference", {}).get("B_combined_recall_by_model_mean", {})
    lomo["recall_in_domain"] = lomo.held_out.astype(str).map(ref)
    fig, ax = plt.subplots(figsize=(W1, 2.0))
    x = np.arange(len(lomo))
    ax.bar(x - 0.2, lomo.recall_in_domain, 0.38, color=C["B"], label="model seen in training (B)")
    ax.bar(x + 0.2, lomo.recall_unseen, 0.38, yerr=lomo.sd, color=C["C"], capsize=1.5, label="model left out")
    ax.set_xticks(x, lomo.held_out.astype(str)); ax.set_xlabel("external model id"); ax.set_ylabel("recall (T1)"); ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, fontsize=6, loc="lower left")
    save(fig, out, "X6_E5_leave_one_model_out", lomo)

    # X7 E6 original open-set method on external traffic
    e6 = m("open_set")
    rows = []
    for mn, v in e6["a_original_open_set_on_external"]["methods"].items():
        rows.append({"method": mn, "original_unknown_recall": v["original_all_test"]["unknown_recall"],
                     "external_rejected": v["external_main_all_POST"]["rejected_as_unknown"]["rate"],
                     "ci_low": v["external_main_all_POST"]["rejected_as_unknown"]["ci95"][0], "ci_high": v["external_main_all_POST"]["rejected_as_unknown"]["ci95"][1]})
    data = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(W1, 2.0))
    x = np.arange(len(data))
    ax.bar(x - 0.2, data.original_unknown_recall, 0.38, color=C["original_AI"], label="original unknown AI endpoints (test)")
    errbar(ax, x + 0.2, data.external_rejected, list(zip(data.ci_low, data.ci_high)), C["external_POST"], "external /generate", 0.38)
    mshort = {"gradient_boosting_msp": "GB MSP", "random_forest_msp": "RF MSP", "logistic_regression_msp": "LR MSP", "knn_distance": "kNN dist."}
    ax.set_xticks(x, [mshort.get(mn, mn) for mn in data.method]); ax.set_ylabel("rejected as unknown"); ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, fontsize=6, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    save(fig, out, "X7_E6_open_set", data)

    # X8 E7 feature ablation
    e7 = pd.DataFrame(m("feature_ablation")["summary"])
    keep = ["all_eight", "timing_only", "counts_only", "sizes_only", "sizes_and_counts"]
    fig, axes = plt.subplots(1, 3, figsize=(W2, 2.1))
    for ax, (task, col, title) in zip(axes, (("T0", "external_recall", "T0 trained on original: external flagged share"),
                                             ("T1_B", "external_recall", "T1 combined: external recall"), ("T2", "external_id_macro_f1", "T2 model identification macro-F1"))):
        q = e7[(e7.task == task) & e7.set.isin(keep)].set_index("set").reindex(keep)
        ax.bar(range(len(keep)), q[col], color=C["external_POST"]); ax.set_xticks(range(len(keep)), [k.replace("_", "\n") for k in keep], fontsize=5.5)
        ax.set_title(title, fontsize=6.5); ax.set_ylim(0, 1.05)
    fig.tight_layout()
    save(fig, out, "X8_E7_feature_ablation", e7)

    # X9 E8 robustness
    e8 = m("robustness")["conditions"]
    rows = [{"condition": c, "E1_frozen": v["E1_frozen_gradient_boosting_recall"]["rate"], "E4_B_all": v["E4_B_combined_gradient_boosting_recall"]["mean_all"],
             "E4_B_unseen": v["E4_B_combined_gradient_boosting_recall"]["mean_unseen_prompts"],
             "E2_id_unseen": (v.get("E2_identification_accuracy_unseen_prompts_known_models") or {}).get("mean")} for c, v in e8.items()]
    data = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(W2, 2.0))
    x = np.arange(len(data))
    for i, (col, lab_, colr) in enumerate((("E1_frozen", "frozen original detector (flagged share)", C["original_AI"]),
                                           ("E4_B_unseen", "combined T1 model, unseen prompts (recall)", C["B"]),
                                           ("E2_id_unseen", "model identification, unseen prompts (accuracy)", C["C"]))):
        ax.bar(x + (i - 1) * 0.27, data[col].fillna(0), 0.26, color=colr, label=lab_)
    cn = {"reference_main_test": "main test", "temp03": "temp. 0.3", "temp05": "temp. 0.5", "temp07": "temp. 0.7", "delay": "delay", "crafted": "crafted",
          "scalability_new_models": "new models"}
    ax.set_xticks(x, [cn.get(c, c) for c in data.condition]); ax.set_ylim(0, 1.05); ax.set_ylabel("share")
    ax.legend(frameon=False, fontsize=6, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    save(fig, out, "X9_E8_robustness", data)

    # X10 PCA
    pca = pd.read_csv(RESULTS / ("feature_ablation" + smoke_tag()) / "pca_points.csv")
    fig, ax = plt.subplots(figsize=(W1, 2.6))
    for k in ("original_nonAI", "original_AI", "external_GET", "external_POST"):
        q = pca[pca.group == k]
        ax.scatter(q.pc1, q.pc2, s=2, alpha=0.35, color=C[k], label=labels[k], linewidths=0)
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2"); ax.legend(frameon=False, fontsize=6, markerscale=4)
    save(fig, out, "X10_PCA", pca)
    checksum_dir(out)
    print("[figures] written to", out)


if __name__ == "__main__":
    main()
