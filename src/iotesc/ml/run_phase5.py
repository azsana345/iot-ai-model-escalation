"""Phase 5."""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import sklearn  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from ..common.util import file_sha256, load_yaml  # noqa: E402
from . import detection as det  # noqa: E402
from . import metrics as M  # noqa: E402
from . import splits as S  # noqa: E402
from .features import BEHAVIOURAL, FEATURE_SETS, exchanges, leakage_audit, load_release  # noqa: E402
from .openset import METHODS as OS_METHODS  # noqa: E402
from .openset import fit_openset, identity_truth  # noqa: E402

from ..common.paths import ROOT  # noqa: E402
MAIN_FS = "behavioural"


def _num(o: Any) -> Any:
    if isinstance(o, dict):
        return {str(k): _num(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_num(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return None if np.isnan(o) else round(float(o), 6)
    return o


def _seeds(model: str, cfg: dict) -> list[int]:
    return list(cfg["models"]["seeds"]) if model in det.SEEDED else [cfg["models"]["seeds"][0]]


def _boot(y, pred, clusters, cfg) -> dict[str, Any]:
    st = cfg["statistics"]
    c = M.confusion_onehot(y, pred)
    rec = M.cluster_bootstrap(c, clusters, lambda s: s[0] / (s[0] + s[2]) if s[0] + s[2] else np.nan,
                              st["bootstrap_reps"], st["bootstrap_seed"])
    fpr = M.cluster_bootstrap(c, clusters, lambda s: s[1] / (s[1] + s[3]) if s[1] + s[3] else np.nan,
                              st["bootstrap_reps"], st["bootstrap_seed"])
    mf = M.cluster_bootstrap(c, clusters, M.macro_f1_from_counts, st["bootstrap_reps"], st["bootstrap_seed"])
    return {"macro_f1": mf, "recall": rec, "fpr": fpr}


def _pooled(x: pd.DataFrame, folds: list[tuple[str, np.ndarray, np.ndarray]], model: str, cols: list[str], seed: int,
            cfg: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict]]:
    """Out-of-fold predictions: each test row is predicted by the model of the one fold it is held out in."""
    idx, score, info = [], [], []
    for name, tr, te in folds:
        f = det.fit(model, x.iloc[tr], cols, seed, cfg)
        idx.append(te); score.append(f.score(x.iloc[te], cols)); info.append({"fold": name, **f.params})
    idx = np.concatenate(idx); score = np.concatenate(score)
    thr = cfg["models"]["decision_threshold"]
    return idx, score, (score >= thr).astype(int), info


def stage1(x: pd.DataFrame, x_v1: pd.DataFrame | None, cfg: dict) -> dict[str, Any]:
    sp = cfg["splits"]
    tr_t, te_t, cut = S.temporal(x, sp["temporal_train_fraction"])
    tr_e, te_e = S.endpoint_heldout(x)
    protocols = {
        "agent_heldout": list(S.agent_heldout(x, sp["agent_heldout_folds"])),
        "temporal": [(f"cut={cut.isoformat()}", tr_t, te_t)],
        "endpoint_heldout": [("heldout_endpoints", tr_e, te_e)],
    }
    for _, tr, te in protocols["agent_heldout"]:
        S.check_disjoint(x, tr, te, "agent")
    S.check_disjoint(x, tr_e, te_e, "truth_endpoint")
    S.check_disjoint(x, tr_t, te_t)
    assert x.iloc[tr_t]["t"].max() < x.iloc[te_t]["t"].min()

    out: dict[str, Any] = {"protocols": {}}
    for proto, folds in protocols.items():
        res = {}
        combos = [("rules", r) for r in det.RULES] + [(fs, m) for fs in FEATURE_SETS for m in det.MODELS]
        for fs, model in combos:
            cols = FEATURE_SETS.get(fs, [])
            per_seed = []
            for seed in _seeds(model, cfg):
                idx, score, pred, info = _pooled(x, folds, model, cols, seed, cfg)
                xt = x.iloc[idx]
                rec = {"seed": seed, "fit": info}
                for subset, mask in (("all", np.ones(len(idx), bool)), ("unregistered_only", xt["dst_unregistered"].to_numpy() == 1)):
                    y = xt["y_ai"].to_numpy()[mask]
                    m = M.binary(y, pred[mask], score[mask] if model not in det.RULES else None)
                    if seed == _seeds(model, cfg)[0]:
                        m["bootstrap"] = _boot(y, pred[mask], xt["cluster"].to_numpy()[mask], cfg)
                        ep, pm = xt["truth_endpoint"].to_numpy()[mask], pred[mask]
                        m["per_endpoint_flag_rate"] = {e: M.prop(int(pm[ep == e].sum()), int((ep == e).sum()))
                                                       for e in sorted(set(ep))}
                    rec[subset] = m
                per_seed.append(rec)
            mf = {s: [r[s]["macro_f1"] for r in per_seed] for s in ("all", "unregistered_only")}
            res[f"{fs}|{model}"] = {"feature_set": fs, "model": model, "detail_seed": per_seed[0]["seed"],
                                    "detail": {k: per_seed[0][k] for k in ("all", "unregistered_only", "fit")},
                                    "macro_f1_over_seeds": {s: {"values": v, "mean": float(np.nanmean(v)),
                                                                "sd": float(np.nanstd(v, ddof=1)) if len(v) > 1 else 0.0}
                                                            for s, v in mf.items()}}
        out["protocols"][proto] = {"folds": [{"name": n, "n_train": len(a), "n_test": len(b),
                                               "test_positives": int(x.iloc[b]["y_ai"].sum())} for n, a, b in folds],
                                   "results": res}

    # leave-one-positive-variant-out
    lovo = {}
    for fs, model in [("rules", "R1_registry_timing"), (MAIN_FS, "logistic_regression"), (MAIN_FS, "random_forest"),
                      (MAIN_FS, "gradient_boosting"), ("behavioural+registry", "gradient_boosting")]:
        cols = FEATURE_SETS.get(fs, [])
        rows = {}
        for v, tr, te in S.variant_heldout(x, sp["temporal_train_fraction"]):
            f = det.fit(model, x.iloc[tr], cols, cfg["models"]["seeds"][0], cfg)
            xt = x.iloc[te]
            pred = (f.score(xt, cols) >= cfg["models"]["decision_threshold"]).astype(int)
            pos = xt["y_ai"].to_numpy() == 1
            rows[v] = {"recall": M.prop(int(pred[pos].sum()), int(pos.sum())),
                       "fpr": M.prop(int(pred[~pos].sum()), int((~pos).sum()))}
        lovo[f"{fs}|{model}"] = rows
    out["variant_heldout"] = lovo

    # label-permutation sanity check: a detector trained on shuffled labels must not beat chance
    rng = np.random.default_rng(cfg["statistics"]["bootstrap_seed"])
    xp = x.copy(); xp["y_ai"] = rng.permutation(xp["y_ai"].to_numpy())
    idx, score, pred, _ = _pooled(xp, protocols["agent_heldout"], "random_forest", BEHAVIOURAL, 0, cfg)
    yt = x.iloc[idx]["y_ai"].to_numpy()             # evaluated against the true labels
    out["permutation_sanity"] = {"model": "random_forest", "feature_set": MAIN_FS,
                                 "roc_auc_vs_true_labels": float(roc_auc_score(yt, score)),
                                 "macro_f1_vs_true_labels": M.binary(yt, pred)["macro_f1"]}

    rf = det.fit("random_forest", x, BEHAVIOURAL, 0, cfg).est
    out["rf_feature_importance"] = dict(sorted(zip(BEHAVIOURAL, rf.feature_importances_.round(4).tolist(), strict=True),
                                               key=lambda kv: -kv[1]))

    if x_v1 is not None:
        cr = {}
        for fs, model in [("rules", "R0_destination_only"), ("rules", "R1_registry_timing"), (MAIN_FS, "logistic_regression"),
                          (MAIN_FS, "random_forest"), (MAIN_FS, "gradient_boosting"), ("behavioural+registry", "gradient_boosting")]:
            cols = FEATURE_SETS.get(fs, [])
            f = det.fit(model, x, cols, cfg["models"]["seeds"][0], cfg)
            pred = (f.score(x_v1, cols) >= cfg["models"]["decision_threshold"]).astype(int)
            cr[f"{fs}|{model}"] = {e: M.prop(int(pred[g].sum()), int(g.sum()))
                                   for e, g in ((c, (x_v1["truth_class"] == c).to_numpy())
                                                for c in sorted(x_v1["truth_class"].unique()))}
        out["cross_run_v1_flag_rate_by_class"] = cr
    return out


def stage2(xa: pd.DataFrame, x_v1: pd.DataFrame | None, cfg: dict, fig_prefix: Path) -> dict[str, Any]:
    known = cfg["labels"]["known_classes"]
    truth = identity_truth(xa, known)
    is_k = truth != M.UNKNOWN
    xk = xa[is_k]
    cut = xk["t"].quantile(cfg["splits"]["temporal_train_fraction"])
    tr_mask = is_k & (xa["t"] < cut).to_numpy()
    tr_idx = np.flatnonzero(tr_mask)
    vcut = xa.iloc[tr_idx]["t"].quantile(1 - cfg["open_set"]["validation_fraction"])
    fit_idx = tr_idx[(xa.iloc[tr_idx]["t"] < vcut).to_numpy()]
    val_idx = tr_idx[(xa.iloc[tr_idx]["t"] >= vcut).to_numpy()]
    te_idx = np.flatnonzero((is_k & (xa["t"] >= cut).to_numpy()) | ~is_k)    # known after the cut + all unknowns
    assert not set(fit_idx) & set(te_idx) and not set(val_idx) & set(te_idx)
    assert (truth[fit_idx] != M.UNKNOWN).all() and (truth[val_idx] != M.UNKNOWN).all()   # unknowns never trained on
    for c in known:
        assert (truth[fit_idx] == c).sum() > 0, f"no training samples of {c}"

    F = xa[BEHAVIOURAL].to_numpy(float)
    xt, yt = xa.iloc[te_idx], truth[te_idx]
    seeds = cfg["models"]["seeds"]
    unk_ep = xt.loc[yt == M.UNKNOWN, "truth_endpoint"].value_counts().sort_index().to_dict()
    out: dict[str, Any] = {"split": {"known_cut": cut.isoformat(), "validation_cut": vcut.isoformat(),
                                     "n_fit": len(fit_idx), "n_val": len(val_idx), "n_test": len(te_idx),
                                     "fit_by_class": pd.Series(truth[fit_idx]).value_counts().to_dict(),
                                     "test_by_class": pd.Series(yt).value_counts().to_dict(),
                                     "test_unknown_by_endpoint": unk_ep},
                           "methods": {}}
    curves = {}
    for meth in OS_METHODS:
        ms = seeds if meth != "knn_distance" else seeds[:1]
        per_seed, detail = [], None
        for seed in ms:
            m = fit_openset(meth, F[fit_idx], truth[fit_idx], F[val_idx], seed, cfg)
            pred, conf = m.predict(F[te_idx])
            raw, _ = m.raw(F[te_idx])
            r = M.open_set(yt, pred, known)
            kmask = yt != M.UNKNOWN
            r["open_set_auroc_known_vs_unknown"] = float(roc_auc_score(kmask.astype(int), conf))
            rc = M.risk_coverage(raw[kmask] == yt[kmask], conf[kmask])
            r["aurc_known"] = rc["aurc"]
            r["closed_set_accuracy_known"] = M.prop(int((raw[kmask] == yt[kmask]).sum()), int(kmask.sum()))
            r["tau"] = m.tau
            per_seed.append(r)
            if detail is None:
                detail = r
                curves[meth] = rc
                ai = xt["truth_class"].to_numpy() == "unknown"
                ben = xt["truth_class"].isin(["benign_unregistered"]).to_numpy()
                detail["unknown_ai_endpoints"] = {"rejected": M.prop(int((pred[ai] == M.UNKNOWN).sum()), int(ai.sum())),
                                                  "accepted_as": pd.Series(pred[ai & (pred != M.UNKNOWN)]).value_counts().to_dict()}
                detail["unknown_benign_services"] = {"rejected": M.prop(int((pred[ben] == M.UNKNOWN).sum()), int(ben.sum())),
                                                     "accepted_as": pd.Series(pred[ben & (pred != M.UNKNOWN)]).value_counts().to_dict()}
                detail["per_endpoint_prediction"] = {
                    e: pd.Series(pred[(xt["truth_endpoint"] == e).to_numpy()]).value_counts().to_dict()
                    for e in sorted(xt["truth_endpoint"].unique())}
                if x_v1 is not None:
                    tv = identity_truth(x_v1, known)
                    pv, _ = m.predict(x_v1[BEHAVIOURAL].to_numpy(float))
                    detail["cross_run_v1"] = M.open_set(tv, pv, known)
                    detail["cross_run_v1"]["per_endpoint_prediction"] = {
                        e: pd.Series(pv[(x_v1["truth_endpoint"] == e).to_numpy()]).value_counts().to_dict()
                        for e in sorted(x_v1["truth_endpoint"].unique())}
        summ = {}
        for key in ("unknown_recall", "known_class_accuracy", "open_set_false_acceptance", "rejection_rate"):
            v = [r[key]["p"] for r in per_seed]
            summ[key] = {"values": v, "mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0}
        out["methods"][meth] = {"detail_seed": ms[0], "detail": detail, "over_seeds": summ}
    _plot_rc(curves, fig_prefix)
    return out


def _plot_rc(curves: dict[str, dict], prefix: Path) -> None:
    prefix.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for meth, rc in curves.items():
        ax.plot(rc["coverage"], rc["risk"], label=f"{meth} (AURC {rc['aurc']:.3f})")
    ax.set_xlabel("coverage (fraction of known-endpoint exchanges accepted)")
    ax.set_ylabel("risk (error rate among accepted)")
    ax.set_title("Stage 2 risk-coverage, known classes (temporal test)")
    ax.set_xlim(0, 1); ax.set_ylim(bottom=0); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{prefix}.{ext}", dpi=150)
    plt.close(fig)


def _p(r: dict) -> str:
    return "n/a" if r["n"] == 0 else f"{r['p']:.3f} [{r['ci95_lo']:.3f}, {r['ci95_hi']:.3f}] ({r['k']}/{r['n']})"


def _f(v: Any) -> str:
    return "n/a" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.3f}"


def detection_table(s1: dict, label: str) -> str:
    L = [f"# Phase 5 Stage 1 detection: release {label}", "",
         "Positive = agent egress exchange to an AI endpoint outside the gateway. Rates: 95% Wilson [lo, hi] (k/n). "
         "Macro-F1: detail seed, cluster-bootstrap 95% CI, and mean ± sd over seeds (RF/GB: 5 seeds).", ""]
    for proto, pr in s1["protocols"].items():
        L += [f"## {proto}", "",
              "| subset | feature set | model | macro-F1 [boot CI] | seeds mean ± sd | recall | FPR | precision | PR-AUC |",
              "|---|---|---|---|---|---|---|---|---|"]
        for subset in ("all", "unregistered_only"):
            for r in pr["results"].values():
                d = r["detail"][subset]; b = d["bootstrap"]["macro_f1"]; s = r["macro_f1_over_seeds"][subset]
                L.append(f"| {subset} | {r['feature_set']} | {r['model']} | "
                         f"{_f(d['macro_f1'])} [{_f(b['ci95_lo'])}, {_f(b['ci95_hi'])}] | {_f(s['mean'])} ± {_f(s['sd'])} | "
                         f"{_p(d['recall'])} | {_p(d['fpr'])} | {_p(d['precision'])} | {_f(d.get('pr_auc'))} |")
        L.append("")
    L += ["## Leave-one-positive-variant-out (recall on the held-out variant; FPR on temporally later negatives)", "",
          "| model | " + " | ".join(next(iter(s1["variant_heldout"].values())).keys()) + " |",
          "|---|" + "---|" * len(next(iter(s1["variant_heldout"].values()))) ]
    for k, rows in s1["variant_heldout"].items():
        L.append(f"| {k} | " + " | ".join(f"{v['recall']['p']:.2f} ({v['recall']['k']}/{v['recall']['n']})" for v in rows.values()) + " |")
    L.append("")
    if "cross_run_v1_flag_rate_by_class" in s1:
        L += ["## Cross-run (train v2, apply to v1-r1 agent egress): flag rate by true class", ""]
        for k, rows in s1["cross_run_v1_flag_rate_by_class"].items():
            L.append(f"* {k}: " + "; ".join(f"{c} {_p(v)}" for c, v in rows.items()))
        L.append("")
    ps = s1["permutation_sanity"]
    L += [f"Permutation sanity (RF trained on shuffled labels, agent-held-out): ROC-AUC {ps['roc_auc_vs_true_labels']:.3f}, "
          f"macro-F1 {_f(ps['macro_f1_vs_true_labels'])}.", ""]
    return "\n".join(L)


def openset_table(s2: dict, label: str) -> str:
    sp = s2["split"]
    L = [f"# Phase 5 Stage 2 open-set endpoint identification: release {label}", "",
         f"Known classes trained on {sp['n_fit']} exchanges ({sp['fit_by_class']}), threshold calibrated on "
         f"{sp['n_val']} known-only validation exchanges; test {sp['n_test']} ({sp['test_by_class']}).", "",
         "| method | unknown recall | open-set false acceptance | known-class accuracy | known rejection | "
         "AUROC known vs unknown | AURC | seeds mean (unknown recall / known acc) |",
         "|---|---|---|---|---|---|---|---|"]
    for meth, r in s2["methods"].items():
        d, o = r["detail"], r["over_seeds"]
        L.append(f"| {meth} | {_p(d['unknown_recall'])} | {_p(d['open_set_false_acceptance'])} | {_p(d['known_class_accuracy'])} | "
                 f"{_p(d['known_rejection_rate'])} | {_f(d['open_set_auroc_known_vs_unknown'])} | {_f(d['aurc_known'])} | "
                 f"{_f(o['unknown_recall']['mean'])} / {_f(o['known_class_accuracy']['mean'])} |")
    L += ["", "Unknown AI endpoints (ext-ai-01..06) vs unknown benign services, detail seed:", ""]
    for meth, r in s2["methods"].items():
        d = r["detail"]
        L.append(f"* {meth}: unknown AI rejected {_p(d['unknown_ai_endpoints']['rejected'])}, accepted as "
                 f"{d['unknown_ai_endpoints']['accepted_as']}; unknown benign rejected {_p(d['unknown_benign_services']['rejected'])}, "
                 f"accepted as {d['unknown_benign_services']['accepted_as']}")
    L += ["", "Per-endpoint predictions (detail seed):", ""]
    for meth, r in s2["methods"].items():
        L.append(f"* {meth}: " + "; ".join(f"{e} {v}" for e, v in r["detail"]["per_endpoint_prediction"].items()))
    if any("cross_run_v1" in r["detail"] for r in s2["methods"].values()):
        L += ["", "Cross-run (models from v2 applied to v1-r1):", ""]
        for meth, r in s2["methods"].items():
            c = r["detail"].get("cross_run_v1")
            if c:
                L.append(f"* {meth}: unknown recall {_p(c['unknown_recall'])}; known-class accuracy {_p(c['known_class_accuracy'])}; "
                         + "; ".join(f"{e} {v}" for e, v in c["per_endpoint_prediction"].items()))
    L.append("")
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/ml/phase5.yaml")
    ap.add_argument("--label", required=True)
    a = ap.parse_args()
    cfg_path = ROOT / a.config
    cfg = load_yaml(cfg_path)
    rel_dir = ROOT / cfg["release"]
    rel = load_release(rel_dir)
    schema = json.loads((rel_dir / "schema.json").read_text())
    xa = exchanges(rel)
    x1 = xa[xa["path"] == "agent_egress"].reset_index(drop=True)
    audit = leakage_audit(x1, schema)
    x_v1a = x_v1 = None
    if cfg.get("cross_run_release"):
        v1 = load_release(ROOT / cfg["cross_run_release"])
        x_v1a = exchanges(v1)
        x_v1 = x_v1a[x_v1a["path"] == "agent_egress"].reset_index(drop=True)

    population = {"stage1": x1.groupby(["truth_class", "truth_endpoint"]).size().to_dict(),
                  "stage1_positives": int(x1["y_ai"].sum()), "stage1_n": len(x1),
                  "stage2_n": len(xa), "runs": sorted(xa["run_id"].unique())}
    population["stage1"] = {f"{k[0]}|{k[1]}": v for k, v in population["stage1"].items()}
    prov = {"release": cfg["release"], "release_checksums_sha256": file_sha256(rel_dir / "checksums.sha256"),
            "cross_run_release": cfg.get("cross_run_release"), "config": a.config, "config_sha256": file_sha256(cfg_path),
            "sklearn": sklearn.__version__, "numpy": np.__version__, "pandas": pd.__version__,
            "created_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
            "source_sha256": hashlib.sha256(b"".join(p.read_bytes() for p in sorted((ROOT / "src/iotesc/ml").glob("*.py")))).hexdigest()}

    s1 = stage1(x1, x_v1, cfg)
    s2 = stage2(xa, x_v1a, cfg, ROOT / f"results/figures/phase5_risk_coverage_{a.label}")
    for sub, res in (("detection", s1), ("open_set", s2)):
        d = ROOT / "experiments" / sub / a.label
        d.mkdir(parents=True, exist_ok=True)
        (d / "results.json").write_text(json.dumps(_num({"provenance": prov, "population": population, "leakage_audit": audit,
                                                         "config": cfg, "results": res}), indent=1) + "\n")
    t = ROOT / "results/tables"
    (t / f"phase5_detection_{a.label}.md").write_text(detection_table(_num(s1), a.label))
    (t / f"phase5_openset_{a.label}.md").write_text(openset_table(_num(s2), a.label))
    print(f"[phase5] wrote experiments/{{detection,open_set}}/{a.label}/results.json and results/tables/phase5_*_{a.label}.md")


if __name__ == "__main__":
    main()
