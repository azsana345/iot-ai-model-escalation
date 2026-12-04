"""Phase 9."""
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
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.metrics import f1_score, roc_auc_score  # noqa: E402
from sklearn.model_selection import GroupKFold, train_test_split  # noqa: E402

from ..analysis.stats import prop  # noqa: E402
from ..authorization.run_phase6 import _num  # noqa: E402
from ..common.util import file_sha256, load_yaml  # noqa: E402
from ..ml import detection as det  # noqa: E402
from ..ml import splits as S  # noqa: E402
from ..ml.features import exchanges, load_release  # noqa: E402
from . import ton_iot as T  # noqa: E402

from ..common.paths import ROOT  # noqa: E402


def verify_files(root: Path, manifest: Path) -> dict[str, Any]:
    want = {f["path"]: f["sha256"] for f in json.loads(manifest.read_text())["files"]}
    got = {}
    for rel in want:
        p = root / rel
        got[rel] = hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None
    bad = sorted(k for k in want if want[k] != got[k])
    if bad:
        raise SystemExit(f"TON_IoT files missing or modified (run scripts/get_ton_iot.sh): {bad}")
    return {"files_verified": len(want), "manifest": str(manifest.relative_to(ROOT))}


def audit(net: pd.DataFrame, iot: dict[str, pd.DataFrame], cfg: dict) -> dict[str, Any]:
    doc = cfg["documented_train_test_counts"]
    actual = net["ton_type"].value_counts().to_dict()
    sensor_cols = {d: T.SENSORS[d] for d in iot}
    out: dict[str, Any] = {
        "network": {"rows": len(net), "columns": len(net.columns) - 2,
                    "timestamp_column_present": "ts" in net.columns,
                    "counts_vs_documented": {t: {"documented": doc["network"].get(t), "actual": int(actual.get(t, 0))}
                                             for t in sorted(set(doc["network"]) | set(actual))},
                    "proto": net["proto"].value_counts().to_dict(),
                    "service_top": net["service"].value_counts().head(8).to_dict(),
                    "http_records": int((net["http_method"].astype(str) != "-").sum()),
                    "tcp_sf_bidirectional": int(net.query(cfg["network_transfer"]["comparable_subset"]).shape[0]),
                    "exact_duplicate_rows": int(net.drop(columns=["source_row"]).duplicated().sum())},
        "iot": {}}
    for dev, d in iot.items():
        cols = sensor_cols[dev]
        feat = d[cols + ["timestamp"]]
        dup_feat = feat.duplicated(keep=False)
        conflict = d[dup_feat].groupby(cols + ["timestamp"], dropna=False)["ton_label"].nunique()
        dates = T.date_ordinal(d["timestamp"])
        per_date = d.assign(_d=dates).groupby("_d")["ton_label"].agg(["mean", "size"])
        mixed = per_date[(per_date["mean"] > 0) & (per_date["mean"] < 1)]
        out["iot"][dev] = {
            "rows": len(d), "normal": int((d["ton_label"] == 0).sum()), "attack": int((d["ton_label"] == 1).sum()),
            "documented_normal": doc["iot_normal_per_device"], "types": d["ton_type"].value_counts().to_dict(),
            "timestamp_parse_failures": int(d["timestamp"].isna().sum()),
            "first": str(d["timestamp"].min()), "last": str(d["timestamp"].max()),
            "normal_period": [str(d.loc[d["ton_label"] == 0, "timestamp"].min()), str(d.loc[d["ton_label"] == 0, "timestamp"].max())],
            "attack_period": [str(d.loc[d["ton_label"] == 1, "timestamp"].min()), str(d.loc[d["ton_label"] == 1, "timestamp"].max())],
            "periods_overlap": bool(d.loc[d["ton_label"] == 1, "timestamp"].min() <= d.loc[d["ton_label"] == 0, "timestamp"].max()
                                    and d.loc[d["ton_label"] == 0, "timestamp"].min() <= d.loc[d["ton_label"] == 1, "timestamp"].max()),
            "n_dates": int(per_date.shape[0]), "dates_with_both_classes": int(mixed.shape[0]),
            "rows_on_mixed_dates": int(mixed["size"].sum()),
            "exact_duplicate_rows": int(d.drop(columns=["source_row"]).duplicated().sum()),
            "feature_duplicates_with_conflicting_labels": int((conflict > 1).sum())}
    return out


def _duration_tau(x: pd.DataFrame, y: np.ndarray, grid: list[float]) -> float:
    dur = np.expm1(x["log_duration"].to_numpy())
    best, tau = -2.0, grid[0]
    for g in grid:
        p = dur >= g
        j = p[y == 1].mean() - p[y == 0].mean()
        if j > best + 1e-12:
            best, tau = j, g
    return float(tau)


class Detector:
    def __init__(self, model: str, p5: dict, nt: dict):
        self.model, self.p5, self.nt = model, p5, nt

    def fit(self, X: pd.DataFrame, y: np.ndarray, unreg: np.ndarray) -> "Detector":
        if self.model == "duration_rule":
            self.tau = _duration_tau(X[unreg], y[unreg], self.nt["duration_tau_grid_s"])
        else:
            self.est = det.make(self.model, self.nt["seed"], self.p5)
            self.est.fit(X.to_numpy(float), y)
        return self

    def flag(self, X: pd.DataFrame) -> np.ndarray:
        if self.model == "duration_rule":
            return np.expm1(X["log_duration"].to_numpy()) >= self.tau
        return self.est.predict_proba(X.to_numpy(float))[:, 1] >= self.p5["models"]["decision_threshold"]


def _flag_rate_by(net: pd.DataFrame, flags: np.ndarray, col: str, mask: np.ndarray | None = None) -> dict[str, Any]:
    keep = np.ones(len(net), bool) if mask is None else mask
    vals = net[col].astype(str).to_numpy()
    return {k: prop(int(flags[(vals == k) & keep].sum()), int(((vals == k) & keep).sum())) for k in sorted(set(vals[keep]))}


def network_transfer(net: pd.DataFrame, cfg: dict, p5: dict) -> dict[str, Any]:
    nt = cfg["network_transfer"]
    x1 = exchanges(load_release(ROOT / cfg["release"]))
    x1 = x1[x1["path"] == "agent_egress"].reset_index(drop=True)
    Xo, y = T.ours_common(x1), x1["y_ai"].to_numpy()
    unreg = x1["dst_unregistered"].to_numpy() == 1
    Xt = T.ton_common(net)
    comp = net.eval(nt["comparable_subset"]).to_numpy()
    out: dict[str, Any] = {"assumption": "TON_IoT (2019) contains no AI-inference traffic: every flag is a false positive "
                                         "with respect to AI inference", "detectors": {}}
    for dc in nt["detectors"]:
        m = dc["model"]
        # (a) how good is the common-feature detector on v2 itself (agent-held-out, out of fold)?
        pred = np.zeros(len(x1), bool)
        for _, tr, te in S.agent_heldout(x1, p5["splits"]["agent_heldout_folds"]):
            d = Detector(m, p5, nt).fit(Xo.iloc[tr], y[tr], unreg[tr])
            pred[te] = d.flag(Xo.iloc[te])
        v2 = {"recall_ai": prop(int(pred[y == 1].sum()), int((y == 1).sum())),
              "fpr_benign_egress": prop(int(pred[y == 0].sum()), int((y == 0).sum())),
              "fpr_unregistered_benign": prop(int(pred[(y == 0) & unreg].sum()), int(((y == 0) & unreg).sum()))}
        # (b) trained on all of v2, applied unchanged to TON_IoT
        d = Detector(m, p5, nt).fit(Xo, y, unreg)
        f = d.flag(Xt)
        normal = (net["ton_label"] == 0).to_numpy()
        out["detectors"][m] = {
            "v2_agent_heldout": v2, "tau_s": getattr(d, "tau", None),
            "ton_flag_rate_all": prop(int(f.sum()), len(f)),
            "ton_flag_rate_normal": prop(int(f[normal].sum()), int(normal.sum())),
            "ton_flag_rate_attack": prop(int(f[~normal].sum()), int((~normal).sum())),
            "ton_flag_rate_comparable": prop(int(f[comp].sum()), int(comp.sum())),
            "ton_flag_rate_comparable_normal": prop(int(f[comp & normal].sum()), int((comp & normal).sum())),
            "by_type": _flag_rate_by(net, f, "ton_type"), "by_service_normal": _flag_rate_by(net, f, "service", normal)}
    # descriptive: where do the populations sit in the common feature space?
    q = lambda X: {c: float(np.median(np.expm1(X[c]))) if c.startswith("log_") and c != "log_resp_req_ratio"  # noqa: E731
                   else float(np.median(X[c])) for c in T.COMMON_FEATURES}
    out["medians"] = {"v2_ai": q(Xo[y == 1]), "v2_benign_unregistered": q(Xo[(y == 0) & unreg]),
                      "ton_normal_comparable": q(Xt[comp & normal]), "ton_attack_comparable": q(Xt[comp & ~normal])}
    return out


def telemetry(iot: dict[str, pd.DataFrame], cfg: dict) -> dict[str, Any]:
    tc = cfg["telemetry"]
    out = {}
    for dev, d in iot.items():
        d = d[d["timestamp"].notna()].reset_index(drop=True)
        y = d["ton_label"].to_numpy()
        tf = T.time_features(d["timestamp"])
        sets = {"sensor_only": d[T.SENSORS[dev]], "time_only": tf, "sensor_and_time": pd.concat([d[T.SENSORS[dev]], tf], axis=1)}
        groups = T.date_ordinal(d["timestamp"]).to_numpy()
        res = {}
        for name in tc["feature_sets"]:
            X = sets[name].to_numpy(float)
            r = {}
            rs = tc["splits"]["random_stratified"]
            tr, te = train_test_split(np.arange(len(y)), test_size=rs["test_fraction"], stratify=y, random_state=rs["seed"])
            m = _model(tc).fit(X[tr], y[tr])
            p = m.predict_proba(X[te])[:, 1]
            r["random_stratified"] = {"roc_auc": float(roc_auc_score(y[te], p)),
                                      "macro_f1": float(f1_score(y[te], p >= 0.5, average="macro")), "n_test": len(te)}
            oof = np.full(len(y), np.nan)
            for tr, te in GroupKFold(n_splits=tc["splits"]["date_grouped"]["folds"]).split(X, y, groups):
                if len(set(y[tr])) < 2:
                    continue
                oof[te] = _model(tc).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
            ok = ~np.isnan(oof)
            r["date_grouped"] = {"roc_auc": float(roc_auc_score(y[ok], oof[ok])) if len(set(y[ok])) == 2 else None,
                                 "macro_f1": float(f1_score(y[ok], oof[ok] >= 0.5, average="macro")), "n_scored": int(ok.sum())}
            res[name] = r
        out[dev] = res
    return out


def _model(tc: dict) -> HistGradientBoostingClassifier:
    m = tc["model"]
    return HistGradientBoostingClassifier(max_iter=m["max_iter"], learning_rate=m["learning_rate"],
                                          max_leaf_nodes=m["max_leaf_nodes"], class_weight="balanced",
                                          random_state=tc["seed"])


def _p(r: dict) -> str:
    return "n/a" if r["n"] == 0 else f"{r['p']:.3f} [{r['ci95_lo']:.3f}, {r['ci95_hi']:.3f}] ({r['k']}/{r['n']})"


def table(res: dict, label: str) -> str:
    a, n, t = res["audit"], res["network_transfer"], res["telemetry"]
    an = a["network"]
    L = [f"# Phase 9 TON_IoT evaluation: {label}", "",
         f"Files verified against the tracked manifest: {res['files']['files_verified']}.", "",
         "## E9.1 Compatibility audit", "", f"Network: {an['rows']} rows, {an['columns']} columns; "
         f"timestamp column present: {an['timestamp_column_present']}; HTTP records: {an['http_records']}; "
         f"TCP SF with payload both ways: {an['tcp_sf_bidirectional']}; exact duplicate rows: {an['exact_duplicate_rows']}.", "",
         "| type | documented | actual |", "|---|---|---|"]
    for k, v in a["network"]["counts_vs_documented"].items():
        L.append(f"| {k} | {v['documented']} | {v['actual']} |")
    L += ["", "| device | rows | normal (documented) | attack | dates | dates with both classes | rows on mixed dates | "
          "exact duplicates | conflicting-label feature duplicates | timestamp parse failures |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for dev, v in a["iot"].items():
        L.append(f"| {dev} | {v['rows']} | {v['normal']} ({v['documented_normal']}) | {v['attack']} | {v['n_dates']} | "
                 f"{v['dates_with_both_classes']} | {v['rows_on_mixed_dates']} | {v['exact_duplicate_rows']} | "
                 f"{v['feature_duplicates_with_conflicting_labels']} | {v['timestamp_parse_failures']} |")
    L += ["", "Recording periods (normal | attack; overlap):", ""]
    for dev, v in a["iot"].items():
        L.append(f"* {dev}: {v['normal_period'][0]} -> {v['normal_period'][1]} | {v['attack_period'][0]} -> "
                 f"{v['attack_period'][1]}; overlap: {v['periods_overlap']}")
    L += ["", "## E9.2 AI-inference detector on TON_IoT connections (assumption: no AI traffic in TON_IoT)", "",
          "| detector | v2 recall (AI) | v2 FPR (unregistered benign) | TON flag rate: all | normal | attack | "
          "comparable (TCP SF, payload both ways) | comparable normal |", "|---|---|---|---|---|---|---|---|"]
    for m, r in n["detectors"].items():
        v = r["v2_agent_heldout"]
        L.append(f"| {m} | {_p(v['recall_ai'])} | {_p(v['fpr_unregistered_benign'])} | {_p(r['ton_flag_rate_all'])} | "
                 f"{_p(r['ton_flag_rate_normal'])} | {_p(r['ton_flag_rate_attack'])} | {_p(r['ton_flag_rate_comparable'])} | "
                 f"{_p(r['ton_flag_rate_comparable_normal'])} |")
    L += ["", "Flag rate by TON_IoT type:", ""]
    for m, r in n["detectors"].items():
        L.append(f"* {m}: " + "; ".join(f"{k} {v['p']:.3f}" for k, v in r["by_type"].items()))
    L += ["", "Medians in the common feature space (duration s, packets, bytes):", ""]
    for k, v in n["medians"].items():
        L.append(f"* {k}: " + ", ".join(f"{c}={x:.3g}" for c, x in v.items()))
    L += ["", "## E9.3 Telemetry anomaly detection (gradient boosting; ROC-AUC / macro-F1)", "",
          "| device | features | random stratified split | date-grouped CV (whole dates held out) |", "|---|---|---|---|"]
    for dev, r in t.items():
        for fs, v in r.items():
            dg = v["date_grouped"]
            auc = "n/a" if dg["roc_auc"] is None else f"{dg['roc_auc']:.3f}"
            L.append(f"| {dev} | {fs} | {v['random_stratified']['roc_auc']:.3f} / {v['random_stratified']['macro_f1']:.3f} | "
                     f"{auc} / {dg['macro_f1']:.3f} (n={dg['n_scored']}) |")
    L.append("")
    return "\n".join(L)


def plot(res: dict, label: str) -> None:
    det_res = res["network_transfer"]["detectors"]
    types = list(next(iter(det_res.values()))["by_type"])
    fig, ax = plt.subplots(figsize=(8, 4.0))
    w = 0.8 / len(det_res)
    for i, (m, r) in enumerate(det_res.items()):
        ax.bar(np.arange(len(types)) + i * w, [r["by_type"][t]["p"] for t in types], w, label=m)
    ax.set_xticks(np.arange(len(types)) + 0.4 - w / 2, types, rotation=20, fontsize=8)
    ax.set_ylabel("flagged as AI inference"); ax.set_ylim(0, 1); ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8, ncol=3, loc="upper center",
              bbox_to_anchor=(0.5, -0.24))
    ax.set_title("Our AI-inference detector on TON_IoT connections (no AI traffic)")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(ROOT / f"results/figures/phase9_detector_on_ton_{label}.{ext}", dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/external/phase9.yaml")
    ap.add_argument("--label", required=True)
    a = ap.parse_args()
    cfg = load_yaml(ROOT / a.config)
    root = ROOT / cfg["ton_iot_dir"]
    files = verify_files(root, ROOT / cfg["ton_iot_manifest"])
    p5 = load_yaml(ROOT / cfg["phase5_config"])
    net, iot = T.load_network(root), T.load_iot(root)
    res = {"files": files, "audit": audit(net, iot, cfg), "network_transfer": network_transfer(net, cfg, p5),
           "telemetry": telemetry(iot, cfg)}
    srcs = sorted((ROOT / "src/iotesc").glob("**/*.py"))
    prov = {"config": a.config, "config_sha256": file_sha256(ROOT / a.config),
            "ton_iot_manifest_sha256": file_sha256(ROOT / cfg["ton_iot_manifest"]),
            "release_checksums_sha256": file_sha256(ROOT / cfg["release"] / "checksums.sha256"),
            "source_tree_sha256": hashlib.sha256(b"".join(p.read_bytes() for p in srcs)).hexdigest(),
            "created_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds")}
    d = ROOT / "experiments/external" / a.label
    d.mkdir(parents=True, exist_ok=True)
    out = _num({"provenance": prov, "config": cfg, "results": res})
    (d / "results.json").write_text(json.dumps(out, indent=1) + "\n")
    (ROOT / f"results/tables/phase9_{a.label}.md").write_text(table(out["results"], a.label))
    plot(out["results"], a.label)
    print(f"[phase9] wrote {d.relative_to(ROOT)}/results.json and results/tables/phase9_{a.label}.md")


if __name__ == "__main__":
    main()
