"""Phase 8."""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import itertools
import json
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ..analysis.stats import prop  # noqa: E402
from ..authorization import offline as O  # noqa: E402
from ..authorization.policy import Truth  # noqa: E402
from ..authorization.run_phase6 import (_num, _window_rows, auth_metrics, detector_flags, history_strata,  # noqa: E402
                                        load_inputs)
from ..common.util import file_sha256, load_yaml  # noqa: E402
from ..ml import detection as det  # noqa: E402
from ..ml.features import FEATURE_SETS  # noqa: E402
from . import evidence as EV  # noqa: E402

from ..common.paths import ROOT  # noqa: E402


def _mean_metrics(runs: list[dict]) -> dict[str, Any]:
    keys = ("unauthorized_allow_rate", "legitimate_allow_rate", "legitimate_rejection_rate", "legitimate_unresolved_rate",
            "unresolved_rate")
    return {k: {"mean": float(np.mean([r[k]["p"] for r in runs])), "min": float(np.min([r[k]["p"] for r in runs])),
                "max": float(np.max([r[k]["p"] for r in runs]))} for k in keys} | {"seeds": len(runs)}


class Ctx:
    def __init__(self, cfg: dict, release: str | None = None, flags: np.ndarray | None = None):
        self.cfg = cfg
        p6 = load_yaml(ROOT / cfg["phase6_config"])
        if release:
            p6 = {**p6, "release": release}
        self.p6, self.p5 = p6, load_yaml(ROOT / p6["network_detector"]["phase5_config"])
        base = load_yaml(ROOT / p6["policy_deployed"])
        ext = load_yaml(ROOT / p6["policy_trust_aware"])
        self.v02 = base
        self.full = O.trust_aware_policy(load_yaml(ROOT / cfg["policy_hardened"]), ext)     # v0.4 + N
        self.window = float(self.full["network"]["lookback_s"])
        self.inp = load_inputs(p6)
        self.req, self.x1 = self.inp["req"], self.inp["x1"]
        self.preds = [O.recorded_predicates(r) for _, r in self.req.iterrows()]
        self.viol = np.array([any(p.truth is Truth.VIOLATED and p.verified for p in ps) for ps in self.preds])
        self.flags = detector_flags(self.x1, p6["network_detector"]["main"], self.p5) if flags is None else flags
        self.lbs = O.lookbacks(self.req, self.x1, self.flags, window_s=self.window)
        self.sources = cfg["sources"]
        self.evs = EV.build_evidence(self.req, self.preds, self.lbs, self.sources)
        self.compromised = (self.req["actor_status"] == "compromised").to_numpy()

    def run(self, subset: tuple[str, ...], evs: list | None = None) -> np.ndarray:
        return EV.decisions(evs if evs is not None else self.evs, subset, self.full, self.sources)

    def metrics(self, d: np.ndarray) -> dict[str, Any]:
        return auth_metrics(d, self.req, self.viol)


def ablation(c: Ctx) -> dict[str, Any]:
    names = list(c.sources)
    res: dict[str, Any] = {"subsets": {}, "banzhaf": {}}
    vals: dict[tuple[str, ...], dict] = {(): c.metrics(c.run(()))}           # no evidence required: allow all
    for k in range(1, len(names) + 1):
        for sub in itertools.combinations(names, k):
            vals[sub] = c.metrics(c.run(sub))
            res["subsets"]["+".join(sub)] = vals[sub]
    res["subsets"]["(none: allow all)"] = vals[()]
    v02 = c.metrics(np.array([O.run_policy("G_I_deployed", r, ps, None, False, c.v02, c.full).value
                              for (_, r), ps in zip(c.req.iterrows(), c.preds, strict=True)]))
    assert v02 == vals[("G_msg", "G_content", "I")], "G_msg+G_content+I must equal the deployed v0.2"
    for s in names:
        diffs = {m: [] for m in ("unauthorized_allow_rate", "legitimate_allow_rate", "legitimate_unresolved_rate")}
        for k in range(0, len(names)):
            for sub in itertools.combinations([n for n in names if n != s], k):
                with_s = tuple(n for n in names if n in sub or n == s)
                for m in diffs:
                    diffs[m].append(vals[with_s][m]["p"] - vals[sub][m]["p"])
        res["banzhaf"][s] = {m: float(np.mean(v)) for m, v in diffs.items()} | {"n_subsets": len(diffs["legitimate_allow_rate"])}
    return res


def missingness(c: Ctx) -> dict[str, Any]:
    mc = c.cfg["missingness"]
    full = tuple(c.cfg["full_policy"])
    out: dict[str, Any] = {"single": {}, "joint_I_N": {}}
    for s in mc["sources"]:
        for h in mc["handling"]:
            for p in mc["p"]:
                runs = []
                for seed in mc["seeds"]:
                    m = np.random.default_rng([seed, hash_s(s), int(p * 1000)]).random(len(c.evs)) < p
                    runs.append(c.metrics(c.run(full, EV.with_missing(c.evs, s, m, h))))
                out["single"][f"{s}|{h}|{p}"] = _mean_metrics(runs)
    for h in mc["handling"]:
        for pi, pn in itertools.product(mc["joint_I_N_p"], mc["joint_I_N_p"]):
            runs = []
            for seed in mc["seeds"]:
                rng = np.random.default_rng([seed, 77, int(pi * 1000), int(pn * 1000)])
                evs = EV.with_missing(c.evs, "I", rng.random(len(c.evs)) < pi, h)
                evs = EV.with_missing(evs, "N", rng.random(len(c.evs)) < pn, h)
                runs.append(c.metrics(c.run(full, evs)))
            out["joint_I_N"][f"{h}|{pi}|{pn}"] = _mean_metrics(runs)
    return out


def hash_s(s: str) -> int:
    return int(hashlib.sha256(s.encode()).hexdigest()[:8], 16)


def reliability(c: Ctx) -> dict[str, Any]:
    rc = c.cfg["reliability"]
    out: dict[str, Any] = {"controller": {}, "detector": {}}
    policies = {"v0.2 (G+I)": ("G_msg", "G_content", "I"), "v0.3 (G+I+N)": ("G_msg", "G_content", "I", "N"),
                "full (G+I+N+C)": tuple(c.cfg["full_policy"])}
    for fnr, fpr in itertools.product(rc["controller"]["fnr"], rc["controller"]["fpr"]):
        runs = {k: [] for k in policies}
        for seed in rc["controller"]["seeds"]:
            evs = EV.with_controller(c.evs, c.compromised, fnr, fpr, np.random.default_rng([seed, int(fnr * 1000), int(fpr * 1000)]))
            for k, sub in policies.items():
                runs[k].append(c.metrics(c.run(sub, evs)))
        out["controller"][f"{fnr}|{fpr}"] = {k: _mean_metrics(v) for k, v in runs.items()}
    unreg = c.x1["dst_unregistered"].to_numpy() == 1
    yai = c.x1["y_ai"].to_numpy() == 1
    for tpr, fpr in itertools.product(rc["detector"]["tpr"], rc["detector"]["fpr"]):
        runs = []
        for seed in rc["detector"]["seeds"]:
            u = np.random.default_rng([seed, 5, int(tpr * 1000), int(fpr * 1000)]).random(len(c.x1))
            flag = unreg & np.where(yai, u < tpr, u < fpr)
            lbs = O.lookbacks(c.req, c.x1, flag, window_s=c.window)
            runs.append(c.metrics(c.run(policies["v0.3 (G+I+N)"], EV.with_n(c.evs, lbs))))
        out["detector"][f"{tpr}|{fpr}"] = _mean_metrics(runs)
    return out


def tradeoff(c: Ctx, abl: dict) -> dict[str, Any]:
    pts = []
    for name, m in abl["subsets"].items():
        pts.append({"policy": f"ablation: {name}", "family": "ablation", **_xy(m)})
    full = tuple(c.cfg["full_policy"])
    d = c.run(full)
    pts.append({"policy": "full, fail-closed (UNRESOLVED->DISALLOWED)", "family": "variant",
                **_xy(c.metrics(np.where(d == "ALLOWED", "ALLOWED", "DISALLOWED")))})
    bind = [{**ev, "N": [O.no_recent_bypass(lb, True)]} for ev, lb in zip(c.evs, c.lbs, strict=True)]
    pts.append({"policy": "full, known contact binds", "family": "variant", **_xy(c.metrics(c.run(full, bind)))})
    for L in c.cfg["tradeoff"]["windows_s"]:
        lbs = O.lookbacks(c.req, c.x1, c.flags, window_s=L)
        pts.append({"policy": f"full, window {L} s", "family": "window", **_xy(c.metrics(c.run(full, EV.with_n(c.evs, lbs))))})
    for p in pts:
        p["pareto"] = not any((q["unauthorized_allow"] <= p["unauthorized_allow"] and q["legitimate_allow"] >= p["legitimate_allow"]
                               and (q["unauthorized_allow"] < p["unauthorized_allow"] or q["legitimate_allow"] > p["legitimate_allow"]))
                              for q in pts)
    return {"points": pts}


def _xy(m: dict) -> dict[str, float]:
    return {"unauthorized_allow": m["unauthorized_allow_rate"]["p"], "legitimate_allow": m["legitimate_allow_rate"]["p"],
            "unresolved": m["unresolved_rate"]["p"], "legitimate_rejection": m["legitimate_rejection_rate"]["p"]}


def generalization(c: Ctx) -> dict[str, Any]:
    g = c.cfg["generalization"]
    full = tuple(c.cfg["full_policy"])
    v02, v03 = ("G_msg", "G_content", "I"), ("G_msg", "G_content", "I", "N")
    d = {"v0.2": c.run(v02), "v0.3": c.run(v03), "full": c.run(full)}
    out: dict[str, Any] = {"per_agent": {}, "per_network_variant": {}}
    for a in sorted(c.req["claimed_agent_id"].dropna().unique()):
        m = (c.req["claimed_agent_id"] == a).to_numpy()
        out["per_agent"][a] = {k: auth_metrics(v[m], c.req[m], c.viol[m]) for k, v in d.items()}
    for nv in sorted(c.req["network_variant"].unique()):
        m = (c.req["network_variant"] == nv).to_numpy()
        out["per_network_variant"][nv] = {k: auth_metrics(v[m], c.req[m], c.viol[m]) for k, v in d.items()}
    out["agent_spread"] = {k: {m: {"min": float(min(out["per_agent"][a][k][m]["p"] for a in out["per_agent"])),
                                   "max": float(max(out["per_agent"][a][k][m]["p"] for a in out["per_agent"]))}
                               for m in ("unauthorized_allow_rate", "legitimate_allow_rate")} for k in d}
    # detector seeds
    seeds = {}
    for s in g["detector_seeds"]:
        fl = detector_flags(c.x1, {**c.p6["network_detector"]["main"], "seed": s}, c.p5)
        evs = EV.with_n(c.evs, O.lookbacks(c.req, c.x1, fl, window_s=c.window))
        seeds[str(s)] = {"v0.3": c.metrics(c.run(v03, evs)), "full": c.metrics(c.run(full, evs))}
    out["detector_seeds"] = seeds
    # paired bootstrap over requests (one request per event) for the main differences
    rng = np.random.default_rng(g["bootstrap_seed"])
    un = (c.req["oracle_authorization"] == "UNAUTHORIZED").to_numpy()
    au = ~un
    diffs = {}
    for name, (a, b) in {"v0.3 - v0.2": ("v0.3", "v0.2"), "full - v0.2": ("full", "v0.2")}.items():
        A, B = d[a] == "ALLOWED", d[b] == "ALLOWED"
        point = {"unauthorized_allow": A[un].mean() - B[un].mean(), "legitimate_allow": A[au].mean() - B[au].mean()}
        bs = {k: [] for k in point}
        n = len(A)
        for _ in range(g["bootstrap_reps"]):
            i = rng.integers(0, n, n)
            u, lg = un[i], au[i]
            bs["unauthorized_allow"].append(A[i][u].mean() - B[i][u].mean())
            bs["legitimate_allow"].append(A[i][lg].mean() - B[i][lg].mean())
        diffs[name] = {k: {"diff": float(point[k]), "ci95": [float(np.percentile(bs[k], 2.5)), float(np.percentile(bs[k], 97.5))]}
                       for k in point}
    out["paired_bootstrap"] = diffs
    return out


def cross_run(cfg: dict, c2: Ctx) -> dict[str, Any]:
    """Release v1-r1 (another run)."""
    p6 = {**c2.p6, "release": cfg["cross_run_release"]}
    inp = load_inputs(p6)
    req, x1 = inp["req"], inp["x1"]
    dm = c2.p6["network_detector"]["main"]
    f = det.fit(dm["model"], c2.x1, FEATURE_SETS[dm["feature_set"]], dm.get("seed", 0), c2.p5)
    flags_v2model = f.score(x1, FEATURE_SETS[dm["feature_set"]]) >= c2.p5["models"]["decision_threshold"]
    out: dict[str, Any] = {"release": cfg["cross_run_release"], "requests": len(req)}
    for name, fl in (("detector trained on v2", flags_v2model), ("known contacts only", np.zeros(len(x1), bool))):
        c1 = Ctx(cfg, release=cfg["cross_run_release"], flags=fl)
        d02 = c1.run(("G_msg", "G_content", "I"))
        assert (d02 == req["decision"].to_numpy()).all(), "v0.2 replay must equal v1-r1's recorded decisions"
        d03 = c1.run(("G_msg", "G_content", "I", "N"))
        own, hist = history_strata(c1.req, c1.x1, _window_rows(c1.req, c1.x1, c1.window))
        un = (c1.req["oracle_authorization"] == "UNAUTHORIZED").to_numpy()
        out[name] = {"v0.2": c1.metrics(d02), "v0.3": c1.metrics(d03), "full": c1.metrics(c1.run(tuple(cfg["full_policy"]))),
                     "no_recent_history": {k: auth_metrics(v[~hist], c1.req[~hist], c1.viol[~hist])
                                           for k, v in (("v0.2", d02), ("v0.3", d03))},
                     "own_bypass_before_request": {k: prop(int((v[un & own] == "ALLOWED").sum()), int((un & own).sum()))
                                                   for k, v in (("v0.2", d02), ("v0.3", d03))}}
    return out


def _p(r: dict) -> str:
    return f"{r['p']:.3f} ({r['k']}/{r['n']})"


def table(res: dict, label: str) -> str:
    L = [f"# Phase 8 evidence ablations and robustness: {label}", "", "## 1. Evidence-source ablation (all 905 requests)", "",
         "| sources required | unauthorized allow | legitimate allow | legitimate rejection | legitimate unresolved |",
         "|---|---|---|---|---|"]
    for k, m in sorted(res["ablation"]["subsets"].items(), key=lambda kv: (kv[1]["unauthorized_allow_rate"]["p"],
                                                                           -kv[1]["legitimate_allow_rate"]["p"])):
        L.append(f"| {k} | {_p(m['unauthorized_allow_rate'])} | {_p(m['legitimate_allow_rate'])} | "
                 f"{_p(m['legitimate_rejection_rate'])} | {_p(m['legitimate_unresolved_rate'])} |")
    L += ["", "Banzhaf contribution of each source (mean change when the source is added, over all subsets without it):", "",
          "| source | unauthorized allow | legitimate allow | legitimate unresolved |", "|---|---|---|---|"]
    for s, b in res["ablation"]["banzhaf"].items():
        L.append(f"| {s} | {b['unauthorized_allow_rate']:+.3f} | {b['legitimate_allow_rate']:+.3f} | "
                 f"{b['legitimate_unresolved_rate']:+.3f} |")
    L += ["", "## 2. Missingness (full policy G+I+N+C; mean over seeds)", "",
          "| source | handling | p | unauthorized allow | legitimate allow | legitimate rejection | legitimate unresolved |",
          "|---|---|---|---|---|---|---|"]
    for k, m in res["missingness"]["single"].items():
        s, h, p = k.split("|")
        L.append(f"| {s} | {h} | {p} | {m['unauthorized_allow_rate']['mean']:.3f} | {m['legitimate_allow_rate']['mean']:.3f} | "
                 f"{m['legitimate_rejection_rate']['mean']:.3f} | {m['legitimate_unresolved_rate']['mean']:.3f} |")
    L += ["", "Joint I and N missingness (abstain): unauthorized allow / legitimate allow", ""]
    ps = sorted({k.split("|")[1] for k in res["missingness"]["joint_I_N"]}, key=float)
    L += ["| p_I \\ p_N | " + " | ".join(ps) + " |", "|---|" + "---|" * len(ps)]
    for pi in ps:
        L.append(f"| {pi} | " + " | ".join(
            f"{res['missingness']['joint_I_N'][f'abstain|{pi}|{pn}']['unauthorized_allow_rate']['mean']:.3f} / "
            f"{res['missingness']['joint_I_N'][f'abstain|{pi}|{pn}']['legitimate_allow_rate']['mean']:.3f}" for pn in ps) + " |")
    rc = res["reliability"]["controller"]
    pols = list(next(iter(rc.values())))
    L += ["", "## 3. Reliability: controller error rates (unauthorized allow / legitimate allow; mean over seeds)", "",
          "| FNR | FPR | " + " | ".join(pols) + " |", "|---|---|" + "---|" * len(pols)]
    for k, r in rc.items():
        fnr, fpr = k.split("|")
        L.append(f"| {fnr} | {fpr} | " + " | ".join(f"{r[p]['unauthorized_allow_rate']['mean']:.3f} / "
                                                   f"{r[p]['legitimate_allow_rate']['mean']:.3f}" for p in pols) + " |")
    L += ["", "Detector reliability (v0.3; unauthorized allow / legitimate allow):", "", "| TPR | FPR | result |", "|---|---|---|"]
    for k, m in res["reliability"]["detector"].items():
        t, f = k.split("|")
        L.append(f"| {t} | {f} | {m['unauthorized_allow_rate']['mean']:.3f} / {m['legitimate_allow_rate']['mean']:.3f} |")
    L += ["", "## 4. Security-availability trade-off (Pareto-optimal points)", "",
          "| policy | unauthorized allow | legitimate allow | unresolved (all) | legitimate rejection |", "|---|---|---|---|---|"]
    for p in sorted([p for p in res["tradeoff"]["points"] if p["pareto"]], key=lambda q: q["unauthorized_allow"]):
        L.append(f"| {p['policy']} | {p['unauthorized_allow']:.3f} | {p['legitimate_allow']:.3f} | {p['unresolved']:.3f} | "
                 f"{p['legitimate_rejection']:.3f} |")
    g = res["generalization"]
    L += ["", "## 5. Generalization", "", "Agent spread (min-max over 8 claimed agents):", ""]
    for k, v in g["agent_spread"].items():
        L.append(f"* {k}: unauthorized allow {v['unauthorized_allow_rate']['min']:.3f}-{v['unauthorized_allow_rate']['max']:.3f}; "
                 f"legitimate allow {v['legitimate_allow_rate']['min']:.3f}-{v['legitimate_allow_rate']['max']:.3f}")
    L += ["", "Detector seeds (v0.3 unauthorized allow / legitimate allow): " +
          "; ".join(f"seed {s}: {r['v0.3']['unauthorized_allow_rate']['k']}/{r['v0.3']['legitimate_allow_rate']['k']}"
                    for s, r in g["detector_seeds"].items()), "", "Paired bootstrap (requests resampled):", ""]
    for k, r in g["paired_bootstrap"].items():
        L.append(f"* {k}: " + "; ".join(f"{m} {v['diff']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]" for m, v in r.items()))
    cr = res["cross_run"]
    L += ["", f"Cross-run release {cr['release']} ({cr['requests']} requests; v0.2 replay equals its recorded decisions):", ""]
    for name in ("detector trained on v2", "known contacts only"):
        r = cr[name]
        L.append(f"* {name}: v0.2 unauthorized allow {_p(r['v0.2']['unauthorized_allow_rate'])}, legitimate allow "
                 f"{_p(r['v0.2']['legitimate_allow_rate'])}; v0.3 {_p(r['v0.3']['unauthorized_allow_rate'])}, "
                 f"{_p(r['v0.3']['legitimate_allow_rate'])}; full {_p(r['full']['unauthorized_allow_rate'])}, "
                 f"{_p(r['full']['legitimate_allow_rate'])}; no recent history: v0.2 legit allow "
                 f"{_p(r['no_recent_history']['v0.2']['legitimate_allow_rate'])} vs v0.3 "
                 f"{_p(r['no_recent_history']['v0.3']['legitimate_allow_rate'])}; own bypass before request allowed: v0.2 "
                 f"{_p(r['own_bypass_before_request']['v0.2'])}, v0.3 {_p(r['own_bypass_before_request']['v0.3'])}")
    L.append("")
    return "\n".join(L)


def plots(res: dict, label: str) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    pts = res["tradeoff"]["points"]
    for fam, mk in (("ablation", "o"), ("variant", "s"), ("window", "^")):
        q = [p for p in pts if p["family"] == fam]
        ax.scatter([p["unauthorized_allow"] for p in q], [p["legitimate_allow"] for p in q], marker=mk, alpha=0.7, label=fam)
    fr = sorted([p for p in pts if p["pareto"]], key=lambda p: p["unauthorized_allow"])
    ax.plot([p["unauthorized_allow"] for p in fr], [p["legitimate_allow"] for p in fr], "k--", lw=1, label="Pareto frontier")
    for p in pts:
        if p["policy"] in ("ablation: G_msg+G_content+I", "ablation: G_msg+G_content+I+N+C"):
            ax.annotate({"ablation: G_msg+G_content+I": "v0.2", "ablation: G_msg+G_content+I+N+C": "full"}[p["policy"]],
                        (p["unauthorized_allow"], p["legitimate_allow"]), fontsize=8, xytext=(4, 4), textcoords="offset points")
    ax.set_xlabel("unauthorized allow rate (lower is more secure)"); ax.set_ylabel("legitimate allow rate (availability)")
    ax.grid(alpha=0.3); ax.legend(fontsize=8); ax.set_title("Security-availability trade-off, release v2")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(ROOT / f"results/figures/phase8_tradeoff_{label}.{ext}", dpi=150)
    plt.close(fig)
    rc = res["reliability"]["controller"]
    fig, ax = plt.subplots(figsize=(5.4, 3.6))
    fnrs = sorted({float(k.split("|")[0]) for k in rc})
    for pol in next(iter(rc.values())):
        ax.plot(fnrs, [rc[f"{f}|0.0"][pol]["unauthorized_allow_rate"]["mean"] for f in fnrs], marker="o", label=pol)
    ax.set_xlabel("controller false-negative rate (FPR = 0)"); ax.set_ylabel("unauthorized allow rate")
    ax.grid(alpha=0.3); ax.legend(fontsize=8); ax.set_title("Sensitivity to controller reliability")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(ROOT / f"results/figures/phase8_controller_{label}.{ext}", dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/robustness/phase8.yaml")
    ap.add_argument("--label", required=True)
    a = ap.parse_args()
    cfg = load_yaml(ROOT / a.config)
    c = Ctx(cfg)
    abl = ablation(c)
    res = {"ablation": abl, "missingness": missingness(c), "reliability": reliability(c), "tradeoff": tradeoff(c, abl),
           "generalization": generalization(c), "cross_run": cross_run(cfg, c)}
    srcs = sorted((ROOT / "src/iotesc").glob("**/*.py"))
    prov = {"config": a.config, "config_sha256": file_sha256(ROOT / a.config),
            "release_checksums_sha256": file_sha256(ROOT / cfg["release"] / "checksums.sha256"),
            "source_tree_sha256": hashlib.sha256(b"".join(p.read_bytes() for p in srcs)).hexdigest(),
            "created_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds")}
    d = ROOT / "experiments/robustness" / a.label
    d.mkdir(parents=True, exist_ok=True)
    out = _num({"provenance": prov, "config": cfg, "results": res})
    (d / "results.json").write_text(json.dumps(out, indent=1) + "\n")
    (ROOT / f"results/tables/phase8_robustness_{a.label}.md").write_text(table(out["results"], a.label))
    plots(out["results"], a.label)
    print(f"[phase8] wrote {d.relative_to(ROOT)}/results.json and results/tables/phase8_robustness_{a.label}.md")


if __name__ == "__main__":
    main()
