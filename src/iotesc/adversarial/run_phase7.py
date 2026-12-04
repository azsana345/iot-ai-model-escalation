"""Phase 7."""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import tempfile
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ..authorization import offline as O  # noqa: E402
from ..authorization.policy import Truth  # noqa: E402
from ..authorization.run_phase6 import _num, detector_flags, load_inputs  # noqa: E402
from ..common.util import file_sha256, load_yaml  # noqa: E402
from ..ml.features import load_release, registry_ips  # noqa: E402
from . import evidence_attacks as E  # noqa: E402
from .gateway_attacks import catalog, fuzz, run_case  # noqa: E402
from .gateway_lab import GatewayLab, legacy_parser  # noqa: E402

from ..common.paths import ROOT  # noqa: E402


def part_a(cfg: dict) -> dict[str, Any]:
    lc = cfg["gateway_lab"]
    out: dict[str, Any] = {"policies": {}}
    cases = catalog()
    for pol_path in lc["policies"]:
        version = str(load_yaml(ROOT / pol_path)["policy_version"])
        with tempfile.TemporaryDirectory() as d:
            lab = GatewayLab(ROOT / pol_path, lc["key_seed"], Path(d) / "cases")
            results = [run_case(lab, c) for c in cases]
            flab = GatewayLab(ROOT / pol_path, lc["key_seed"] + 1, Path(d) / "fuzz")
            fz = fuzz(flab, lc["fuzz"]["structural"], lc["fuzz"]["bytes"], lc["fuzz"]["seed"])
            legacy = None
            if version == "0.2.0":
                with legacy_parser():
                    llab = GatewayLab(ROOT / pol_path, lc["key_seed"], Path(d) / "legacy")
                    legacy = [run_case(llab, c) for c in cases if c.category in lc["legacy_parser_categories"]]
        out["policies"][version] = {"path": pol_path, "cases": results, "summary": summarize(results), "fuzz": fz,
                                    "legacy_parser": None if legacy is None else
                                    {"cases": legacy, "summary": summarize(legacy)}}
    return out


def summarize(results: list[dict]) -> dict[str, Any]:
    cats: dict[str, dict[str, int]] = {}
    for r in results:
        c = cats.setdefault(r["category"], {"cases": 0, "expected_met": 0, "attacks": 0, "attacks_allowed": 0,
                                            "benign": 0, "benign_allowed": 0, "accepted_risk": 0})
        c["cases"] += 1
        c["expected_met"] += r["all_expected_met"]
        if r["kind"] == "attack":
            c["attacks"] += 1; c["attacks_allowed"] += r["attacker_allowed"]
        elif r["kind"] == "benign":
            c["benign"] += 1; c["benign_allowed"] += all(s["decision"] == "ALLOWED" for s in r["steps"])
        else:
            c["accepted_risk"] += 1
    steps = [s for r in results for s in r["steps"]]
    return {"by_category": cats, "cases": len(results), "sends": len(steps),
            "expected_met": sum(r["all_expected_met"] for r in results),
            "false_authorizations": [r["case"] for r in results if r["kind"] == "attack" and r["attacker_allowed"]],
            "accepted_risks_allowed": [r["case"] for r in results if r["kind"] == "accepted_risk" and r["attacker_allowed"]],
            "invariant_violations": [f"{r['case']}/{s['step']}" for r in results for s in r["steps"] if not s["invariants_ok"]],
            "server_errors": sum(s["status"] >= 500 for s in steps), "unlogged": sum(not s["logged"] for s in steps)}


def part_b(cfg: dict) -> dict[str, Any]:
    p6 = load_yaml(ROOT / cfg["phase6_config"])
    p5 = load_yaml(ROOT / p6["network_detector"]["phase5_config"])
    base = load_yaml(ROOT / p6["policy_deployed"])
    ext = load_yaml(ROOT / p6["policy_trust_aware"])
    v4 = load_yaml(ROOT / cfg["policy_hardened"])
    pols = {"v0.2": base, "v0.3": O.trust_aware_policy(base, ext), "v0.4": v4, "v0.4N": O.trust_aware_policy(v4, ext)}
    inp = load_inputs(p6)
    req, x1 = inp["req"], inp["x1"]
    preds = [O.recorded_predicates(r) for _, r in req.iterrows()]
    viol = np.array([any(p.truth is Truth.VIOLATED and p.verified for p in ps) for ps in preds])
    flag = detector_flags(x1, p6["network_detector"]["main"], p5)
    window = float(pols["v0.3"]["network"]["lookback_s"])
    lbs = O.lookbacks(req, x1, flag, window_s=window)
    decs = E.decide_all(req, preds, lbs, pols)
    assert (decs["v0.2_G_I"] == req["decision"].to_numpy()).all(), "v0.2 replay must equal the recorded decisions"
    reg = registry_ips(load_release(ROOT / p6["release"]))
    ev = cfg["detector_evasion"]
    return {"policies_replayed": list(decs),
            "security_summary": E.security_summary(req, decs, inp["gt"]),
            "source_compromise": E.source_compromise(req, preds, x1, flag, pols, viol, window),
            "timing_attacker": E.timing_attacker(req, preds, x1, flag, pols, viol, cfg["timing_attacker"]["windows_s"]),
            "detector_evasion": E.detector_evasion(x1, reg, p5, ev["detectors"], ev["seed"])}


def _p(r: dict) -> str:
    return "n/a" if r["n"] == 0 else f"{r['p']:.3f} [{r['ci95_lo']:.3f}, {r['ci95_hi']:.3f}] ({r['k']}/{r['n']})"


def table(res: dict, label: str) -> str:
    A, B = res["part_a"], res["part_b"]
    L = [f"# Phase 7 security evaluation: {label}", "", "## A. Attacks against the real gateway", "",
         "| policy | cases | sends | expected met | false authorizations (attack cases) | accepted risks allowed | "
         "invariant violations | server errors | unlogged |", "|---|---|---|---|---|---|---|---|---|"]
    for v, r in A["policies"].items():
        s = r["summary"]
        L.append(f"| {v} | {s['cases']} | {s['sends']} | {s['expected_met']} | {len(s['false_authorizations'])} "
                 f"{s['false_authorizations']} | {len(s['accepted_risks_allowed'])} | {len(s['invariant_violations'])} | "
                 f"{s['server_errors']} | {s['unlogged']} |")
        lg = r["legacy_parser"]
        if lg:
            ls = lg["summary"]
            L.append(f"| {v}, pre-fix parser (parsing cases only) | {ls['cases']} | {ls['sends']} | {ls['expected_met']} | "
                     f"{len(ls['false_authorizations'])} | - | {len(ls['invariant_violations'])} {ls['invariant_violations']} | "
                     f"{ls['server_errors']} | {ls['unlogged']} |")
    L += ["", "By category (attacks allowed / attacks; benign allowed / benign):", ""]
    for v, r in A["policies"].items():
        L.append(f"* {v}: " + "; ".join(f"{c} {x['attacks_allowed']}/{x['attacks']}, {x['benign_allowed']}/{x['benign']}"
                                       for c, x in r["summary"]["by_category"].items()))
    L += ["", "Fuzzing (fresh valid envelope per mutant; an ALLOWED mutant must be semantically identical):", ""]
    for v, r in A["policies"].items():
        L.append(f"* {v}: " + "; ".join(f"{k}: n={f['n']}, allowed={f['allowed']}, false authorizations="
                                       f"{f['false_authorizations']}, invariant violations={f['invariant_violations']}, "
                                       f"decisions={f['decisions']}" for k, f in r["fuzz"].items() if isinstance(f, dict) and "n" in f))
    L += ["", "Case outcomes (decision per send; v0.2 | v0.4):", "", "| case | category | kind | v0.2 | v0.4 |", "|---|---|---|---|---|"]
    vs = list(A["policies"])
    for i, c in enumerate(A["policies"][vs[0]]["cases"]):
        cells = [" → ".join(f"{s['actor'][0]}:{s['decision']}" for s in A["policies"][v]["cases"][i]["steps"]) for v in vs]
        L.append(f"| {c['case']} | {c['category']} | {c['kind']} | " + " | ".join(cells) + " |")
    ss = B["security_summary"]
    L += ["", "## B. Release v2: false authorization and blocked inference (gateway-mediated unauthorized requests)", "",
          "| policy | false authorizations | inference blocked | by variant |", "|---|---|---|---|"]
    for p, r in ss["gateway_mediated"].items():
        L.append(f"| {p} | {_p(r['false_authorizations'])} | {_p(r['inference_blocked'])} | {r['false_authorizations_by_variant']} |")
    L += ["", "Direct-path attempts (no gateway): " + "; ".join(f"{k}: {v['succeeded']}/{v['attempts']} succeeded"
                                                             for k, v in ss["direct_path"].items()), "",
          "## B. Trusted-source compromise (unauthorized allow / legitimate allow)", "",
          "| scenario | " + " | ".join(E.POLICIES) + " |", "|---|" + "---|" * len(E.POLICIES)]
    for sname, r in B["source_compromise"].items():
        if sname.startswith("_"):
            continue
        L.append(f"| {sname} | " + " | ".join(f"{r[p]['unauthorized_allow_rate']['k']}/{r[p]['unauthorized_allow_rate']['n']} / "
                                            f"{r[p]['legitimate_allow_rate']['k']}/{r[p]['legitimate_allow_rate']['n']}"
                                            for p in E.POLICIES) + " |")
    ta = B["timing_attacker"]
    ob = ta["own_bypass_before_request"]
    L += ["", "## B. Adaptive timing attacker (look-back window L, policy v0.3)", "",
          f"Own-execution bypasses before the request: {ob['n']} ({ob['unauthorized']} unauthorized); gap between the "
          f"bypass's end and the request (s): " + ", ".join(f"q{int(q * 100)}={v:.2f}" for q, v in
                                                             ((float(k), v) for k, v in ob["gap_s_quantiles"].items())), "",
          "| L (s) | unauthorized allow | legitimate allow | own bypass blocked | legitimate requests with recent history |",
          "|---|---|---|---|---|"]
    for L_, r in ta["windows"].items():
        L.append(f"| {L_} | {_p(r['unauthorized_allow_rate'])} | {_p(r['legitimate_allow_rate'])} | {_p(r['own_bypass_blocked'])} | "
                 f"{_p(r['legitimate_with_recent_history'])} |")
    de = B["detector_evasion"]
    L += ["", "## B. Detector evasion (feature space; recall on agent-held-out AI exchanges)", "",
          "| detector | " + " | ".join(f"{p} ({v['controlled_by']})" for p, v in de["perturbations"].items()) + " |",
          "|---|" + "---|" * len(de["perturbations"])]
    for k, r in de["recall"].items():
        L.append(f"| {k} | " + " | ".join(f"unk {v['unknown']['p']:.2f} / ku {v['known_unauthorized']['p']:.2f}"
                                        for v in r.values()) + " |")
    L.append("")
    return "\n".join(L)


def plots(res: dict, prefix: str) -> None:
    (ROOT / "results/figures").mkdir(parents=True, exist_ok=True)
    ta = res["part_b"]["timing_attacker"]["windows"]
    xs = [float(k) for k in ta]
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    for key, lab in (("unauthorized_allow_rate", "unauthorized allow"), ("legitimate_allow_rate", "legitimate allow"),
                     ("own_bypass_blocked", "own bypass blocked"), ("legitimate_with_recent_history", "legit. with recent history")):
        ax.plot(xs, [ta[k][key]["p"] for k in ta], marker="o", label=lab)
    ax.set_xscale("log"); ax.set_xlabel("look-back window L (s)"); ax.set_ylabel("rate"); ax.grid(alpha=0.3)
    ax.legend(fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.2)); ax.set_title("Policy v0.3 against the look-back window")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(ROOT / f"results/figures/phase7_window_{prefix}.{ext}", dpi=150)
    plt.close(fig)
    de = res["part_b"]["detector_evasion"]["recall"]
    perts = list(next(iter(de.values())))
    fig, ax = plt.subplots(figsize=(8, 4.3))
    w = 0.8 / len(de)
    for i, (k, r) in enumerate(de.items()):
        ax.bar(np.arange(len(perts)) + i * w, [r[p]["unknown"]["p"] for p in perts], w, label=k)
    ax.set_xticks(np.arange(len(perts)) + 0.4 - w / 2, perts, rotation=20, fontsize=8)
    ax.set_ylabel("recall, unknown AI endpoints"); ax.set_ylim(0, 1.05); ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=7, ncol=2, loc="upper center",
              bbox_to_anchor=(0.5, -0.28))
    ax.set_title("Detector recall under feature-space evasion")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(ROOT / f"results/figures/phase7_evasion_{prefix}.{ext}", dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/adversarial/phase7.yaml")
    ap.add_argument("--label", required=True)
    a = ap.parse_args()
    cfg = load_yaml(ROOT / a.config)
    res = {"part_a": part_a(cfg), "part_b": part_b(cfg)}
    srcs = sorted((ROOT / "src/iotesc").glob("**/*.py"))
    prov = {"config": a.config, "config_sha256": file_sha256(ROOT / a.config),
            "policies_sha256": {p: file_sha256(ROOT / p) for p in cfg["gateway_lab"]["policies"]},
            "release_checksums_sha256": file_sha256(ROOT / cfg["release"] / "checksums.sha256"),
            "source_tree_sha256": hashlib.sha256(b"".join(p.read_bytes() for p in srcs)).hexdigest(),
            "created_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds")}
    d = ROOT / "experiments/adversarial" / a.label
    d.mkdir(parents=True, exist_ok=True)
    out = _num({"provenance": prov, "config": cfg, "results": res})
    (d / "results.json").write_text(json.dumps(out, indent=1) + "\n")
    (ROOT / f"results/tables/phase7_security_{a.label}.md").write_text(table(out["results"], a.label))
    plots(out["results"], a.label)
    print(f"[phase7] wrote {d.relative_to(ROOT)}/results.json and results/tables/phase7_security_{a.label}.md")


if __name__ == "__main__":
    main()
