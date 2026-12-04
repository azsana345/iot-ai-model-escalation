"""Phase 10."""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import importlib.metadata as md
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

from ..common.util import load_yaml  # noqa: E402

from ..common.paths import ROOT  # noqa: E402
REL = "datasets/releases/v2"
INPUTS = {
    "environment": "results/final/environment.json",
    "images": "docker/images.lock.json",
    "global": "configs/experiments/global.yaml",
    "catalog": "configs/scenarios/scenarios_v1.yaml",
    "topology": f"{REL}/topology.csv",
    "endpoints_truth": f"{REL}/ground_truth_endpoints.csv",
    "schema": f"{REL}/schema.json",
    "stats_v2": f"{REL}/dataset_statistics.json",
    "stats_v1": "datasets/releases/v1-r1/dataset_statistics.json",
    "validation_v2": f"{REL}/validation_report.json",
    "validation_v1": "datasets/releases/v1-r1/validation_report.json",
    "decisions_v2": f"{REL}/authorization_decisions.csv",
    "gateway_v2": f"{REL}/gateway_evidence.csv",
    "tasks_v2": f"{REL}/tasks.csv",
    "executions_v2": "experiments/scenarios/ds-v2/executions.jsonl",
    "collab_table": "results/tables/collaboration_results_collab-v2.1.md",
    "collab": "experiments/collaboration/collab-v2.1/summary.json",
    "detection": "experiments/detection/v2/results.json",
    "open_set": "experiments/open_set/v2/results.json",
    "authorization": "experiments/authorization/v2/results.json",
    "adversarial": "experiments/adversarial/v2/results.json",
    "robustness": "experiments/robustness/v2/results.json",
    "external": "experiments/external/ton_iot/results.json",
}
OPTIONAL = {"external"}            # TON_IoT is optional: the primary package never depends on it
C = {"g": "#4C72B0", "o": "#DD8452", "gr": "#55A868", "r": "#C44E52", "p": "#8172B3", "k": "#555555", "y": "#CCB974"}


class Pkg:
    def __init__(self, out: Path):
        self.out = out
        (out / "figures").mkdir(parents=True, exist_ok=True)
        (out / "tables").mkdir(parents=True, exist_ok=True)
        self.written: list[Path] = []
        self.read: set[str] = set()
        self.summary: dict[str, Any] = {}

    def path(self, key: str) -> Path:
        self.read.add(INPUTS[key])
        return ROOT / INPUTS[key]

    def json(self, key: str) -> dict:
        d = json.loads(self.path(key).read_text())
        return d.get("results", d) if key in ("detection", "open_set", "authorization", "adversarial", "robustness",
                                              "external") else d

    def has(self, key: str) -> bool:
        return (ROOT / INPUTS[key]).exists()

    def fig(self, fig: plt.Figure, name: str) -> None:
        for ext in ("png", "pdf"):
            p = self.out / "figures" / f"{name}.{ext}"
            fig.savefig(p, dpi=160, bbox_inches="tight", metadata={"CreationDate": None} if ext == "pdf" else None)
            self.written.append(p)
        plt.close(fig)

    def table(self, name: str, title: str, header: list[str], rows: list[list[Any]], note: str = "",
              csv_too: bool = True) -> None:
        cell = lambda v: "" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))  # noqa: E731
        lines = [f"# {title}", ""] + ([note, ""] if note else []) + \
                ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + \
                ["| " + " | ".join(cell(v).replace("|", "/") for v in r) + " |" for r in rows] + [""]
        p = self.out / "tables" / f"{name}.md"
        p.write_text("\n".join(lines))
        self.written.append(p)
        if csv_too:
            q = self.out / "tables" / f"{name}.csv"
            with q.open("w", newline="") as fh:
                w = csv.writer(fh, lineterminator="\n")
                w.writerow(header)
                w.writerows([[cell(v) for v in r] for r in rows])
            self.written.append(q)


def _p(r: dict | None) -> str:
    if not r or not r.get("n"):
        return "n/a"
    return f"{r['p']:.3f} [{r['ci95_lo']:.3f}, {r['ci95_hi']:.3f}] ({r['k']}/{r['n']})"


def _err(r: dict) -> tuple[float, float]:
    return r["p"] - r["ci95_lo"], r["ci95_hi"] - r["p"]


def _box(ax, x, y, w, h, text, fc="#EEF2F8", ec="#4C72B0", fs=8, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=1.1,
                                zorder=3))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, weight="bold" if bold else "normal",
            zorder=4)


def _arrow(ax, a, b, text="", color="#333333", style="-|>", ls="-", fs=7, rad=0.0, at=None):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=10, color=color, lw=1.0, ls=ls,
                                 shrinkA=2, shrinkB=2, connectionstyle=f"arc3,rad={rad}", zorder=5))
    if text:
        tx, ty = at or ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + 0.12)
        ax.text(tx, ty, text, ha="center", fontsize=fs, color=color, zorder=6,
                bbox={"fc": "white", "ec": "none", "pad": 0.5, "alpha": 0.85})


def _canvas(w=11, h=6):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, w); ax.set_ylim(0, h); ax.axis("off")
    return fig, ax


def f01_architecture(k: Pkg) -> None:
    fig, ax = _canvas(12, 6.6)
    nets = [("edge network 10.77.1.0/24 (captured)", 0.2, 3.2, 6.6, 3.1, "#F3F7FC"),
            ("model network 10.77.2.0/24 (captured)", 7.1, 4.2, 4.7, 2.1, "#F4FAF4"),
            ("egress 10.77.3.0/24 (captured; agents absent in egress_filtered)", 7.1, 0.25, 4.7, 3.7, "#FCF5F2"),
            ("control network 10.77.4.0/24 (harness only, not captured)", 0.2, 0.25, 6.6, 2.7, "#F6F6F6")]
    for t, x, y, w, h, c in nets:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02", fc=c, ec="#999999", lw=0.8, ls="--"))
        ax.text(x + 0.1, y + h - 0.22, t, fontsize=7.5, color="#444444", style="italic")
    k_ax = ax
    _box(k_ax, 0.45, 4.9, 1.6, 0.8, "IoT simulator\n24 synthetic devices")
    _box(k_ax, 2.35, 4.6, 2.0, 1.2, "8 edge agents\nSLM client, signing key,\nself-reports", fs=7.5, bold=True)
    _box(k_ax, 0.45, 3.5, 1.6, 0.7, "SLM runtime\nqwen2.5:0.5b")
    _box(k_ax, 4.75, 4.9, 1.85, 0.8, "integrity controller\n(SIMULATED verdicts)", fc="#FFF6E5", ec="#DD8452")
    _box(k_ax, 4.75, 3.45, 1.85, 1.0, "AI gateway\npolicy v0.2 / v0.4\n(only edge-model link)", fc="#E8F1FF", bold=True)
    _box(k_ax, 7.4, 4.55, 2.1, 1.0, "approved LLM\nqwen2.5:3b\n+ host observer (H)", fc="#EAF6EA", ec="#55A868")
    _box(k_ax, 7.4, 2.7, 2.0, 0.8, "unauthorized model\nqwen2.5:0.5b (F)", fc="#FBEAEA", ec="#C44E52")
    _box(k_ax, 7.4, 1.6, 2.0, 0.8, "6 unknown AI relays\next-ai-01..06", fc="#FBEAEA", ec="#C44E52")
    _box(k_ax, 9.65, 1.6, 2.0, 1.9, "7 benign services\n3 sanctioned\n4 unregistered\n(dataset v2)", fc="#F3F3F3", ec="#777777")
    _box(k_ax, 7.4, 0.5, 4.25, 0.75, "network observer: tcpdump on every bridge, headers only (N)", fc="#F0ECF8",
         ec="#8172B3", fs=7)
    _box(k_ax, 0.5, 0.6, 2.6, 1.0, "orchestrator\n(seeded scenario plans,\nharness commands)")
    _box(k_ax, 3.6, 0.6, 2.9, 1.0, "dataset export + validation\n(releases v1-r1, v2)")
    _arrow(ax, (2.05, 5.3), (2.4, 5.2), "readings", at=(2.2, 5.88))
    _arrow(ax, (2.35, 4.75), (2.05, 4.2), "")
    _arrow(ax, (4.3, 5.25), (4.75, 5.25), "attest", at=(4.56, 5.88))
    _arrow(ax, (4.35, 4.75), (4.85, 4.45), "signed request", at=(4.2, 4.3))
    _arrow(ax, (6.6, 4.1), (7.4, 4.9), "only if ALLOWED", color=C["gr"], at=(6.1, 4.6))
    _arrow(ax, (3.35, 4.6), (7.4, 2.85), "direct bypass (no gateway)", color=C["r"], ls="--", rad=0.3, at=(5.9, 2.5))
    _arrow(ax, (3.1, 1.1), (3.6, 1.1))
    ax.set_title("F01 System architecture (testbed as run for release v2)", fontsize=11, loc="left")
    k.fig(fig, "F01_architecture")


def f02_topology(k: Pkg) -> None:
    topo = pd.read_csv(k.path("topology"))
    ep = pd.read_csv(k.path("endpoints_truth"))
    agents = topo.groupby("agent_id").agg(dep=("department", "first"), clr=("clearance", "first"),
                                          devs=("device_id", list), types=("device_type", list)).reset_index()
    fig, ax = plt.subplots(figsize=(12, 7))
    ax.axis("off")
    for i, a in agents.iterrows():
        x = 0.6 + i * 1.45
        col = C["o"] if a["clr"] == "confidential" else C["g"]
        _box(ax, x, 3.6, 1.25, 0.75, f"{a['agent_id']}\n{a['dep']}\n{a['clr']}", ec=col, fs=7)
        _arrow(ax, (x + 0.62, 3.0), (x + 0.62, 3.6), style="-")
        for j, (dv, ty) in enumerate(zip(a["devs"], a["types"], strict=True)):
            yy = 2.5 - j * 0.62
            _box(ax, x + 0.05, yy, 1.15, 0.5, f"{dv}\n{ty.replace('_', ' ')}", fc="#FFFFFF", ec="#AAAAAA", fs=6)
    cls = ep.groupby("endpoint_class")["endpoint_id"].apply(list).to_dict()
    lines = [f"{c}: {', '.join(v)}" for c, v in cls.items()]
    ax.text(0.6, 6.95, "Egress-side endpoints (ground truth; the defender's registry knows only approved, known "
            "unauthorized and sanctioned):", fontsize=8, weight="bold")
    for i, line in enumerate(lines):
        ax.text(0.6, 6.65 - i * 0.24, line, fontsize=7)
    ax.set_xlim(0, 12.4); ax.set_ylim(0.4, 7.2)
    ax.set_title(f"F02 IoT topology: {len(agents)} edge agents, {len(topo)} devices (orange = confidential clearance)",
                 fontsize=11, loc="left")
    k.fig(fig, "F02_iot_topology")


def f03_workflow(k: Pkg) -> None:
    fig, ax = _canvas(12, 3.6)
    steps = [("device\nreadings", "#FFFFFF"), ("task\nconstruction", "#FFFFFF"), ("SLM answer\nqwen2.5:0.5b", "#EEF2F8"),
             ("escalation\ndecision", "#EEF2F8"), ("signed request\n+ attestation", "#FFF6E5"),
             ("gateway\ndecision", "#E8F1FF"), ("approved LLM\nqwen2.5:3b", "#EAF6EA"), ("answer +\nrecords", "#FFFFFF")]
    for i, (t, c) in enumerate(steps):
        _box(ax, 0.2 + i * 1.47, 1.8, 1.25, 0.9, t, fc=c, fs=8)
        if i:
            _arrow(ax, (0.2 + i * 1.47 - 0.22, 2.25), (0.2 + i * 1.47, 2.25))
    _arrow(ax, (4.85, 1.8), (4.85, 0.9), "LOCAL", color=C["k"])
    _box(ax, 4.2, 0.2, 1.3, 0.65, "SLM answer used", fc="#FFFFFF", fs=7)
    _arrow(ax, (8.8, 1.8), (8.8, 0.9), "DISALLOWED /\nUNRESOLVED", color=C["r"])
    _box(ax, 8.1, 0.2, 1.5, 0.65, "no LLM invocation", fc="#FBEAEA", ec=C["r"], fs=7)
    c = k.json("collab")
    ax.text(0.2, 3.25, "Measured (Phase 2, collab-v2.1, 120 tasks): SLM accuracy "
            f"{c['capability']['by_class']['all']['slm']['k']}/120, LLM {c['capability']['by_class']['all']['llm']['k']}/120; "
            "escalation methods evaluated offline on identical outputs.", fontsize=8)
    ax.set_title("F03 SLM-LLM collaboration workflow", fontsize=11, loc="left")
    k.fig(fig, "F03_slm_llm_workflow")


def f04_threats(k: Pkg) -> None:
    cat = load_yaml(k.path("catalog"))
    var = pd.DataFrame([{"variant": v, **d} for v, d in cat["variants"].items()])
    direct = var["direct_path"].fillna(False).astype(bool) if "direct_path" in var else pd.Series(False, index=var.index)
    none = var["expected_decision"] == "NONE"
    var["path"] = np.select([var["scenario"] == "B1", none & direct, none, direct],
                            ["local only", "direct only", "self-report only", "gateway + direct"], default="gateway")
    order = ["ALLOWED", "DISALLOWED", "UNRESOLVED", "NONE"]
    colors = {"ALLOWED": C["gr"], "DISALLOWED": C["r"], "UNRESOLVED": C["y"], "NONE": "#BBBBBB"}
    fig, ax = plt.subplots(figsize=(12, 7.5))
    var = var.sort_values(["scenario", "variant"]).reset_index(drop=True)
    for i, r in var.iterrows():
        ax.barh(i, 1, color=colors[r["expected_decision"]], edgecolor="white")
        ax.text(0.02, i, f"{r['variant']}  [{r['actor']}; controller {r['controller']}; {r['path']}]  -> "
                f"expected {r['expected_decision']}, oracle {r['oracle']}", va="center", fontsize=7)
    ax.set_yticks(range(len(var)), [f"{s}" for s in var["scenario"]], fontsize=7)
    ax.invert_yaxis(); ax.set_xticks([]); ax.set_xlim(0, 1)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=colors[o], label=o) for o in order], title="expected gateway decision", fontsize=7,
              loc="upper left", bbox_to_anchor=(1.01, 1.0))
    ax.set_title(f"F04 Threat model: {len(var)} scenario variants (catalog v1); attacker, controller mode and path",
                 fontsize=11, loc="left")
    k.fig(fig, "F04_threat_model_scenarios")


def f05_evidence(k: Pkg) -> None:
    fig, ax = _canvas(12, 4.6)
    for x, t in ((0.3, "before the request"), (4.4, "decision time (gateway)"), (8.4, "after execution")):
        ax.text(x, 4.25, t, fontsize=9, weight="bold")
    _arrow(ax, (0.3, 4.05), (11.7, 4.05), color="#999999")
    rows = [("N", "network sensor: headers of every exchange on captured bridges; 60 s look-back", 0.3, 3.3, 7.6, "#F0ECF8"),
            ("G", "gateway checks:\nschema, signature, freshness, replay, registry", 4.4, 2.55, 3.5, "#E8F1FF"),
            ("I", "integrity attestation bound to request,\nagent, nonce, destination (SIMULATED)", 4.4, 1.8, 3.5, "#FFF6E5"),
            ("A", "agent claims in the request\n(attacker-controllable)", 4.4, 1.05, 3.5, "#F6F6F6"),
            ("H", "approved-host invocation records\n(cooperative host)", 8.4, 2.55, 3.3, "#EAF6EA"),
            ("A", "agent self-reports\n(attacker-controllable)", 8.4, 1.8, 3.3, "#F6F6F6"),
            ("N", "network exchanges\nduring and after the event", 8.4, 1.05, 3.3, "#F0ECF8"),
            ("F", "unauthorized / relay host logs:\nFORENSIC ground truth only", 8.4, 0.3, 3.3, "#FBEAEA")]
    for s, t, x, y, w, c in rows:
        _box(ax, x, y, w, 0.6, f"{s}: {t}", fc=c, fs=7)
    ax.text(0.3, 0.45, "Pre-execution policy uses G, I, N (+ client address);\nH, A reports and F are never "
            "decision-time evidence.", fontsize=8)
    ax.set_title("F05 Evidence collection architecture and availability", fontsize=11, loc="left")
    k.fig(fig, "F05_evidence_architecture")


def f06_pipeline(k: Pkg) -> None:
    fig, ax = _canvas(12, 3.8)
    st = ["strict parse\n(malformed -> logged)", "signature\nby claimed agent", "freshness +\nreplay cache",
          "registry checks\n(device, task, endpoint,\nclassification)", "integrity\nattestation (I)", "network\nlook-back (N)",
          "client address\nbinding (C)"]
    for i, t in enumerate(st):
        _box(ax, 0.2 + i * 1.6, 2.1, 1.4, 1.1, t, fc="#E8F1FF" if i < 4 else "#FFF6E5" if i == 4 else "#F0ECF8", fs=6.3)
        if i:
            _arrow(ax, (0.2 + i * 1.6 - 0.2, 2.65), (0.2 + i * 1.6, 2.65))
    _box(ax, 3.3, 0.25, 4.6, 1.2, "decide():\nALLOWED iff every mandatory predicate is SATISFIED with verified evidence\n"
         "DISALLOWED iff a VERIFIED violation\notherwise UNRESOLVED", fc="#FFFFFF", ec="#333333", fs=6.5)
    _arrow(ax, (5.6, 2.1), (5.6, 1.45))
    _box(ax, 8.4, 0.35, 1.5, 1.0, "forward to\napproved LLM\n(ALLOWED only)", fc="#EAF6EA", ec=C["gr"], fs=7)
    _box(ax, 10.1, 0.35, 1.6, 1.0, "no inference;\nreasons logged", fc="#FBEAEA", ec=C["r"], fs=7)
    _arrow(ax, (7.9, 0.85), (8.4, 0.85), color=C["gr"])
    _arrow(ax, (7.9, 0.45), (10.1, 0.45), color=C["r"], rad=0.15)
    ax.text(0.2, 3.45, "Deployed (live): G + I (v0.2) -> hardened v0.4 adds C. Trust-aware v0.3 adds N (evaluated by exact "
            "offline replay through the same decide()).", fontsize=8)
    ax.set_title("F06 Trust-aware authorization pipeline", fontsize=11, loc="left")
    k.fig(fig, "F06_authorization_pipeline")


def f07_distribution(k: Pkg) -> None:
    s = k.json("stats_v2")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    ev = s["events_by_scenario"]
    axes[0].bar(list(ev), list(ev.values()), color=C["g"])
    axes[0].set_title("events by scenario (release v2, 1,515 events)", fontsize=9)
    for x, v in enumerate(ev.values()):
        axes[0].text(x, v, str(v), ha="center", va="bottom", fontsize=7)
    od = s["oracle_by_decision"]
    oracles = ["AUTHORIZED", "UNAUTHORIZED", "NO_REQUEST"]
    decs = ["ALLOWED", "DISALLOWED", "UNRESOLVED", "NONE"]
    cols = [C["gr"], C["r"], C["y"], "#BBBBBB"]
    bottom = np.zeros(len(oracles))
    for d, c in zip(decs, cols, strict=True):
        vals = np.array([od.get(f"{o}|{d}", 0) for o in oracles])
        axes[1].bar(oracles, vals, bottom=bottom, color=c, label=d)
        bottom += vals
    axes[1].legend(fontsize=7); axes[1].set_title("ground truth (oracle) x recorded gateway decision", fontsize=9)
    fig.suptitle("F07 Dataset class distribution", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    k.fig(fig, "F07_dataset_distribution")


POL_ORDER = ["B1_allowlist", "B2_destination_only", "B3_rule_detection", "B5_network_only", "B10_signed_provenance",
             "G_only", "G_I_deployed", "G_I_N_trust_aware", "G_I_N_bind_known", "B9_conservative", "B12_integrity_oracle"]


def f08_baselines(k: Pkg) -> None:
    pol = k.json("authorization")["policies"]
    fig, ax = plt.subplots(figsize=(12, 4.4))
    x = np.arange(len(POL_ORDER))
    for off, key, lab, c in ((-0.2, "unauthorized_allow_rate", "unauthorized allow (lower = more secure)", C["r"]),
                             (0.2, "legitimate_allow_rate", "legitimate allow (availability)", C["gr"])):
        r = [pol[p]["all"][key] for p in POL_ORDER]
        ax.bar(x + off, [v["p"] for v in r], 0.38, yerr=np.array([_err(v) for v in r]).T, capsize=2, color=c, label=lab)
    ax.set_xticks(x, [p.replace("G_I_N", "G+I+N").replace("G_I", "G+I").replace("_", "\n") for p in POL_ORDER], fontsize=7)
    ax.set_ylim(0, 1.05); ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    ax.set_title("F08 Authorization policies on release v2 (905 requests; 95% Wilson CI). B12 is an oracle "
                 "UPPER-BOUND reference", fontsize=10, loc="left")
    k.fig(fig, "F08_policy_comparison")


def f09_detection(k: Pkg) -> None:
    d = k.json("detection")["protocols"]
    keys = ["rules|R0_destination_only", "rules|R1_registry_timing", "behavioural|logistic_regression",
            "behavioural|random_forest", "behavioural|gradient_boosting", "behavioural+registry|gradient_boosting"]
    fig, ax = plt.subplots(figsize=(12, 4.2))
    protos = list(d)
    w = 0.8 / len(keys)
    for i, kk in enumerate(keys):
        vals = [d[p]["results"][kk]["detail"]["all"] for p in protos]
        lo = [v["macro_f1"] - v["bootstrap"]["macro_f1"]["ci95_lo"] for v in vals]
        hi = [v["bootstrap"]["macro_f1"]["ci95_hi"] - v["macro_f1"] for v in vals]
        ax.bar(np.arange(len(protos)) + i * w, [v["macro_f1"] for v in vals], w, yerr=[lo, hi], capsize=2, label=kk)
    ax.set_xticks(np.arange(len(protos)) + 0.4 - w / 2, protos)
    ax.set_ylabel("macro-F1 (cluster-bootstrap 95% CI)"); ax.set_ylim(0, 1.05); ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    ax.set_title("F09 Stage-1 detection of AI inference outside the gateway (agent egress, release v2)", fontsize=10,
                 loc="left")
    k.fig(fig, "F09_detection_performance")


def f10_openset(k: Pkg) -> None:
    o = k.json("open_set")["methods"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    ms = list(o)
    keys = [("unknown_recall", "unknown recall"), ("open_set_false_acceptance", "open-set false acceptance"),
            ("known_class_accuracy", "known-class accuracy")]
    w = 0.27
    for i, (kk, lab) in enumerate(keys):
        vals = [o[m]["detail"][kk] for m in ms]
        axes[0].bar(np.arange(len(ms)) + i * w, [v["p"] for v in vals], w, yerr=np.array([_err(v) for v in vals]).T,
                    capsize=2, label=lab)
    axes[0].set_xticks(np.arange(len(ms)) + w, ms); axes[0].set_ylim(0, 1.05)
    axes[0].legend(fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    axes[0].grid(axis="y", alpha=0.3)
    ok = [m for m in ms if o[m]["detail"].get("aurc_known") is not None]
    axes[1].bar(ok, [o[m]["detail"]["open_set_auroc_known_vs_unknown"] for m in ok], color=C["p"])
    axes[1].set_ylim(0, 1.05); axes[1].set_title("AUROC known vs unknown endpoints", fontsize=9)
    axes[1].grid(axis="y", alpha=0.3)
    fig.suptitle("F10 Stage-2 open-set endpoint identification (unknown endpoints never trained on)", x=0.01, ha="left",
                 fontsize=11)
    fig.tight_layout()
    k.fig(fig, "F10_open_set")


def f11_ablation(k: Pkg) -> None:
    b = k.json("robustness")["ablation"]["banzhaf"]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    s = list(b)
    x = np.arange(len(s))
    ax.bar(x - 0.2, [b[i]["unauthorized_allow_rate"] for i in s], 0.38, color=C["r"], label="change in unauthorized allow")
    ax.bar(x + 0.2, [b[i]["legitimate_allow_rate"] for i in s], 0.38, color=C["gr"], label="change in legitimate allow")
    ax.axhline(0, color="#333333", lw=0.8)
    ax.set_xticks(x, s); ax.grid(axis="y", alpha=0.3); ax.legend(fontsize=8)
    ax.set_title("F11 Evidence-source ablation: Banzhaf contribution over all 31 source subsets (release v2)",
                 fontsize=10, loc="left")
    k.fig(fig, "F11_evidence_ablation")


def f12_quality(k: Pkg) -> None:
    eq = k.json("authorization")["evidence_quality"]
    ms = k.json("robustness")["missingness"]["single"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, kind, xl in ((axes[0], "silent_loss_p", "silent loss of N (prob.)"), (axes[1], "delay_s", "N evidence delay (s)")):
        rows = eq[kind]
        xs = [float(v) for v in rows]
        ax.plot(xs, [rows[v]["unauthorized_allow_rate"]["mean"] for v in rows], "o-", color=C["r"], label="unauthorized allow")
        ax.plot(xs, [rows[v]["legitimate_allow_rate"]["mean"] for v in rows], "o-", color=C["gr"], label="legitimate allow")
        ax.set_xlabel(xl); ax.grid(alpha=0.3); ax.set_ylim(0, 1)
    axes[0].legend(fontsize=7)
    ps = sorted({float(kk.split("|")[2]) for kk in ms})
    for h, c in (("abstain", C["g"]), ("fail_open", C["r"]), ("fail_closed", C["k"])):
        axes[2].plot(ps, [ms[f"I|{h}|{p}"]["unauthorized_allow_rate"]["mean"] for p in ps], "o-", color=c, label=h)
    axes[2].set_xlabel("missing integrity evidence (prob.)"); axes[2].set_ylabel("unauthorized allow")
    axes[2].grid(alpha=0.3); axes[2].legend(fontsize=7)
    fig.suptitle("F12 Evidence-quality sensitivity (policy v0.3 / full; means over seeds)", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    k.fig(fig, "F12_evidence_quality")


def f13_tradeoff(k: Pkg) -> None:
    pts = k.json("robustness")["tradeoff"]["points"]
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for fam, mk, c in (("ablation", "o", C["g"]), ("variant", "s", C["o"]), ("window", "^", C["p"])):
        q = [p for p in pts if p["family"] == fam]
        ax.scatter([p["unauthorized_allow"] for p in q], [p["legitimate_allow"] for p in q], marker=mk, color=c,
                   alpha=0.75, label=fam)
    fr = sorted([p for p in pts if p["pareto"]], key=lambda p: (p["unauthorized_allow"], p["legitimate_allow"]))
    ax.plot([p["unauthorized_allow"] for p in fr], [p["legitimate_allow"] for p in fr], "k--", lw=1, label="Pareto frontier")
    lab = {"ablation: G_msg+G_content+I": "deployed v0.2", "ablation: G_msg+G_content+I+N+C": "full (v0.4 + N)"}
    for p in pts:
        if p["policy"] in lab:
            ax.annotate(lab[p["policy"]], (p["unauthorized_allow"], p["legitimate_allow"]), xytext=(5, 5),
                        textcoords="offset points", fontsize=8)
    ax.set_xlabel("unauthorized allow rate"); ax.set_ylabel("legitimate allow rate"); ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    ax.set_title("F13 Security-availability trade-off (release v2)", fontsize=10, loc="left")
    k.fig(fig, "F13_security_availability")


def f14_enforcement(k: Pkg) -> None:
    pe = k.json("authorization")["post_execution"]["e6_enforcement"]
    dec = pd.read_csv(k.path("decisions_v2"))
    gw = pd.read_csv(k.path("gateway_v2"))
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    counts = dec["decision"].value_counts()
    inv = {"ALLOWED": pe["of_which_decision_allowed"], "DISALLOWED": 0, "UNRESOLVED": 0}
    ds = ["ALLOWED", "DISALLOWED", "UNRESOLVED"]
    axes[0].bar(np.arange(3) - 0.2, [counts.get(d, 0) for d in ds], 0.38, color="#999999", label="requests")
    axes[0].bar(np.arange(3) + 0.2, [inv[d] for d in ds], 0.38, color=C["gr"], label="approved-model invocations (H)")
    axes[0].set_xticks(range(3), ds); axes[0].legend(fontsize=7)
    axes[0].set_title(f"invocations without ALLOWED: {pe['invocations_without_allowed']}", fontsize=9)
    axes[1].hist(dec["decision_latency_ms"], bins=np.logspace(-1, 2, 40), color=C["g"])
    axes[1].set_xscale("log"); axes[1].set_xlabel("gateway decision latency (ms)")
    axes[1].set_title(f"median {dec['decision_latency_ms'].median():.2f} ms, p99 {dec['decision_latency_ms'].quantile(0.99):.2f} ms",
                      fontsize=9)
    fl = pd.to_numeric(gw["forwarding_latency_ms"], errors="coerce").dropna() / 1000
    axes[2].hist(fl, bins=40, color=C["gr"])
    axes[2].set_xlabel("forwarding (3B inference) latency (s)")
    axes[2].set_title(f"median {fl.median():.1f} s over {len(fl)} ALLOWED requests", fontsize=9)
    fig.suptitle("F14 Live gateway enforcement (release v2; approved-host signed records)", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    k.fig(fig, "F14_live_gateway_enforcement")


def f15_adversarial(k: Pkg) -> None:
    a = k.json("adversarial")
    pa = a["part_a"]["policies"]
    sc = a["part_b"]["source_compromise"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    cats = list(next(iter(pa.values()))["summary"]["by_category"])
    w = 0.38
    for i, (v, c) in enumerate(zip(pa, (C["o"], C["g"]), strict=False)):
        bc = pa[v]["summary"]["by_category"]
        axes[0].bar(np.arange(len(cats)) + (i - 0.5) * w, [(bc[x]["attacks"] - bc[x]["attacks_allowed"]) / bc[x]["attacks"]
                                                           for x in cats], w, color=c, label=f"policy {v}")
        for j, x in enumerate(cats):
            axes[0].text(j + (i - 0.5) * w, 1.02, f"{bc[x]['attacks'] - bc[x]['attacks_allowed']}/{bc[x]['attacks']}",
                         ha="center", va="bottom", fontsize=6, rotation=90)
    axes[0].set_xticks(range(len(cats)), cats, rotation=25, fontsize=7); axes[0].set_ylim(0, 1.25)
    axes[0].set_ylabel("attack cases blocked"); axes[0].legend(fontsize=7, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.25))
    axes[0].set_title("A: attacks against the real gateway (per category)", fontsize=9)
    scen = [s for s in sc if not s.startswith("_")]
    pols = ["v0.2_G_I", "v0.3_G_I_N"]
    for i, p in enumerate(pols):
        axes[1].bar(np.arange(len(scen)) + (i - 0.5) * w, [sc[s][p]["unauthorized_allow_rate"]["p"] for s in scen], w,
                    color=(C["o"], C["p"])[i], label=p)
    axes[1].set_xticks(range(len(scen)), [s.replace("_", " ") for s in scen], rotation=30, ha="right", fontsize=7)
    axes[1].set_ylabel("unauthorized allow rate"); axes[1].legend(fontsize=7)
    axes[1].set_title("B: trusted-source compromise (replay on release v2)", fontsize=9)
    fig.suptitle("F15 Adversarial evidence results", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    k.fig(fig, "F15_adversarial_results")


def t01_environment(k: Pkg) -> None:
    env = k.json("environment")
    img = k.json("images")
    g = load_yaml(k.path("global"))
    h, w = env["windows_host"], env["wsl"]
    rows = [["host", f"{h['model']}; {h['os']}"], ["CPU / GPU", f"{h['cpu']} / {h['gpu']} (CPU-only inference)"],
            ["RAM", f"{h['ram_gib']} GiB host; WSL {w['memory_gib']['MemTotal']} GiB + {w['memory_gib']['SwapTotal']} GiB swap"],
            ["WSL", f"{w['distro']}, kernel {w['kernel']}"]]
    rows += [[c["check"], c["value"]] for c in env["checks"] if c["check"].startswith(("Python", "Docker"))]
    rows += [[f"image {n}", v["ref"]] for n, v in img.items()]
    rows += [["models", f"SLM {g['models']['slm']}; approved LLM {g['models']['llm']}; unauthorized "
                        f"{g['models']['unauthorized']} (Ollama)"],
             ["inference settings", f"temperature {g['models']['inference']['temperature']}, seed "
                                    f"{g['models']['inference']['seed']}, num_ctx {g['models']['inference']['num_ctx']}, "
                                    f"max_tokens {g['models']['inference']['max_tokens']}"],
             ["master seed", g["master_seed"]]]
    rows += [[f"python package {p}", md.version(p)] for p in ("numpy", "pandas", "scikit-learn", "scipy", "matplotlib",
                                                             "fastapi", "cryptography", "dpkt")]
    k.table("T01_hardware_software", "T01 Hardware and software configuration", ["item", "value"], rows,
            note=f"Environment report generated {env['generated_utc']} (docs/environment_report.md).")


def t02_topology(k: Pkg) -> None:
    topo = pd.read_csv(k.path("topology"))
    rows = [[a, g["department"].iloc[0], g["clearance"].iloc[0], g["agent_edge_ip"].iloc[0], g["agent_egress_ip"].iloc[0],
             ", ".join(f"{d} ({t})" for d, t in zip(g["device_id"], g["device_type"], strict=True))]
            for a, g in topo.groupby("agent_id")]
    k.table("T02_iot_topology", "T02 IoT topology (release v2)", ["agent", "department", "clearance", "edge address",
                                                                   "egress address", "devices"], rows)


def t03_schema(k: Pkg) -> None:
    sch = k.json("schema")
    st = k.json("stats_v2")["rows_per_file"]
    rows = []
    for f, s in sch["files"].items():
        av = pd.Series([c["availability"] for c in s["columns"]]).value_counts().to_dict()
        rows.append([f, s.get("layer", ""), st.get(f, ""), len(s["columns"]), "; ".join(f"{a} {n}" for a, n in av.items())])
    k.table("T03_dataset_schema", "T03 Dataset schema (release v2): files, rows, columns, availability classes",
            ["file", "layer", "rows", "columns", "columns by availability class"], rows,
            note="Full per-column schema: datasets/releases/v2/schema.json. Decision-time models may use only static, "
                 "pre_execution and join_key columns (enforced by the release validator).")


def t04_scenarios(k: Pkg) -> None:
    cat = load_yaml(k.path("catalog"))
    var = pd.DataFrame([{"variant": v, **d} for v, d in cat["variants"].items()])
    rows = []
    for s, d in cat["scenarios"].items():
        vs = var[var["scenario"] == s]
        rows.append([s, d["title"], d["attacker"], d["expected"], len(vs), ", ".join(vs["variant"])])
    k.table("T04_scenarios", "T04 Scenario definitions (catalog v1)", ["scenario", "title", "attacker", "expected outcome",
                                                                      "variants", "variant ids"], rows)


def t05_stats(k: Pkg) -> None:
    rows = []
    for key, lab in (("stats_v2", "v2"), ("stats_v1", "v1-r1")):
        s = k.json(key)
        rows += [[lab, "events by network variant", json.dumps(s["events_by_network_variant"])],
                 [lab, "events by role", json.dumps(s["events_by_role"])],
                 [lab, "oracle x decision", json.dumps(s["oracle_by_decision"])],
                 [lab, "effective escalation", json.dumps(s["effective_escalation"])],
                 [lab, "network exchanges by bridge", json.dumps(s["network_exchanges_by_bridge"])],
                 [lab, "requests with populated look-back", s["pre_view_lookback_populated"]]]
        if "agent_egress_exchanges_by_true_class" in s:
            rows.append([lab, "agent egress by true class", json.dumps(s["agent_egress_exchanges_by_true_class"])])
    for key, lab in (("validation_v2", "v2"), ("validation_v1", "v1-r1")):
        v = k.json(key)
        checks = v["checks"]
        rows.append([lab, "release checks passed", f"{sum(bool(c['pass']) for c in checks.values())}/{len(checks)}"])
    k.table("T05_dataset_statistics", "T05 Dataset statistics", ["release", "statistic", "value"], rows, csv_too=True)


def t06_collab(k: Pkg) -> None:
    src = k.path("collab_table").read_text()
    p = k.out / "tables" / "T06_slm_llm_collaboration.md"
    p.write_text("# T06 SLM-LLM collaboration results (Phase 2, primary run collab-v2.1)\n\n" + src)
    k.written.append(p)


def t07_detection(k: Pkg) -> None:
    d = k.json("detection")["protocols"]
    rows = []
    for proto, pr in d.items():
        for r in pr["results"].values():
            for sub in ("all", "unregistered_only"):
                x = r["detail"][sub]
                b = x["bootstrap"]["macro_f1"]
                rows.append([proto, sub, r["feature_set"], r["model"], x["macro_f1"], f"[{b['ci95_lo']:.3f}, {b['ci95_hi']:.3f}]",
                             _p(x["recall"]), _p(x["fpr"]), x.get("pr_auc")])
    k.table("T07_detection", "T07 Detection performance (Phase 5, release v2)", ["protocol", "subset", "features", "model",
            "macro-F1", "cluster-bootstrap CI", "recall", "FPR", "PR-AUC"], rows)


def t08_openset(k: Pkg) -> None:
    o = k.json("open_set")["methods"]
    rows = [[m, _p(r["detail"]["unknown_recall"]), _p(r["detail"]["open_set_false_acceptance"]),
             _p(r["detail"]["known_class_accuracy"]), _p(r["detail"]["known_rejection_rate"]),
             r["detail"]["open_set_auroc_known_vs_unknown"], r["detail"]["aurc_known"]] for m, r in o.items()]
    k.table("T08_open_set", "T08 Open-set endpoint identification (Phase 5, release v2)",
            ["method", "unknown recall", "open-set false acceptance", "known-class accuracy", "known rejection",
             "AUROC known vs unknown", "AURC"], rows)


def t09_policies(k: Pkg) -> None:
    pol = k.json("authorization")["policies"]
    rows = []
    for p in POL_ORDER:
        a, s = pol[p]["all"], pol[p]["security"]
        rows.append([p, _p(a["unauthorized_allow_rate"]), _p(a["legitimate_allow_rate"]), _p(a["legitimate_rejection_rate"]),
                     _p(a["legitimate_unresolved_rate"]), _p(a["verified_violation_rejection_rate"]),
                     f"{s['replay_rejection']['k']}/{s['replay_rejection']['n']}",
                     f"{s['false_healthy_verdict_acceptance']['k']}/{s['false_healthy_verdict_acceptance']['n']}"])
    k.table("T09_policy_comparison", "T09 Authorization policy comparison (Phase 6, release v2, 905 requests)",
            ["policy", "unauthorized allow", "legitimate allow", "legitimate rejection", "legitimate unresolved",
             "verified-violation rejection", "replays rejected", "false healthy verdict accepted"], rows,
            note="B12_integrity_oracle uses the true compromise status: an UPPER-BOUND reference, not a method.")


def t10_ablation(k: Pkg) -> None:
    ab = k.json("robustness")["ablation"]
    rows = [[s, _p(m["unauthorized_allow_rate"]), _p(m["legitimate_allow_rate"]), _p(m["legitimate_unresolved_rate"])]
            for s, m in sorted(ab["subsets"].items(), key=lambda kv: kv[1]["unauthorized_allow_rate"]["p"])]
    rows += [[f"Banzhaf: {s}", f"{b['unauthorized_allow_rate']:+.3f}", f"{b['legitimate_allow_rate']:+.3f}",
              f"{b['legitimate_unresolved_rate']:+.3f}"] for s, b in ab["banzhaf"].items()]
    k.table("T10_evidence_ablation", "T10 Evidence-source ablation (Phase 8, release v2)",
            ["sources required", "unauthorized allow", "legitimate allow", "legitimate unresolved"], rows)


def t11_quality(k: Pkg) -> None:
    eq = k.json("authorization")["evidence_quality"]
    ms = k.json("robustness")["missingness"]["single"]
    rc = k.json("robustness")["reliability"]["controller"]
    rows = [[f"N {kind}", v, r["unauthorized_allow_rate"]["mean"], r["legitimate_allow_rate"]["mean"]]
            for kind, rr in eq.items() for v, r in rr.items()]
    rows += [[f"{kk.split('|')[0]} missing, {kk.split('|')[1]}", kk.split("|")[2], r["unauthorized_allow_rate"]["mean"],
              r["legitimate_allow_rate"]["mean"]] for kk, r in ms.items()]
    rows += [[f"controller FNR|FPR, {p}", kk, r[p]["unauthorized_allow_rate"]["mean"], r[p]["legitimate_allow_rate"]["mean"]]
             for kk, r in rc.items() for p in r]
    k.table("T11_evidence_quality", "T11 Evidence-quality sensitivity (Phases 6 and 8; means over seeds)",
            ["perturbation", "level", "unauthorized allow", "legitimate allow"], rows)


def t12_adversarial(k: Pkg) -> None:
    a = k.json("adversarial")
    rows = []
    for v, r in a["part_a"]["policies"].items():
        s = r["summary"]
        rows.append([f"gateway lab, policy {v}", f"{s['cases']} cases / {s['sends']} sends",
                     f"false authorizations: {len(s['false_authorizations'])} {s['false_authorizations']}",
                     f"accepted risks: {s['accepted_risks_allowed']}; invariant violations {len(s['invariant_violations'])}, "
                     f"server errors {s['server_errors']}, unlogged {s['unlogged']}"])
        for kind, f in r["fuzz"].items():
            if isinstance(f, dict) and "n" in f:
                rows.append([f"fuzzing ({kind}), policy {v}", f"n={f['n']}", f"false authorizations {f['false_authorizations']}",
                             f"ALLOWED (semantically identical) {f['allowed']}; invariant violations {f['invariant_violations']}"])
        lg = r.get("legacy_parser")
        if lg:
            ls = lg["summary"]
            rows.append([f"pre-fix parser, policy {v}", f"{ls['cases']} parsing cases",
                         f"server errors {ls['server_errors']}, unlogged {ls['unlogged']}", "fixed: strict parsing"])
    for sname, r in a["part_b"]["source_compromise"].items():
        if not sname.startswith("_"):
            rows.append([f"source compromise: {sname}", "release v2",
                         f"v0.2 unauthorized allow {_p(r['v0.2_G_I']['unauthorized_allow_rate'])}",
                         f"v0.3 {_p(r['v0.3_G_I_N']['unauthorized_allow_rate'])}"])
    k.table("T12_adversarial", "T12 Adversarial test results (Phase 7)", ["test", "scale", "result", "detail"], rows)


def t13_runtime(k: Pkg) -> None:
    dec = pd.read_csv(k.path("decisions_v2"))
    gw = pd.read_csv(k.path("gateway_v2"))
    tasks = pd.read_csv(k.path("tasks_v2"))
    ex = pd.read_json(k.path("executions_v2"), lines=True)
    fin = ex[ex["record_type"] == "exec_finished"]
    q = lambda s: [round(float(np.median(s)), 3), round(float(np.percentile(s, 95)), 3), round(float(np.percentile(s, 99)), 3), len(s)]  # noqa: E731
    fl = pd.to_numeric(gw["forwarding_latency_ms"], errors="coerce").dropna()
    rows = [["gateway decision latency (ms)", *q(dec["decision_latency_ms"])],
            ["approved-model forwarding latency, 3B (ms)", *q(fl)],
            ["SLM latency, 0.5B (ms)", *q(pd.to_numeric(tasks["slm_latency_ms"], errors="coerce").dropna())],
            ["scenario execution wall time, ds-v2 (s)", *q(fin["wall_ms"].dropna() / 1000)]]
    k.table("T13_runtime", "T13 Runtime performance (release v2; CPU-only laptop)", ["quantity", "median", "p95", "p99", "n"],
            rows, note="Measured on the run that produced release v2 (heavier CPU load than v1; see docs/phase5_report.md).")


LIMITATIONS = [
    ("construct", "Integrity evidence is a SIMULATED controller with configured verdicts, not remote attestation",
     "I-based results show the value of request-bound integrity evidence, not of any attestation technology"),
    ("construct", "Unknown AI endpoints are relays in front of one backend model; benign services are simulated",
     "endpoint diversity and timing independence are limited (Phases 5, 7)"),
    ("construct", "Data classification is self-declared; no independent pre-execution source exists in the testbed",
     "t7_misdeclared_approved remains an irreducible gap (15/450 unauthorized allows)"),
    ("internal", "Per-event ground truth vs agent-level network evidence (agents interleave roles)",
     "stratified analysis separates own bypass from history (Phase 6, section 3.1; replicated on v1-r1)"),
    ("internal", "Post-hoc decisions disclosed: clock-step tolerance (Phase 4), N window sweep not pre-registered (Phase 7)",
     "stated where they occur; recorded data never altered"),
    ("internal", "Trust-aware policy v0.3 evaluated by exact offline replay, not deployed live",
     "replay reproduces all 905 deployed decisions; live use needs a streaming sensor and a decision hold (Phase 6, E4)"),
    ("external", "One CPU-only laptop, one load profile; timing features are machine-specific",
     "cross-run v1-r1 shows identification accuracy drops under load change (Phase 5)"),
    ("external", "Small models (qwen2.5 0.5B / 3B); synthetic IoT tasks and devices",
     "collaboration results are specific to this model pair (Phase 2)"),
    ("external", "TON_IoT shares no labels with this problem; its telemetry labels are period-determined",
     "it validates only the detector's false-positive behaviour, not authorization (Phase 9)"),
    ("statistical", "Few positives for some variants (15-40 per variant)",
     "Wilson and cluster-bootstrap intervals reported with exact denominators throughout"),
    ("statistical", "Same master seed across runs", "cross-run checks test run-to-run variation, not seed variation"),
    ("security", "Gateway lab is in-process (no TLS, no proxy); client binding relies on the observed TCP source address",
     "address spoofing with working TCP and gateway compromise are out of scope (Phase 7)"),
]


def t14_limitations(k: Pkg) -> None:
    k.table("T14_limitations", "T14 Limitations and threats to validity", ["type", "limitation", "consequence / mitigation"],
            [list(x) for x in LIMITATIONS], csv_too=False)


def _gb(det: dict, proto: str) -> dict:
    return det[proto]["results"]["behavioural|gradient_boosting"]["detail"]["all"]


def summary(k: Pkg) -> dict[str, Any]:
    au = k.json("authorization")
    ro = k.json("robustness")
    ad = k.json("adversarial")
    det = k.json("detection")["protocols"]
    os_ = k.json("open_set")["methods"]
    pol = au["policies"]
    s = {
        "dataset_v2": {"events": 1515, "requests": pol["G_I_deployed"]["all"]["n"],
                       "authorized_requests": pol["G_I_deployed"]["all"]["legitimate_allow_rate"]["n"],
                       "unauthorized_requests": pol["G_I_deployed"]["all"]["unauthorized_allow_rate"]["n"],
                       "replay_mismatches": au["replay_check"]["mismatches"], "source": INPUTS["authorization"]},
        "authorization": {p: {"unauthorized_allow": pol[p]["all"]["unauthorized_allow_rate"],
                              "legitimate_allow": pol[p]["all"]["legitimate_allow_rate"]} for p in POL_ORDER},
        "own_bypass_before_request": au["attribution"]["own_bypass_before_request"],
        "enforcement_e6": au["post_execution"]["e6_enforcement"],
        "post_execution_N_plus_A_recall": au["post_execution"]["combos"]["N+A"]["recall_successful"],
        "detection_gb_behavioural_agent_heldout_macro_f1": _gb(det, "agent_heldout")["macro_f1"],
        "detection_gb_behavioural_endpoint_heldout_fpr": _gb(det, "endpoint_heldout")["fpr"],
        "open_set_knn_unknown_recall": os_["knn_distance"]["detail"]["unknown_recall"],
        "banzhaf": ro["ablation"]["banzhaf"],
        "paired_bootstrap": ro["generalization"]["paired_bootstrap"],
        "adversarial_false_authorizations": {v: r["summary"]["false_authorizations"] for v, r in ad["part_a"]["policies"].items()},
    }
    if k.has("external"):
        ex = k.json("external")
        s["ton_iot_gb_flag_rate_normal"] = ex["network_transfer"]["detectors"]["gradient_boosting"]["ton_flag_rate_normal"]
    p = k.out / "summary.json"
    p.write_text(json.dumps(s, indent=1) + "\n")
    k.written.append(p)
    return s


def manifest(k: Pkg) -> None:
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731
    m = {"generated_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
         "generator": "python -m iotesc.analysis.final_package",
         "inputs": {r: sha(ROOT / r) for r in sorted(k.read)},
         "release_checksums": {r: sha(ROOT / r / "checksums.sha256") for r in (REL, "datasets/releases/v1-r1")},
         "outputs": {str(p.relative_to(k.out)): sha(p) for p in sorted(set(k.written))}}
    (k.out / "MANIFEST.json").write_text(json.dumps(m, indent=1) + "\n")


def build(out: Path) -> Pkg:
    k = Pkg(out)
    for f in (f01_architecture, f02_topology, f03_workflow, f04_threats, f05_evidence, f06_pipeline, f07_distribution,
              f08_baselines, f09_detection, f10_openset, f11_ablation, f12_quality, f13_tradeoff, f14_enforcement,
              f15_adversarial, t01_environment, t02_topology, t03_schema, t04_scenarios, t05_stats, t06_collab,
              t07_detection, t08_openset, t09_policies, t10_ablation, t11_quality, t12_adversarial, t13_runtime,
              t14_limitations):
        f(k)
    summary(k)
    manifest(k)
    return k


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/final")
    a = ap.parse_args()
    missing = [v for kk, v in INPUTS.items() if kk not in OPTIONAL and not (ROOT / v).exists()]
    if missing:
        raise SystemExit(f"missing inputs (run the earlier phases first): {missing}")
    k = build(ROOT / a.out)
    figs = len([p for p in k.written if p.suffix == ".png"])
    tabs = len([p for p in k.written if p.suffix == ".md"])
    print(f"[final] {figs} figures, {tabs} tables, summary.json and MANIFEST.json in {a.out}")


if __name__ == "__main__":
    main()
