"""Compare the results of a new experimental run."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from ..dataset.common import ROOT

RATES = ("unauthorized_approval_rate", "legitimate_approval_rate", "overall_unresolved_rate", "selective_risk")
POLICIES = ("combined", "client_binding", "signed_provenance", "destination_allowlist")
MODELS = ("gradient_boosting", "random_forest", "mlp", "logistic_regression")


def load(d: Path, name: str) -> Any:
    p = d / "metrics" / name
    return json.loads(p.read_text()) if p.exists() else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--official", default="results/official")
    ap.add_argument("--new", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--kind", default="full", choices=["pilot", "full", "full-dataset"])
    a = ap.parse_args()
    off, new, out = ROOT / a.official, ROOT / a.new, ROOT / a.out
    oa, na = load(off, "authorization.json"), load(new, "authorization.json")
    od, nd = load(off, "detection.json"), load(new, "detection.json")
    missing = [n for n, x in (("authorization.json", na), ("detection.json", nd)) if x is None]
    if missing:
        raise SystemExit(f"the new evaluation is incomplete: {missing}")
    rows = []
    for pol in POLICIES:
        for r in RATES:
            o, n = oa["policies"][pol][r], na["policies"][pol][r]
            if pol == "combined" and r in oa["across_seeds"]:
                lo, hi = oa["across_seeds"][r]["t95"]
                ref = "t interval over the three official test run sets"
            else:
                lo, hi = o["ci95_lo"], o["ci95_hi"]
                ref = "Wilson 95% interval of the official value"
            rows.append({"what": f"{pol}: {r}", "official": o["p"], "official_low": lo, "official_high": hi, "reference": ref, "new": n["p"], "new_n": n["n"],
                         "inside": (lo - 1e-9 <= n["p"] <= hi + 1e-9) if a.kind != "pilot" else None})
    for m in MODELS:
        o = od["results"]["protocols"]["cross_run"]["models"][m]["validated_threshold"]
        n = nd["results"]["protocols"]["cross_run"]["models"][m]["validated_threshold"]
        lo, hi = o["ci95_macro_f1"]
        rows.append({"what": f"detection {m}: macro_f1", "official": o["macro_f1"], "official_low": lo, "official_high": hi, "reference": "cluster bootstrap 95% interval",
                     "new": n["macro_f1"], "new_n": n["n"], "inside": (lo - 1e-9 <= n["macro_f1"] <= hi + 1e-9) if a.kind != "pilot" else None})
    judged = [r for r in rows if r["inside"] is not None]
    rep = {"kind": a.kind, "official": a.official, "new": a.new, "rows": rows, "judged": len(judged), "inside": sum(r["inside"] for r in judged),
           "note": "statistical comparison; new runs are not expected to reproduce the official numbers exactly"}
    (out / "comparison.json").write_text(json.dumps(rep, indent=1) + "\n")
    L = [f"# Reproduction report ({a.kind})", "", f"New results: `{a.new}`. Official results: `{a.official}`.", "", rep["note"] + ".", ""]
    if a.kind == "pilot":
        L += ["The pilot uses a smaller profile with another mix of scenarios, so its rates are shown but not compared.", ""]
    else:
        L += [f"{rep['inside']} of {rep['judged']} key results lie inside the official range.", ""]
    L += ["| Result | Official | Official range | New | n | Inside |", "|---|---|---|---|---|---|"]
    L += [f"| {r['what']} | {r['official']:.3f} | {r['official_low']:.3f}–{r['official_high']:.3f} | {r['new']:.3f} | {r['new_n']} | {'' if r['inside'] is None else ('yes' if r['inside'] else 'no')} |" for r in rows]
    (out / "REPRODUCTION_REPORT.md").write_text("\n".join(L) + "\n")
    print("\n".join(L[:8]))


if __name__ == "__main__":
    main()
