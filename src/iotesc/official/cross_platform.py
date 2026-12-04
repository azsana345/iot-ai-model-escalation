"""Recalculate every cross-platform comparison from the preserved outputs in results/cross_platform."""
from __future__ import annotations

import argparse
import datetime as dt
import json

from ..common.paths import ROOT, guard_output
from . import compare_results

X = "results/cross_platform"
MAC = f"{X}/macbook/reproduced"
INV = f"{MAC}/investigation"
ML = ["detection.json", "identification.json", "openset.json", "learning_curve.json", "leakage_audit.json"]

# name, reference, reproduction, environment of the reproduction, metric files (None: all), kind
PAIRS = [
    ("dell_repeat_vs_dell_reference", "results/official", f"{X}/dell/native_repeat", "Dell WSL2 x86_64, native, second run", ML, "repeatability"),
    ("mac_native_repeat_vs_mac_native", f"{INV}/mac_native_original", f"{INV}/mac_native_repeat", "MacBook Air ARM64, macOS 14.6, native, second run", ML, "repeatability"),
    ("mac_docker_arm64_repeat_vs_mac_docker_arm64", f"{INV}/mac_docker_arm64", f"{INV}/mac_docker_arm64_repeat", "MacBook Air, Docker linux/arm64, second run", ML, "repeatability"),
    ("dell_docker_amd64_repeat_vs_dell_docker_amd64", f"{X}/dell/docker_amd64/run1", f"{X}/dell/docker_amd64/run2", "Dell, Docker linux/amd64 (docker/analysis), second run", None, "repeatability"),
    ("mac_native_vs_dell_reference", "results/official", f"{INV}/mac_native_original", "MacBook Air ARM64, macOS 14.6, native", ML, "cross-platform"),
    ("mac_thread_limited_vs_dell_reference", "results/official", f"{INV}/mac_single_thread", "MacBook Air ARM64, macOS 14.6, native, numerical threads limited to 1", ML, "cross-platform"),
    ("mac_docker_arm64_vs_dell_reference", "results/official", f"{INV}/mac_docker_arm64", "MacBook Air, Docker linux/arm64 (earlier recipe), 1 thread", ML, "cross-platform"),
    ("mac_docker_arm64_vs_mac_native", f"{INV}/mac_native_original", f"{INV}/mac_docker_arm64", "MacBook Air, Docker linux/arm64 against native macOS", ML, "cross-platform"),
    ("dell_docker_amd64_vs_dell_reference", "results/official", f"{X}/dell/docker_amd64/run1", "Dell, Docker linux/amd64 (docker/analysis), 1 thread", None, "cross-platform"),
    ("mac_full_analysis_vs_dell_reference", "results/official", f"{MAC}/analysis", "MacBook Air ARM64, macOS 14.6, native, reproduce.sh analysis", None, "analytical"),
    ("mac_supplementary_vs_dell_reference", "results/supplementary", f"{MAC}/supplementary", "MacBook Air ARM64, macOS 14.6, native, reproduce.sh supplementary", None, "supplementary"),
    ("mac_repro_comparison_vs_dell_reference", "results/official", f"{MAC}/repro-comparison", "MacBook Air ARM64, macOS 14.6, native, reproduce.sh repro-comparison", ["reproducibility.json"], "repeat-run recalculation"),
]

M2 = f"{X}/macbook_release_1.0.2/reproduced"
M2N1, M2N2 = f"{M2}/analysis/20261127T031640Z", f"{M2}/analysis/20261127T032312Z"
M2D1, M2D2 = f"{M2}/docker-analysis/20261127T030247Z/run1", f"{M2}/docker-analysis/20261127T030247Z/run2"
MAC_ENV = "MacBook Air, Apple M3, macOS 14.6"
PAIRS += [
    ("r102_mac_native_vs_dell_reference", "results/official", M2N1, f"{MAC_ENV}, native, reproduce.sh analysis", None, "cross-platform"),
    ("r102_mac_docker_arm64_vs_dell_reference", "results/official", M2D1, f"{MAC_ENV}, docker/analysis linux/arm64, 1 thread", None, "cross-platform"),
    ("r102_mac_docker_arm64_vs_mac_native", M2N1, M2D1, f"{MAC_ENV}, docker/analysis linux/arm64 against native macOS", None, "cross-platform"),
    ("r102_mac_native_repeat_vs_mac_native", M2N1, M2N2, f"{MAC_ENV}, native, second reproduce.sh analysis", None, "repeatability"),
    ("r102_mac_docker_arm64_repeat_vs_mac_docker_arm64", M2D1, M2D2, f"{MAC_ENV}, docker/analysis linux/arm64, second run", None, "repeatability"),
    ("r102_mac_supplementary_vs_dell_reference", "results/supplementary", f"{M2}/supplementary/20261127T033121Z", f"{MAC_ENV}, native, reproduce.sh supplementary", None, "supplementary"),
    ("r102_mac_repro_comparison_vs_dell_reference", "results/official", f"{M2}/repro-comparison/20261127T033218Z", f"{MAC_ENV}, native, reproduce.sh repro-comparison",
     ["reproducibility.json"], "repeat-run recalculation"),
]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    out = guard_output(a.out or f"reproduced/cross-platform/{dt.datetime.now(dt.UTC):%Y%m%dT%H%M%SZ}")
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for name, ref, new, env, only, kind in PAIRS:
        if not (ROOT / new).is_dir():
            rows.append({"comparison": name, "kind": kind, "status": f"not available ({new} is missing)"})
            print(f"{name}: not available")
            continue
        args = [ref, new, "--label", name, "--out-dir", str(out / name), "--environment", env] + (["--only", *only] if only else [])
        print(f"== {name}")
        compare_results.main(args)
        s = json.loads(next((out / name).glob("comparison_*.json")).read_text())
        rows.append({"comparison": name, "kind": kind, "reference": ref, "reproduction": new, "environment": env,
                     "values_compared": s["values_compared"], "metric_differences": s["metric_differences"],
                     "prediction_records": s["prediction_records_aligned"], "final_prediction_differences": s["final_prediction_differences"],
                     "prediction_score_differences": s["prediction_score_differences"],
                     "prediction_agreement_percent": s["prediction_agreement_percent"], "failures": s["failures"], "result": s["result"]})
    ref = {r["comparison"]: r for r in rows if "metric_differences" in r}
    def reduction(nat, dock):
        if not (nat and dock and nat["metric_differences"] and nat["final_prediction_differences"]):
            return {}
        return {"metric_difference_reduction_percent": round(100 * (1 - dock["metric_differences"] / nat["metric_differences"]), 2),
                "final_prediction_difference_reduction_percent": round(100 * (1 - dock["final_prediction_differences"] / nat["final_prediction_differences"]), 2)}
    derived = reduction(ref.get("mac_native_vs_dell_reference"), ref.get("mac_docker_arm64_vs_dell_reference"))
    derived_r102 = reduction(ref.get("r102_mac_native_vs_dell_reference"), ref.get("r102_mac_docker_arm64_vs_dell_reference"))
    summary = {"made_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"), "tolerance": "|ref-new| <= 1e-9*max(1,|ref|)",
               "comparisons": rows, "arm64_container_against_native_mac": derived,
               "release_1.0.2_arm64_container_against_native_mac": derived_r102}
    repeat_failed = [r["comparison"] for r in rows if r["kind"] == "repeatability" and r.get("result") not in (None, "same")]
    invalid = [r["comparison"] for r in rows if r.get("result") == "FAILED"]
    summary |= {"repeatability_failed": repeat_failed, "invalid_comparisons": invalid}
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    L = ["# Cross-platform comparisons", "", f"Recalculated {summary['made_at']} with `iotesc.official.compare_results` "
         "(tolerance 1e-9 relative, as for the official comparison).", "",
         "| Comparison | Kind | Values | Metric differences | Prediction records | Final predictions changed | Score differences | Result |",
         "|---|---|---:|---:|---:|---:|---:|---|"]
    for r in rows:
        if "metric_differences" in r:
            L.append(f"| {r['comparison']} | {r['kind']} | {r['values_compared']:,} | {r['metric_differences']:,} | {r['prediction_records']:,} | "
                     f"{r['final_prediction_differences']:,} | {r['prediction_score_differences']:,} | {r['result']} |")
        else:
            L.append(f"| {r['comparison']} | {r['kind']} | | | | | | {r['status']} |")
    if derived:
        L += ["", f"The arm64 container has {derived['metric_difference_reduction_percent']}% fewer metric differences and "
              f"{derived['final_prediction_difference_reduction_percent']}% fewer changed final predictions than native macOS, both "
              "against the Dell reference (earlier investigation)."]
    if derived_r102:
        L += ["", f"Release 1.0.2 on the MacBook: the arm64 analysis container has {derived_r102['metric_difference_reduction_percent']}% fewer "
              f"metric differences and {derived_r102['final_prediction_difference_reduction_percent']}% fewer changed final predictions "
              "than native macOS, both against the Dell reference."]
    L += ["", "Repeatability (same environment twice): " + ("every repeat is the same." if not repeat_failed else f"FAILED for {', '.join(repeat_failed)}.")]
    if invalid:
        L += ["", f"Invalid or incomplete comparisons: {', '.join(invalid)}."]
    L += ["", "Changed final predictions are counted on the stable keys of each prediction file. Agreement means the same "
          "prediction, not a correct one."]
    (out / "SUMMARY.md").write_text("\n".join(L) + "\n")
    print("summary:", out / "SUMMARY.md")
    if invalid:
        print("invalid or incomplete comparisons:", ", ".join(invalid))
        return 4
    if repeat_failed:
        print("repeatability check failed:", ", ".join(repeat_failed))
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
