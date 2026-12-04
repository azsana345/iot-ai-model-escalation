"""Compare a reproduced result folder with a reference folder."""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..common.paths import ROOT

TIMES = {"train_s", "predict_us_per_exchange", "timing"}
IGNORED_TEXT = {"dataset"}
TOL = 1e-9
PRED_ABS = 1e-12
EXIT_SAME, EXIT_DIFFERENT, EXIT_INVALID, EXIT_USAGE = 0, 3, 4, 2
EXIT_OF = {"same": EXIT_SAME, "DIFFERENT": EXIT_DIFFERENT, "FAILED": EXIT_INVALID}
MEANING = {"same": "complete; everything the same within the tolerance",
           "DIFFERENT": "complete and valid; some values or predictions differ",
           "FAILED": "invalid or incomplete; required files or records are missing, unreadable or duplicated"}
SOURCE = {"templates.json": "recalculated from the official dataset", "sensor.json": "recalculated from the released pcap files",
          "fresh.json": "recalculated from the fresh run set (reproduction_inputs/fresh_gen1)",
          "authorization.json": "recalculated from the official dataset", "detection.json": "recalculated from the official dataset",
          "openset.json": "recalculated from the official dataset", "identification.json": "recalculated from the official dataset",
          "learning_curve.json": "recalculated from the official dataset", "leakage_audit.json": "recalculated from the official dataset",
          "adversarial.json": "recalculated (attack lab, no dataset needed)",
          "reproducibility.json": "needs the regenerated run set (reproduction_inputs/repro1)"}
EXPECTED_UNAVAILABLE = {"reproducibility.json": "not made by analysis; recalculated by: bash scripts/reproduce.sh repro-comparison"}
PRED = {
    "detection_predictions.csv.gz": {"metric": "detection.json", "keys": ["protocol_name", "model", "exchange_id"], "final": ["y_pred"]},
    "identification_predictions.csv.gz": {"metric": "identification.json", "keys": ["model", "exchange_id"], "final": ["y_pred"]},
    "openset_predictions.csv.gz": {"metric": "openset.json", "keys": ["method", "exchange_id"], "final": ["y_pred"]},
    "authorization_decisions.csv.gz": {"metric": "authorization.json", "keys": ["run_id", "event_id"], "final": None},  # None: every decision column
}
AUTH_INFO = {"request_id", "ground_truth", "actual_execution_outcome", "split"}
NUMERIC = {"score", "confidence"}


def num_differs(a: float, b: float, abs_extra: float = 0.0) -> bool:
    if math.isnan(a) or math.isnan(b):
        return not (math.isnan(a) and math.isnan(b))
    if math.isinf(a) or math.isinf(b):
        return a != b
    return abs(a - b) > TOL * max(1.0, abs(a)) + abs_extra


def num_differs_vec(a: np.ndarray, b: np.ndarray, abs_extra: float = 0.0) -> np.ndarray:
    na, nb = np.isnan(a), np.isnan(b)
    inf = np.isinf(a) | np.isinf(b)
    with np.errstate(invalid="ignore"):
        finite = np.abs(a - b) > TOL * np.maximum(1.0, np.abs(a)) + abs_extra
    return np.where(na | nb, na != nb, np.where(inf, a != b, finite))


def rel(a: float, b: float) -> float | None:
    if any(map(math.isnan, (a, b))) or any(map(math.isinf, (a, b))):
        return None
    return abs(a - b) / abs(a) if a else (0.0 if a == b else None)


def is_num(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def context(path: str) -> tuple[str, str]:
    """Protocol and model of a metric path, when the path names them."""
    s = path.split("/")
    after = lambda k: s[s.index(k) + 1].split("[")[0] if k in s and s.index(k) + 1 < len(s) else ""  # noqa: E731
    model = after("models") or after("methods")
    if not model and s[0] == "identification":
        model = after("results")
    return after("protocols"), model


def walk(a: Any, b: Any, path: str, out: list[dict]) -> int:
    """Number of compared values; every difference is appended to out."""
    def add(kind, ref, new, ad=None, rd=None):
        p, m = context(path)
        out.append({"path": path, "kind": kind, "reference": ref, "reproduced": new, "abs_diff": ad, "rel_diff": rd, "protocol": p, "model": m})
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) - set(b), key=str):
            if k not in TIMES:
                out.append({"path": f"{path}/{k}", "kind": "missing in reproduction", "reference": _short(a[k]), "reproduced": None,
                            "abs_diff": None, "rel_diff": None, "protocol": context(path)[0], "model": context(path)[1]})
        for k in sorted(set(b) - set(a), key=str):
            if k not in TIMES:
                out.append({"path": f"{path}/{k}", "kind": "not in reference", "reference": None, "reproduced": _short(b[k]),
                            "abs_diff": None, "rel_diff": None, "protocol": context(path)[0], "model": context(path)[1]})
        return sum(walk(a[k], b[k], f"{path}/{k}", out) for k in a if k in b and k not in TIMES)
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            add("length differs", len(a), len(b))
        return sum(walk(x, y, f"{path}[{i}]", out) for i, (x, y) in enumerate(zip(a, b, strict=False)))
    if is_num(a) and is_num(b):
        fa, fb = float(a), float(b)
        if num_differs(fa, fb):
            add("value", a, b, None if math.isnan(fa - fb) else abs(fa - fb), rel(fa, fb))
        return 1
    if type(a) is not type(b) and not (is_num(a) and is_num(b)):
        add("type differs", _short(a), _short(b))
        return 1
    if a != b and path.rsplit("/", 1)[-1] not in IGNORED_TEXT:
        add("value", a, b)
    return 1


def _short(x: Any) -> Any:
    return x if not isinstance(x, (dict, list)) else f"<{type(x).__name__} of {len(x)}>"


def load_json(p: Path) -> Any:
    return json.loads(p.read_text())        # Python's json reads NaN and Infinity as floats


def read_pred(p: Path) -> pd.DataFrame:
    return pd.read_csv(p, dtype=str, keep_default_na=False)


def to_float(s: pd.Series) -> np.ndarray:
    return np.array([float(v) if v != "" else math.nan for v in s], dtype=float)


def compare_predictions(ref: Path, new: Path, spec: dict) -> tuple[dict, list[dict]]:
    x, y = read_pred(ref), read_pred(new)
    keys = spec["keys"]
    res: dict[str, Any] = {"reference_records": len(x), "reproduced_records": len(y), "problems": []}
    rows: list[dict] = []
    if list(x.columns) != list(y.columns):
        res["problems"].append(f"columns differ: missing {sorted(set(x.columns) - set(y.columns))}, "
                               f"unexpected {sorted(set(y.columns) - set(x.columns))}")
    if not set(keys) <= set(x.columns) & set(y.columns):
        res["problems"].append(f"key columns {keys} missing")
        res["status"] = "FAILED"
        return res, rows
    final = spec["final"] or [c for c in x.columns if c not in keys and c not in AUTH_INFO]
    dx, dy = int(x.duplicated(keys).sum()), int(y.duplicated(keys).sum())
    if dx or dy:
        res["problems"].append(f"duplicated keys: {dx} in reference, {dy} in reproduction")
    x, y = x.drop_duplicates(keys, keep=False), y.drop_duplicates(keys, keep=False)
    m = x.merge(y, on=keys, how="outer", suffixes=("@ref", "@new"), indicator=True)
    res["missing_in_reproduction"] = int((m["_merge"] == "left_only").sum())
    res["unexpected_in_reproduction"] = int((m["_merge"] == "right_only").sum())
    if res["missing_in_reproduction"] or res["unexpected_in_reproduction"]:
        res["problems"].append(f"{res['missing_in_reproduction']} records missing, {res['unexpected_in_reproduction']} unexpected")
    b = m[m["_merge"] == "both"].reset_index(drop=True)
    res["aligned_records"] = len(b)
    shared = [c for c in x.columns if c not in keys and c in y.columns]
    score_diff, label_diff, score_by, score_max = {}, {}, {}, {}
    group = [k for k in keys if k not in ("exchange_id", "event_id", "run_id")]
    final_changed = np.zeros(len(b), dtype=bool)
    any_diff = np.zeros(len(b), dtype=bool)
    for c in shared:
        r, n = b[f"{c}@ref"], b[f"{c}@new"]
        if c in NUMERIC:
            fr, fn = to_float(r), to_float(n)
            d = num_differs_vec(fr, fn, PRED_ABS)
            score_diff[c] = int(d.sum())
            if d.any():
                gap = np.abs(fr - fn)[d & np.isfinite(fr) & np.isfinite(fn)]
                score_max[c] = float(gap.max()) if gap.size else None
                if group:
                    score_by[c] = {" / ".join(map(str, k if isinstance(k, tuple) else (k,))): int(v) for k, v in b[d].groupby(group).size().items()}
        else:
            d = (r != n).to_numpy()
            label_diff[c] = int(d.sum())
            if c in final:
                final_changed |= d
        any_diff |= d
    res["score_differences"] = score_diff
    res["score_max_abs_difference"] = score_max
    res["score_differences_by"] = score_by
    res["label_differences"] = label_diff
    res["final_prediction_differences"] = int(final_changed.sum())
    res["final_columns"] = final
    res["prediction_agreement_percent"] = round(100 * (1 - final_changed.sum() / len(b)), 6) if len(b) else None
    if group and final_changed.any():
        res["final_differences_by"] = {" / ".join(map(str, k if isinstance(k, tuple) else (k,))): int(v)
                                       for k, v in b[final_changed].groupby(group).size().items()}
    for i in np.flatnonzero(any_diff):
        row = {k: b.at[i, k] for k in keys}
        for c in shared:
            if b.at[i, f"{c}@ref"] != b.at[i, f"{c}@new"]:
                rows.append({**row, "column": c, "reference": b.at[i, f"{c}@ref"], "reproduced": b.at[i, f"{c}@new"],
                             "final": c in final})
    bad = res["problems"] or res["final_prediction_differences"] or any(score_diff.values()) or any(label_diff.values())
    res["status"] = "FAILED" if res["problems"] else ("DIFFERENT" if bad else "same")
    return res, rows


def environment_of(d: Path, given: str | None) -> Any:
    rec = d / "run_record.json"
    if rec.is_file():
        r = json.loads(rec.read_text())
        return {"source": "run_record.json", **{k: r.get(k) for k in ("os", "machine", "python", "blas_lapack", "openmp", "threads", "docker_image")}}
    return given or "not recorded"


def unique(base: Path) -> Path:
    if not base.with_suffix(".json").exists():
        return base
    i = 2
    while base.with_name(f"{base.name}_{i}").with_suffix(".json").exists():
        i += 1
    return base.with_name(f"{base.name}_{i}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("reference")
    ap.add_argument("reproduced")
    ap.add_argument("--only", nargs="*", help="metric files to compare (their prediction files are compared as well)")
    ap.add_argument("--label", help="short name of the reference in the report file name (default: from its path)")
    ap.add_argument("--out-dir", help="where the reports go (default: the reproduced folder)")
    ap.add_argument("--environment", help="describes where the reproduction ran, when it has no run_record.json")
    a = ap.parse_args(argv)
    A, B = (ROOT / a.reference).resolve(), (ROOT / a.reproduced).resolve()
    OUT = (ROOT / a.out_dir).resolve() if a.out_dir else B
    for p, what in ((A, "reference"), (B, "reproduced")):
        if not p.is_dir():
            raise SystemExit(f"{what} folder not found: {p}")
    protected = [A, (ROOT / "results/official").resolve(), (ROOT / "datasets/IoT-AI-Escalation-Dataset-v1.0").resolve()]
    if any(OUT == q or OUT.is_relative_to(q) for q in protected):
        raise SystemExit(f"refusing to write the comparison into {OUT}: it is the reference or a protected folder")
    md = lambda x: x / "metrics" if (x / "metrics").is_dir() else x  # noqa: E731   (supplementary results have no metrics/ folder)

    files: dict[str, dict] = {}
    discrepancies: list[dict] = []
    total = metric_diff = 0
    failures: list[str] = []
    names = sorted(p.name for p in md(A).glob("*.json"))
    if a.only:
        unknown = sorted(set(a.only) - set(names))
        if unknown:
            raise SystemExit(f"--only names files the reference does not have: {unknown}")
        names = [n for n in names if n in a.only]
    for name in names:
        src = SOURCE.get(name, "unknown")
        q = md(B) / name
        if not q.exists():
            if name in EXPECTED_UNAVAILABLE:
                files[name] = {"source": src, "status": "not reproduced (expected)", "note": EXPECTED_UNAVAILABLE[name]}
            else:
                files[name] = {"source": src, "status": "FAILED: file not produced"}
                failures.append(f"{name} missing")
            continue
        try:
            d: list[dict] = []
            n = walk(load_json(md(A) / name), load_json(q), Path(name).stem, d)
        except json.JSONDecodeError as e:
            files[name] = {"source": src, "status": f"FAILED: unreadable ({e})"}
            failures.append(f"{name} unreadable")
            continue
        for x in d:
            x["file"] = name
        total += n
        metric_diff += len(d)
        discrepancies += d
        files[name] = {"source": src, "values": n, "differences": len(d), "status": "same" if not d else "DIFFERENT"}
    extra = sorted(p.name for p in md(B).glob("*.json") if not (md(A) / p.name).exists() and not p.name.startswith(("comparison_", "REPRODUCTION_STATUS", "run_record")))

    preds: dict[str, dict] = {}
    pred_rows: list[dict] = []
    wanted = [f for f, s in PRED.items() if s["metric"] in names and (A / "predictions" / f).exists()]
    for f in wanted:
        q = B / "predictions" / f
        if not q.exists():
            preds[f] = {"status": "FAILED: file not produced"}
            failures.append(f"{f} missing")
            continue
        r, rows = compare_predictions(A / "predictions" / f, q, PRED[f])
        preds[f] = r
        pred_rows += [{"file": f, **x} for x in rows]
        failures += [f"{f}: {p}" for p in r["problems"]]

    score_n = sum(sum(r.get("score_differences", {}).values()) for r in preds.values())
    final_n = sum(r.get("final_prediction_differences", 0) for r in preds.values())
    aligned = sum(r.get("aligned_records", 0) for r in preds.values())
    other_labels = sum(v for r in preds.values() for c, v in r.get("label_differences", {}).items() if c not in (r.get("final_columns") or []))
    result = "FAILED" if failures else ("same" if not (metric_diff or score_n or final_n or other_labels) else "DIFFERENT")
    status = {
        "reference": a.reference, "reproduced": a.reproduced, "compared_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "environment": environment_of(B, a.environment),
        "tolerance": {"relative": TOL, "absolute_floor": 1.0, "rule": "|ref-new| <= 1e-9*max(1,|ref|) (+1e-12 for prediction scores)"},
        "result": result, "result_meaning": MEANING[result], "exit_status": EXIT_OF[result], "files": files, "unexpected_metric_files": extra, "predictions": preds,
        "values_compared": total, "metric_differences": metric_diff,
        "prediction_records_aligned": aligned, "prediction_score_differences": score_n,
        "final_prediction_differences": final_n, "other_label_differences": other_labels,
        "prediction_agreement_percent": round(100 * (1 - final_n / aligned), 6) if aligned else None,
        "failures": failures,
        "differences": metric_diff + score_n + final_n + other_labels + len(failures),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    label = a.label or re.sub(r"[^A-Za-z0-9]+", "_", a.reference.strip("/")).strip("_")
    base = unique(OUT / ("comparison_vs_" + label + ("_" + "_".join(Path(x).stem for x in a.only) if a.only else "")))
    with open(base.with_suffix(".json"), "x") as fh:          # "x": never overwrite a report
        fh.write(json.dumps(status, indent=1, default=str) + "\n")
    cols = ["file", "path", "kind", "protocol", "model", "reference", "reproduced", "abs_diff", "rel_diff"]
    with open(base.with_name(base.name + "_discrepancies.csv"), "x", newline="") as fh:
        w = csv.DictWriter(fh, cols)
        w.writeheader()
        w.writerows(discrepancies)
    if pred_rows:
        pc = sorted({k for r in pred_rows for k in r}, key=lambda k: (k != "file", k))
        with open(base.with_name(base.name + "_prediction_differences.csv"), "x", newline="") as fh:
            w = csv.DictWriter(fh, pc)
            w.writeheader()
            w.writerows(pred_rows)
    with open(base.with_suffix(".md"), "x") as fh:
        fh.write(report_md(status, discrepancies))

    for name, s in files.items():
        print(f"{name}: {s['status']}" + (f", {s['values']} values, {s['differences']} differences" if "values" in s else ""))
    for f, r in preds.items():
        if "aligned_records" in r:
            print(f"{f}: {r['aligned_records']} records, {sum(r['score_differences'].values())} score differences, "
                  f"{r['final_prediction_differences']} final predictions changed ({r['prediction_agreement_percent']}% agree)")
        else:
            print(f"{f}: {r['status']}")
    for x in failures:
        print("  FAILED:", x)
    print(f"{total} values compared, {metric_diff} metric differences; {final_n} final predictions changed of {aligned}; "
          f"{score_n} score differences; result {result} ({MEANING[result]})")
    print("report:", base.with_suffix(".md"))
    return EXIT_OF[result]


def cli() -> int:
    """The command line: a refusal or a missing folder is an exit status of its own (2), never the same as "different"."""
    try:
        return main()
    except SystemExit as e:
        if isinstance(e.code, str):
            print(e.code, file=sys.stderr)
            return EXIT_USAGE
        return EXIT_USAGE if e.code is None else int(e.code)


def report_md(s: dict, disc: list[dict]) -> str:
    env = s["environment"]
    L = [f"# Comparison with {s['reference']}", "",
         f"* reproduction: `{s['reproduced']}`", f"* environment: {json.dumps(env) if isinstance(env, dict) else env}",
         f"* compared at {s['compared_at']}; tolerance {s['tolerance']['rule']}", f"* result: **{s['result']}** ({s['result_meaning']}; exit status {s['exit_status']})", "",
         "## Metric files", "", "| File | Source | Values | Differences | Status |", "|---|---|---:|---:|---|"]
    for n, x in s["files"].items():
        L.append(f"| {n} | {x['source']} | {x.get('values', '')} | {x.get('differences', '')} | {x['status']} |")
    L += ["", f"{s['values_compared']} values compared, {s['metric_differences']} differences.", ""]
    if s["predictions"]:
        L += ["## Predictions (aligned on stable keys)", "",
              "| File | Records | Missing | Unexpected | Score differences | Final predictions changed | Agreement |",
              "|---|---:|---:|---:|---:|---:|---:|"]
        for f, r in s["predictions"].items():
            if "aligned_records" in r:
                L.append(f"| {f} | {r['aligned_records']} | {r['missing_in_reproduction']} | {r['unexpected_in_reproduction']} | "
                         f"{sum(r['score_differences'].values())} | {r['final_prediction_differences']} | {r['prediction_agreement_percent']}% |")
            else:
                L.append(f"| {f} | | | | | {r['status']} | |")
        L += ["", "Agreement is the share of records whose final prediction is the same in both runs. It is not classification "
              "accuracy: both runs can be wrong in the same way.", ""]
        for f, r in s["predictions"].items():
            if r.get("final_differences_by"):
                L += [f"Changed final predictions in {f}: " + ", ".join(f"{k} {v}" for k, v in r["final_differences_by"].items()), ""]
    if s["failures"]:
        L += ["## Failures", ""] + [f"* {x}" for x in s["failures"]] + [""]
    if disc:
        L += ["## Metric differences (first 100; all of them are in the _discrepancies.csv file)", "",
              "| File | Path | Protocol | Model | Reference | Reproduced | Abs. difference | Rel. difference |", "|---|---|---|---|---:|---:|---:|---:|"]
        for x in disc[:100]:
            L.append(f"| {x['file']} | `{x['path']}` | {x['protocol']} | {x['model']} | {x['reference']} | {x['reproduced']} | "
                     f"{'' if x['abs_diff'] is None else f'{x['abs_diff']:.3g}'} | {'' if x['rel_diff'] is None else f'{x['rel_diff']:.3g}'} |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    raise SystemExit(cli())
