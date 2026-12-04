"""Compare two complete result trees (repeated native runs, or native vs Docker).

Exact equality for predictions, labels, split manifests and every non-float value; a predefined relative tolerance of 1e-9 (absolute
1e-12) for floating-point metrics, the same tolerance as the original project's comparator. Run records, timings, paths and checksum files
are excluded because they describe the run, not the result.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import pandas as pd

from .common import write_json

REL, ABS = 1e-9, 1e-12
SKIP_FILES = {"run_record.json", "CHECKSUMS.sha256", "e0_log.txt", "original_pipeline_run_record.json"}
# run descriptions, not results. split_manifest_sha256 hashes a gzip file whose header holds the write time; the split manifests
# themselves are compared row by row (data splits).
SKIP_KEYS = ("train_s", "predict_us_per_exchange", "minutes", "started_at", "compared_at", "run_record", "elapsed", "time_s", "split_manifest_sha256")


def close(a, b) -> bool:
    if isinstance(a, bool) or isinstance(b, bool) or not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
        return a == b
    if math.isnan(a) and math.isnan(b):
        return True
    return abs(a - b) <= max(ABS, REL * max(abs(a), abs(b)))


def walk(a, b, path, diffs, n):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if any(s in k for s in SKIP_KEYS):
                continue
            if k not in a or k not in b:
                diffs.append(f"{path}/{k}: only in one run"); continue
            walk(a[k], b[k], f"{path}/{k}", diffs, n)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            diffs.append(f"{path}: length {len(a)} vs {len(b)}"); return
        for i, (x, y) in enumerate(zip(a, b)):
            walk(x, y, f"{path}[{i}]", diffs, n)
    else:
        n[0] += 1
        if not close(a, b):
            diffs.append(f"{path}: {a!r} vs {b!r}")


def compare(ra: Path, rb: Path) -> dict:
    out = {"a": str(ra), "b": str(rb), "files": 0, "values": 0, "differences": [], "only_in_a": [], "only_in_b": []}
    def keep(p: Path) -> bool:    # results only: no run records, binary model files, rendered images, text summaries or smoke-test leftovers
        return p.is_file() and p.name not in SKIP_FILES and p.suffix not in (".pkl", ".png", ".pdf", ".md", ".key") and "smoke" not in p.name
    fa = {p.relative_to(ra) for p in ra.rglob("*") if keep(p)}
    fb = {p.relative_to(rb) for p in rb.rglob("*") if keep(p)}
    out["only_in_a"], out["only_in_b"] = sorted(map(str, fa - fb)), sorted(map(str, fb - fa))
    n = [0]
    for rel in sorted(fa & fb):
        out["files"] += 1
        a, b = ra / rel, rb / rel
        if rel.suffix == ".json":
            walk(json.loads(a.read_text()), json.loads(b.read_text()), str(rel), out["differences"], n)
        elif rel.name.endswith((".csv", ".csv.gz")):
            x, y = pd.read_csv(a, low_memory=False), pd.read_csv(b, low_memory=False)
            if list(x.columns) != list(y.columns) or len(x) != len(y):
                out["differences"].append(f"{rel}: shape/columns differ"); continue
            for c in x.columns:
                if any(s in c for s in SKIP_KEYS):           # timing columns describe the run, not the result
                    continue
                n[0] += len(x)
                if pd.api.types.is_float_dtype(x[c]) and pd.api.types.is_float_dtype(y[c]):
                    u, v = x[c].to_numpy(), y[c].to_numpy()
                    bad = ~((abs(u - v) <= pd.Series(abs(u)).combine(pd.Series(abs(v)), max).to_numpy() * REL + ABS) | (pd.isna(u) & pd.isna(v)))
                else:                    # missing on both sides counts as equal (pandas 3 string columns compare NaN != NaN)
                    u = x[c].astype(object).where(x[c].notna(), "<missing>").astype(str).to_numpy()
                    v = y[c].astype(object).where(y[c].notna(), "<missing>").astype(str).to_numpy()
                    bad = u != v
                if bad.any():
                    out["differences"].append(f"{rel}:{c}: {int(bad.sum())} rows differ")
        else:
            n[0] += 1
            if a.read_bytes() != b.read_bytes():
                out["differences"].append(f"{rel}: bytes differ")
    out["values"] = n[0]
    out["identical_within_tolerance"] = not out["differences"] and not out["only_in_a"] and not out["only_in_b"]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("a"); ap.add_argument("b"); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = compare(Path(a.a), Path(a.b))
    write_json(Path(a.out), {**res, "tolerance": {"relative": REL, "absolute": ABS}, "differences_listed": res["differences"][:500]})
    print(f"[compare] {res['files']} files, {res['values']:,} values, {len(res['differences'])} differences, only-in-a {len(res['only_in_a'])}, "
          f"only-in-b {len(res['only_in_b'])} -> {'IDENTICAL' if res['identical_within_tolerance'] else 'DIFFERENT'}")
    for d in res["differences"][:20]:
        print("   ", d)
    sys.exit(0 if res["identical_within_tolerance"] else 3)


if __name__ == "__main__":
    main()
