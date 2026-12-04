"""Count values that are not bit-identical (tolerance 0) between two result trees, for JSON numbers and CSV float columns."""
import json, math, sys
from pathlib import Path
import numpy as np
import pandas as pd

A, B = Path(sys.argv[1]), Path(sys.argv[2])
SKIP = ("train_s", "predict_us", "minutes", "started_at", "compared_at", "split_manifest_sha256", "time_s")
tot = nz = 0; maxrel = 0.0


def walk(a, b):
    global tot, nz, maxrel
    if isinstance(a, dict):
        for k in a:
            if any(s in k for s in SKIP) or k not in b: continue
            walk(a[k], b[k])
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for x, y in zip(a, b): walk(x, y)
    elif isinstance(a, float) and isinstance(b, float):
        tot += 1
        if not (a == b or (math.isnan(a) and math.isnan(b))):
            nz += 1; maxrel = max(maxrel, abs(a - b) / max(abs(a), abs(b)))


for e in ["original_to_external", "external_within_dataset", "combined_training", "domain_generalization", "open_set", "feature_ablation", "robustness"]:
    for p in (A / e).glob("*"):
        q = B / e / p.name
        if p.suffix == ".json" and p.name != "run_record.json":
            walk(json.loads(p.read_text()), json.loads(q.read_text()))
        elif p.name.endswith((".csv", ".csv.gz")):
            x, y = pd.read_csv(p, low_memory=False), pd.read_csv(q, low_memory=False)
            for c in x.columns:
                if any(s in c for s in SKIP) or not pd.api.types.is_float_dtype(x[c]): continue
                u, v = x[c].to_numpy(), y[c].to_numpy(); ok = (u == v) | (np.isnan(u) & np.isnan(v))
                tot += len(u); nz += int((~ok).sum())
                if (~ok).any(): maxrel = max(maxrel, float(np.max(np.abs(u[~ok] - v[~ok]) / np.maximum(np.abs(u[~ok]), np.abs(v[~ok])))))
print(json.dumps({"float_values": tot, "not_bit_identical": nz, "max_relative_difference": maxrel}))
