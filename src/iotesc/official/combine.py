"""Put new test runs next to the released development runs."""
from __future__ import annotations

import argparse
import json

import pandas as pd

from ..dataset.common import ROOT

DEV = ("dev1", "dev2")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--official", default="datasets/IoT-AI-Escalation-Dataset-v1.0")
    ap.add_argument("--new", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    off, new, out = ROOT / a.official, ROOT / a.new, ROOT / a.out
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty")
    if out.resolve().is_relative_to(off.resolve()) or out.resolve().is_relative_to(new.resolve()):
        raise SystemExit("the combined data is written next to its inputs, never inside them")
    em_o = json.loads((off / "manifests/experiment_manifest.json").read_text())
    em_n = json.loads((new / "manifests/experiment_manifest.json").read_text())
    if set(em_n["split_roles"].values()) != {"test"}:
        raise SystemExit("the new dataset must hold test runs only")
    dev_runs = {r for e in DEV for r in em_o["experiments"][e]}
    clash = dev_runs & {r for rs in em_n["experiments"].values() for r in rs}
    if clash:
        raise SystemExit(f"run names used twice: {sorted(clash)}")
    counts = {}
    for sub in ("data", "ml_ready", "ml_ready/splits"):
        (out / sub).mkdir(parents=True, exist_ok=True)
        for p in sorted((new / sub).glob("*.csv")):
            x = pd.read_csv(off / sub / p.name, low_memory=False, dtype=str, keep_default_na=False)
            y = pd.read_csv(p, low_memory=False, dtype=str, keep_default_na=False)
            if list(x.columns) != list(y.columns):
                raise SystemExit(f"{sub}/{p.name}: columns differ between the official and the new dataset")
            if "run_id" in x:
                x = x[x.run_id.isin(dev_runs)]
                z = pd.concat([x, y], ignore_index=True)
            else:                                   # static tables (topology, endpoints): must be the same
                z = pd.concat([x, y], ignore_index=True).drop_duplicates()
            z.to_csv(out / sub / p.name, index=False, lineterminator="\n")
            counts[f"{sub}/{p.name}"] = {"official_dev_rows": len(x), "new_rows": len(y), "rows": len(z)}
    (out / "manifests").mkdir(exist_ok=True)
    rm_o = [r for r in json.loads((off / "manifests/run_manifest.json").read_text()) if r["run_id"] in dev_runs]
    rm_n = json.loads((new / "manifests/run_manifest.json").read_text())
    (out / "manifests/run_manifest.json").write_text(json.dumps(rm_n + rm_o, indent=1) + "\n")    # new runs first: eval_auth reads the first entry
    em = {"experiments": {**{e: em_o["experiments"][e] for e in DEV}, **em_n["experiments"]}, "split_roles": {**{e: em_o["split_roles"][e] for e in DEV}, **em_n["split_roles"]},
          "heldout": em_o["heldout"], "heldout_agents": em_o["heldout_agents"]}
    (out / "manifests/experiment_manifest.json").write_text(json.dumps(em, indent=1) + "\n")
    dm = json.loads((new / "manifests/dataset_manifest.json").read_text())
    dm["combined_from"] = {"official_development_runs": a.official, "new_test_runs": a.new}
    (out / "manifests/dataset_manifest.json").write_text(json.dumps(dm, indent=1) + "\n")
    (out / "raw_evidence").mkdir(exist_ok=True)
    (out / "raw_evidence/logs").symlink_to((new / "raw_evidence/logs").resolve())
    (out / "raw_evidence/pcap").mkdir()                                       # eval_auth measures pcap storage; the new captures stay in place
    (out / "combine_report.json").write_text(json.dumps({"tables": counts, "development_runs": sorted(dev_runs), "test_runs": [r["run_id"] for r in rm_n]}, indent=1) + "\n")
    print(f"combined {len(counts)} tables: {len(dev_runs)} released development runs + {len(rm_n)} new test runs -> {a.out}")


if __name__ == "__main__":
    main()
