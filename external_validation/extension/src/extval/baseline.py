"""E0: reproduce the original official analysis with the original pipeline, in a writable copy of the read-only baseline.

The baseline itself is never written. The copy gets its own environment from the original uv.lock (original setup script) and runs
`bash scripts/reproduce.sh analysis`, whose own comparator checks all 101,543 values and 646,595 records against results/official.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time

from .common import BASELINE, ROOT, out_dir, run_record, write_json, checksum_dir


def main() -> None:
    od = out_dir("baseline_verification", overwrite=True)
    work = ROOT / "experiments" / "E0_original_copy"
    if work.exists():
        subprocess.run(["chmod", "-R", "u+w", str(work)], check=True)
        shutil.rmtree(work)
    work.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(BASELINE, work, symlinks=True)
    subprocess.run(["chmod", "-R", "u+w", str(work)], check=True)
    ok = subprocess.run(["sha256sum", "-c", "--quiet", "CHECKSUMS.sha256"], cwd=work).returncode == 0
    log = od / "e0_log.txt"
    t0 = time.time()
    with open(log, "w") as fh:
        for step in ("setup", "analysis"):
            fh.write(f"=== reproduce.sh {step}\n"); fh.flush()
            r = subprocess.run(["bash", "scripts/reproduce.sh", step], cwd=work, stdout=fh, stderr=subprocess.STDOUT,
                               env={k: v for k, v in __import__("os").environ.items() if k not in ("IOTESC_ROOT", "PYTHONPATH", "VIRTUAL_ENV")})
            fh.write(f"=== exit {r.returncode}\n"); fh.flush()
            if r.returncode != 0:
                break
    latest = (work / "reproduced/analysis/LATEST").read_text().strip() if (work / "reproduced/analysis/LATEST").exists() else None
    comp = json.loads((work / "reproduced/analysis" / latest / "comparison_vs_results_official.json").read_text()) if latest else {}
    res = {"copy_checksums_ok_before_run": ok, "analysis_run": latest, "minutes": round((time.time() - t0) / 60, 1),
           "comparison": {k: comp.get(k) for k in ("result", "result_meaning", "values_compared", "metric_differences", "prediction_records_aligned",
                                                     "prediction_score_differences", "final_prediction_differences", "differences")}}
    if latest:
        shutil.copy(work / "reproduced/analysis" / latest / "comparison_vs_results_official.json", od / "comparison_vs_results_official.json")
        shutil.copy(work / "reproduced/analysis" / latest / "run_record.json", od / "original_pipeline_run_record.json")
    write_json(od / "metrics.json", res)
    write_json(od / "run_record.json", run_record("baseline (E0)"))
    checksum_dir(od)
    print("[E0]", json.dumps(res["comparison"]))
    sys.exit(0 if comp.get("result") == "same" else 1)


if __name__ == "__main__":
    main()
