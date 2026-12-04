"""Record where and how a reproduction ran, so two outputs can be compared knowing what was different."""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import platform
import subprocess
import sys
from importlib import metadata
from pathlib import Path
from typing import Any

from ..common.paths import ROOT

DATASET_MANIFEST = "datasets/IoT-AI-Escalation-Dataset-v1.0/manifests/checksums.sha256"
CONFIG = "configs/evaluation/official_v1.yaml"
PACKAGES = ("numpy", "scipy", "scikit-learn", "pandas", "joblib", "threadpoolctl", "matplotlib", "pyyaml")
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS",
               "BLIS_NUM_THREADS", "LOKY_MAX_CPU_COUNT", "PYTHONHASHSEED")


def now() -> str:
    return dt.datetime.now(dt.UTC).isoformat(timespec="seconds")


def sha(p: Path) -> str | None:
    if not p.is_file():
        return None
    return hashlib.sha256(p.read_bytes()).hexdigest()


def cpu_name() -> str | None:
    try:
        if sys.platform == "darwin":
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, timeout=5).stdout.strip() or None
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith(("model name", "Model")):
                return line.split(":", 1)[1].strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return platform.processor() or None


def operating_system() -> dict[str, Any]:
    d: dict[str, Any] = {"system": platform.system(), "release": platform.release(), "platform": platform.platform()}
    if sys.platform == "darwin":
        d["macos"] = platform.mac_ver()[0]
    try:
        d["wsl2"] = "microsoft" in Path("/proc/version").read_text().lower()
    except OSError:
        d["wsl2"] = False
    os_release = Path("/etc/os-release")
    if os_release.is_file():
        d["distribution"] = dict(x.split("=", 1) for x in os_release.read_text().splitlines() if "=" in x).get("PRETTY_NAME", "").strip('"')
    return d


RUNTIME = "runtime inspection (threadpoolctl, libraries loaded in this process)"
BUILD = "build configuration (numpy/scipy show_config)"
VENDORS = {"accelerate": "Apple Accelerate", "scipy-openblas": "OpenBLAS", "openblas": "OpenBLAS", "mkl": "Intel MKL", "blis": "BLIS"}


def _threadpool_info() -> list[dict]:
    import scipy.linalg  # noqa: F401   (loads LAPACK)
    import sklearn.ensemble  # noqa: F401   (loads OpenMP)
    from threadpoolctl import threadpool_info
    return threadpool_info()


def _show_configs() -> dict[str, Any]:
    import numpy
    import scipy
    return {"numpy": lambda: numpy.show_config(mode="dicts"), "scipy": lambda: scipy.show_config(mode="dicts")}


def runtime_libraries(info=_threadpool_info) -> dict[str, Any]:
    """What threadpoolctl sees loaded. An empty BLAS list is kept as it is: it means "not reported", not "none"."""
    try:
        x = info()
    except Exception as e:  # noqa: BLE001   (a real failure: record it, do not guess)
        return {"source": RUNTIME, "status": f"failed: {type(e).__name__}: {e}", "blas_lapack": None, "openmp": None}
    blas = [{k: i.get(k) for k in ("internal_api", "version", "num_threads", "threading_layer", "architecture")}
            | {"library": Path(i.get("filepath", "")).name} for i in x if i.get("user_api") == "blas"]
    omp = [{"internal_api": i.get("internal_api"), "num_threads": i.get("num_threads"), "library": Path(i.get("filepath", "")).name}
           for i in x if i.get("user_api") == "openmp"]
    return {"source": RUNTIME, "status": "detected" if blas else "no BLAS/LAPACK library reported", "blas_lapack": blas, "openmp": omp}


def build_libraries(configs=None) -> dict[str, Any]:
    """BLAS and LAPACK named in the numpy and scipy build configuration, exactly as they report them."""
    out: dict[str, Any] = {"source": BUILD}
    try:
        configs = _show_configs() if configs is None else configs
    except Exception as e:  # noqa: BLE001
        return out | {"status": f"failed: {type(e).__name__}: {e}"}
    for pkg, get in configs.items():
        try:
            deps = (get() or {}).get("Build Dependencies", {})
            out[pkg] = {k: {f: deps[k].get(f, "unknown") for f in ("name", "version", "found", "detection method")}
                        for k in ("blas", "lapack") if isinstance(deps.get(k), dict)}
            if not out[pkg]:
                out[pkg] = "not reported"
        except Exception as e:  # noqa: BLE001   (older versions have no dict mode)
            out[pkg] = f"failed: {type(e).__name__}: {e}"
    ok = [p for p in configs if isinstance(out.get(p), dict)]
    out["status"] = "read" if len(ok) == len(configs) else ("partly read" if ok else "not available")
    return out


def blas_summary(runtime: dict, build: dict) -> dict[str, Any]:
    """One line on which BLAS is used and where that comes from."""
    blas = runtime.get("blas_lapack") or []
    if blas:
        names = sorted({VENDORS.get(str(b.get("internal_api")).lower(), str(b.get("internal_api"))) for b in blas})
        return {"library": ", ".join(names), "source": RUNTIME, "threads": [b.get("num_threads") for b in blas]}
    names = sorted({VENDORS.get(str(d.get("name")).lower(), str(d.get("name"))) for pkg in ("numpy", "scipy")
                    if isinstance(build.get(pkg), dict) for d in build[pkg].values() if d.get("name") not in (None, "unknown")})
    if names:
        return {"library": ", ".join(names), "source": BUILD, "threads": "unknown (not reported at runtime)"}
    return {"library": "unknown", "source": None, "threads": "unknown"}


def numeric_libraries(info=_threadpool_info, configs=None) -> dict[str, Any]:
    rt, bd = runtime_libraries(info), build_libraries(configs)
    out = {"blas_lapack": rt["blas_lapack"], "openmp": rt["openmp"], "numeric_runtime": rt, "numeric_build": bd,
           "blas": blas_summary(rt, bd),
           # kept for the records written before this change (comparison reports read these two keys)
           "numpy_build": {k: {"name": v["name"], "version": v["version"]} for k, v in bd["numpy"].items()} if isinstance(bd.get("numpy"), dict)
           else bd.get("numpy", bd["status"])}
    errors = [f"runtime: {rt['status']}"] * rt["status"].startswith("failed") + [f"build: {bd['status']}"] * (bd["status"] != "read")
    if errors:
        out["error"] = "; ".join(errors)
    return out


def docker() -> dict[str, Any] | None:
    if not Path("/.dockerenv").exists() and not os.environ.get("IOTESC_IMAGE"):
        return None
    return {"in_container": Path("/.dockerenv").exists(), "image": os.environ.get("IOTESC_IMAGE"), "image_id": os.environ.get("IOTESC_IMAGE_ID")}


def environment() -> dict[str, Any]:
    versions = {}
    for p in PACKAGES:
        try:
            versions[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            versions[p] = None
    libs = numeric_libraries()
    return {
        "os": operating_system(), "machine": platform.machine(), "cpu": cpu_name(), "cpu_count": os.cpu_count(),
        "python": platform.python_version(), "python_implementation": platform.python_implementation(),
        "packages": versions, "uv_lock_sha256": sha(ROOT / "uv.lock"),
        "blas_lapack": libs["blas_lapack"], "openmp": libs["openmp"], "blas": libs["blas"],
        "numeric_runtime": libs["numeric_runtime"], "numeric_build": libs["numeric_build"], "numpy_build": libs["numpy_build"],
        **({"numeric_libraries_error": libs["error"]} if "error" in libs else {}),
        "threads": {v: os.environ.get(v) for v in THREAD_VARS},
        "docker_image": docker(),
        "dataset_manifest_sha256": sha(ROOT / DATASET_MANIFEST), "config_sha256": {CONFIG: sha(ROOT / CONFIG)},
        "project_root": str(ROOT),
    }


def comparisons_in(d: Path) -> list[dict[str, Any]]:
    """The comparison reports in the output folder."""
    rows = []
    for p in sorted(d.glob("comparison_vs_*.json")):
        try:
            s = json.loads(p.read_text())
            rows.append({"report": p.name, "reference": s.get("reference"), "result": s.get("result"),
                         "metric_differences": s.get("metric_differences"), "final_prediction_differences": s.get("final_prediction_differences"),
                         "prediction_score_differences": s.get("prediction_score_differences"), "failures": len(s.get("failures") or [])})
        except (OSError, ValueError) as e:
            rows.append({"report": p.name, "result": f"unreadable: {e}"})
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["start", "finish", "show"])
    ap.add_argument("--out")
    ap.add_argument("--command")
    ap.add_argument("--reference")
    ap.add_argument("--exit", type=int)
    a = ap.parse_args(argv)
    if a.action == "show":
        env = environment() | {"recorded_at": now()}
        text = json.dumps(env, indent=1) + "\n"
        if a.out:
            p = ROOT / a.out
            p.parent.mkdir(parents=True, exist_ok=True)
            with open(p, "x") as fh:           # a new file every time
                fh.write(text)
            print(p)
        else:
            print(text, end="")
        return 0
    if not a.out:
        raise SystemExit("--out is needed")
    rec = ROOT / a.out / "run_record.json"
    if a.action == "start":
        rec.parent.mkdir(parents=True, exist_ok=True)
        with open(rec, "x") as fh:
            fh.write(json.dumps({"command": a.command, "comparison_reference": a.reference, "started_at": now(), "completed_at": None,
                                 "exit_status": None, **environment()}, indent=1) + "\n")
        return 0
    r = json.loads(rec.read_text())
    r |= {"completed_at": now(), "exit_status": a.exit, "comparisons": comparisons_in(rec.parent)}
    rec.write_text(json.dumps(r, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
