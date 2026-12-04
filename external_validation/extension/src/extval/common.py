"""Paths, configuration and small helpers shared by the extension. Nothing here writes into the original baseline."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(os.environ.get("EXT_ROOT", Path(__file__).resolve().parents[3]))
BASELINE = Path(os.environ.get("EXT_BASELINE", ROOT / "original_baseline" / "IOT project for Reproducing-Sana Azizi"))
EXTERNAL = ROOT / "datasets" / "external" / "AI-Traffic-Analysis"
# where derived external data (intermediate/harmonized/processed/splits) is written and read; the raw archives always come from EXTERNAL/raw
DATA_OUT = Path(os.environ["EXT_DATA_OUT"]) if os.environ.get("EXT_DATA_OUT") else EXTERNAL
RESULTS = Path(os.environ.get("EXT_RESULTS", ROOT / "results"))
CONFIG = ROOT / "extension" / "configs" / "extension_v1.yaml"
ORIG_DS = BASELINE / "datasets" / "IoT-AI-Escalation-Dataset-v1.0"
ORIG_CFG = BASELINE / "configs" / "evaluation" / "official_v1.yaml"


def load_cfg() -> dict[str, Any]:
    return yaml.safe_load(CONFIG.read_text())


def load_orig_cfg() -> dict[str, Any]:
    return yaml.safe_load(ORIG_CFG.read_text())


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def guard(path: Path) -> Path:
    """Refuse any output inside the original baseline or the raw external archives."""
    p = path.resolve()
    for forbidden in (BASELINE.resolve(), (EXTERNAL / "raw").resolve()):
        if p == forbidden or forbidden in p.parents:
            raise SystemExit(f"refusing to write into {forbidden}")
    return path


def out_dir(name: str, overwrite: bool = False) -> Path:
    d = guard(RESULTS / name)
    if d.exists() and any(d.iterdir()) and not overwrite and not os.environ.get("EXT_OVERWRITE"):
        raise SystemExit(f"{d} already has results; set EXT_OVERWRITE=1 to replace them")
    d.mkdir(parents=True, exist_ok=True)
    return d


def write_json(p: Path, obj: Any) -> None:
    guard(p).write_text(json.dumps(obj, indent=1, sort_keys=False, default=_default) + "\n")


def _default(o: Any) -> Any:
    try:
        import numpy as np
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
    except ImportError:
        pass
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def run_record(command: str, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    import numpy, pandas, scipy, sklearn  # noqa: E401
    try:
        from threadpoolctl import threadpool_info
        blas = [{k: x.get(k) for k in ("internal_api", "version", "num_threads")} for x in threadpool_info()]
    except Exception:
        blas = []
    rec = {"command": command, "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "python": sys.version.split()[0],
           "platform": platform.platform(), "machine": platform.machine(), "cpu_count": os.cpu_count(),
           "packages": {"numpy": numpy.__version__, "pandas": pandas.__version__, "scipy": scipy.__version__, "scikit-learn": sklearn.__version__},
           "blas": blas, "config_sha256": sha256(CONFIG), "original_config_sha256": sha256(ORIG_CFG),
           "in_docker": Path("/.dockerenv").exists()}
    try:
        rec["git"] = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5).stdout.strip() or None
    except Exception:
        rec["git"] = None
    rec.update(extra or {})
    return rec


def checksum_dir(d: Path) -> None:
    lines = [f"{sha256(p)}  {p.relative_to(d).as_posix()}" for p in sorted(d.rglob("*")) if p.is_file() and p.name != "CHECKSUMS.sha256"]
    (d / "CHECKSUMS.sha256").write_text("\n".join(lines) + "\n")
