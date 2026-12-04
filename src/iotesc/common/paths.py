"""Find the project folder (configs/, datasets/, results/) wherever the package is installed."""
from __future__ import annotations

import os
from pathlib import Path

MARKERS = ("pyproject.toml", "configs", "src/iotesc")


class ProjectRootError(RuntimeError):
    pass


def is_project(p: Path) -> bool:
    return all((p / m).exists() for m in MARKERS)


def find_root(env: dict[str, str] | None = None, here: Path | None = None, cwd: Path | None = None) -> Path:
    env = os.environ if env is None else env
    if env.get("IOTESC_ROOT"):
        p = Path(env["IOTESC_ROOT"]).expanduser().resolve()
        if not is_project(p):
            raise ProjectRootError(f"IOTESC_ROOT={p} is not the project folder (it needs {', '.join(MARKERS)})")
        return p
    src = (here or Path(__file__)).resolve().parents[3]
    if (src / "src/iotesc").is_dir():
        return src
    start = (cwd or Path.cwd()).resolve()
    for p in (start, *start.parents):
        if is_project(p):
            return p
    raise ProjectRootError(
        f"cannot find the project folder: the package is installed at {src} and the current folder is {start}. "
        "Run the command from inside the project folder, or set IOTESC_ROOT to it.")


def project_path(p: str | Path, what: str = "file") -> Path:
    """An absolute path stays as it is; a relative one is read from the project folder. Stops with a clear message if it is missing."""
    q = Path(p).expanduser()
    q = q if q.is_absolute() else ROOT / q
    if not q.exists():
        raise FileNotFoundError(f"{what} not found: {q} (relative paths are read from the project folder {ROOT}; "
                                "give an absolute path or set IOTESC_ROOT)")
    return q


ROOT = find_root()


PROTECTED = ("datasets/IoT-AI-Escalation-Dataset-v1.0", "results/official", "results/supplementary", "results/cross_platform",
             "reproduction_inputs")


def guard_output(p: str | Path) -> Path:
    """Where a tool may write."""
    q = Path(p).expanduser()
    q = (q if q.is_absolute() else ROOT / q).resolve()
    if os.environ.get("IOTESC_ALLOW_OFFICIAL_WRITE") != "1":
        for x in PROTECTED:
            r = (ROOT / x).resolve()
            if q == r or q.is_relative_to(r):
                raise SystemExit(f"refusing to write into {q}: {x} is protected (give --out under reproduced/)")
    return q
