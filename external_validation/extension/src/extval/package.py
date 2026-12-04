"""Standalone extension reproduction package (new version identifier; the original release is not touched).

Not included, by design: the original baseline (distributed separately as the original reproduction ZIP), the external raw archives and every
file holding per-exchange external data (extracted features, per-exchange predictions, models trained on external data), because the Zenodo
record declares no license. All of these are regenerated from the verified download by `bash scripts/reproduce_extension.sh all`.
"""
from __future__ import annotations

import fnmatch
import zipfile
from pathlib import Path

from .common import ROOT, sha256, write_json

VERSION = "extension-1.0"
NAME = f"IoT-AI-Escalation-External-Validation-{VERSION}"
INCLUDE = ["README.md", "REPRODUCE_EXTENSION.md", ".dockerignore", "scripts/*", "docker/*", "tests/*", "extension/src/**", "extension/configs/*",
           "extension/env/pyproject.toml", "extension/env/uv.lock", "extension/env/README.md", "documentation/**", "reports/**",
           "datasets/external/AI-Traffic-Analysis/processed/feature_mapping.csv", "datasets/external/AI-Traffic-Analysis/processed/feature_definitions.json",
           "datasets/external/AI-Traffic-Analysis/processed/label_mapping.csv", "datasets/external/AI-Traffic-Analysis/processed/data_quality_report.json",
           "datasets/external/AI-Traffic-Analysis/processed/dataset_card.md",
           "datasets/external/AI-Traffic-Analysis/external_dataset_manifest.json", "datasets/external/AI-Traffic-Analysis/splits/external_prompt_partition.csv",
           "datasets/external/AI-Traffic-Analysis/harmonized/extraction_summary.json", "original_baseline/SOURCE.txt", "original_baseline/before_all_files.sha256",
           "results/**", "logs/*"]
EXCLUDE = ["*/models/*.pkl", "*predictions.csv.gz", "results/feature_ablation/pca_points.csv", "results/figures/X10_PCA.csv", "*__pycache__*", "*.pyc",
           "results_smoke/*", "*/.venv/*", "*.local.json"]
TEXT = (".py", ".sh", ".md", ".json", ".txt", ".log", ".csv", ".yaml", ".yml", ".tex", ".bib", ".sha256", ".toml", "")


def sanitize(b: bytes) -> bytes:
    """Machine-specific absolute paths in text files are replaced by placeholders (results and code are otherwise byte-identical)."""
    import re
    t = b.decode("utf-8")
    for old, new in ((str(ROOT), "<extension root>"), (str(Path.home()), "~")):
        t = t.replace(old, new)
    t = re.sub(r"/mnt/[a-z]/Users/[^/\s\"']+", "<Windows user folder>", t)
    t = re.sub(r"[A-Z]:\\\\?Users\\\\?[^\\\s\"']+", r"C:\Users\<user>", t)
    return t.encode("utf-8")


def wanted(rel: str) -> bool:
    return any(fnmatch.fnmatch(rel, p) for p in INCLUDE) and not any(fnmatch.fnmatch(rel, p) for p in EXCLUDE)


def main() -> None:
    files = sorted(p for p in ROOT.rglob("*") if p.is_file() and wanted(p.relative_to(ROOT).as_posix())
                   and not p.relative_to(ROOT).as_posix().startswith(("packages/", "original_baseline/IOT", "experiments/", "results_docker/", "datasets/external/AI-Traffic-Analysis/raw")))
    dest = ROOT / "packages"; dest.mkdir(exist_ok=True)
    import hashlib
    zp = dest / f"{NAME}.zip"
    lines = []
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for p in files:
            rel = p.relative_to(ROOT).as_posix()
            data = p.read_bytes()
            if p.suffix in TEXT and p.name != "before_all_files.sha256":
                try:
                    data = sanitize(data)
                except UnicodeDecodeError:
                    pass
            z.writestr(f"{NAME}/{rel}", data)
            lines.append(f"{hashlib.sha256(data).hexdigest()}  {rel}")
        z.writestr(f"{NAME}/CHECKSUMS.sha256", "\n".join(lines) + "\n")
    with zipfile.ZipFile(zp) as z:
        assert z.testzip() is None
        names = z.namelist()
    bad = [n for n in names if any(s in n for s in (".venv/", "__pycache__", ".pkl", "/raw/", "secrets", ".env"))]
    info = {"package": zp.name, "version": VERSION, "files": len(files) + 1, "bytes": zp.stat().st_size, "sha256": sha256(zp), "forbidden_entries": bad}
    write_json(dest / f"{NAME}.json", info)
    (dest / f"{NAME}.zip.sha256").write_text(f"{info['sha256']}  {zp.name}\n")
    print(info)


if __name__ == "__main__":
    main()
