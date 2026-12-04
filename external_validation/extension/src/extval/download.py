"""Download the external dataset from Zenodo and verify it against the recorded manifest (publisher MD5 and SHA-256).

The data is not redistributed with this extension (the Zenodo record declares no license); this script fetches the exact files.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

from .common import EXTERNAL, ROOT

MANIFEST = ROOT / "documentation" / "external_dataset_manifest.json"


def digest(p: Path, algo: str) -> str:
    h = hashlib.new(algo)
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def verify(f: dict, p: Path) -> bool:
    return p.exists() and p.stat().st_size == f["size_bytes"] and digest(p, "md5") == f["publisher_md5"] and digest(p, "sha256") == f["sha256"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify-only", action="store_true")
    a = ap.parse_args()
    m = json.loads(MANIFEST.read_text())
    raw = EXTERNAL / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    bad = 0
    for f in m["files"]:
        p = raw / f["name"]
        if verify(f, p):
            print(f"ok        {f['name']}")
            continue
        if a.verify_only:
            print(f"MISSING/BAD {f['name']}"); bad += 1; continue
        part = p.with_suffix(p.suffix + ".part")
        req = urllib.request.Request(f["url"], headers={"User-Agent": "dataset-download/1.0"})
        with urllib.request.urlopen(req, timeout=120) as r, open(part, "wb") as out:
            while b := r.read(1 << 20):
                out.write(b)
        part.rename(p)
        if verify(f, p):
            print(f"fetched   {f['name']}")
        else:
            print(f"BAD       {f['name']} (size or checksum differs from the manifest)"); bad += 1
    print(f"{len(m['files']) - bad}/{len(m['files'])} files verified against {MANIFEST.name} (record {m['doi']})")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
