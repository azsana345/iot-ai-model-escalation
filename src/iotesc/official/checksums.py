"""Check a sha256sum-style list with Python only, so it works the same on Linux, WSL2 and macOS."""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def check(listing: Path, root: Path) -> tuple[int, list[str]]:
    bad, n = [], 0
    for line in listing.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, name = line.split("  ", 1)
        n += 1
        p = root / name.lstrip("*")
        if not p.is_file():
            bad.append(f"missing  {name}")
        elif sha256(p) != digest:
            bad.append(f"differs  {name}")
    return n, bad


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("listing")
    ap.add_argument("--root")
    a = ap.parse_args()
    lst = Path(a.listing)
    root = Path(a.root) if a.root else (lst.parent.parent if lst.parent.name == "manifests" else lst.parent)
    n, bad = check(lst, root)
    for b in bad[:50]:
        print(b)
    print(f"{n} files checked, {len(bad)} problems" + ("" if bad else ": all files match"))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
