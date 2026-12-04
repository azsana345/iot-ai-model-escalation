"""Verify a downloaded TON_IoT subset and write its provenance manifest."""
import argparse
import csv
import datetime as dt
import hashlib
import json
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--expect")
    a = ap.parse_args()
    root = Path(a.root)
    files, ok = [], True
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.name == "MANIFEST.json":
            continue
        b = p.read_bytes()
        rec = {"path": str(p.relative_to(root)), "bytes": len(b), "sha256": hashlib.sha256(b).hexdigest()}
        if p.suffix == ".pdf":
            rec["type_ok"] = b[:5] == b"%PDF-"
        else:
            text = b.decode("utf-8-sig", errors="strict")
            rows = list(csv.reader(text.splitlines()))
            rec.update(type_ok=not text.lstrip().lower().startswith("<"), columns=rows[0], data_rows=len(rows) - 1)
        ok &= rec["type_ok"]
        files.append(rec)
    if a.expect:
        want = {f["path"]: f["sha256"] for f in json.loads(Path(a.expect).read_text())["files"]}
        got = {f["path"]: f["sha256"] for f in files}
        if want != got:
            print("sha256 mismatch against", a.expect, sorted(set(want.items()) ^ set(got.items()))[:6])
            ok = False
    man = {"dataset": "TON_IoT (UNSW Canberra)", "source_page": "https://research.unsw.edu.au/projects/toniot-datasets",
           "share_folder": "https://unsw-my.sharepoint.com/:f:/g/personal/z5025758_ad_unsw_edu_au/"
                           "EvBTaetotpdGnW7rJQ8fCvYBh8063CNeY9W33MpRsarJaQ?e=yZlnxW",
           "folder_modified": "2024-02-08", "downloaded_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
           "terms": "Free academic research use granted in perpetuity; commercial use requires permission from "
                    "Dr Nour Moustafa; cite the papers listed on the source page. Not redistributed "
                    "(datasets/external is gitignored).",
           "subset": "Train_Test IoT (7 sensors) and network CSVs, IoT/network feature descriptions and record "
                     "statistics (PDF), ReadMe",
           "files": files}
    (root / "MANIFEST.json").write_text(json.dumps(man, indent=1) + "\n")
    for f in files:
        print(f["type_ok"], f["bytes"], f.get("data_rows", "-"), f["path"])
    print("ALL OK" if ok else "PROBLEM")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
