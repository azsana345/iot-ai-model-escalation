"""Feature extraction from the external captures with the ORIGINAL, unchanged extractor of the baseline project.

Each capture is streamed out of its archive into a private temporary folder and passed to iotesc.dataset.netflow.read_pcaps and
iotesc.dataset.netflow.exchanges; the eight features come from iotesc.ml.features.add_features. The HTTP method of an exchange is
taken from the first payload byte of its first request packet (a field the original reader already records); it is used to select
the analysis unit, never as a model input.
"""
from __future__ import annotations

import argparse
import hashlib
import multiprocessing as mp
import os
import re
import shutil
import tempfile
import time
import zipfile
from pathlib import Path

import pandas as pd

from .common import BASELINE, DATA_OUT, EXTERNAL, guard, load_cfg, sha256, write_json

NAME = re.compile(r"M(?P<model>\d+)-C(?P<category>\d+)-P(?P<prompt>\d+)-S(?P<sample>\d+)\.pcap$")
METHOD = {0x47: "GET", 0x50: "POST"}
_zip = None
_port = None


def _init(archive: str, port: int) -> None:
    global _zip, _port
    _zip, _port = zipfile.ZipFile(archive), port


def _one(member: str) -> tuple[dict, list[dict]]:
    from iotesc.dataset import netflow
    data = _zip.read(member)
    base = Path("/dev/shm") if Path("/dev/shm").is_dir() else None
    td = tempfile.mkdtemp(dir=base)
    try:
        (Path(td) / "capture.pcap").write_bytes(data)
        pk = netflow.read_pcaps(Path(td))
        ex = netflow.exchanges(pk)
    finally:
        shutil.rmtree(td, ignore_errors=True)
    first_byte = {p.ts: p.b0 for p in pk if p.dport == _port and p.payload > 0}
    m = NAME.search(member)
    key = {"member": member, "model_id": int(m["model"]), "category": int(m["category"]), "prompt": int(m["prompt"]), "sample": int(m["sample"])}
    info = {**key, "member_sha256": hashlib.sha256(data).hexdigest(), "member_bytes": len(data), "tcp_packets": len(pk), "exchanges": len(ex)}
    rows = []
    for i, e in enumerate(ex):
        rows.append({**key, "exchange_index": i, "method": METHOD.get(first_byte.get(e["start_ts"], -1), "OTHER"), **e})
    return info, rows


def code_key(archive: Path) -> str:
    parts = [sha256(archive), sha256(BASELINE / "src/iotesc/dataset/netflow.py"), sha256(BASELINE / "src/iotesc/ml/features.py"), sha256(Path(__file__))]
    return hashlib.sha256("|".join(parts).encode()).hexdigest()


def extract(archive: Path, condition: str, port: int, workers: int, limit: int | None = None) -> pd.DataFrame:
    from iotesc.ml.features import add_features
    inter = guard(DATA_OUT / "intermediate"); inter.mkdir(parents=True, exist_ok=True)
    tag = condition + (f"_smoke{limit}" if limit else "")
    out, info_out, keyf = inter / f"exchanges_{tag}.csv.gz", inter / f"files_{tag}.csv.gz", inter / f"exchanges_{tag}.key"
    key = code_key(archive)
    if out.exists() and keyf.exists() and keyf.read_text().strip() == key:
        print(f"[extract] {condition}: cached ({out.name})", flush=True)
        return pd.read_csv(out)
    with zipfile.ZipFile(archive) as z:
        members = sorted(n for n in z.namelist() if NAME.search(n))
    if limit:
        members = members[:: max(1, len(members) // limit)][:limit]
    t0 = time.time()
    infos, rows = [], []
    with mp.get_context("fork").Pool(workers, initializer=_init, initargs=(str(archive), port)) as pool:
        for k, (info, r) in enumerate(pool.imap(_one, members, chunksize=16), 1):
            infos.append(info); rows.extend(r)
            if k % 5000 == 0:
                print(f"[extract] {condition}: {k}/{len(members)} captures, {time.time() - t0:.0f} s", flush=True)
    x = pd.DataFrame(rows)
    reg = {"known_unauthorized": set(), "sanctioned": set(), "approved": set()}   # registry features are never used by the extension
    x = add_features(x, reg)
    x.insert(0, "condition", condition); x.insert(1, "archive", archive.name)
    x["source_id"] = condition + "|" + x["member"] + "|" + x["exchange_index"].astype(str)
    x = x.sort_values(["member", "exchange_index"]).reset_index(drop=True)
    x.to_csv(out, index=False, float_format="%.9g")
    fi = pd.DataFrame(infos).sort_values("member"); fi.insert(0, "condition", condition)
    fi.to_csv(info_out, index=False)
    keyf.write_text(key + "\n")
    print(f"[extract] {condition}: {len(members)} captures -> {len(x)} exchanges in {time.time() - t0:.0f} s", flush=True)
    return x


def harmonize(frames: list[pd.DataFrame], tag: str = "") -> pd.DataFrame:
    """One table in the original feature space, plus traceability and grouping columns (none of which is ever a model input)."""
    cols = ["source_id", "condition", "archive", "member", "exchange_index", "model_id", "category", "prompt", "sample", "method",
            "duration_s", "time_to_first_response_s", "req_packets", "req_payload_bytes", "resp_packets", "resp_payload_bytes",
            "new_connection", "outcome", "tcp_flags_seen",
            "log_duration", "log_ttfr", "log_tail", "log_req_bytes", "log_resp_bytes", "log_resp_req_ratio"]
    h = pd.concat([f[cols] for f in frames], ignore_index=True)
    d = guard(DATA_OUT / "harmonized"); d.mkdir(parents=True, exist_ok=True)
    h.to_csv(d / f"external_exchanges{tag}.csv.gz", index=False, float_format="%.9g")
    return h


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) - 2)))
    ap.add_argument("--smoke", type=int, default=0, help="captures per archive for a smoke run")
    a = ap.parse_args()
    cfg = load_cfg()["external"]
    frames, summary = [], {}
    for arc, cond in cfg["archives"].items():
        x = extract(EXTERNAL / "raw" / arc, cond, cfg["service_port"], a.workers, a.smoke or None)
        frames.append(x)
        summary[cond] = {"exchanges": len(x), "by_method": x.method.value_counts().to_dict()}
    tag = f"_smoke{a.smoke}" if a.smoke else ""
    h = harmonize(frames, tag)
    write_json(DATA_OUT / "harmonized" / f"extraction_summary{tag}.json", {"rows": len(h), "conditions": summary})
    print("[extract] done", len(h), "exchanges", flush=True)


if __name__ == "__main__":
    main()
