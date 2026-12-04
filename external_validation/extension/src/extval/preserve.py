"""Original project preservation check: re-verify the baseline against its own manifests and against the snapshot taken before the extension,
and check the other copies of the original project for modification since the extension started."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

from .common import BASELINE, ROOT, out_dir, run_record, sha256, write_json

# Optional machine-local checks of other copies of the original project, read from extension/configs/preservation_targets.local.json
# (not distributed): {"files": {"label": ["path", "sha256"]}, "folders": {"label": "path"}}. Without it only the checks that always apply run:
# the baseline's own 2,001/914 manifests and the before/after snapshot.
LOCAL = ROOT / "extension/configs/preservation_targets.local.json"
_cfg = json.loads(LOCAL.read_text()) if LOCAL.exists() else {"files": {}, "folders": {}}
OTHER = {k: (Path(v[0]), v[1]) for k, v in _cfg.get("files", {}).items()}
FOLDERS = {k: Path(v) for k, v in _cfg.get("folders", {}).items()}


def run(cmd, cwd) -> bool:
    return subprocess.run(cmd, cwd=cwd, capture_output=True).returncode == 0


def main() -> None:
    od = out_dir("preservation", overwrite=True)
    res = {"checked_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    res["project_checksums_2001"] = {"lines": sum(1 for _ in open(BASELINE / "CHECKSUMS.sha256")), "all_ok": run(["sha256sum", "-c", "--quiet", "CHECKSUMS.sha256"], BASELINE)}
    ds = BASELINE / "datasets/IoT-AI-Escalation-Dataset-v1.0"
    res["dataset_checksums_914"] = {"lines": sum(1 for _ in open(ds / "manifests/checksums.sha256")), "all_ok": run(["sha256sum", "-c", "--quiet", "manifests/checksums.sha256"], ds)}
    before = ROOT / "original_baseline/before_all_files.sha256"
    now = subprocess.run("find . -type f -exec sha256sum {} + | sort -k2", shell=True, cwd=BASELINE, capture_output=True, text=True).stdout
    snap = dict(reversed(x.split("  ", 1)) for x in before.read_text().splitlines() if x)
    cur = dict(reversed(x.split("  ", 1)) for x in now.splitlines() if x)
    changed = sorted(p for p, h in snap.items() if cur.get(p) != h)
    added = sorted(set(cur) - set(snap))
    # every file of the snapshot must be byte-identical; files added later (the paper/ and external_validation/ folders of the
    # final submission, covered by ADDITIONS.sha256) are listed, not counted as changes
    res["baseline_all_files_vs_snapshot"] = {"files_before": len(snap), "files_now": len(cur), "identical": not changed,
                                             "changed_or_missing": changed[:20], "added_after_snapshot": added[:50], "n_added": len(added)}
    res["baseline_read_only"] = not any(p.stat().st_mode & 0o222 for p in BASELINE.rglob("*") if p.is_file())
    res["other_copies"] = {}
    for k, (p, h) in OTHER.items():
        res["other_copies"][k] = {"exists": p.exists(), "sha256_expected": h, "sha256_unchanged": p.exists() and sha256(p) == h}
    ref = ROOT / "original_baseline/SOURCE.txt"                      # written when the extension started
    res["folders_modified_since_extension_start"] = {}
    for k, f in FOLDERS.items():
        if f.exists():
            out = subprocess.run(["find", str(f), "-newer", str(ref), "-type", "f", "-not", "-path", "*/.venv/*"], capture_output=True, text=True).stdout.split()
            res["folders_modified_since_extension_start"][k] = {"files": len(out), "examples": [Path(x).name for x in out[:5]]}
    ok = (res["project_checksums_2001"]["all_ok"] and res["dataset_checksums_914"]["all_ok"] and res["baseline_all_files_vs_snapshot"]["identical"]
          and all(v["sha256_unchanged"] for v in res["other_copies"].values() if v["exists"])
          and all(v["files"] == 0 for v in res["folders_modified_since_extension_start"].values()))
    res["all_preserved"] = ok
    write_json(od / "preservation.json", res)
    write_json(od / "run_record.json", run_record("verify (preservation)"))
    print(json.dumps(res, indent=1))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
