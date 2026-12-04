"""Write SUBMISSION_MANIFEST.json and CHECKSUMS.sha256 at the top of a reproduction package."""
from __future__ import annotations

import argparse
import hashlib
import json
import tomllib
from pathlib import Path


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("package")
    ap.add_argument("--verified")
    a = ap.parse_args()
    T = Path(a.package)
    D = T / "datasets/IoT-AI-Escalation-Dataset-v1.0"
    files = [p for p in sorted(T.rglob("*")) if p.is_file() and p.name not in ("CHECKSUMS.sha256", "SUBMISSION_MANIFEST.json")]
    stats = json.loads((D / "validation/dataset_validation_report.json").read_text())["statistics"]
    dm = json.loads((D / "manifests/dataset_manifest.json").read_text())
    py = tomllib.loads((T / "pyproject.toml").read_text())
    ver = json.loads(Path(a.verified).read_text()) if a.verified else {}
    man = {
        "project": "Unauthorized AI-Model Escalation in IoT Environments: Trust-Aware Evidence Sufficiency for the Authorization Decision",
        "author": "Sana Azizi",
        "release_version": "1.0.4-reproduction", "official_dataset": {"name": dm["dataset"], "version": dm["version"],
                                                                     "checksums_sha256": sha(D / "manifests/checksums.sha256"), "checksummed_files": len((D / "manifests/checksums.sha256").read_text().splitlines()),
                                                                     "events": stats["events"], "requests": stats["requests"], "runs": stats["runs"],
                                                                     "network_exchanges": stats["network_exchanges"], "pcap_files": stats["capture_files"], "packets": stats["packets"]},
        "source_code_revision": {"source_tree_sha256_of_official_runs": dm["source_tree_sha256"], "git": ver.get("git", "no commit yet; see the release notes")},
        "required_software": {"python": py["project"]["requires-python"], "uv": "0.13.7 (installed by scripts/setup_env.sh)", "docker": "Docker Desktop or Docker Engine with Compose, for experiments only",
                              "python_packages": "uv.lock", "images": "docker/images.lock.json, docker/images_platforms.lock.json", "models": "configs/models.lock.json, configs/models_extra.lock.json"},
        "operating_systems": {"tested": ["Windows 11 with WSL2 Ubuntu, x86_64: everything except full and full-dataset as single commands; analysis container linux/amd64"],
                              "tested_in_part": ["macOS 14.6 on Apple Silicon (MacBook Air, Apple M3) with release 1.0.2-reproduction: environment, analysis twice, evidence, supplementary and repro-comparison natively, "
                                                 "docker-repeat with the linux/arm64 analysis image; smoke 298 passed, 1 failed (Accelerate metadata, corrected in 1.0.3), 23 skipped; "
                                                 "releases 1.0.3 and 1.0.4 not yet run there; not the live testbed"],
                              "not_tested": ["native Linux", "the live testbed on arm64", "linux/amd64 containers on Apple Silicon (stalled under emulation)"]},
        "contents": {"official_dataset": "datasets/IoT-AI-Escalation-Dataset-v1.0 (data, ml_ready, raw_evidence, manifests, documentation/schema.json, validation)",
                     "raw_evidence": f"{stats['capture_files']} pcap files and the logs of all {stats['runs']} runs, inside the dataset",
                     "supplements": "datasets/supplements/v1.0-public-keyring (public test keys for the evidence check)",
                     "reproduction_inputs": "repro1 (final1 executed again) and fresh_gen1 (fresh run set), as datasets without raw evidence; locked_files.sha256",
                     "results": "results/official (the reference), results/supplementary, results/reproducibility (records of the verification runs), results/cross_platform (MacBook and Dell repeat and container runs with their comparisons; JSON, CSV and prediction files)",
                     "analysis_container": "docker/analysis/Dockerfile, scripts/analysis_docker.sh",
                     "experiments": "experiments/official (freeze files, deviations), experiments/audit (ground-truth audit)",
                     "not_included": ["model weights and container images (downloaded by the pilot)", "the Python environment (installed by setup)", "private test keys (generated locally)",
                                      "formal reports (separate folder Documents and Reports)", "development releases and runs (separate Historical Archive)", "TON_IoT data",
                                      "the testbed's working data (datasets/raw, experiments/scenarios), kept in the complete research project"]},
        "files": len(files), "bytes": sum(p.stat().st_size for p in files),
        "reproduction_commands": ["check", "setup", "smoke", "analysis", "evidence", "supplementary", "repro-comparison", "environment", "compare", "cross-platform",
                                  "docker-build", "docker-verify", "docker-analysis", "docker-repeat", "pilot", "full", "full-dataset", "stop", "assemble"],
        "verified_workflows": ver.get("verified", []), "not_executed_workflows": ver.get("not_executed", ["full", "full-dataset", "releases 1.0.3 and 1.0.4 on macOS", "the live testbed on macOS or arm64"]),
        "known_limitations": ["one simulated testbed on one laptop; scripted escalation; simulated integrity controller", "128-byte packet capture; some internal networks not captured",
                              "three test run sets; wide intervals between run sets", "40.6% of legitimate requests not allowed; 145 unauthorized approvals had no evidence before the decision",
                              "detection fails on unseen serving software (recall 0.111) and across protocols",
                              "the analysis repeats exactly within an environment but not across platforms: on Apple Silicon 1,594 of 101,543 values differ natively and 775 in the arm64 analysis container; 50 and 1 of 646,595 final predictions; cause not isolated",
                              "not yet repeated by another person"],
    }
    (T / "SUBMISSION_MANIFEST.json").write_text(json.dumps(man, indent=1) + "\n")
    rows = [f"{sha(p)}  {p.relative_to(T).as_posix()}" for p in files] + [f"{sha(T / 'SUBMISSION_MANIFEST.json')}  SUBMISSION_MANIFEST.json"]
    (T / "CHECKSUMS.sha256").write_text("\n".join(rows) + "\n")
    print(f"{len(rows)} files listed, {man['bytes'] / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
