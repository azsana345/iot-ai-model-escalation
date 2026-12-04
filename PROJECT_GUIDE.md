# Project guide: unified project folder

**Project:** Unauthorized AI-Model Escalation in IoT Environments
**Paper:** *Trust-Aware Evidence Sufficiency for Authorizing LLM Escalation by IoT Edge Agents* (revised version)
**Author:** Sana Azizi, Department of Computer Science, University of Regina
**Course:** CS890, Fall 2026

This folder brings the complete project together in one place: the original reproduction release 1.0.4 (code, generated dataset and official results) and the external validation on the AI-Traffic-Analysis dataset. The paper is submitted separately. The release files and the external validation files are byte-identical to their released versions; every file added for this folder is listed below with its checksum in `ADDITIONS.sha256`.

## Layout

| Path | Content | Verified by |
|---|---|---|
| project root (`README.md`, `REPRODUCE.md`, `src/`, `configs/`, `scripts/`, `tests/`, `docker/`, `experiments/`, `results/`, ...) | Release 1.0.4: the gateway, the testbed, the analysis code and the official results | `CHECKSUMS.sha256` (2,001 files) |
| `datasets/IoT-AI-Escalation-Dataset-v1.0/` | The generated dataset (data, raw evidence, ML-ready views, validation, manifests, documentation) | `manifests/checksums.sha256` inside it (914 files) |
| `external_validation/` | The external validation package (extension 1.0), unpacked: code, configurations, tests, Docker files, documentation, results, figures and logs | `external_validation/CHECKSUMS.sha256` (254 files) |
| `PROJECT_GUIDE.md`, `GETTING_THE_DATA.md`, `RELEASE_ASSETS.sha256`, `ADDITIONS.sha256`, `scripts/fetch_release_assets.sh`, `scripts/prepare_external_baseline.sh`, folder-local `.gitignore` / `.gitattributes` files | Added for this folder (see below) | `ADDITIONS.sha256` |

Not included: the external AI-Traffic-Analysis data (Zenodo, 1.63 GB). Its Zenodo record declares no license, so it is not redistributed; the external validation downloads it and verifies every file (see step 3).

## 1. Verify the folder

```bash
sha256sum -c --quiet CHECKSUMS.sha256 && echo "release 1.0.4: 2,001 files OK"
(cd datasets/IoT-AI-Escalation-Dataset-v1.0 && sha256sum -c --quiet manifests/checksums.sha256) && echo "dataset: 914 files OK"
(cd external_validation && sha256sum -c --quiet CHECKSUMS.sha256) && echo "external validation: 254 files OK"
sha256sum -c --quiet ADDITIONS.sha256 && echo "additions OK"
```

After a `git clone`, first run `bash scripts/fetch_release_assets.sh` (see `GETTING_THE_DATA.md`); the submission ZIP already contains all data folders.

## 2. Reproduce the original analysis (release 1.0.4)

Follow [REPRODUCE.md](REPRODUCE.md). Its commands run from the project root.

## 3. Reproduce the external validation

```bash
bash scripts/prepare_external_baseline.sh      # verified copy of the release for the external validation (about 1 GB)
cd external_validation
bash scripts/reproduce_extension.sh check
bash scripts/reproduce_extension.sh setup
bash scripts/reproduce_extension.sh download   # 14 Zenodo files, 1.63 GB, verified against MD5 and SHA-256
bash scripts/reproduce_extension.sh all
```

`external_validation/REPRODUCE_EXTENSION.md` describes every command, the three reproduction levels and the expected results. Why the copy: the external validation reads the original release from `external_validation/original_baseline/IOT project for Reproducing-Sana Azizi/` and its `setup` command makes that folder read-only, so that nothing can write into it. `prepare_external_baseline.sh` places a copy of exactly the 2,004 released files there (checked against `external_validation/original_baseline/before_all_files.sha256`), so the release files at the project root are never made read-only or written to. The copy, the downloaded data and the regenerated per-exchange files are ignored by git (`external_validation/.gitignore`).

Results already included: `external_validation/results/` (tables, figures, reproducibility reports) and `external_validation/reports/`. Existing results are never overwritten silently; a command whose output folder already has results stops unless `EXT_OVERWRITE=1` is set.

## Files added for this folder

| File | Purpose |
|---|---|
| `PROJECT_GUIDE.md` | This guide |
| `GETTING_THE_DATA.md` | How a git clone obtains the three large release folders |
| `RELEASE_ASSETS.sha256` | SHA-256 of the three release assets |
| `scripts/fetch_release_assets.sh` | Downloads, verifies and unpacks the release assets (git clone only) |
| `scripts/prepare_external_baseline.sh` | Verified copy of the release for the external validation |
| `datasets/.gitignore`, `reproduction_inputs/.gitignore`, `results/.gitignore` | Keep the unpacked release assets out of git |
| `datasets/generated/topology/.gitattributes` | Keeps the released CRLF line endings of `topology.csv`, so `CHECKSUMS.sha256` verifies after a clone |
| `external_validation/.gitignore` | Keeps the release copy, the external data and regenerated per-exchange files out of git |
| `.github/README.md` | Landing page shown by GitHub for the repository |
| `CITATION.cff` | Citation metadata |
| `THIRD_PARTY_NOTICES.md` | Licenses of third-party packages, images, models and the external dataset |
| `ADDITIONS.sha256` | Checksums of all other files in this table |

No release file and no external validation file was changed. The release `README.md` describes release 1.0.4 itself; this guide describes the combined folder.

## Platforms

For release 1.0.4 see `REPRODUCE.md`. The external validation was run on Ubuntu under WSL2 on Windows 11; it has not been run on macOS or ARM64.
