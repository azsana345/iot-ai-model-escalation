# Reproducibility Verification Report

All checks were executed on 2026-12-02/03 on the Dell development laptop:
- Intel Core i5-1334U, 10 threads, Windows 11 + WSL2 Ubuntu 26.04;
- WSL2 memory 7.8 GB + 4 GB swap;
- Docker 29.7.2, no GPU.

Machine-readable evidence is in `results/reproducibility/`, `results/baseline_verification/` and `results/preservation/`.

## 1. Inputs

| Input | Verification | Result |
|---|---|---|
| Original project, release 1.0.4 | `CHECKSUMS.sha256` and dataset manifest | 2,001/2,001 and 914/914, before and after |
| External dataset, 14 files, 1.63 GB | publisher MD5 + recorded SHA-256 (`external_dataset_manifest.json`) | 14/14 verified; raw folder made read-only |
| Dependencies | the original `uv.lock`, copied byte-identically (checked by sha256 in `setup`) and installed with `uv sync --locked` | Python 3.12.16, numpy 2.5.4, scipy 1.18.1, scikit-learn 1.9.1, pandas 3.1.1, dpkt 1.9.8; no upgrade |
| Configuration | `extension/configs/extension_v1.yaml`; protocol freeze hashes in `documentation/protocol_freeze.json` | post-freeze changes listed in `Protocol_Deviations.md` (path handling and presentation only) |

## 2. Tests

| Suite | Result |
|---|---|
| Extension tests (`bash scripts/reproduce_extension.sh tests`) | **19 passed**, 0 failed, 0 skipped |
| Original test suite (`reproduce.sh smoke` in a writable copy of the baseline) | **319 passed, 23 skipped**, 0 failed; 914 dataset files match; validation all pass |

The extension tests cover:
- extraction on synthetic packet captures: exchange segmentation, packet direction, byte and packet counts, timing;
- feature transformations against the original definitions;
- HTTP method and file-name parsing;
- the grouped, deterministic and disjoint partition;
- configuration;
- one-class metric handling (unsupported metrics are `None`);
- cluster bootstrap and McNemar;
- label-type handling;
- the comparator (tolerance and missing values);
- the write guards;
- download verification against corruption;
- model serialization;
- integration checks: baseline manifests and read-only state, frozen-model reproduction of the official scores, the real split, the prompt-id mapping against byte-identical copies, and the leakage audit.

The original suite's 23 skips are those of the original release: they need the development archive or Docker.

## 3. Reproduction levels executed

| Level | What | Where | Executed |
|---|---|---|---|
| 1. Analytical | partitions, leakage audit, all experiments, figures, tables from the processed table | native | yes (reported run) |
| 2. Feature regeneration | the eight features from 65,800 raw captures with the original extractor | native (run 2) and Docker | yes, twice |
| 3. Full | verified download → features → experiments → figures | native: download + all steps; Docker: from the verified raw archives, network off | yes |
| Original baseline (E0) | the original `reproduce.sh analysis`, unchanged | native, writable copy | yes |

## 4. Results of the comparisons

The predefined tolerance is relative 1e-9 / absolute 1e-12, the same as the original project's comparator. Exact equality is required for predictions, labels and partitions.

| Comparison | Values compared | Differences beyond tolerance | Not bit-identical | Notes |
|---|---|---|---|---|
| E0: original pipeline vs `results/official` | 101,543 values; 646,595 prediction records | 0 | n/a | "same" |
| Native run 1 (reported) vs native run 2 (features regenerated from raw) | 32,839,324, in 13 groups: 8 experiments, tables, figure data, harmonized/processed/split data | 0 | 0 of 764,178 floating-point values | bit-identical |
| Native run 1 vs Docker (features regenerated from raw, network off, read-only) | the same 13 groups | 0 | 29 of 764,178 floats (max relative difference 9.7×10⁻¹¹) | all predictions, labels, splits and features identical; the 29 values are metric aggregates affected by single- (Docker) vs multi-threaded (native) floating-point summation |
| Frozen official models applied by the extension vs official test scores | 6 models × 10,667 | 0 | 0 | |
| Rebuilt open-set method vs official open-set predictions | 4 methods × 10,667 | 0 | n/a | 100% agreement |

**Excluded from comparison:** run records, wall-clock times (training and prediction time) and rendered images (PNG/PDF; their data CSVs are compared). Also excluded is the SHA-256 of a gzip split-manifest file, because gzip headers embed the write time; the split manifests themselves are compared row by row and are identical.

## 4b. Clean-room test of the standalone package

A fresh folder held only three inputs:
- the extension package;
- the original submission ZIP;
- the verified raw archives, copied rather than downloaded a second time.

| Step | Result |
|---|---|
| Package checksum manifest | all files match |
| `check` | ok |
| `setup` | baseline verified (2,001 files) and made read-only; the environment was built from the original `uv.lock` |
| `verify-data` | 14/14 files match the manifest |
| `smoke` (600 captures per archive, whole pipeline) | exit 0 |
| `tests` | 16 passed, 3 skipped: the three integration tests need the full extracted dataset, which a smoke run does not produce |

The first clean-room attempt exposed a gap: the package did not make a freshly extracted baseline read-only. `setup` now verifies and locks it, and the test passes.

## 5. Docker environment

| Item | Value |
|---|---|
| Image | `iotesc-extension:1.0`, id `sha256:c2bc5efe…e08b`, amd64, 183 MB |
| Base images | `python:3.12.16-slim@sha256:191083cd…` and `ghcr.io/astral-sh/uv:0.13.7@sha256:96f40d39…`, the same digests as the original analysis image |
| Run | `--network none`, `--read-only` root filesystem, workspace mounted read-only, results to a separate writable folder, non-root user (uid 10001), 6 GB memory limit, 1 BLAS/OpenMP thread |
| Duration and resources | 1,908 s; CPU peak 935%, mean 467%; memory reached the 6 GiB limit (including file cache) and the run completed with exit status 0 |

## 6. Determinism

- **Seeds:** split 20270201; training 20270201–05; bootstrap 20270202; original models use their original seed 20270901.
- **Environment:** `PYTHONHASHSEED=0`.
- **Determinism checks:**
  - Gradient boosting with the original configuration gives the same result for every seed on the original data. It has no subsampling, which is why its SD is 0 in condition A.
  - The native repeat shows the pipeline is deterministic on one machine.
  - Docker shows it is stable across thread counts within 1e-10.

## 7. Limitations

- **Not tested on macOS or ARM64.** Earlier MacBook results of the original project apply only to the versions on which they were obtained.
- **One machine.** No second computer was used for the extension; the Docker run shares the hardware.
- **No external raw data in the package.** The record has no license, so level 3 depends on Zenodo continuing to serve the files; their checksums are recorded.
- **Path changes after the freeze.** The reported results were computed before the path-handling change (Protocol_Deviations.md #1); the repeated and Docker runs, which use the changed code, reproduce them exactly or within 1e-10.
