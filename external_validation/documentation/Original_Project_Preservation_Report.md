# Original Project Preservation Report

Checked by `bash scripts/reproduce_extension.sh verify` (`results/preservation/preservation.json`) on 2026-12-02 21:24 (local time) after all experiments, the repeated
run and E0.

## Original project, release 1.0.4-reproduction

| Check | Before the extension (2026-12-02) | After | Result |
|---|---|---|---|
| Project checksums (`CHECKSUMS.sha256`) | 2,001/2,001 | 2,001/2,001 | unchanged |
| Dataset checksums (`manifests/checksums.sha256`) | 914/914 | 914/914 | unchanged |
| SHA-256 of every file in the baseline (2,004 files, snapshot `before_all_files.sha256`) | recorded | recomputed | identical |
| Baseline folder permissions | made read-only at extraction | still read-only | no write possible |
| Submission ZIP `Final Project- Sana Azizi/IOT project for Reproducing-Sana Azizi.zip` | sha256 `ce8d08a9…5487` | same | unchanged |
| Tested ZIP in `Complete Master Research Project/04_Reproduction_Package` | sha256 `f2ecff08…f5cd` | same | unchanged |
| Files modified since the extension started in `~/unauthorized-ai-model-escalation-iot`, `Complete Master Research Project`, `Final Project- Sana Azizi` | | 0, 0, 0 | unchanged |

## Original results and tests

| Check | Result |
|---|---|
| E0: original analysis pipeline, unchanged, in a writable copy | 101,543 values and 646,595 records compared with `results/official`: 0 differences, 0 changed predictions ("same") |
| Original test suite (`reproduce.sh smoke` in the copy) | 914 dataset files match, all validation checks pass, **319 passed, 23 skipped**, 0 failed (the same counts as the final Dell verification) |
| Frozen official models applied by the extension | all six reproduce the official test scores with 0 differences |
| Rebuilt official open-set method | reproduces the official open-set predictions 100% |

## How the original was protected

- **Read-only baseline:** the extension reads the original only from `original_baseline/`, a read-only extraction of the submitted package.
- **Write guards:** every write passes `extval.common.guard`, which refuses paths inside the baseline and inside the raw external archives.
- **Unchanged original code:** original code is used through the installed package built from a checksum-verified copy of the baseline source; no original file was edited.
- **E0 in a copy:** E0 ran in a separate writable copy (`experiments/E0_original_copy`).
- **Same dependencies:** the original `uv.lock` is used unchanged; no dependency was upgraded.
- **Separate packages:** the original reproduction ZIP is kept separately; the extension package has its own version (extension-1.0).
