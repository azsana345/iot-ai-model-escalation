# External Dataset Validation: Research Extension (extension-1.0)

Extension of *Unauthorized AI-Model Escalation in IoT Environments: Trust-Aware Evidence Sufficiency for the Authorization Decision* (release
1.0.4-reproduction). It asks whether the network evidence component, the detector of bypassing AI traffic, generalizes to an independently collected
dataset. The original project, its dataset, results and paper are not modified: they are used read-only from `original_baseline/`.

## What was done

- **External dataset:** AI-Traffic-Analysis (Zenodo 10.5281/zenodo.21620136), 14 files, 1.63 GB, every file verified against the publisher's MD5 and recorded with SHA-256.
  The record declares no license, so the data is analysed but not redistributed.
- **Features:** the original eight, computed from 65,800 external packet captures by the **original, unchanged** extraction code.
- **Experiments:**
  - E0: the original analysis reproduced;
  - E1: the frozen original detectors on external traffic;
  - E2: external model identification;
  - E4: combined training with size-matched controls;
  - E5: leave-one-domain-out;
  - E6: open set;
  - E7: feature ablation and domain shift;
  - E8: robustness to temperature, delay, crafted prompts and new models.
- **Not applicable:** E3 (no negative class in the external data) and E9 (no authorization evidence).
- **The authorization results (UAR/LAR) are not externally validated.**

## Main findings

| Question | Result |
|---|---|
| Does the frozen detector transfer? | No: it flags 7.1% of external AI inference exchanges (CI 5.4–9.1%), against 85.0% recall in distribution, in line with the original unseen-serving result (11.1%) |
| Are the datasets comparable? | No: a dataset-source classifier separates their AI exchanges with AUC 0.9993; 7 of 8 features shift with KS 0.60–0.95 |
| Does combined training help? | External recall rises to 100% with original FPR 0.69–0.82%, but source and label are confounded, so this does not show generalization to a third environment |
| Can new LLMs be recognised as unknown? | No: AUROC 0.42–0.75, leave-one-model-out mean 0.494 |
| Is the original project unchanged? | Yes: 2,001 + 914 checksums and an identical before/after snapshot; E0 reproduces 101,543 values with 0 differences; original tests 319 passed, 23 skipped |

Full numbers: `results/tables/results_summary.md`. Interpretation: `documentation/Experimental_Results_Report.md`.

## Layout

| Path | Content |
|---|---|
| `original_baseline/` | the original release, read-only (not included in the package; extract the original ZIP here) |
| `extension/src/extval/` | extension code: download, extraction (wraps the original extractor), preparation and leakage audit, experiments, figures, tables, comparison, preservation, packaging |
| `extension/configs/extension_v1.yaml` | the frozen protocol configuration |
| `extension/env/` | the original `pyproject.toml` and `uv.lock`, unchanged |
| `datasets/external/AI-Traffic-Analysis/` | `raw/` (read-only downloads), `intermediate/`, `harmonized/`, `processed/`, `splits/` |
| `results/` | one folder per experiment with metrics, configuration, run record, predictions, models and checksums; `figures/`, `tables/`, `reproducibility/`, `preservation/` |
| `documentation/` | verification, compatibility, protocol, results, reproducibility and preservation reports |
| `reports/paper_extension/` | IEEE-format proposed paper extension (LaTeX + PDF) |
| `docker/` | the extension image (same pinned bases as the original analysis image) |
| `tests/` | extension tests |

## Reproduce

See `REPRODUCE_EXTENSION.md`. In short: extract the original reproduction ZIP into `original_baseline/`, then run `bash scripts/reproduce_extension.sh all`.
