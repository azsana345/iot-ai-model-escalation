# Trust-Aware Evidence Sufficiency for Authorizing LLM Escalation by IoT Edge Agents

Sana Azizi, Department of Computer Science, University of Regina (CS890, Fall 2026)

This repository contains the code, testbed, generated dataset (as a release asset), official results and external validation of the project *Unauthorized AI-Model Escalation in IoT Environments*.

## The question

IoT edge agents answer tasks with a small local language model and escalate harder tasks to a larger model. An escalation is unauthorized when it violates the organizational policy on destinations, models or data classes. A gateway that must decide **before** inference only has the evidence that exists at that moment, and part of it comes from the agent that may be compromised. The work asks when that evidence suffices. The gateway returns one of three decisions over twelve verifiable security predicates:

* **ALLOWED**: every mandatory predicate is supported by verified evidence;
* **DISALLOWED**: a verified violation exists;
* **UNRESOLVED**: the evidence does not suffice. Nothing runs.

## Main results

* A 47-container testbed with real inference and packet capture produced an audited dataset of 5,015 scenario events, 3,230 authorization requests and 149,693 network exchanges.
* The enforced policy allowed 14.47% of 1,002 unauthorized requests, against 72.46% for a destination allowlist, while allowing 59.40% of 936 legitimate requests. The remaining approvals stem from trusted but wrong evidence; direct calls that bypass the gateway are stopped only by egress control.
* A gradient-boosting traffic detector reached a macro-F1 of 0.939 on held-out runs, but its recall on serving software never seen in training was 0.111, and it flagged only 7.1% of the inference exchanges of an independent public LLM traffic dataset. Adding external training data raised that share to 100%, which shows adaptation to that environment, not general validity. The deployed detector and all authorization results are unchanged by the external validation.

## Repository layout

| Path | Content |
|---|---|
| `README.md`, `REPRODUCE.md`, `src/`, `configs/`, `scripts/`, `tests/`, `docker/`, `experiments/`, `results/` | Release 1.0.4: gateway, testbed, analysis code and official results |
| `datasets/` | Generated data and supplements; the full dataset `IoT-AI-Escalation-Dataset-v1.0` is a release asset |
| `external_validation/` | External validation on the AI-Traffic-Analysis dataset (code, configurations, tests, results, reports) |
| `PROJECT_GUIDE.md` | Guide to the combined folder and the external validation |
| `GETTING_THE_DATA.md` | How a clone obtains the three large release assets |
| `CITATION.cff`, `THIRD_PARTY_NOTICES.md` | Citation metadata and third-party notices |

## Quick start

```bash
bash scripts/fetch_release_assets.sh                       # dataset and large result folders, verified by SHA-256
sha256sum -c --quiet CHECKSUMS.sha256 && echo "release 1.0.4: all files verified"
bash scripts/reproduce.sh check
bash scripts/reproduce.sh setup                            # uv 0.13.7, Python 3.12.16, locked packages
bash scripts/reproduce.sh smoke                            # tests
bash scripts/reproduce.sh analysis                         # recalculates every result from the dataset
```

[REPRODUCE.md](REPRODUCE.md) describes every command, the expected outputs and the container workflow. [PROJECT_GUIDE.md](PROJECT_GUIDE.md) describes the external validation.

## Data

* **Generated dataset** (`IoT-AI-Escalation-Dataset-v1.0`): published as an asset of the GitHub release `v1.0.4`; see [GETTING_THE_DATA.md](GETTING_THE_DATA.md).
* **External dataset** (AI-Traffic-Analysis, version v2, Zenodo record 21620136): not redistributed, because its record declares no license. The external validation downloads it from Zenodo and verifies every file.

## Security note

No private keys or credentials are included. All keys in the testbed are test keys generated locally by `scripts/gen_keys.py` into `secrets/`, which git ignores; `datasets/supplements/v1.0-public-keyring/` holds only public keys. The integrity controller is simulated. The testbed is a research prototype and is not intended for production use.

## Platforms

Release 1.0.4 was reproduced on Ubuntu under WSL2 on Windows 11 and, for the analysis, on macOS (see `REPRODUCE.md` and `results/cross_platform/`). The external validation was run on Ubuntu under WSL2 on Windows 11 only.

## Citation

See [CITATION.cff](CITATION.cff).

## License

No license has been applied yet. Until a license file is added, all rights are reserved by the author.
