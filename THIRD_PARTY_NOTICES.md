# Third-party notices

This repository does not include third-party source code, model weights or third-party datasets. The components below are installed, pulled or downloaded by the scripts at run time and keep their own licenses. Licenses of Python packages are taken from the package metadata installed in the reference environment (`uv.lock`).

## Python packages (direct dependencies)

| Package | Version in the reference environment | License (package metadata) |
|---|---|---|
| fastapi | 0.162.5 | MIT |
| uvicorn | 0.54.0 | BSD-3-Clause |
| httpx | 0.28.1 | BSD-3-Clause |
| pydantic | 2.14.3 | MIT |
| cryptography | 50.0.2 | Apache-2.0 OR BSD-3-Clause |
| PyYAML | 6.0.3 | MIT |
| numpy | 2.5.4 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 |
| pandas | 3.1.1 | BSD-3-Clause |
| scipy | 1.18.1 | BSD License |
| scikit-learn | 1.9.1 | BSD-3-Clause |
| matplotlib | 3.11.2 | Matplotlib License (PSF-based) |
| dpkt | 1.9.8 | BSD |
| pytest (tests) | 9.2.0 | MIT |

Transitive dependencies and their exact versions are listed in `uv.lock`.

## Container images (pulled at build time, pinned by digest in `docker/`)

| Image | Use |
|---|---|
| `python:3.12.16-slim` | Base image of the analysis and testbed containers |
| `ghcr.io/astral-sh/uv:0.13.7` | Installs the locked Python packages |
| `ollama/ollama:0.40.16` | Serves the local and approved models in the testbed |
| `ghcr.io/ggml-org/llama.cpp` | Serving software of part of the unknown AI endpoints |
| Alpine image (`docker/Dockerfile.netobs`) | Base image of the network observer |

Each image is distributed under the licenses of its own components.

## Language models (pulled at run time, weights never redistributed)

| Model tag | Role | License |
|---|---|---|
| `qwen2.5:0.5b` | Local model of the edge agents; known unauthorized endpoint | Apache-2.0 (as recorded in `configs/experiments/global.yaml`) |
| `qwen2.5:3b` | Approved larger model | Qwen Research License (as recorded in `configs/experiments/global.yaml`): only outputs are published, never weights |
| `smollm2:135m`, `granite4:350m`, `tinyllama:1.1b` | Unknown AI endpoints | Each model's own license; the license layer of every pulled model is recorded by digest in `configs/models.lock.json` and `configs/models_extra.lock.json` |

## External dataset (not redistributed)

AI-Traffic-Analysis, version v2, Zenodo record 21620136 (DOI 10.5281/zenodo.21620136), associated with: S. Pouryousef et al., "A large-scale benchmark and risk assessment of traffic analysis attacks on cloud LLM services", arXiv:2609.31877v2 [cs.CR], 2026. The Zenodo record declares no license, so no file of the dataset is included. The external validation downloads the data from Zenodo and verifies every file. This repository contains only results computed from it (aggregate tables, figures, reports) and metadata needed to reproduce them (file manifest with checksums, feature and label mappings, and the prompt-level train/test partition). The code repository associated with that paper is licensed separately; none of its code is included here.
