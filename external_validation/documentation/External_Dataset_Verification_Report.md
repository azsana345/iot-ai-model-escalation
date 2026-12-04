# External Dataset Verification Report

Dataset: **AI-Traffic-Analysis**, Zenodo record 21620136
Audit date: 2026-12-02. Source of every statement below: the Zenodo API record (saved as `zenodo_record_21620136.json`), the downloaded archives, and direct inspection of the packet captures.

## 1. Provenance

| Item | Finding |
|---|---|
| Repository | Zenodo, https://zenodo.org/records/21620136 (HTTP 200) |
| DOI | 10.5281/zenodo.21620136, resolves to the record |
| Concept DOI | 10.5281/zenodo.21617585 (all versions) |
| Versions | Two records under the concept: 21617586 and 21620136, both published 2026-07-27. 21620136 is the latest. Neither carries a version label, so "Version 2" is an inference from the order, not a label set by the creators |
| Title | AI-Traffic-Analysis |
| Publication date | 2026-07-27 (record created 2026-07-28) |
| Creators | "Anonymous"; no affiliation, ORCID or contact |
| Associated publication | None listed (no related identifiers, no references) |
| Resource type | Dataset, open access |
| **License** | **None declared.** The record has no license field. Without a license, the default is that no redistribution right is granted. The data is used here for analysis only; the extension package will contain download scripts and checksums, not the data |

## 2. What the dataset contains (verified)

- Purpose stated by the creators: fingerprinting and identifying the underlying language model from network traffic behaviour.
- Collection: an agent client talking to a local LLM inference service. Each model runs behind its own container host name (`llm-<model>:8000`).
- **Encryption: none in the captures.** The record says "encrypted network traffic", but the packets carry plain HTTP/1.1: `GET /health`, then `POST /generate` with `Accept: text/event-stream`, answered with `Transfer-Encoding: chunked` server-sent events. There is no TLS handshake in any inspected capture.
- Serving software: a single implementation, a `uvicorn` server exposing `/health` and `/generate`.
- Link type Ethernet (DLT 1), snapshot length 262,144 (full payloads), TCP port 8000, plus a few mDNS/IGMP/ICMPv6 background packets.
- Naming: `M{model}-C{category}-P{prompt}-S{sample}.pcap`.

| Archive | Files | Content |
|---|---|---|
| captures-complete-data.zip (1.45 GB, 8.08 GB unpacked) | 60,000 pcap (folder `captures-final/`) | 10 models × 60 prompts (6 categories × 10) × 100 samples |
| features-complete.zip | 60,000 JSON | 35 unnamed numeric features + model name per capture |
| captures-temp03/05/07.zip | 600 each | 10 models × 60 prompts × 1 sample at temperature 0.3/0.5/0.7 |
| captures-delay.zip | 1,000 | 10 models × 10 prompts × 10 samples, one category, delay condition |
| captures-crafted.zip | 1,000 | 10 models × 10 prompts × 10 samples, crafted prompts |
| features-crafted-prompts.zip | **800** | covers only 8 of the 10 crafted prompts: a discrepancy with the 1,000 captures |
| captures-scalability.zip (261 MB unpacked) | 2,000 pcap | **20 models** (the 10 above plus 10 not in the main set) × 10 prompts × 10 samples |

Models 1–10: haolunli-llama-3.2-3b-srl, xtra-computing-xtragpt-3b, unsloth-phi-4-mini-reasoning, patronusai-glider, nvidia-acereason-nemotron-1.1-7b, qwen-qwen2.5-7b-instruct, typhoon-ai-llama3.1-typhoon2-8b-instruct, rfrancu-llmtwin-llama-3.1-8b, qwen-qwen3-14b-base, megascience-qwen3-14b-megascience. The "size" field is "?" for every model.

## 3. Labels available

Available per capture: model identity, prompt category, prompt id, sample id, robustness condition.
**Not available:** any non-AI traffic, any approved/unauthorized or policy label, agent identity or claims, integrity evidence, organisational context, timestamps relative to any authorization decision.

## 4. The creators' feature files

The 35 feature values per capture have no names or definitions anywhere in the record. They cannot be shown to be equivalent to the eight features of this project and are therefore **not used**; features are re-extracted from the raw captures with the project's own frozen extraction code.

## 5. Suitability

- Suitable for: evaluating the network-detection component on AI inference traffic collected independently, with an unseen serving implementation and ten unseen model families; model identification; open-set recognition; robustness to temperature, delay and prompt crafting.
- Not suitable for: binary classification on its own (one class only), authorization evaluation (no policy, identity or provenance evidence), encrypted-traffic claims (the traffic is plaintext).
- Risks: anonymous creators and no paper, so collection details (hardware, network path, client code) cannot be checked; no license.
