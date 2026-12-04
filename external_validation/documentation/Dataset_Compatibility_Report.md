# Dataset Compatibility Report

Original: IoT-AI Escalation Trust and Authorization Dataset v1.0 (release 1.0.4). External: AI-Traffic-Analysis, Zenodo 10.5281/zenodo.21620136.

## 1. The two research components

| Component | Can the external data evaluate it? | Why |
|---|---|---|
| A. Network detection and classification | **Partly** | it contains real AI inference traffic with full packet captures, but no non-AI traffic |
| B. Trust-aware authorization (12 predicates, ALLOWED/DISALLOWED/UNRESOLVED, UAR/LAR) | **No** | it has no agent identity, signed requests, integrity evidence, organisational policy or authorization ground truth |

External AI traffic is not unauthorized AI traffic. Whether a request is authorized depends on policy, identity, provenance and integrity, none of which exists in the external data.

## 2. Feature compatibility: exact

The eight original features were recomputed from the external packet captures with the **original, unchanged** code (`iotesc.dataset.netflow.read_pcaps`, `exchanges`; `iotesc.ml.features.add_features`). The installed package is built from the baseline source and verified by checksum. The creators' own 35 features are unnamed and undocumented, so they are not used.

| Aspect | Original | External | Effect |
|---|---|---|---|
| Link layer | Ethernet | Ethernet | none |
| Snap length | 128 bytes | 262,144 bytes | none: payload bytes come from the IP total length |
| Port | 8000/8080/8443/11434 | 8000 | none: 8000 is an original service port |
| Encryption | half HTTP, half HTTPS (TLS records filtered on 8443) | plaintext HTTP only (the record's "encrypted" description is not borne out by the captures) | comparable to the original HTTP half only |
| Segmentation | a new exchange when the client sends after the server | same code | identical |
| Retransmissions | counted as sent, no deduplication | same | identical |
| Connection reuse | exchanges split inside a connection | same; every external capture starts a new connection | identical rule |
| Streaming | server-sent chunks counted as response packets | same | identical |
| Units per capture | many exchanges per run | 2 (GET /health, POST /generate) in 65,791 of 65,800 captures; 5 with none, 4 with several requests | kept as extracted |
| Decision-time availability | feature known when the exchange ends | same | identical |

## 3. Label compatibility

| Task | Original | External |
|---|---|---|
| T0, the frozen target `y_ai_escalation` | 1 = known-unauthorized or unknown AI endpoint; 0 = benign service | every exchange = 1 by a **synthetic policy assignment**: an AI endpoint the organisation never registered is, by the original policy, an unknown AI endpoint |
| T1, shared "AI-service vs non-AI-service exchange" | AI = approved, known-unauthorized or unknown endpoint | every exchange = 1 (the destination is an LLM service) |
| T2, model identity (10 classes) | none | real labels from the file names |
| Authorization | real | **none** |

**Correction to the Stage 1–4 plan, found during implementation.** The released detection view (`ml_ready/escalation_detection.csv`) contains only agent-egress exchanges:
- 10,171 benign-unregistered;
- 4,860 benign-sanctioned;
- 1,124 unknown;
- 870 known-unauthorized.

It contains **no approved-model exchanges**. The original target therefore equals T1 on every original row (checked in code). The plan's statement that "approved traffic is negative in T0" describes the extraction code path, not the released view. As a result, T1 differs from T0 only in how the external data is labelled (positive in both). This does not change any experiment; it is stated here so that no reader expects an approved-model class in the original evaluation.

## 4. Valid, conditionally valid and invalid experiments

| Experiment | Status | Reason |
|---|---|---|
| E0 baseline reproduction | valid | original pipeline |
| E1 frozen models on external | valid, recall only | one class; synthetic policy label |
| E2 within-external | valid for T2; invalid for binary | no negative class |
| E3 external → original | **not applicable** | positives only; no binary detector can be trained |
| E4 combined training | conditionally valid | external adds positives only, so source and label are confounded; checked with a dataset-source classifier and size-matched controls |
| E5 leave-one-domain-out | valid for model and prompt category; not applicable for serving software, protocol and session | one value each |
| E6 open set | valid | the original method on external traffic; new models in the scalability set; leave-one-model-out |
| E7 feature ablation and domain shift | valid | |
| E8 robustness | valid | temperature, delay, crafted prompts, new models; scalability copies of main captures excluded |
| E9 authorization integration | **not applicable** | no authorization evidence or ground truth |

## 5. Data anomalies found and how they are handled

- **Copied captures.** 800 scalability captures (8 models × 10 prompts × 10 samples) are byte-identical to main-set captures. The 1,002 scalability exchanges of main-set models are excluded; only the 10 models absent from the main set are used as new traffic.
- **Prompt numbering.** Crafted, delay and scalability number prompts 1–10 inside one category. They are mapped to the main numbering (10·(c−1)+p), which the byte-identical copies confirm. Crafted prompts may be new texts; mapping them can only shrink the "unseen prompt" subsets.
- **Crafted feature files.** `features-crafted-prompts.zip` has 800 entries for 1,000 crafted captures. This is irrelevant here because features are re-extracted from the captures.
- **Broken captures.** 5 captures have no TCP exchange. 4 captures have 5 or 10 exchanges: 2 main-set captures and their 2 scalability copies. They are kept, never removed to improve results.
- **Constant feature.** `req_packets` is constant (2) for all external `/generate` exchanges.
