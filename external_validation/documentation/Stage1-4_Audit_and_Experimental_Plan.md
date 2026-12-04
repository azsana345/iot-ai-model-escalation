# Research Extension: Stage 1–4 Audit and Proposed Experimental Protocol

> Note added after implementation: one statement below is corrected. The released original detection view has no approved-model exchanges, so the
> original target and the shared task T1 coincide on the original data (see Dataset_Compatibility_Report.md §3 and Protocol_Deviations.md).

Status: **proposal for approval.** No extension code has been written, no model has been trained and no external test result has been looked at.

## Stage 1. Original project (verified 2026-12-02)

- Baseline: the submitted package `Final Project- Sana Azizi/IOT project for Reproducing-Sana Azizi.zip` (sha256 `ce8d08a9…5487`), release **1.0.4-reproduction**, extracted to `original_baseline/` and made read-only.
- Checksums: **2,001/2,001 project files** and **914/914 dataset files** verified. A before-snapshot of all 2,004 files is in `original_baseline/before_all_files.sha256`.
- Git: the project has no commit history ("no commit yet" in the manifest); provenance therefore rests on the checksum manifests.
- Official values (from `results/official/tables`) agree with the brief: gradient boosting, threshold 0.80, cross-run test: accuracy 0.976001, precision 0.937888, recall 0.850362, F1 0.891983, macro-F1 0.939242, ROC-AUC 0.99588, FPR 0.007428, TP/FP/FN/TN 1057/70/186/9354. Policy v1.0: UAR 0.144711, LAR 0.594017. No discrepancy.
- Original prediction target (`y_ai_escalation`): 1 for an exchange with a **known-unauthorized or unknown** AI endpoint; 0 for benign services **and for the approved AI model**. It is "unapproved AI exchange", not "AI vs non-AI".
- Detection view: 17,025 exchanges; train (dev1) 2,789 (376 positive), validation (dev2) 3,569 (375), test (final1–3) 10,667 (1,243). HTTP 8,655 / HTTPS 8,370.
- Resources: 158 GB free on C:, WSL 7.8 GB memory + 4 GB swap, 10 CPU threads, no GPU.
- Pre-existing issues: none found in this audit. The other project folder (`C:\Users\<user>\Projects\IIoT-DriftEscalation`, 11.2 GB, budget-aware SLM–LLM IIoT intrusion detection) is unrelated: nothing in this project references it.

## Stage 2. External dataset

See `External_Dataset_Verification_Report.md`. Short version: the record exists and the DOI resolves, but the creators are anonymous, there is no paper and **no license**. The captures are **plaintext HTTP**, not encrypted, from **one serving implementation** (uvicorn, `/generate` with server-sent events), and contain **AI traffic only**.

## Stage 3. Compatibility

### Features: the original eight can be reproduced exactly

The original extractor `iotesc/dataset/netflow.py` (`read_pcaps`, `exchanges`) and `iotesc/ml/features.py` (`add_features`) run **unchanged** on the external captures, imported from the read-only baseline. Tested on 6 captures: each gives two exchanges, a `GET /health` (93 B request, 181 B response) and the streamed `POST /generate` (7–71 s, 13–183 kB response).

| Feature | Definition (original code) | External status |
|---|---|---|
| log_duration | log1p(last data packet − first request data packet), s | identical computation |
| log_ttfr | log1p(first response data packet − start), missing → duration | identical |
| log_tail | log1p(duration − ttfr) | identical |
| req_packets / resp_packets | data-bearing TCP packets client→server / server→client | identical |
| log_req_bytes / log_resp_bytes | log1p(TCP payload bytes from IP total length) | identical; uses IP length, so the different snap lengths (128 vs 262,144) do not matter |
| log_resp_req_ratio | log1p(resp) − log1p(req) | identical |

Segmentation is the original one: a new exchange starts when the client sends data after the server has. Port 8000 is already one of the original service ports. TLS filtering applies only to port 8443 and is never triggered (as for the original HTTP half). Each capture starts with a new connection. Remaining differences, documented rather than corrected: one client and server pair per capture, a different network (container host names, real Ethernet with background mDNS), and different hardware.

**Not used:** the creators' 35 unnamed features (undefined), IPs, ports, host names, file names, timestamps, prompt or model ids as inputs.

### Labels and tasks

| Task | Original | External | Use |
|---|---|---|---|
| T0 frozen target: unapproved AI exchange | real labels | **synthetic policy assignment**: an endpoint not registered by the organisation that serves AI is, by the original policy, an *unknown AI endpoint*, so y = 1 | recall only (one class) |
| T1 shared: AI-service exchange vs non-AI service | AI = approved, known-unauthorized and unknown endpoints; non-AI = benign services (from the endpoint ground truth) | all exchanges to the LLM service = AI | combined training; external side recall only |
| T2 model identification (10 classes) | – | real labels | within external |
| Authorization (UAR/LAR) | real | **none** | not applicable |

`/health` exchanges are AI-endpoint traffic by the destination rule but are not inference; they are reported separately, and the primary external unit is the `/generate` exchange.

### Compatibility matrix

| Exp. | Status | Reason |
|---|---|---|
| E0 baseline reproduction | VALID | `reproduce.sh analysis` in a writable copy of the baseline |
| E1 original → external (frozen models) | VALID, recall only | one class; label is a policy assignment |
| E2 external within-dataset | VALID for T2 (model identification), INVALID for binary | no negative class |
| E3 external → original | **NOT APPLICABLE** | a binary detector cannot be trained from positives only |
| E4 combined training (T1) | CONDITIONALLY VALID | external adds positives only, so "external = AI" is confounded with the source; a dataset-source classifier and sample-size-matched controls are mandatory |
| E5 leave-one-domain-out | VALID per model (10 folds) for T1 recall and T2 open set; NOT APPLICABLE for serving software, protocol and session (one each in the external data) | |
| E6 open set | VALID: the frozen original open-set method on external traffic (should all be "unknown"), and within-external with held-out models plus models 11–20 from the scalability set | |
| E7 feature ablation | VALID | timing-only, counts-only, sizes-only, leave-one-feature-out |
| E8 robustness | VALID | temperature 0.3/0.5/0.7, delay and crafted-prompt captures as separate conditions; reference = held-out main-set prompts (the main set's temperature is not documented) |
| E9 authorization integration | **NOT APPLICABLE** for UAR/LAR | no identity, policy, integrity or decision ground truth; at most an illustrative replay of the network veto, which is E1 in another form |

## Stage 4. Proposed protocol (to be frozen before any external test result is seen)

**Hypotheses.**
- H1: the frozen detector's recall on external `/generate` exchanges is well below its in-distribution recall (0.850). This is expected from the 0.111 recall on unseen serving software.
- H2: adding external training data (T1) raises external recall without raising the false-positive rate on the original test set.
- H3: size features transfer worse than timing features.
- H4: open-set rejection flags external traffic as unknown at a higher rate than the in-distribution unknown rate (0.584).

**Partitions.**
- *Original:* unchanged; dev1 trains, dev2 validates, final1–3 test. The test runs are never used for fitting or thresholds.
- *External main set:* grouped by **prompt id**. Per category, 6 prompts train, 2 validation and 2 test, so 36/12/12 prompts. All models and all 100 samples of a prompt stay in one partition, and the assignment uses a fixed seed (20270201).
- *Robustness and scalability sets:* test-only.

**Models.**
- The six original classifiers with their original configurations and search spaces, so new models get the same budget.
- Baselines: majority class, the original rule-based baseline, and the frozen original models.
- Five training seeds (20270201–05) per new model; mean, standard deviation and per-seed results are reported.

**Thresholds.** Chosen on validation only:
- original dev2 for E1;
- dev2 plus external validation for E4;
- external validation for E2.

**Metrics.**
- All the metrics from the brief where both classes exist; recall with a cluster bootstrap CI where only positives exist.
- Unknown rejection, coverage and selective risk for open set.
- Expected calibration error (ECE), training time and inference time.

**Statistics.**
- Cluster bootstrap with 2,000 resamples: clusters are prompts (external) and run|event (original).
- McNemar for paired comparisons on identical observations.
- Effect sizes with CIs.
- Kolmogorov–Smirnov and Wasserstein per feature, PCA, and a dataset-source classifier for domain shift.

**Leakage checks.** Automated before training:
- no identity, time, file or label columns among the features;
- disjoint prompt groups;
- no duplicate feature rows across partitions;
- the original test runs absent from all training data.

**Registry.** Every planned, failed, discarded and not-applicable experiment is listed with its reason.

## Resources and timing (estimates)

- Downloads: 1.65 GB (in progress, MD5 verified per file).
- Feature extraction: read directly from the archives, without unpacking about 10 GB. Estimated 30–60 min on 8 processes; output about 130,000 exchanges, under 50 MB.
- Experiments: under 1 hour CPU in total.
- Implementation, tests, reports, Docker and packaging: most of a working day.

## Protection of the original project

- The baseline copy is read-only, with before and after checksum snapshots.
- `~/unauthorized-ai-model-escalation-iot`, `Complete Master Research Project` and the submission folder are never written.
- Original code is imported from the read-only baseline, never edited.
- Same `uv.lock`; no new packages are expected, and any that are needed go into a separate extension lock.
- New results live only under `Research_Extension_External_Validation/`.
