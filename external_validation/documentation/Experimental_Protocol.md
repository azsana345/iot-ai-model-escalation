# Experimental Protocol (frozen before the full run)

Frozen on 2026-12-02 after the smoke run (600 captures per archive, quick mode) and **before** any full external test result was computed. The hashes of
the configuration and code at freeze time are in `protocol_freeze.json`. Any later change is reported as exploratory in the results report.

## Research questions

- **ERQ1.** How well do the frozen original detectors generalize to independently collected AI traffic? (E1)
- **ERQ2.** How do model family, prompt category, temperature, delay and prompt crafting affect detection? (E5, E8)
- **ERQ3.** Does training with compatible data from both sources improve generalization, and at what cost on the original test set? (E4, with size-matched controls)
- **ERQ4.** Which features transfer across datasets? (E7: ablation, permutation importance, KS/Wasserstein/SMD, PCA, dataset-source classifier)
- **ERQ5.** How reliable is open-set recognition on independently collected AI traffic? (E6)

## Hypotheses (directional, stated in advance)

- **H1.** The frozen gradient-boosting detector flags a smaller share of external `/generate` exchanges than its in-distribution recall (0.850).
- **H2.** Adding external training data (T1, condition B) raises external recall over original-only training (A) and keeps the original-test FPR within 0.01 of A.
- **H3.** The two datasets' AI exchanges are separable by a dataset-source classifier (AUC > 0.9). This would mean collection-environment differences dominate.
- **H4.** The original open-set method rejects external exchanges as unknown at a rate different from its in-distribution unknown recall (0.584). The direction is not predicted.

## Prediction targets

- **T0 (original target, frozen models):** unapproved-AI exchange. External exchanges are positive by a **synthetic policy assignment**: an AI endpoint the organisation never registered is an unknown AI endpoint. External data has one class only, so only the flagged share (recall) is reported.
- **T1 (shared):** AI-service exchange (approved, known-unauthorized or unknown AI endpoint) vs non-AI service exchange. External: all positive.
- **T2:** model identity (10 classes), external only.
- **No authorization target.** UAR and LAR are not computed on external data.

## Data and units

- **Original:** detection view of release 1.0.4, the original partitions unchanged (dev1 train, dev2 validation, final1–3 test). The original test runs never enter any training or threshold set; this is asserted in code.
- **External main set:** 60,000 captures, 120,005 exchanges. The primary unit is the `POST /generate` exchange (59,999); `GET /health` (60,006) is reported separately.
- **Data issues, kept and documented:** 5 captures with no exchange, and 4 captures with several requests.
- **External partition:** whole prompts, 6/2/2 per category, seed 20270201, giving 36/12/12 prompts; all models and samples of a prompt stay together.
- **Robustness conditions** are test-only:
  - temperature 0.3/0.5/0.7, with global prompt ids;
  - delay and crafted, with prompts 1–10 inside one category, mapped to global ids;
  - scalability, **new models only**: 800 scalability captures of main-set models are byte-identical copies of main captures and are excluded.
- For trained models, robustness results are also reported on prompts not seen in training or validation.

## Features

The original eight (`log_duration, log_ttfr, log_tail, req_packets, resp_packets, log_req_bytes, log_resp_bytes, log_resp_req_ratio`). They are computed by the original, unchanged extraction code. No identity, time, file, prompt or model id is a model input.

## Models

The six original classifiers with the original hyperparameters (`configs/evaluation/official_v1.yaml`); no new search space, so the budget equals the original. Also:
- baselines: majority, known-bad list, not-sanctioned list, and the registry+timing rule, all rebuilt as in the original;
- the frozen official models;
- training seeds 20270201–05 for new models;
- the SVM is trained on a seeded stratified sample of 12,000 rows when a training set is larger (same rule everywhere).

## Thresholds and selection

- Validation only:
  - T0 frozen: the official validated thresholds;
  - T1 condition A and D: dev2;
  - T1 B and C: dev2 + external validation;
  - open set: 95% known acceptance on validation.
- Thresholds use the original macro-F1 grid.
- Nothing is selected on a test set.

## T1 training conditions (E4)

- **A:** dev1 only.
- **B:** dev1 + all external training POST.
- **C:** dev1 + external training POST sampled to the number of dev1 AI exchanges, balanced over models.
- **D:** dev1 + the same number of resampled dev1 AI exchanges, so more rows but no new diversity.

C vs D separates diversity from sample size.

## Metrics and statistics

- Binary metrics from the original `metrics.binary` where both classes exist. For one-class external data: the flagged share with numerator, denominator and 95% cluster-bootstrap interval.
- Multiclass metrics from `metrics.multiclass`; open-set metrics from `metrics.open_set`.
- ECE.
- Bootstrap: 2,000 resamples, seed 20270202. Clusters are (condition, prompt) for external and run|event for original.
- Seeds: mean, SD and per-seed values.
- McNemar exact test on identical observations.
- Domain shift: two-sample KS, Wasserstein, standardized mean difference, PCA, and a dataset-source gradient-boosting classifier (AUC).

## Not applicable (with reasons)

- **E3:** no negative class in external data.
- **E9:** no identity, policy, integrity or decision ground truth.
- **E5 for serving implementation, protocol and collection session:** one value each.

## Invalidity criteria

An experiment is reported as failed or invalid if:
- a leakage check fails;
- a frozen model does not reproduce the official test predictions;
- the rebuilt open-set method does not reproduce the official open-set predictions;
- any external test prompt appears in a training or threshold set.
