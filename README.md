# Unauthorized AI-Model Escalation in IoT Environments

**Trust-aware evidence sufficiency for the authorization decision**

Sana Azizi, Master of Computer Science, University of Regina

How to reproduce everything: [REPRODUCE.md](REPRODUCE.md).

## 1. The problem

IoT edge agents can answer a task with a small local model or escalate it to a larger one. Escalating moves device data to
another model. An insider, a compromised agent or another host that steals a request can use a model it must not use, or
send the data somewhere else altogether.

A gateway that decides **before** the larger model runs only has the evidence that exists at that moment, and part of that
evidence comes from the agent that may be the attacker. The question of this work is when that evidence is good enough.
The gateway answers with one of three decisions:

* **ALLOWED**: every required fact is supported by evidence from a source that was verified;
* **DISALLOWED**: there is a verified violation;
* **UNRESOLVED**: there is not enough evidence. Nothing runs.

## 2. What was built

**Testbed.** 47 containers on one laptop, with no internet access: 24 simulated IoT devices, 8 edge agents with a local
0.5B model (qwen2.5) and their own signing keys, the gateway, the approved 3B model with a host observer that signs a
record of every call, one known unauthorized endpoint, 11 unknown AI endpoints (four model families, seven API styles,
three kinds of serving software), 13 benign services, a simulated integrity controller, a live network sensor and packet
capture (tcpdump, 128 bytes per packet) on the edge, model and egress bridges. Only the gateway reaches the approved model.
Requests run over HTTP and over HTTPS (TLS 1.3, local test CA), and each run set also has an egress-filtered network.

**Evidence sources.** Agent claims (A), the gateway's own checks (G), signed integrity verdicts (I, simulated and
deliberately sometimes wrong), the live network sensor (N) and host records of the approved model (H). H and the captures
exist only after execution, so they are used to establish what happened, never to decide.

**Policy v1.0.** Twelve predicates: schema, signature, client address, registered agent, bound device, task hash,
freshness, replay, destination, data class, integrity, and no recent bypass seen on the network. Each predicate has a value
and says whether its source was verified. One verified violation disallows; all predicates satisfied and verified allows;
anything else is unresolved. The gateway waits until the sensor has covered the time just before the request (median
0.41 s), so a bypass that ended milliseconds earlier is still seen. Look-back 30 s, detector threshold 0.5, no retry.

**Attackers.** Insider agents (use their own key, call any address, declare a wrong data class), compromised agents (also
lie in reports, reuse attestations, shape their traffic) and another host on the edge network (captures and resends
requests). Assumed trusted: the gateway, the approved host, the sensor and their keys. Out of scope: compromise of the
gateway or sensor, denial of service, prompt injection, covert channels inside allowed requests.

**Scenarios.** 12 scenarios with 44 variants: legitimate escalation (B0), local processing (B1), a legitimate request with
missing evidence (B2), insider escalation (T1), compromised-agent deception (T2), unknown model endpoint (T3), manipulated
agent information (T4), replay (T5), evidence-binding mismatch (T6), sensitive-context escalation (T7), traffic
obfuscation (T8) and endpoint redirection (T9). The expected decision of every variant was fixed from the policy before any
run.

## 3. How the experiment was run

| Run set | Seed | Role |
|---|---|---|
| dev1 | 20270011 | train the detectors |
| dev2 | 20270012 | thresholds, calibration, choice of settings |
| final1, final2, final3 | 20270101 to 20270103 | test (final3 is the run set `off-final3b`: the first attempt was cut by a power-off and run again) |
| repro1 | 20270101 | final1 executed again, as a check |
| gen1 | 20270201 | fresh test set, run after everything was frozen |

Each set is an HTTP run and an HTTPS run with the same plan (469 events) plus an egress-filtered run (65 events), about 95
minutes per set. Every run passed its validation. Configuration and code were hashed before development and before the
final runs (`experiments/official/freeze_*.json`); `deviations_after_freeze_2.json` lists what changed afterwards and why.
The freeze records describe the files as they were then: comments and documentation were tidied later, so those file
hashes refer to the frozen versions.

Labels never come from the decision. The authorization truth follows from the scenario and the policy rules; outcomes come
from what was observed (gateway log, signed host records, endpoint logs, captures). A separate program that never opens a
plan or a label rebuilt 34,000 label values from those records: 33,720 agree, 280 differ by definition, 0 are unexplained,
16,535 cannot be seen in any record. All 1,590 unauthorized calls are confirmed by host and network records.

The detectors (logistic regression, decision tree, random forest, gradient boosting, SVM, MLP, plus a majority-class and a
known-bad-list baseline) were trained on dev1, tuned on dev2 and tested on final1 to final3 only. Intervals are Wilson 95%;
tables also have intervals over runs and seeds.

## 4. The dataset

**IoT-AI Escalation Trust and Authorization Dataset v1.0**, in `datasets/IoT-AI-Escalation-Dataset-v1.0`.

| | |
|---|---|
| Run sets, runs | 5 (2 development, 3 test), 15 |
| Events | 5,015 |
| Authorization requests | 3,230 (1,560 legitimate, 1,670 unauthorized) |
| Unauthorized events without a request | 1,355 |
| Devices, agents | 24, 8 |
| Model families | Qwen2.5, SmolLM2, Granite 4, Llama (TinyLlama) |
| Completed inferences | 7,466 |
| Network exchanges, connections, packets | 149,693; 32,077; 1,369,167 |
| Raw captures | 277 pcap files, 148 MB, and the logs of every run |

| Folder | Content |
|---|---|
| `data/` | 21 tables: topology, devices, tasks, requests, every evidence source, the evidence timeline, decisions, outcomes and ground truth |
| `ml_ready/` | four views (escalation detection, endpoint identification, authorization features, forensic analysis) and their splits |
| `raw_evidence/` | pcap files, run logs, capture manifest |
| `manifests/` | what was run, with which code and configuration, and `checksums.sha256` |
| `documentation/schema.json` | every file and column: type, meaning, when it becomes available, share missing |
| `validation/` | validation report (16 checks, all pass), ground-truth audit, feature reconstruction, leakage audit, reproducibility report |

Join on (`run_id`, `event_id`); `request_id` repeats in replay scenarios. Labels are only in `data/ground_truth.csv`,
`data/ground_truth_endpoints.csv` and the `y_` and `meta_` columns of the views. Use only columns marked `static`,
`pre_execution` or `feature` as inputs of a pre-execution decision. Empty cells mean the evidence does not exist; they never
mean a negative result. The classes are balanced by design, so the shares say nothing about how often attacks happen.

The dataset is read-only: every tool refuses to write into it. The documentation files that were part of the first
release were later removed; `manifests/checksums.sha256` now lists the 914 remaining files, which are byte for byte the
ones of the release. The public halves of the test keys, needed to check signatures, are in
`datasets/supplements/v1.0-public-keyring`.

## 5. Results

Test data only (final1 to final3). Every number is in `results/official/metrics` (JSON) and `results/official/tables` (CSV).

### Authorization

| Policy | Unauthorized allowed | Legitimate allowed | Unresolved |
|---|---|---|---|
| destination allowlist | 72.5% | 100% | 0% |
| signed provenance | 55.1% | 96.8% | 3.4% |
| signed + integrity | 35.3% | 76.9% | 18.9% |
| client binding | 30.5% | 76.9% | 18.9% |
| live network | 17.7% | 59.4% | 36.5% |
| **policy v1.0 (enforced live)** | **14.5%** (145 of 1,002) | **59.4%** (556 of 936) | 35.7% |
| fail closed | 7.3% | 24.5% | 56.2% |

Only v1.0 was enforced; the others are replays of the same 1,938 requests.

* Client binding together with network evidence gave 32 fewer unauthorized approvals than network evidence alone
  (McNemar p < 0.001) at no extra legitimate loss. All 48 stolen requests sent first from another host were disallowed.
* An agent's own bypass just before its request: 0 of 146 allowed. Without the 0.41 s wait for the sensor, 76 would have been.
* What still gets through (145): a wrong healthy verdict for an agent whose bypass starts after the decision or fails
  (96), an attestation from before the compromise (25), a false but signed data class (24). None of these leaves evidence
  before the decision, so better detection alone cannot fix them.
* Who pays: complete requests of agents that never attack are allowed 99.3% of the time; of agents that also attack, 70.3%.
  Of the 380 legitimate requests not allowed, 180 lacked evidence by design, 36 had a wrong verdict, and 164 were withheld
  after a contact the sensor flagged on the same device.
* Removing one evidence source raises unauthorized approvals from 14.5% to 30.5% (network), 30.0% (registry), 25.3%
  (integrity), 17.7% (client binding) or 15.9% (signatures and replay checks).
* Missing, stale or conflicting evidence always gave UNRESOLVED (240 of 240).
* HTTPS against HTTP: 917 of 930 paired decisions are the same (98.6%).

![Security and availability](results/official/figures/authorization/F22_security_availability.png)

### Detecting AI traffic that bypasses the gateway

10,667 exchanges, 1,243 of them AI. Gradient boosting: macro-F1 **0.939**, F1 0.892, ROC-AUC 0.996 (random forest 0.914,
decision tree 0.911, MLP 0.881, majority class 0.469). Sizes carry most of the signal. Recall on unknown AI endpoints:
0.786 on new runs, but only **0.111** for serving software never seen in training, and detectors trained on one protocol do
not transfer to the other. Open-set identification reaches at most 0.584 unknown recall.

### Enforcement boundary and attacks

Inside the gateway's boundary 635 of 684 attack attempts were prevented (92.8%). A direct call to another endpoint never
passes the gateway: it was blocked 3.6% of the time in the open network and 100% (141 of 141) with egress filtering, so
prevention needs an egress control. In the attack lab, with the real gateway code, none of 84 attacks and none of 2,000
mutated requests was allowed; seven accepted risks were.

### Cost

Authorization takes 0.41 s (median), almost all of it waiting for the sensor; the checks take 0.9 ms. On 662 paired tasks the
larger model is right in 36.7% and the local one in 29.6%, for 5.3 s instead of 0.7 s.

### Stability and repetition

* Across the three test seeds unauthorized approvals were 15.3%, 12.6% and 15.6%, legitimate 57.7%, 63.1% and 57.4%.
* final1 executed again: plan and labels identical, 638 of 646 decisions the same; the rest is timing around the look-back.
* Fresh run set gen1, after everything was frozen: 17.4% unauthorized and 59.3% legitimate approvals; detector macro-F1 0.932.
* Held-out task types: the tree detectors lose 0.04 to 0.06 macro-F1.

### On other computers

The analysis was recalculated from the dataset on the original Dell laptop (Windows 11, WSL2), in an analysis container on
the Dell, and on an Apple Silicon MacBook (natively and in an arm64 container). Each comparison covers 101,543 values and
646,595 prediction and authorization records, with a tolerance of 1e-9 relative.

| Comparison | Metric differences | Changed final predictions |
|---|---:|---:|
| Dell, run again | 0 | 0 |
| Dell, analysis container (amd64) | 0 | 0 |
| MacBook, native | 1,594 | 50 |
| MacBook, analysis container (arm64) | 775 | 1 |
| MacBook, each environment run twice | 0 | 0 |

Each environment repeats itself exactly, and the authorization decisions are the same everywhere. Across processors and
numerical libraries the machine-learning results differ in the last digits and a few predictions change; the cause is not
isolated (architecture, BLAS, OpenMP and compilers changed together). Agreement here means the same prediction, not a
correct one. The outputs of these runs and every comparison are in `results/cross_platform`.

## 6. Limitations

* One simulated testbed on one laptop, scripted scenarios: nothing here shows how often attacks happen or how the method
  does in a real network.
* The integrity controller is simulated; its verdicts are configured. It is not remote attestation.
* 40.6% of legitimate requests are not allowed.
* Bypasses in the scenarios happen seconds before a request. An attacker who waits longer than the 30 s look-back is not seen.
* A bypass after the approval, a false but signed data class and an attestation from before a compromise leave no evidence
  in time.
* Detection does not transfer to unseen serving software or across protocols; two held-out conditions rest on one endpoint.
* Small models on a CPU; headers only (128 bytes per packet); three test seeds give wide intervals; memory was nearly
  exhausted at times and Windows was updated between final2 and final3b.
* The live sensor has a known defect with reused TLS client ports; it can only withhold approvals, and a corrected tracker
  changes no decision on the final runs.
* The 120 tasks repeat in every run, so detection partly relies on task types seen in training.
* Results are not numerically identical across platforms (section 5).
* The work has not yet been repeated by another person.

## 7. Where things are

| Path | Content |
|---|---|
| `src/iotesc/` | gateway, agents, sensor, scenarios, dataset layers; `official/` builds, evaluates and reproduces dataset v1.0 |
| `configs/` | policies, scenarios, testbed profiles, dataset and evaluation settings, model and image locks |
| `datasets/IoT-AI-Escalation-Dataset-v1.0/` | the dataset with its raw captures |
| `results/official/` | the reference results: metrics, tables, predictions, figures |
| `results/supplementary/` | fresh run set, held-out task types, corrected sensor |
| `results/reproducibility/`, `results/cross_platform/` | records of the reproduction runs and of the runs on other computers |
| `reproduction_inputs/` | the re-executed final1 and the fresh run set, used by the reproduction commands |
| `experiments/official/`, `experiments/audit/` | freeze records and deviations; the ground-truth audit |
| `scripts/`, `docker/`, `tests/` | setup, testbed, reproduction; container definitions; tests |

Modules named `run_phase<N>` and the older scripts belong to the development stages before dataset v1.0; the dataset and
everything reported here use `src/iotesc/official`.
