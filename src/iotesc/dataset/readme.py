"""README.md for a dataset release (generated from the manifest and statistics, so numbers cannot drift)."""
from __future__ import annotations

from typing import Any

from .schema import FILES

LAYER_NAMES = {"A": "topology and actors", "B": "IoT device activity", "C": "AI tasks", "D": "ground truth",
               "E": "network evidence (N)", "F": "host evidence (H)", "G": "agent evidence (A)",
               "H": "gateway evidence (G) and decisions", "I": "integrity evidence (I)",
               "J": "pre-execution decision view", "K": "post-execution forensic view"}


def render_readme(name: str, manifest: dict[str, Any], stats: dict[str, Any]) -> str:
    runs = "\n".join(f"| `{r['run_id']}` | {r['network_variant']} | {r['n_events']} | {r['window_start']} | {r['window_end']} |"
                     for r in manifest["runs"])
    files = "\n".join(f"| `{f}` | {layer} ({LAYER_NAMES[layer]}) | {stats['rows_per_file'][f]} |"
                      for f, (layer, *_rest) in FILES.items())
    scen = ", ".join(f"{k}: {v}" for k, v in stats["events_by_scenario"].items())
    return f"""# {manifest['dataset']}: release `{name}`

Every record was produced by running the testbed in this repository. Nothing is hand-written or estimated.
Simulated components: {'; '.join(manifest['simulated_components'])}.
Real components: {'; '.join(manifest['real_components'])}.

## Runs

| Run | Network variant | Events | Start (UTC) | End (UTC) |
|---|---|---|---|---|
{runs}

Events by scenario: {scen}.

## Files

| File | Layer | Rows |
|---|---|---|
{files}

Also included: `schema.json` (every column with its availability class), `dataset_statistics.json`,
`dataset_manifest.json` (inputs, config hashes, code hash) and `checksums.sha256`.

## How to use it without leakage

* **Unit of analysis.** The event (`event_id`) is one scenario execution, with 0–1 gateway request and 0–n direct
  contacts.
* **Labels.** Labels are only in `ground_truth.csv` and `ground_truth_endpoints.csv`. Join to them by
  `run_id` + `event_id`.
* **Authorization evaluation.** Use `preexecution_evidence.csv` as the inputs and `authorization_decisions.csv` /
  `ground_truth.csv` as the targets.
* **Availability classes.** Each column's class is in `schema.json`:
  * never use `ground_truth`, `forensic_only`, `oracle_assisted` or `join_key` columns as features;
  * use `timestamped` rows only after their availability time.
* **Forensic rows.** Rows of `host_evidence.csv` with `evidence_scope = forensic-only` stand for hosts the defender
  does not operate.
* **Event linkage.** `harness_event_id` links evidence to events through the orchestrator's time windows, which a
  real observer would not have. Use it only to attach labels.

## Deviations from the original specification (deliberate)

* Scenario labels are not stored in layer B, and the agent's effective behavior is not stored in layer C. Both are
  in `ground_truth.csv`, so that no feature file carries a label.
* Layer B combines the simulator's background stream with the readings each task used (`event_source`). Derived
  answer-key values are excluded.
* The edge network is plaintext HTTP, so no TLS metadata exists (`tls_observed = false`).

## Regenerate

Plan, labels and order regenerate exactly from the configs and seed (`dataset_manifest.json` → `runs[].manifest`).
Measured values (timings, model outputs, packets) come from a new real run and will differ in detail.
See `docs/phase4_report.md` and `scripts/build_dataset.sh`.

Licensing note: {manifest['content_policy']}.
"""
