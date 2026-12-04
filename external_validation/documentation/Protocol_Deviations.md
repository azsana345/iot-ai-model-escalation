# Changes after the protocol freeze

The protocol and code were frozen on 2026-12-03 01:19 UTC (`protocol_freeze.json`), after the smoke run and before any full external result. The full experiments
(`results/`) were then run with exactly the frozen code. The changes below were made afterwards. None changes a method, a partition, a threshold rule, a model,
a metric or a reported number. The repeated native run and the Docker run use the changed code and are compared with the reported results.

| # | File(s) | Change | Why | Effect on results |
|---|---|---|---|---|
| 1 | `common.py`, `extract.py`, `data.py`, `prepare.py`, `experiments.py` | Derived external data (intermediate/harmonized/processed/splits) is read and written through `DATA_OUT` (env `EXT_DATA_OUT`, default unchanged) | the Docker run mounts the workspace read-only and writes regenerated data to `/output` | none: same files at the default location; verified by the repeated and Docker runs |
| 2 | `figures.py` | Shorter axis labels and legend placement | overlapping labels | none on numbers; figure data CSVs unchanged |
| 3 | `tables.py`, `baseline.py`, `compare.py`, `preserve.py`, `download.py`, `package.py`, tests, Docker files | Written after the freeze | reporting, verification and packaging only | none on experiment outputs |

## Correction of a statement in the Stage 1–4 plan (not a code change)

The plan said that the original target treats approved-model traffic as negative. The released detection view contains no approved-model exchanges, so T1 and T0 are identical on the original data. This was found by an explicit check after the full run. No experiment depended on it; see the Dataset Compatibility Report, section 3.

## Observations after the full run (exploratory, not confirmatory)

- Leaving out `log_req_bytes` raises model-identification macro-F1 from 0.427 to 0.607 (E7). This was not hypothesised in advance; it is reported as an exploratory finding.
- The MLP's 95% flagged share in E1 is interpreted as extrapolation. This interpretation came after seeing the result; it rests on the 0% the same model gives to `/health` exchanges and on the out-of-range inputs.
