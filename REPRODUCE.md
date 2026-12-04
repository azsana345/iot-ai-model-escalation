# Reproducing the project

What the project is and what it found: [README.md](README.md). This page goes from an empty computer to every result.
All commands are `bash scripts/reproduce.sh <command>`, run from the project folder. Times are from the original laptop
(Dell, Intel Core i5-1334U, no GPU, 8 GB for WSL2).

## 1. What you need

| For | Software | Memory and disk |
|---|---|---|
| checks, analysis, comparisons | bash, curl, tar, python3 (any version; the project installs its own Python 3.12) | 4 GB memory, 3 GB disk |
| the analysis container | Docker (Docker Desktop on Windows and macOS, Docker Engine on Linux) | 4 GB memory for Docker, 4 GB disk |
| experiments (`pilot`, `full`, `full-dataset`) | Docker with Compose | 8 GB memory for Docker plus 4 GB swap, 30 GB disk |

No GPU is needed. An 8 GB MacBook runs the analysis, the checks and the container, but not the experiments.

## 2. Prepare the computer

**Windows 11.** Everything runs inside WSL2 Ubuntu, never in PowerShell. In PowerShell as administrator:

```powershell
wsl --install -d Ubuntu
```

Restart, open Ubuntu and create a user. For experiments, give WSL memory in `C:\Users\<you>\.wslconfig`:

```ini
[wsl2]
memory=8GB
swap=4GB
```

then `wsl --shutdown`. Install Docker Desktop and turn on Settings > General > "Use the WSL 2 based engine" and
Settings > Resources > WSL integration > Ubuntu. `docker info` must work inside Ubuntu.

**macOS (Apple Silicon).** `xcode-select --install`. `uname -m` must print `arm64`; if it prints `x86_64` the terminal runs
under Rosetta. Install Docker Desktop for Apple Silicon (4 GB memory is enough for the analysis container).

**Linux.** Install Docker Engine with the Compose plugin and let your user run it: `sudo usermod -aG docker "$USER"`,
then log out and in. Native Linux was not tested (WSL2 Ubuntu was).

## 3. Get the project and check it

Extract the ZIP. On Windows extract it inside Ubuntu (for example into `~`), not on the Windows drive: Docker and file
permissions work much better there.

```bash
cd ~
python3 -m zipfile -e "/mnt/c/Users/<your Windows user>/Desktop/IOT project for Reproducing-Sana Azizi.zip" .
cd ~/"IOT project for Reproducing-Sana Azizi"
python3 src/iotesc/official/checksums.py CHECKSUMS.sha256
```

The last line must say `all files match`.

## 4. Install

```bash
bash scripts/reproduce.sh check         # what this machine can run
bash scripts/reproduce.sh setup         # uv 0.13.7, Python 3.12.16 and the exact packages of uv.lock into .venv
bash scripts/reproduce.sh environment   # records this computer in reproduced/environment/
```

## 5. Tests

```bash
bash scripts/reproduce.sh smoke
```

Checks the 914 dataset checksums, runs the 16 dataset validation checks, checks the locked results and the cross-platform
evidence, and runs the tests (about 2 minutes). Expected: `all pass: True`, `all files match` four times, then
`319 passed, 23 skipped` and nothing failed. The skipped tests need the development archive or Docker.

## 6. Recalculate every result from the dataset

```bash
bash scripts/reproduce.sh analysis
```

About 6 minutes. Recalculates authorization, detection, open set, calibration, learning curves, leakage audit and the attack
lab, then every table and figure, into `reproduced/analysis/<time>/`, and compares all 101,543 values and 646,595 prediction
and authorization records with `results/official`. On the Dell: `0 metric differences ... result same`.
`reproducibility.json` is listed as "not reproduced (expected)": it compares two executions and is recalculated by
`repro-comparison`.

## 7. Rebuild the evidence from the raw captures

```bash
bash scripts/reproduce.sh evidence
```

Under a minute. Parses all 277 pcap files again and rebuilds the network features, request-to-flow links, evidence timing
and observable outcomes from the raw files only. Expected: `all pass: True` in
`reproduced/evidence/<time>/evidence_verification.json` (923 checksums in the original list, now 914; 1,369,167 packets;
149,692 of 149,693 exchanges identical, the one exception is a documented clock step in a TLS handshake; 34,000 label
values with 0 unexplained differences).

## 8. Supplementary results and the repeated run set

```bash
bash scripts/reproduce.sh supplementary      # held-out task types, corrected sensor, fresh run set gen1
bash scripts/reproduce.sh repro-comparison   # final1 against its re-execution, from reproduction_inputs/repro1
```

Both compare with the stored results; on the Dell both are `same` (271 and 369 values). `repro-comparison` recalculates the
re-executed run set that is shipped with the project; it does not run a new experiment.

## 9. The analysis in a container

```bash
bash scripts/reproduce.sh docker-build      # image iotesc-analysis:1.0-<arch> for this machine's own architecture
bash scripts/reproduce.sh docker-verify     # Python 3.12.16, uv 0.13.7, locked packages, one thread, read-only dataset
bash scripts/reproduce.sh docker-analysis   # the analysis in the container, compared with results/official (~7 min)
bash scripts/reproduce.sh docker-repeat     # the analysis twice; the second run must be the same as the first (~13 min)
```

The container has no network, the dataset and `results/official` are mounted read-only, and it runs as a normal user.
`docker-verify` must end with `all pass: True`; its thread check fails if no BLAS or OpenMP library is found at all.
On a computer other than the Dell this is the recommended way to recalculate the analysis: it comes much closer to the
Dell than a native run (section 13). Do not set `IOTESC_PLATFORM=amd64` on a Mac: amd64 under emulation stalls there.

## 10. Experiments with the testbed

```bash
bash scripts/reproduce.sh pilot          # 130 events over HTTP, their dataset, evaluation and report (~25 min)
bash scripts/reproduce.sh stop           # stops every testbed container; data is kept
```

The first `pilot` downloads about 5 GB of models and images and checks them against `configs/models.lock.json`,
`configs/models_extra.lock.json` and `docker/images.lock.json`. Its report is `reproduced/pilot/<name>/REPRODUCTION_REPORT.md`.

| Command | What it runs | Time |
|---|---|---|
| `full` | one complete run set again (HTTP, HTTPS, egress-filtered; final1's seed and plan), its dataset, evaluation and comparison with final1 | about 2.5 h |
| `full-dataset` | all five run sets, a new detector trained on the new dev1, a new dataset, the full evaluation | about 9 h |

New runs are compared statistically, not value by value: model answers and timing differ from run to run (final1 run
again gave 638 of 646 decisions the same). `full-dataset` is never started by another command. For long runs keep the
computer plugged in, turn sleep off and keep Windows Update from restarting it: an interrupted run cannot be continued.
If all runs finished but the evaluation did not: `bash scripts/reproduce.sh assemble <pilot or full> <name> <environments>`.

## 11. Compare two result folders

```bash
bash scripts/reproduce.sh compare results/official reproduced/analysis/<time>
bash scripts/reproduce.sh cross-platform
```

`compare` checks two folders metric by metric and prediction by prediction (predictions matched on their identifiers,
never on row order) and writes a report with every difference: path, both values, absolute and relative difference, model,
protocol, changed predictions. `cross-platform` recalculates every Dell and MacBook comparison from the outputs kept in
`results/cross_platform`.

Numbers agree when `|reference - new| <= 1e-9 * max(1, |reference|)`. NaN equals only NaN, infinity only the same
infinity. A missing file or record, or a duplicated identifier, makes the comparison invalid. Score differences and changed
final predictions are counted apart. Agreement means the same prediction, not a correct one.

| Exit status of a comparison | Meaning | In `analysis`, `supplementary`, `docker-analysis` | In `docker-repeat` |
|---|---|---|---|
| 0 | complete, the same | success | success |
| 3 | complete and valid, some values differ | success, with a message | failure |
| 4 | invalid or incomplete | failure | failure |
| 2 | could not start (arguments, missing folder, protected folder) | failure | failure |
| 1 | the program stopped with an error | failure | failure |

`IOTESC_REQUIRE_SAME=1 bash scripts/reproduce.sh analysis` makes any difference a failure as well.

## 12. Where the outputs go

Every run gets a new folder `reproduced/<command>/<UTC time>/`; `reproduced/<command>/LATEST` names the newest. Nothing is
replaced. Each folder has a `run_record.json`: system, processor, Python, packages, the BLAS/LAPACK and OpenMP libraries
(seen at runtime and named in the numpy/scipy build, kept apart), thread settings, the Docker image, the checksums of the
dataset list and of the evaluation configuration, the command, times, exit status and the result of every comparison.

The tools refuse to write into the dataset, `results/official`, `results/supplementary`, `results/cross_platform` and
`reproduction_inputs`. `pilot`, `full` and `full-dataset` check the dataset and the locked results again at the end.

## 13. What to expect on another computer

| Where | Metric differences | Changed final predictions |
|---|---:|---:|
| Dell, any number of runs, native or in the amd64 container | 0 | 0 |
| Apple Silicon, native macOS | 1,594 | 50 |
| Apple Silicon, arm64 container | 775 | 1 |

Each environment repeats itself exactly. The differences are in the last digits of machine-learning results (detection,
identification, open set); authorization and the attack lab are the same everywhere. The run reports the comparison as
complete with differences and still succeeds. The supplementary results differ in 3 of 271 values on Apple Silicon
(Random Forest ROC-AUC, at most 1.5e-6).

On native macOS `threadpoolctl` does not report Apple Accelerate, so in `run_record.json` the runtime BLAS list is empty, the
library is named from the build configuration, and the thread count is `unknown`.

What was run where: everything above on the Dell (WSL2) except `full` and `full-dataset` as single commands, whose steps
were run separately while the research was done. On a MacBook (Apple M3, macOS 14.6): `smoke`, `analysis` twice, `evidence`,
`supplementary`, `repro-comparison`, `docker-build` and `docker-repeat`. Not run anywhere else: native Linux, the testbed on
arm64.

The current version has not been run on a Mac yet. A short check there (about 30 minutes):

```bash
bash scripts/reproduce.sh setup
bash scripts/reproduce.sh smoke            # nothing failed
bash scripts/reproduce.sh environment      # blas: Apple Accelerate, from the build configuration, threads unknown
bash scripts/reproduce.sh docker-build
bash scripts/reproduce.sh docker-verify    # all pass: True
bash scripts/reproduce.sh analysis; echo "exit $?"   # 1,594 and 50 differences, "complete and valid", exit 0
```

## 14. Problems

| Message or symptom | What to do |
|---|---|
| `run first: bash scripts/reproduce.sh setup` | install the Python environment |
| `uv download does not match its SHA-256` | the download was damaged; try again, and stop if it repeats |
| `Docker is not running` | start Docker Desktop (or `sudo systemctl start docker`) and wait until it is ready |
| `The command 'docker' could not be found in this WSL 2 distro` | Docker Desktop > Settings > Resources > WSL integration > Ubuntu |
| `differs ...` or `missing ...` from a checksum check | the file changed or was not extracted; extract the ZIP again |
| `refusing to write into ...: ... is protected` | give `--out` a folder under `reproduced/` |
| `cannot find the project folder` | run from inside the project folder, or `export IOTESC_ROOT=<project folder>` |
| `REPEATABILITY CHECK FAILED` | two runs in one environment differ; keep both folders and check that nothing changed in between |
| `COMPARISON INVALID OR INCOMPLETE` | a result file or record is missing; run the command again into a new folder |
| `docker-verify` fails on threads | do not pass `OMP_NUM_THREADS` or similar to the container; rebuild with `docker-build` |
| containers end with exit code 137 | Docker has too little memory; give it at least 8 GB |
| `the downloaded models differ from configs/...` | the registry served other files; the run stops and the lock files are put back |
| an experiment stopped halfway | `stop`, then start it again (run names are single-use, wait a minute) |
| Docker Desktop closes at startup on Windows after a power cut | quit it and run `bash scripts/windows/clear_docker_sockets.sh` in Ubuntu |
| a linux/amd64 container hangs on a Mac | amd64 under emulation does not work there; build the native image |
