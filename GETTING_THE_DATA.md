# Getting the data (release v1.0.4)

This file applies to a **git clone** of the repository. The course submission ZIP already contains every folder below, so nothing has to be downloaded there.

The repository holds the code, configurations, Docker files, tests, documentation and official results of release 1.0.4 and the external validation (`external_validation/`). Three large parts of release 1.0.4 are published as assets of the GitHub release `v1.0.4` instead of being stored in git:

| Asset | Unpacks to | Size |
|---|---|---|
| `IoT-AI-Escalation-Dataset-v1.0.zip` | `datasets/IoT-AI-Escalation-Dataset-v1.0/` (914 files: data, raw evidence, ML-ready views, validation, manifests, documentation) | 84 MB |
| `reproduction_inputs-v1.0.4.zip` | `reproduction_inputs/repro1/`, `reproduction_inputs/fresh_gen1/` | 26 MB |
| `results_cross_platform-v1.0.4.zip` | `results/cross_platform/` | 165 MB |

The SHA-256 of every asset is in `RELEASE_ASSETS.sha256`.

## Download, verify and unpack

```bash
bash scripts/fetch_release_assets.sh             # all assets
bash scripts/fetch_release_assets.sh dataset     # only the dataset
sha256sum -c --quiet CHECKSUMS.sha256 && echo "release 1.0.4: all files verified"
```

The script downloads each asset, checks it against `RELEASE_ASSETS.sha256` before unpacking, and stops on any mismatch. After all three assets are unpacked, `CHECKSUMS.sha256` verifies that the release tree is byte-identical to release 1.0.4 (2,001 files). The unpacked folders are ignored by git.

Then follow [REPRODUCE.md](REPRODUCE.md) for the original analysis, or [PROJECT_GUIDE.md](PROJECT_GUIDE.md) for the external validation.

## External data (AI-Traffic-Analysis)

The external AI-Traffic-Analysis dataset (Zenodo, DOI 10.5281/zenodo.21620136, 14 files, 1.63 GB) is not included in the repository or in the submission ZIP, because its Zenodo record declares no license. `bash scripts/reproduce_extension.sh download`, run inside `external_validation/`, downloads it from Zenodo and verifies every file against the recorded MD5 and SHA-256 values.

## Keys

No private keys are included. Test keys are generated locally by `scripts/gen_keys.py` into `secrets/`, which git ignores. `datasets/supplements/v1.0-public-keyring/` contains only the public keys used in the released runs.
