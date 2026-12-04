# Acceptance criteria (section 24 of the brief)

| # | Criterion | Status | Evidence |
|---|---|---|---|
| 1 | External dataset verified | met | External_Dataset_Verification_Report.md; 14/14 files MD5 + SHA-256 |
| 2 | Scientific suitability established | met, with limits | suitable for detection, identification, open set and robustness; not for authorization or binary training (Dataset_Compatibility_Report.md) |
| 3 | Feature and label compatibility documented | met | feature_mapping.csv, feature_definitions.json, label_mapping.csv, dataset_card.md, compatibility report §2–3 |
| 4 | Valid experiments executed | met | E0, E1, E2, E4, E5, E6, E7, E8 (`results/`) |
| 5 | Unsupported experiments identified | met | E3 and E9 not applicable; E5 for serving, protocol and session not applicable (`results/experiment_registry.csv`) |
| 6 | Leakage checks pass | met | `results/validation/leakage_audit.json`: 7/7 pass, also inside Docker |
| 7 | Original results unchanged | met | E0: 101,543 values, 0 differences |
| 8 | Original checksums unchanged | met | 2,001 + 914 before and after; 2,004-file snapshot identical |
| 9 | Extension tests pass | met | 19 passed, 0 skipped; original suite 319 passed, 23 skipped (the original release's own skips) |
| 10 | Every reported metric can be regenerated | met | `experiments` + `report`; native repeat bit-identical |
| 11 | Every figure and table can be regenerated | met | `figures` + `report`; figure data compared identical |
| 12 | Reproduction from a clean environment | met (on this machine) | the Docker run regenerated everything from the verified raw archives in a fresh image with no network; the standalone package passed check, setup, verify-data, smoke and tests in an empty folder; a second physical machine was not used |
| 13 | Repeated analytical runs compared | met | native run 1 vs run 2: 0 differences, bit-identical |
| 14 | Native and Docker reproduction evaluated | met | 0 differences beyond 1e-9; 29 of 764,178 floats differ by at most 9.7e-11 |
| 15 | Dependencies and datasets versioned | met | original uv.lock; image digests; dataset manifest with checksums; extension version extension-1.0 |
| 16 | Negative results and limitations documented | met | results report sections "Summary" and "Negative results"; reproducibility report §7 |
| 17 | Licensing and redistribution respected | met | no license declared, so no external data or per-exchange derivatives are in the package; download script + checksums instead |
| 18 | Standalone extension package available | met | `packages/IoT-AI-Escalation-External-Validation-extension-1.0.zip` |
| 19 | No unsupported authorization claims | met | UAR/LAR explicitly not externally validated in every document |
| 20 | Paper additions reflect the evidence | met | `reports/paper_extension/extension.pdf`; every number taken from `results_summary.md` |

**Not tested:** macOS and ARM64, and a second physical machine.
