# Dataset card: AI-Traffic-Analysis as used in this extension

| Field | Value |
|---|---|
| Source | Zenodo record 21620136, DOI 10.5281/zenodo.21620136 (concept DOI 10.5281/zenodo.21617585); published 2026-07-27; creators "Anonymous" |
| License | none declared; analysed only, not redistributed |
| Retrieved | 2026-12-02; 14 files, 1,633 MB; publisher MD5 verified, SHA-256 in `external_dataset_manifest.json` |
| Content | agent client to a uvicorn LLM service on port 8000, plaintext HTTP/1.1: `GET /health`, then `POST /generate` streamed as server-sent events |
| Main set | 60,000 captures = 10 models × 60 prompts (6 categories × 10) × 100 samples |
| Robustness sets | temperature 0.3/0.5/0.7 (600 each), delay (1,000), crafted prompts (1,000, category 5), scalability (2,000: 20 models × 10 prompts × 10 samples, category 2) |
| Exchanges extracted | 131,612 (main 120,005: 59,999 POST, 60,006 GET) |
| Features | the original eight (`feature_mapping.csv`, `feature_definitions.json`), computed by the original, unchanged extraction code |
| Labels | model identity, prompt category and prompt, sample, condition; no non-AI traffic; no authorization labels (`label_mapping.csv`) |
| Partition | main set by whole prompt, 6/2/2 per category (36/12/12), seed 20270201 (`splits/external_prompt_partition.csv`); robustness sets are test-only |
| Known issues | 800 scalability captures are byte-identical copies of main captures (excluded as new traffic); crafted/delay/scalability number prompts within a category (mapped); 5 captures without an exchange; 4 captures with several requests; crafted feature archive has 800 of 1,000 entries; record says "encrypted" but the captures are plaintext |
| Traceability | every row carries `source_id` = condition, archive member, exchange index; `intermediate/files_*.csv.gz` gives the SHA-256 of every capture |
| Intended use here | evaluation of the network-detection component only; never authorization |
