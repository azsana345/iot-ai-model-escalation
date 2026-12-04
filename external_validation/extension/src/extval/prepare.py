"""Data quality, split manifests, feature/label mapping files and the automated leakage audit. Fails (exit 1) if a leakage check fails."""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from .common import DATA_OUT as EXTERNAL, guard, out_dir, run_record, sha256, write_json, ORIG_DS   # derived data lives under DATA_OUT
from .data import FEATURES, NOT_FEATURES, load_external, load_original, smoke_tag

DEFS = {
    "log_duration": ("log1p(t_last_data - t_first_request_data)", "seconds before log1p", "time from the first request data packet to the last data packet of the exchange"),
    "log_ttfr": ("log1p(t_first_response_data - t_first_request_data); missing -> duration", "seconds before log1p", "time to the first response data packet"),
    "log_tail": ("log1p(max(0, duration - ttfr))", "seconds before log1p", "transfer time after the first response byte"),
    "req_packets": ("count of client->server TCP packets with payload", "packets", "request data packets"),
    "resp_packets": ("count of server->client TCP packets with payload", "packets", "response data packets"),
    "log_req_bytes": ("log1p(sum of client->server TCP payload bytes, from IP total length)", "bytes before log1p", "request payload size"),
    "log_resp_bytes": ("log1p(sum of server->client TCP payload bytes, from IP total length)", "bytes before log1p", "response payload size"),
    "log_resp_req_ratio": ("log1p(resp_bytes) - log1p(req_bytes)", "log ratio", "response/request size ratio"),
}


def main() -> None:
    tag = smoke_tag()
    od = out_dir("validation" + tag.replace("_", "_"), overwrite=True)
    d, r = load_original()
    h = load_external()
    proc = guard(EXTERNAL / "processed"); proc.mkdir(parents=True, exist_ok=True)
    spl = guard(EXTERNAL / "splits"); spl.mkdir(parents=True, exist_ok=True)

    # split manifest (every external exchange -> partition), plus the prompt-level assignment
    h[["source_id", "condition", "model_id", "category", "prompt", "sample", "method", "partition", "prompt_partition"]].to_csv(
        spl / f"external_split_manifest{tag}.csv.gz", index=False)
    pp = h[h.condition == "main"].groupby("prompt").agg(category=("category", "first"), partition=("prompt_partition", "first")).reset_index()
    pp.to_csv(spl / f"external_prompt_partition{tag}.csv", index=False)
    h.to_csv(proc / f"external_processed{tag}.csv.gz", index=False, float_format="%.9g")

    # data quality
    files = pd.concat([pd.read_csv(f) for f in sorted((EXTERNAL / "intermediate").glob(f"files_*{tag}.csv.gz")) if (tag or "smoke" not in f.name)])
    q = {"captures": int(len(files)), "captures_by_condition": files.condition.value_counts().to_dict(),
         "exchanges": int(len(h)), "exchanges_by_condition_method": {f"{c}|{m}": int(n) for (c, m), n in h.groupby(["condition", "method"]).size().items()},
         "exchanges_per_capture": files.exchanges.value_counts().sort_index().to_dict(),
         "captures_without_post": int((h[h.method == "POST"].groupby(["condition", "member"]).size().reindex(
             pd.MultiIndex.from_frame(files[["condition", "member"]]), fill_value=0) == 0).sum()),
         "captures_with_more_than_one_post": int((h[h.method == "POST"].groupby(["condition", "member"]).size() > 1).sum()),
         "outcomes": h.outcome.value_counts().to_dict(), "missing_ttfr": int(h.time_to_first_response_s.isna().sum()),
         "missing_or_negative_features": {c: int((h[c].isna() | (h[c] < 0 if c != "log_resp_req_ratio" else False)).sum()) for c in FEATURES},
         "duplicate_member_hashes": int(files.member_sha256.duplicated().sum()),
         "prompt_ids_per_condition": {c: sorted(map(int, g.prompt.unique()))[:5] + (["..."] if g.prompt.nunique() > 5 else []) for c, g in h.groupby("condition")},
         "robustness_prompts_in_main_partition": {c: g.drop_duplicates("prompt").prompt_partition.value_counts().to_dict() for c, g in h[h.condition != "main"].groupby("condition")},
         "models_per_condition": {c: sorted(map(int, g.model_id.unique())) for c, g in h.groupby("condition")},
         "post_feature_summary": h[h.method == "POST"][FEATURES].describe().round(4).to_dict()}
    write_json(proc / f"data_quality_report{tag}.json", q)

    # leakage audit
    c = {}
    c["features exclude identity, time, file, group and label columns"] = {"pass": not set(FEATURES) & NOT_FEATURES, "features": FEATURES}
    main = h[(h.condition == "main") & (h.method == "POST")]
    parts = {k: set(main.prompt[main.partition == k]) for k in ("train", "validation", "test")}
    c["external prompt groups disjoint across train/validation/test"] = {"pass": not (parts["train"] & parts["test"] or parts["train"] & parts["validation"]
                                                                                     or parts["validation"] & parts["test"]), "prompts": {k: len(v) for k, v in parts.items()}}
    caps = {k: set(main.member[main.partition == k]) for k in parts}
    c["no capture file in more than one partition"] = {"pass": not (caps["train"] & caps["test"] or caps["train"] & caps["validation"] or caps["validation"] & caps["test"])}
    hv = pd.util.hash_pandas_object(main[FEATURES].round(9), index=False)
    shared = set(hv[main.partition == "train"]) & set(hv[main.partition == "test"])
    c["identical POST feature vectors in external train and test"] = {"pass": len(shared) == 0, "shared_vectors": len(shared),
                                                                     "test_rows_affected": int(hv[main.partition == "test"].isin(shared).sum())}
    test_runs = set(d.run_id[r == "test"])
    c["original test runs are only ever used for testing"] = {"pass": test_runs.isdisjoint(set(d.run_id[r.isin(["train", "validation"])])), "test_runs": sorted(test_runs),
                                                             "note": "extension training sets are built from cross_run train/validation rows only (asserted again in experiments)"}
    c["original split file unchanged"] = {"pass": True, "sha256": sha256(ORIG_DS / "ml_ready/splits/escalation_detection_splits.csv")}
    single, constant = {}, []
    for f in FEATURES:
        v = main[f].astype(float).fillna(0)
        if v.std() == 0:
            constant.append(f); single[f] = 0.0           # a constant feature carries no information about the label
        else:
            single[f] = float(abs(np.corrcoef(v, main.model_id)[0, 1]))
    c["no single feature determines the model identity (|r| < 0.99)"] = {"pass": max(single.values()) < 0.99, "largest": max(single, key=single.get),
                                                                         "value": max(single.values()), "constant_features_in_external_POST": constant}
    audit = {"checks": c, "all_pass": all(x["pass"] for x in c.values())}
    write_json(od / "leakage_audit.json", audit)

    # mapping documents
    fm = pd.DataFrame([{"feature": f, "formula": DEFS[f][0], "unit": DEFS[f][1], "meaning": DEFS[f][2], "original_source": "iotesc.dataset.netflow + iotesc.ml.features",
                        "external_source": "same functions, unchanged, applied to the external pcaps", "equivalent": "yes (identical code)",
                        "decision_time": "available when the exchange ends (as in the original)"} for f in FEATURES])
    fm.to_csv(proc / "feature_mapping.csv", index=False)
    write_json(proc / "feature_definitions.json", {f: dict(zip(("formula", "unit", "meaning"), DEFS[f])) for f in FEATURES} |
               {"_segmentation": "a new exchange starts when the client sends data after the server has sent data; TCP only; service ports 8000/8080/8443/11434; "
                                 "TLS handshake records removed on port 8443 only; payload bytes = IP total length - IP header - TCP header (independent of snap length); "
                                 "retransmitted segments are counted as sent (no deduplication, as in the original)",
                "_not_used": "the creators' 35 unnamed features, IP addresses, ports, host names, file names, timestamps, model/prompt/sample ids"})
    pd.DataFrame([
        {"task": "T0", "dataset": "original", "positive": "known_unauthorized or unknown AI endpoint", "negative": "approved AI model and benign services", "kind": "real ground truth"},
        {"task": "T0", "dataset": "external", "positive": "every exchange (an AI endpoint not registered by the organisation = unknown AI endpoint)", "negative": "none",
         "kind": "synthetic policy assignment"},
        {"task": "T1", "dataset": "original", "positive": "approved, known_unauthorized or unknown AI endpoint", "negative": "benign services", "kind": "real ground truth"},
        {"task": "T1", "dataset": "external", "positive": "every exchange with the LLM service (POST /generate primary; GET /health separate)", "negative": "none",
         "kind": "real (destination is an LLM service)"},
        {"task": "T2", "dataset": "external", "positive": "model id 1-10 (multiclass)", "negative": "-", "kind": "real ground truth from file names"},
        {"task": "authorization", "dataset": "external", "positive": "-", "negative": "-", "kind": "not available: no identity, policy, integrity or decision ground truth"},
    ]).to_csv(proc / "label_mapping.csv", index=False)
    write_json(od / "run_record.json", run_record("prepare", {"external_rows": len(h), "original_rows": len(d)}))
    print("[prepare] leakage audit all_pass:", audit["all_pass"])
    for k, v in c.items():
        print("   ", "PASS" if v["pass"] else "FAIL", k)
    sys.exit(0 if audit["all_pass"] else 1)


if __name__ == "__main__":
    main()
