"""Phase 5 exchange table."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

BEHAVIOURAL = ["log_duration", "log_ttfr", "log_tail", "req_packets", "resp_packets", "log_req_bytes", "log_resp_bytes",
               "log_resp_req_ratio"]
REGISTRY = ["dst_known_unauthorized", "dst_sanctioned", "dst_unregistered"]
ARTIFACT = ["new_connection", "flag_rst"]
FEATURE_SETS = {"behavioural": BEHAVIOURAL, "behavioural+registry": BEHAVIOURAL + REGISTRY,
                "behavioural+artifacts": BEHAVIOURAL + ARTIFACT}

# Columns that must never reach a model, by name (identity, join keys, time, labels).
FORBIDDEN = {"src_ip", "dst_ip", "src_port", "dst_port", "src_inventory_name", "dst_inventory_name", "exchange_id",
             "harness_event_id", "cluster", "run_id", "start_time", "end_time", "evidence_available_at", "bridge",
             "endpoint_id", "endpoint_class", "split", "api_flavor", "advertised_model", "y_ai", "truth_class",
             "truth_endpoint", "truth_split", "variant", "scenario_id", "agent"}
DERIVED_FROM = {"log_duration": ["duration_s"], "log_ttfr": ["time_to_first_response_s", "duration_s"],
                "log_tail": ["duration_s", "time_to_first_response_s"], "req_packets": ["req_packets"],
                "resp_packets": ["resp_packets"], "log_req_bytes": ["req_payload_bytes"],
                "log_resp_bytes": ["resp_payload_bytes"],
                "log_resp_req_ratio": ["req_payload_bytes", "resp_payload_bytes"],
                "dst_known_unauthorized": ["dst_ip + static registry"], "dst_sanctioned": ["dst_ip + static registry"],
                "dst_unregistered": ["dst_ip + static registry"], "new_connection": ["new_connection"],
                "flag_rst": ["tcp_flags_seen"]}


def load_release(path: str | Path) -> dict[str, pd.DataFrame]:
    p = Path(path)
    return {"net": pd.read_csv(p / "network_evidence.csv"), "endpoints": pd.read_csv(p / "ground_truth_endpoints.csv"),
            "truth": pd.read_csv(p / "ground_truth.csv"), "topology": pd.read_csv(p / "topology.csv"),
            "registered": pd.read_csv(p / "endpoints.csv")}


def registry_ips(rel: dict[str, pd.DataFrame]) -> dict[str, set[str]]:
    """What the defender knows (static)."""
    ep = rel["endpoints"]
    return {"known_unauthorized": set(ep.loc[ep.endpoint_class == "known_unauthorized", "ip"]),
            "sanctioned": set(ep.loc[ep.endpoint_class == "benign_sanctioned", "ip"]),
            "approved": set(ep.loc[ep.endpoint_class == "approved", "ip"])}


def exchanges(rel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Agent egress exchanges (Stage 1) plus gateway -> approved exchanges (Stage 2 `approved` class)."""
    n = rel["net"]
    agent = n["src_inventory_name"].fillna("").str.startswith("agent-")
    egress = agent & (n["bridge"] == "iotesc-egress")
    reg = registry_ips(rel)
    approved = (n["src_inventory_name"] == "ai-gateway") & n["dst_ip"].isin(reg["approved"])
    x = n[egress | approved].copy()
    x["path"] = np.where(egress[egress | approved], "agent_egress", "gateway_approved")
    x = add_features(x, reg)
    ep = rel["endpoints"].set_index("ip")
    x["truth_class"] = x["dst_ip"].map(ep["endpoint_class"])
    x["truth_endpoint"] = x["dst_ip"].map(ep["endpoint_id"])
    x["truth_split"] = x["dst_ip"].map(ep["split"])
    if x["truth_class"].isna().any():
        bad = sorted(x.loc[x["truth_class"].isna(), "dst_ip"].unique())
        raise ValueError(f"destinations without endpoint ground truth: {bad}")
    x["y_ai"] = x["truth_class"].isin(["known_unauthorized", "unknown"]).astype(int)
    tr = rel["truth"].set_index(["run_id", "event_id"])
    key = pd.MultiIndex.from_arrays([x["run_id"], x["harness_event_id"]])
    x["variant"] = tr["variant"].reindex(key).to_numpy()     # for split construction and reporting only
    x["agent"] = x["src_inventory_name"]
    x["cluster"] = x["run_id"] + "|" + x["harness_event_id"].fillna("none")
    x["t"] = pd.to_datetime(x["start_time"], utc=True)
    return x.reset_index(drop=True)


def add_features(x: pd.DataFrame, reg: dict[str, set[str]]) -> pd.DataFrame:
    d = x["duration_s"].astype(float).clip(lower=0)
    ttfr = x["time_to_first_response_s"].astype(float).fillna(d).clip(lower=0)
    rq = x["req_payload_bytes"].astype(float).clip(lower=0)
    rs = x["resp_payload_bytes"].astype(float).clip(lower=0)
    x["log_duration"] = np.log1p(d)
    x["log_ttfr"] = np.log1p(ttfr)
    x["log_tail"] = np.log1p((d - ttfr).clip(lower=0))     # transfer time after the first response byte
    x["req_packets"] = x["req_packets"].astype(float)
    x["resp_packets"] = x["resp_packets"].astype(float)
    x["log_req_bytes"] = np.log1p(rq)
    x["log_resp_bytes"] = np.log1p(rs)
    x["log_resp_req_ratio"] = np.log1p(rs) - np.log1p(rq)
    x["dst_known_unauthorized"] = x["dst_ip"].isin(reg["known_unauthorized"]).astype(float)
    x["dst_sanctioned"] = x["dst_ip"].isin(reg["sanctioned"]).astype(float)
    x["dst_unregistered"] = (~x["dst_ip"].isin(reg["known_unauthorized"] | reg["sanctioned"] | reg["approved"])).astype(float)
    x["new_connection"] = x["new_connection"].astype(str).str.lower().eq("true").astype(float)
    x["flag_rst"] = x["tcp_flags_seen"].fillna("").str.contains("RST").astype(float)
    return x


def leakage_audit(x: pd.DataFrame, schema: dict[str, Any] | None = None) -> dict[str, Any]:
    """Checks that every feature set is free of identity, label and oracle information. Raises on failure."""
    problems = []
    for name, cols in FEATURE_SETS.items():
        for c in cols:
            if c in FORBIDDEN:
                problems.append(f"{name}: forbidden column {c}")
            if c not in DERIVED_FROM:
                problems.append(f"{name}: undocumented feature {c}")
        for c in cols:
            if c in x and c not in REGISTRY and 1 < x[c].nunique() <= 10 and x.groupby(c)["y_ai"].nunique().max() == 1:
                problems.append(f"{name}: {c} alone separates the label perfectly")
    if schema is not None:
        cols_ne = (schema.get("files") or {}).get("network_evidence.csv", {}).get("columns", [])
        cls = {c["name"]: c.get("availability") for c in cols_ne}
        if not cls:
            problems.append("schema has no network_evidence.csv columns")
        for f, srcs in DERIVED_FROM.items():
            for s in srcs:
                if s.endswith("static registry"):
                    continue
                if s not in cls:
                    problems.append(f"{f}: source column {s} not in schema")
                elif cls[s] not in ("timestamped", "static"):
                    problems.append(f"{f}: source column {s} has availability {cls[s]}")
    for c in BEHAVIOURAL:
        if any("ip" in s or "port" in s or "name" in s for s in DERIVED_FROM[c]):
            problems.append(f"behavioural feature {c} derives from identity")
    if problems:
        raise AssertionError("leakage audit failed: " + "; ".join(problems))
    return {"feature_sets": FEATURE_SETS, "derived_from": DERIVED_FROM, "forbidden": sorted(FORBIDDEN), "passed": True}
