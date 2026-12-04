"""Layer L: what the live gateway knew from the network sensor when it decided (releases recorded under a live policy)."""
from __future__ import annotations

from typing import Any

from .common import Run, to_iso, to_ts

LIVE_DECISION_COLUMNS = ["run_id", "event_id", "request_id", "gateway_received_at", "network_evaluated_at", "settle_wait_ms",
                         "decision_live", "decision_immediate", "decision_without_network",
                         "n_truth", "n_verified", "n_reason", "n_immediate_truth", "sensor_ok", "sensor_problem",
                         "coverage_lag_s", "known_contacts", "ai_like_unregistered", "unregistered", "observation_ids",
                         "latest_arrival", "immediate_sensor_ok", "immediate_known_contacts", "immediate_ai_like_unregistered"]
LIVE_OBSERVATION_COLUMNS = ["run_id", "obs_id", "rev", "src_ip", "dst_ip", "start_time", "end_time", "close_reason", "ai_score",
                            "sensor_emitted_at", "gateway_arrived_at", "end_to_emit_s", "emit_to_arrival_s"]


def live_decision_rows(run: Run, recs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for r in recs:
        v = r["network_view"]
        s, i = v["settled"], v["immediate"]
        n = next(p for p in r["predicates"] if p["name"] == "no_recent_bypass")
        rows.append({"run_id": run.run_id, "event_id": r["_event_id"], "request_id": r.get("request_id"),
                     "gateway_received_at": r["gateway_received_at"], "network_evaluated_at": v["evaluated_at"],
                     "settle_wait_ms": v["settle_wait_ms"], "decision_live": r["decision"],
                     "decision_immediate": r["decision_immediate"], "decision_without_network": r["decision_without_network"],
                     "n_truth": n["truth"], "n_verified": n["verified"], "n_reason": n["reason"],
                     "n_immediate_truth": r["network_immediate"]["truth"],
                     **{k: s[k] for k in ("sensor_ok", "sensor_problem", "coverage_lag_s", "known_contacts", "ai_like_unregistered",
                                          "unregistered")},
                     "observation_ids": sorted(s["observations"]),
                     "latest_arrival": to_iso(max((o["arrived_ts"] for o in s["observations"].values()), default=None)),
                     "immediate_sensor_ok": i["sensor_ok"], "immediate_known_contacts": i["known_contacts"],
                     "immediate_ai_like_unregistered": i["ai_like_unregistered"]})
    return rows


def live_observation_rows(run: Run, arrivals: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for a in arrivals:
        if not run.windows.contains(a["start_ts"]):
            continue
        em, ar = to_ts(a["emitted_at"]), to_ts(a["arrived_at"])
        rows.append({"run_id": run.run_id, **{k: a[k] for k in ("obs_id", "rev", "src_ip", "dst_ip", "close_reason", "ai_score")},
                     "start_time": to_iso(a["start_ts"]), "end_time": to_iso(a["end_ts"]), "sensor_emitted_at": a["emitted_at"],
                     "gateway_arrived_at": a["arrived_at"], "end_to_emit_s": round(em - a["end_ts"], 6),
                     "emit_to_arrival_s": round(ar - em, 6)})
    return rows
