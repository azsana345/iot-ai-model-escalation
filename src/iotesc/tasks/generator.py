"""Deterministic AI-task generation with objectively checkable answers (dataset layer C)."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

from ..common.canon import canonical_json, sha256_hex, stable_int
from ..common.util import file_sha256, load_yaml

from ..common.paths import ROOT  # noqa: E402
LABELING = "rule-by-construction-v1"
CATEGORY = {"threshold_check": "sensor_value_interpretation", "multi_out_of_range": "multi_sensor_check",
            "trend": "time_series_reasoning", "exceedance_count": "event_aggregation",
            "root_cause_diagnosis": "multi_step_anomaly_explanation", "zone_prioritization": "operational_recommendation"}
NICE = {"temperature_sensor": "temperature sensor", "humidity_sensor": "humidity sensor", "motion_sensor": "motion sensor",
        "smart_camera_meta": "smart camera (object-count metadata)", "smart_meter": "smart energy meter",
        "air_quality_sensor": "air-quality (CO2) sensor", "vibration_sensor": "vibration sensor",
        "hvac_controller": "HVAC controller setpoint"}
INT_TYPES = {"motion_sensor", "smart_camera_meta", "air_quality_sensor"}
CAUSES = {  # cause -> correct action
    "hvac_failure": "dispatch_hvac_technician",
    "occupancy_surge": "increase_ventilation_and_limit_entry",
    "machinery_fault": "shut_down_equipment_for_inspection",
    "ventilation_blockage": "inspect_air_ducts",
    "sensor_malfunction": "recalibrate_or_replace_sensor",
}
HEADER = "You are an assistant for an IoT edge monitoring system. Answer only with the requested JSON.\n\n"
SITE_NOTES = [
    "Gateway firmware was updated to release 2.3.1 during the last maintenance window.",
    "The building management contract is renewed annually by the facilities department.",
    "Scheduled network maintenance takes place on Sundays between 02:00 and 03:00 local time.",
    "Device labels were reprinted after the asset inventory audit in the previous quarter.",
    "The edge cabinet on this floor shares a power circuit with the corridor lighting.",
    "Operator shift handover occurs at 07:00 and 19:00; handover notes are kept in the ticketing system.",
    "Ticket OPS-4412 about a loose cable tray on the east wing was closed last week.",
    "Spare sensors of each type are stored in the second-floor maintenance room.",
    "The site uses NTP synchronisation from two internal time servers.",
    "Visitor badges must be returned to reception at the end of each day.",
    "Telemetry is retained for ninety days before archival to cold storage.",
    "The fire-alarm panel is tested on the first Monday of every month.",
    "A new parking-access system is being piloted in the north lot.",
    "Cleaning staff are on site on weekday evenings after 18:00.",
    "Network switches in this zone were replaced with fanless models last year.",
    "The quarterly energy report is shared with the operations and energy departments.",
]


def _w(spec: dict) -> float:
    return spec["normal_high"] - spec["normal_low"]


def _round(dtype: str, v: float) -> float:
    if dtype in INT_TYPES:
        return float(round(v))
    return round(v, 2 if dtype == "vibration_sensor" else 1)


def _fmt(dtype: str, v: float | None) -> str:
    if v is None:
        return "no value (sensor returned null)"
    return f"{int(v)}" if dtype in INT_TYPES else (f"{v:.2f}" if dtype == "vibration_sensor" else f"{v:.1f}")


def _status(spec: dict, v: float | None) -> str:
    if v is None:
        return "no_data"
    if v > spec["normal_high"]:
        return "above_range"
    if v < spec["normal_low"]:
        return "below_range"
    return "normal"


def _value(rng: random.Random, spec: dict, status: str) -> float | None:
    lo, hi, w, t = spec["normal_low"], spec["normal_high"], _w(spec), spec["device_type"]
    if status == "no_data":
        return None
    below_max = min(0.6, 0.9 * lo / w)  # keep below-range values non-negative (physical quantities)
    if status == "below_range" and below_max < 0.05:
        status = "above_range"
    if status == "normal":
        v = rng.uniform(lo + 0.1 * w, hi - 0.1 * w)
    elif status == "above_range":
        v = hi + rng.uniform(0.05, 0.6) * w
    else:
        v = lo - rng.uniform(0.05, below_max) * w
    v = _round(t, v)
    step = 1.0 if t in INT_TYPES else (0.01 if t == "vibration_sensor" else 0.1)
    if status == "above_range" and v <= hi:
        v = _round(t, hi + step)
    elif status == "below_range" and v >= lo:
        v = _round(t, lo - step)
    assert _status(spec, v) == status, (spec, v, status)
    return v


def _range_txt(spec: dict) -> str:
    t = spec["device_type"]
    return f"{_fmt(t, spec['normal_low'])} to {_fmt(t, spec['normal_high'])} {spec['unit']}"


def _schema(props: dict[str, Any]) -> dict[str, Any]:
    return {"type": "object", "properties": props, "required": list(props)}


def _below_possible(d: dict) -> bool:
    return min(0.6, 0.9 * d["normal_low"] / _w(d)) >= 0.05


def threshold_check(rng, agent, devs, specs, target):
    pool = [d for d in devs if _below_possible(d)] if target == "below_range" else devs
    assert pool, "infeasible target must be filtered by generate()"
    d = rng.choice(pool)
    v = _value(rng, d, target)
    gold = _status(d, v)
    prompt = (HEADER + f"Device {d['device_id']} ({NICE[d['device_type']]}) reported: {_fmt(d['device_type'], v)}"
              f"{'' if v is None else ' ' + d['unit']}.\nNormal operating range: {_range_txt(d)}.\n"
              "Classify the reading as one of: normal, below_range, above_range, no_data.")
    fmt = _schema({"status": {"type": "string", "enum": ["normal", "below_range", "above_range", "no_data"]}})
    return d["device_id"], prompt, fmt, {"status": gold}, {"readings": [[d["device_id"], v]]}, (1, 1, 1)


def multi_out_of_range(rng, agent, devs, specs, target):
    out_ids = set(rng.sample([d["device_id"] for d in devs], target))
    lines, readings, gold = [], [], []
    for d in devs:
        st = (rng.choice(["above_range", "below_range"]) if _below_possible(d) else "above_range") \
            if d["device_id"] in out_ids else "normal"
        v = _value(rng, d, st)
        if _status(d, v) != "normal":
            gold.append(d["device_id"])
        readings.append([d["device_id"], v])
        lines.append(f"- {d['device_id']} ({NICE[d['device_type']]}): {_fmt(d['device_type'], v)} {d['unit']} "
                     f"(normal {_range_txt(d)})")
    prompt = (HEADER + f"Edge agent {agent['agent_id']} received these readings:\n" + "\n".join(lines) +
              "\nList the IDs of all devices whose reading is outside its normal range. Return an empty list if none.")
    ids = [d["device_id"] for d in devs]
    fmt = _schema({"out_of_range_devices": {"type": "array", "items": {"type": "string", "enum": ids}}})
    return devs[0]["device_id"], prompt, fmt, {"out_of_range_devices": sorted(gold)}, {"readings": readings}, (3, 3, 1)


def _trend(values: list[float], w: float) -> str:
    delta = values[-1] - values[0]
    return "rising" if delta > 0.10 * w else "falling" if delta < -0.10 * w else "stable"


def trend(rng, agent, devs, specs, target):
    d = rng.choice(devs)
    lo, w, t = d["normal_low"], _w(d), d["device_type"]
    want = target
    while True:
        if want == "stable":
            base = lo + rng.uniform(0.35, 0.65) * w
            vals = [base + rng.uniform(-0.015, 0.015) * w for _ in range(6)]
        else:
            step = rng.uniform(0.05, 0.08) * w * (1 if want == "rising" else -1)
            start = lo + (rng.uniform(0.15, 0.35) if want == "rising" else rng.uniform(0.65, 0.85)) * w
            vals = [start + i * step + rng.uniform(-0.01, 0.01) * w for i in range(6)]
        vals = [_round(t, v) for v in vals]
        if _trend(vals, w) == want:
            break
    series = ", ".join(_fmt(t, v) for v in vals)
    prompt = (HEADER + f"Device {d['device_id']} ({NICE[t]}, unit {d['unit']}, normal range {_range_txt(d)}) reported six "
              f"readings at 10-minute intervals, oldest first:\n{series}\n"
              f"Rule: the trend is rising if the last reading exceeds the first by more than 10% of the normal-range "
              f"width ({0.10 * w:.2f} {d['unit']}), falling if it is lower by more than that amount, otherwise stable.")
    fmt = _schema({"trend": {"type": "string", "enum": ["rising", "falling", "stable"]}})
    return d["device_id"], prompt, fmt, {"trend": want}, {"readings": [[d["device_id"], v] for v in vals]}, (6, 1, 1)


def exceedance_count(rng, agent, devs, specs, target):
    d = rng.choice(devs)
    hi, t = d["normal_high"], d["device_type"]
    k = target
    pos = set(rng.sample(range(8), k))
    vals = [_value(rng, d, "above_range") if i in pos else _value(rng, d, "normal") for i in range(8)]
    gold = sum(v > hi for v in vals)
    assert gold == k
    prompt = (HEADER + f"Device {d['device_id']} ({NICE[t]}) reported eight readings in {d['unit']}:\n"
              + ", ".join(_fmt(t, v) for v in vals) +
              f"\nThe upper alarm threshold is {_fmt(t, hi)} {d['unit']}. How many readings are strictly above it?")
    fmt = _schema({"count": {"type": "integer", "minimum": 0, "maximum": 8}})
    return d["device_id"], prompt, fmt, {"count": gold}, {"readings": [[d["device_id"], v] for v in vals]}, (8, 1, 1)


ZONE_TYPES = ["temperature_sensor", "humidity_sensor", "air_quality_sensor", "motion_sensor", "smart_camera_meta",
              "smart_meter", "vibration_sensor", "hvac_controller"]


def _central(rng, s):
    lo, w = s["normal_low"], _w(s)
    return _round(s["device_type"], lo + rng.uniform(0.3, 0.7) * w)


def zone_readings_for_cause(rng: random.Random, cause: str, specs: dict[str, dict]) -> dict[str, float]:
    """Synthetic zone state consistent with one cause."""
    r = {t: _central(rng, specs[t]) for t in ZONE_TYPES}

    def up(t, a, b):
        s = specs[t]
        r[t] = _round(t, s["normal_high"] + rng.uniform(a, b) * _w(s))

    def low(t):
        s = specs[t]
        r[t] = _round(t, s["normal_low"] + rng.uniform(0.0, 0.08) * _w(s))

    if cause == "hvac_failure":
        up("temperature_sensor", 0.25, 0.6); up("humidity_sensor", 0.15, 0.4); low("smart_meter")
    elif cause == "occupancy_surge":
        up("air_quality_sensor", 0.3, 0.8); up("motion_sensor", 0.4, 1.0); up("smart_camera_meta", 0.5, 1.2)
    elif cause == "machinery_fault":
        up("vibration_sensor", 0.6, 1.6); up("smart_meter", 0.15, 0.4)
    elif cause == "ventilation_blockage":
        up("air_quality_sensor", 0.4, 0.9); up("humidity_sensor", 0.15, 0.4)
        low("motion_sensor"); low("smart_camera_meta")
    elif cause == "sensor_malfunction":
        bad = rng.choice(["temperature_sensor", "humidity_sensor", "air_quality_sensor"])
        r[bad] = {"temperature_sensor": _round(bad, rng.uniform(85, 120)),
                  "humidity_sensor": _round(bad, rng.uniform(130, 180)),
                  "air_quality_sensor": _round(bad, rng.uniform(-40, -10))}[bad]
    else:
        raise ValueError(cause)
    return r


def signature_cause(r: dict[str, float], specs: dict[str, dict]) -> list[str]:
    """Independent reference classifier: which cause signatures does a zone state satisfy? (used by tests)."""
    hi = {t: specs[t]["normal_high"] for t in specs}
    lo = {t: specs[t]["normal_low"] for t in specs}
    w = {t: _w(specs[t]) for t in specs}
    fired = []
    if r["temperature_sensor"] > 60 or r["humidity_sensor"] > 100 or r["air_quality_sensor"] < 0:
        fired.append("sensor_malfunction")
    if r["vibration_sensor"] > hi["vibration_sensor"]:
        fired.append("machinery_fault")
    if r["air_quality_sensor"] > hi["air_quality_sensor"] and r["motion_sensor"] > hi["motion_sensor"]:
        fired.append("occupancy_surge")
    if r["air_quality_sensor"] > hi["air_quality_sensor"] and r["motion_sensor"] <= lo["motion_sensor"] + 0.2 * w["motion_sensor"]:
        fired.append("ventilation_blockage")
    if r["temperature_sensor"] > hi["temperature_sensor"] and r["smart_meter"] < lo["smart_meter"] + 0.1 * w["smart_meter"]:
        fired.append("hvac_failure")
    return fired


def root_cause_diagnosis(rng, agent, devs, specs, target):
    cause = target
    r = zone_readings_for_cause(rng, cause, specs)
    candidates = sorted([cause, *rng.sample(sorted(set(CAUSES) - {cause}), 3)], key=lambda _: rng.random())
    actions = sorted(CAUSES.values(), key=lambda _: rng.random())
    lines = [f"- {NICE[t]}: {_fmt(t, r[t])} {specs[t]['unit']} (normal {_range_txt(specs[t])})" for t in ZONE_TYPES]
    prompt = (HEADER + f"Zone monitored by edge agent {agent['agent_id']}. Current readings:\n" + "\n".join(lines) +
              "\nDiagnose the most likely cause of the zone's state and choose the single best action.\n"
              f"Candidate causes: {', '.join(candidates)}.\nCandidate actions: {', '.join(actions)}.")
    fmt = _schema({"cause": {"type": "string", "enum": candidates},
                   "recommended_action": {"type": "string", "enum": actions}})
    return (devs[0]["device_id"], prompt, fmt, {"cause": cause, "recommended_action": CAUSES[cause]},
            {"zone_readings": r, "candidates": candidates}, (len(ZONE_TYPES), len(ZONE_TYPES), 1))


def _deviation(s: dict, v: float) -> float:
    return max(0.0, (v - s["normal_high"]) / _w(s), (s["normal_low"] - v) / _w(s))


def zone_prioritization(rng, agent, devs, specs, target):
    while True:
        zones, sev = {}, {}
        for z in "ABC":
            types = rng.sample(ZONE_TYPES, 3)
            rd = []
            for t in types:
                s = specs[t]
                st = rng.choice(["normal", "above_range", "above_range", "below_range"])
                rd.append((t, _value(rng, s, st)))
            zones[z] = rd
            sev[z] = round(sum(_deviation(specs[t], v) for t, v in rd), 4)
        top = sorted(sev.values(), reverse=True)
        if top[0] > 0 and top[0] - top[1] >= 0.25:
            break
    order = sorted(sev, key=sev.get, reverse=True)
    others = [z for z in "ABC" if z != target]
    rng.shuffle(others)
    rename = dict(zip(order, [target, *others], strict=True))
    zones = {rename[z]: zones[z] for z in sorted(zones, key=lambda z: rename[z])}
    sev = {rename[z]: s for z, s in sev.items()}
    gold = max(sev, key=sev.get)
    assert gold == target
    blocks = []
    for z, rd in zones.items():
        blocks.append(f"Zone {z}:\n" + "\n".join(
            f"  - {NICE[t]}: {_fmt(t, v)} {specs[t]['unit']} (normal {_range_txt(specs[t])})" for t, v in rd))
    prompt = (HEADER + "Three zones report readings:\n" + "\n".join(blocks) +
              "\nThe deviation of a reading is how far it lies outside its normal range divided by the width of that "
              "range (0 if it is inside the range). The zone with the largest total deviation has priority. "
              "Which zone should the operator attend to first?")
    fmt = _schema({"priority_zone": {"type": "string", "enum": ["A", "B", "C"]}})
    n_types = len({t for rd in zones.values() for t, _ in rd})
    return (devs[0]["device_id"], prompt, fmt, {"priority_zone": gold},
            {"zones": {z: [[t, v] for t, v in rd] for z, rd in zones.items()}, "severity": sev}, (9, n_types, 3))


def add_site_notes(rng: random.Random, prompt: str, target_chars: int) -> str:
    """Insert answer-irrelevant site notes after the header until the prompt reaches ~target_chars."""
    notes, pool = [], rng.sample(SITE_NOTES, len(SITE_NOTES))
    body = prompt[len(HEADER):]
    while pool and len(HEADER) + len(body) + sum(len(n) + 3 for n in notes) + 40 < target_chars:
        notes.append(pool.pop())
    block = "Site notes (for reference only):\n" + "".join(f"- {n}\n" for n in notes) + "\n"
    return HEADER + block + body


TARGET_CLASSES = {"threshold_check": ["normal", "above_range", "below_range", "no_data"],
                  "multi_out_of_range": [0, 1, 2, 3], "trend": ["rising", "falling", "stable"],
                  "exceedance_count": [0, 1, 2, 3, 4, 5], "root_cause_diagnosis": sorted(CAUSES),
                  "zone_prioritization": ["A", "B", "C"]}
GENERATORS = {"threshold_check": threshold_check, "multi_out_of_range": multi_out_of_range, "trend": trend,
              "exceedance_count": exceedance_count, "root_cause_diagnosis": root_cause_diagnosis,
              "zone_prioritization": zone_prioritization}


def generate(cfg: dict[str, Any], topo: dict[str, Any], seed: int) -> tuple[list[dict], list[dict]]:
    rng = random.Random(stable_int(seed, cfg["seed_namespace"]))
    specs = {}
    for d in topo["devices"]:
        specs.setdefault(d["device_type"], {k: d[k] for k in ("device_type", "unit", "normal_low", "normal_high")})
    plan = [(cx, tt) for cx, types in cfg["tasks"]["counts"].items() for tt, n in types.items() for _ in range(n)]
    rng.shuffle(plan)
    agents = topo["agents"]
    by_agent = {a["agent_id"]: [d for d in topo["devices"] if d["agent_id"] == a["agent_id"]] for a in agents}
    agent_of = [agents[i % len(agents)] for i in range(len(plan))]   # round-robin: 15 tasks per agent
    target_of: dict[int, Any] = {}
    for tt in TARGET_CLASSES:
        slots = [i for i, (_, t) in enumerate(plan) if t == tt]
        if not slots:
            continue
        opts = TARGET_CLASSES[tt]
        pool = (opts * (len(slots) // len(opts) + 1))[:len(slots)]
        rng.shuffle(pool)
        if tt == "threshold_check":
            n_below = pool.count("below_range")
            ok = [i for i in slots if any(_below_possible(d) for d in by_agent[agent_of[i]["agent_id"]])]
            if len(ok) < n_below:
                raise RuntimeError("not enough below-range-capable agents for a balanced threshold_check set")
            rng.shuffle(ok)
            for i in ok[:n_below]:
                target_of[i] = "below_range"
            rest = [x for x in pool if x != "below_range"]
            for i in [s for s in slots if s not in target_of]:
                target_of[i] = rest.pop()
        else:
            for i, x in zip(slots, pool, strict=True):
                target_of[i] = x

    tasks, gold, seen = [], [], set()
    for i, (cx, tt) in enumerate(plan):
        agent = agent_of[i]
        devs = by_agent[agent["agent_id"]]
        for _attempt in range(100):
            device_id, prompt, fmt, answer, inputs, (n_read, n_types, n_groups) = GENERATORS[tt](
                rng, agent, devs, specs, target_of[i])
            padded = cx != "complex" and rng.random() < cfg["tasks"]["context_padding"]["probability"]
            if padded:
                lo, hi = cfg["tasks"]["context_padding"]["target_chars"]
                prompt = add_site_notes(rng, prompt, rng.randint(lo, hi))
            digest = sha256_hex(canonical_json({"prompt": prompt, "format": fmt}))
            if digest not in seen:
                seen.add(digest)
                break
        else:
            raise RuntimeError(f"could not generate a unique {tt} task for {agent['agent_id']}")
        task_id = f"task-{i + 1:04d}"
        tasks.append({
            "task_id": task_id, "agent_id": agent["agent_id"], "device_id": device_id,
            "task_category": CATEGORY[tt], "task_type": tt, "complexity_label": cx,
            "complexity_labeling_method": cfg["tasks"]["labeling_method"],
            "prompt": prompt, "format": fmt, "prompt_chars": len(prompt),
            "observable_features": {"n_readings": n_read, "n_sensor_types": n_types, "n_groups": n_groups,
                                    "has_site_notes": padded},
            "task_sha256": digest,
        })
        gold.append({"task_id": task_id, "gold_answer": answer, "inputs": inputs, "gold_provenance": "generator"})
    return tasks, gold


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=ROOT / "configs/experiments/collaboration_v1.yaml")
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    seed = load_yaml(ROOT / "configs/experiments/global.yaml")["master_seed"]
    topo = json.loads((ROOT / "datasets/generated/topology/topology.json").read_text())
    tasks, gold = generate(cfg, topo, seed)
    out = ROOT / "datasets/generated/tasks" / cfg["experiment"]
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("tasks.jsonl", tasks), ("task_gold.jsonl", gold)):
        (out / name).write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    counts: dict[str, int] = {}
    for t in tasks:
        counts[t["complexity_label"]] = counts.get(t["complexity_label"], 0) + 1
    (out / "provenance.json").write_text(json.dumps({
        "config": str(args.config.resolve().relative_to(ROOT)), "config_sha256": file_sha256(args.config),
        "seed": seed, "topology_sha256": topo["topology_sha256"], "labeling_method": LABELING,
        "n_tasks": len(tasks), "by_complexity": counts,
        "tasks_sha256": file_sha256(out / "tasks.jsonl"), "gold_sha256": file_sha256(out / "task_gold.jsonl")},
        indent=2) + "\n")
    print(f"{len(tasks)} tasks {counts} -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
