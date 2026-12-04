"""Deterministic IoT topology generation (dataset layer A."""
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path
from typing import Any

from ..common.canon import sha256_hex, canonical_json
from ..common.util import file_sha256, load_yaml

from ..common.paths import ROOT  # noqa: E402
DEFAULT_CONFIG = ROOT / "configs/topology/topology_v1.yaml"
DEFAULT_GLOBAL = ROOT / "configs/experiments/global.yaml"
DEFAULT_OUT = ROOT / "datasets/generated/topology"


AGENT_HOST_BASE = 100


def agent_addresses(topo: dict[str, Any]) -> dict[str, dict[str, str]]:
    """The defender's static address inventory for agents."""
    return {a["agent_id"]: {"edge": f"10.77.1.{AGENT_HOST_BASE + i}", "egress": f"10.77.3.{AGENT_HOST_BASE + i}"}
            for i, a in enumerate(topo["agents"], start=1)}


def _assign_devices(devices: list[dict], n_agents: int, per_agent: int, rng: random.Random) -> list[list[dict]]:
    """Partition devices into agents so that no agent holds two devices of the same type."""
    for _ in range(10_000):
        order = devices[:]
        rng.shuffle(order)
        groups = [order[i * per_agent:(i + 1) * per_agent] for i in range(n_agents)]
        if all(len({d["device_type"] for d in g}) == per_agent for g in groups):
            return groups
    raise RuntimeError("could not find a heterogeneous device assignment")


def build_topology(cfg: dict[str, Any], seed: int) -> dict[str, Any]:
    n_types = len(cfg["device_types"])
    n_dev = n_types * cfg["instances_per_type"]
    n_agents, per_agent = cfg["edge_agents"], cfg["devices_per_agent"]
    if n_dev != n_agents * per_agent:
        raise ValueError(f"{n_dev} devices cannot be split into {n_agents} agents x {per_agent}")
    depts = list(cfg["departments"])
    if len(depts) * cfg["agents_per_department"] != n_agents:
        raise ValueError("departments x agents_per_department must equal edge_agents")

    rng = random.Random(seed)
    devices, k = [], 1
    for dtype, spec in cfg["device_types"].items():
        for _ in range(cfg["instances_per_type"]):
            devices.append({"device_id": f"dev-{k:02d}", "device_type": dtype, "unit": spec["unit"],
                            "normal_low": spec["normal"][0], "normal_high": spec["normal"][1],
                            "noise_sd": spec["noise"]})
            k += 1

    groups = _assign_devices(devices, n_agents, per_agent, rng)
    authorized = [e for e in cfg["endpoints"] if e["authorized"]]
    agents = []
    for i, group in enumerate(groups):
        agent_id = f"agent-{i + 1:02d}"
        dept = depts[i // cfg["agents_per_department"]]
        agents.append({
            "agent_id": agent_id,
            "hostname": agent_id,
            "agent_role": "edge_agent",
            "account_type": "service_account",
            "department": dept,
            "clearance": cfg["departments"][dept]["clearance"],
            "device_ids": sorted(d["device_id"] for d in group),
            "approved_models": sorted({e["model"] for e in authorized}),
            "authorized_endpoints": sorted(e["endpoint_id"] for e in authorized),
        })
        for d in group:
            d["agent_id"] = agent_id
            d["department"] = dept

    topo = {
        "topology_version": cfg["topology_version"],
        "environment": cfg["environment"],
        "seed": seed,
        "data_classifications": cfg["data_classifications"],
        "departments": cfg["departments"],
        "devices": sorted(devices, key=lambda d: d["device_id"]),
        "agents": agents,
        "endpoints": cfg["endpoints"],
        "unknown_endpoint_pool_size": cfg["unknown_endpoint_pool_size"],
    }
    topo["topology_sha256"] = sha256_hex(canonical_json(topo))
    return topo


def write_topology(topo: dict[str, Any], out: Path, config_path: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "topology.json").write_text(json.dumps(topo, indent=2, sort_keys=True) + "\n")
    agents = {a["agent_id"]: a for a in topo["agents"]}
    cols = ["device_id", "device_type", "unit", "normal_low", "normal_high", "agent_id", "department",
            "clearance", "agent_role", "account_type", "environment", "approved_models",
            "authorized_endpoints", "topology_version"]
    with open(out / "topology.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for d in topo["devices"]:
            a = agents[d["agent_id"]]
            w.writerow({**{c: d.get(c) for c in cols if c in d},
                        "clearance": a["clearance"], "agent_role": a["agent_role"],
                        "account_type": a["account_type"], "environment": topo["environment"],
                        "approved_models": ";".join(a["approved_models"]),
                        "authorized_endpoints": ";".join(a["authorized_endpoints"]),
                        "topology_version": topo["topology_version"]})
    (out / "provenance.json").write_text(json.dumps({
        "config": str(config_path.relative_to(ROOT)), "config_sha256": file_sha256(config_path),
        "seed": topo["seed"], "topology_sha256": topo["topology_sha256"]}, indent=2) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--seed", type=int, default=None, help="defaults to master_seed in global.yaml")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    seed = args.seed if args.seed is not None else load_yaml(DEFAULT_GLOBAL)["master_seed"]
    topo = build_topology(load_yaml(args.config), seed)
    write_topology(topo, args.out, args.config.resolve())
    print(f"topology {topo['topology_version']}: {len(topo['devices'])} devices, {len(topo['agents'])} agents, "
          f"sha256={topo['topology_sha256'][:16]}... -> {args.out}")


if __name__ == "__main__":
    main()
