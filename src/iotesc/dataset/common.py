"""Shared helpers for building a dataset release from validated scenario runs."""
from __future__ import annotations

import csv
import datetime as dt
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..common.crypto import Keyring, SigStatus, verify
from ..common.util import load_yaml, parse_iso, read_jsonl
from ..devices.topology import agent_addresses

from ..common.paths import ROOT  # noqa: E402
LIVE = ROOT / "datasets/raw/live"
WINDOW_MARGIN_S = 0.005

# Fixed testbed addresses (scripts/gen_compose.py)
GW_EDGE, GW_MODEL, APPROVED_IP, UNAUTH_IP = "10.77.1.10", "10.77.2.10", "10.77.2.20", "10.77.3.20"
SLM_IP, CTRL_IP, SIM_IP = "10.77.1.20", "10.77.1.30", "10.77.1.40"
BENIGN_CONFIG = ROOT / "configs/scenarios/benign_services.yaml"


def benign_services(path: Path = BENIGN_CONFIG) -> list[dict[str, Any]]:
    """Simulated benign egress services (dataset v2). Present in the config for every release; v1 has no traffic."""
    return load_yaml(path)["services"] if path.exists() else []


SANCTIONED_IPS = {f"10.77.3.{b['ip_suffix']}": b["service_id"] for b in benign_services() if b["registered"]}


def to_ts(s: str | None) -> float | None:
    return parse_iso(s).timestamp() if s else None


def to_iso(x: float | None) -> str | None:
    if x is None:
        return None
    return dt.datetime.fromtimestamp(x, dt.UTC).isoformat().replace("+00:00", "Z")


def host_ips(topo: dict[str, Any]) -> dict[str, dict[str, str]]:
    """Agent inventory addresses (known to the defender)."""
    return agent_addresses(topo)


def signature_status(rec: dict[str, Any], ring: Keyring, role: str) -> str:
    """valid | invalid | missing | unknown_key | malformed | valid_wrong_role."""
    st, info = verify(rec.get("payload"), rec.get("signature"), ring)
    if st is SigStatus.VALID and info is not None and info.role != role:
        return "valid_wrong_role"
    return st.value


@dataclass
class Windows:
    """Event windows [start, end] of one run, sorted by start."""
    run_id: str
    spans: list[tuple[float, float, str]] = field(default_factory=list)

    @classmethod
    def from_executions(cls, run_id: str, ex: list[dict[str, Any]]) -> "Windows":
        st = {r["exec_id"]: to_ts(r["at"]) for r in ex if r["record_type"] == "exec_started"}
        spans = sorted((st[r["exec_id"]], to_ts(r["finished_at"]), r["exec_id"]) for r in ex
                       if r["record_type"] == "exec_finished" and r["exec_id"] in st)
        if not spans:
            raise ValueError(f"run {run_id} has no finished executions")
        return cls(run_id, spans)

    @property
    def start(self) -> float:
        return self.spans[0][0]

    @property
    def end(self) -> float:
        return self.spans[-1][1]

    def event_of(self, t: float | None) -> str | None:
        if t is None:
            return None
        for a, b, e in self.spans:
            if a - WINDOW_MARGIN_S <= t <= b + WINDOW_MARGIN_S:
                return e
        return None

    def contains(self, t: float | None) -> bool:
        return t is not None and self.start - WINDOW_MARGIN_S <= t <= self.end + WINDOW_MARGIN_S


@dataclass
class Run:
    run_id: str
    dir: Path
    manifest: dict[str, Any]
    truth: list[dict[str, Any]]
    executions: list[dict[str, Any]]
    windows: Windows
    pcap_dir: Path
    plan: dict[str, dict[str, Any]] = field(default_factory=dict)      # exec_id -> plan item

    def main_steps(self, exec_id: str) -> list[dict[str, Any]]:
        """Steps of the acting agent's main command in the plan (empty if none)."""
        for a in (self.plan.get(exec_id) or {}).get("actions", []):
            if a.get("do") == "agent" and a.get("capture") == "main":
                return a["body"]["steps"]
        return []

    @property
    def finished(self) -> dict[str, dict[str, Any]]:
        return {r["exec_id"]: r for r in self.executions if r["record_type"] == "exec_finished"}


def load_run(run_id: str, base: Path | None = None) -> Run:
    """Load a scenario run; refuses runs that did not pass iotesc.scenarios.validate."""
    rdir = (base or ROOT / "experiments/scenarios") / run_id
    root = base.parent.parent if base else ROOT                 # a run directory always sits in <root>/experiments/scenarios
    summ = json.loads((rdir / "validation_summary.json").read_text())
    if not summ.get("all_valid"):
        raise SystemExit(f"run {run_id} did not pass validation; refusing to export it")
    ex = read_jsonl(rdir / "executions.jsonl")
    return Run(run_id, rdir, json.loads((rdir / "plan_manifest.json").read_text()),
               read_jsonl(rdir / "ground_truth_final.jsonl"), ex, Windows.from_executions(run_id, ex),
               _abs(Path(summ["pcap_dir"]), root), {p["exec_id"]: p for p in read_jsonl(rdir / "plan.jsonl")})


def _abs(p: Path, root: Path = ROOT) -> Path:
    """Paths in run summaries may be relative to the project root; never resolve them against the cwd."""
    return p if p.is_absolute() else root / p


def cell(v: Any) -> Any:
    if v is None:
        return ""
    if isinstance(v, (list, dict)):
        return json.dumps(v, sort_keys=True)
    return v


def write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    """Write rows with exactly `columns`; an unexpected key is an error (no silent extra data)."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction="raise", lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: cell(r.get(k)) for k in columns} | {k: cell(v) for k, v in r.items() if k not in columns})
