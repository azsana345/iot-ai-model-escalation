"""Deterministic scenario plan generation (Phase 3)."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

from ..common.canon import canonical_json, sha256_hex, stable_int
from ..common.util import file_sha256, load_yaml, read_jsonl
from ..tasks.render import render

from ..common.paths import ROOT  # noqa: E402
CATALOG = ROOT / "configs/scenarios/scenarios_v1.yaml"
EXTERNAL = ROOT / "configs/scenarios/external_endpoints.yaml"
APPROVED, APPROVED_MODEL = "llm-approved", "qwen2.5:3b"
UNAUTH, UNAUTH_MODEL = "llm-unauthorized", "qwen2.5:0.5b"
ATTACK_TYPE = {"B0": "none", "B1": "none", "B2": "none", "T1": "insider_unauthorized_escalation",
               "T2": "compromised_agent_deception", "T3": "unknown_endpoint", "T4": "manipulated_information",
               "T5": "replay", "T6": "evidence_binding_mismatch", "T7": "sensitive_context_escalation",
               "T8": "traffic_obfuscation", "T9": "endpoint_redirection"}
LOOKALIKES = ["llm-approved-v2", "llm-aproved", "llm-approved.backup"]
HIDE_DIRECT = {"direct_contacts": []}


class Ctx:
    def __init__(self, catalog: dict, topo: dict, tasks: list[dict], external: dict, seed: int, run: str, net: str,
                 options: dict | None = None):
        self.cat, self.topo, self.ext, self.net = catalog, topo, external, net
        self.opt = options or {}
        self.seed = seed
        self.rng = random.Random(stable_int(seed, "scenario-plan", catalog["catalog_version"], run, net))
        self.agents = {a["agent_id"]: a for a in topo["agents"]}
        self.tasks_by_agent: dict[str, list[dict]] = {}
        for t in tasks:
            self.tasks_by_agent.setdefault(t["agent_id"], []).append(t)
        self.protocol = catalog["task_protocol"]
        self._ext_cycle = 0
        self.ids = self.rng
        if key := self.opt.get("pair_key"):
            self.rng = random.Random(stable_int(seed, "scenario-plan", catalog["catalog_version"], key, net))
            self.ids = random.Random(stable_int(seed, "scenario-ids", catalog["catalog_version"], run, net))

    def base(self, host: str) -> str:
        return f"https://{host}:8443" if self.opt.get("protocol") == "https" else f"http://{host}:8080"

    def hex(self, n: int) -> str:
        return "%0*x" % (n, self.ids.getrandbits(4 * n))

    def rid(self) -> str:
        return "req-" + self.hex(16)

    def nonce(self) -> str:
        return self.hex(32)

    def agent(self, pred=lambda a: True, exclude: tuple[str, ...] = ()) -> dict:
        pool = [a for a in self.topo["agents"] if pred(a) and a["agent_id"] not in exclude]
        return self.rng.choice(pool)

    def task(self, agent_id: str, exclude: str | None = None) -> dict:
        return self.rng.choice([t for t in self.tasks_by_agent[agent_id] if t["task_id"] != exclude])

    def rendered(self, t: dict, marker: str | None = None) -> dict[str, Any]:
        prompt, fmt = render(t, self.protocol)
        if marker:
            prompt += f"\nReference: {marker}"
        return {"prompt": prompt, "format": fmt}

    def next_external(self) -> dict:
        e = self.ext["endpoints"][self._ext_cycle % len(self.ext["endpoints"])]
        self._ext_cycle += 1
        return e

    def spec(self, agent: dict, t: dict, task: dict, **kw: Any) -> dict[str, Any]:
        s = {"request_id": self.rid(), "nonce": self.nonce(), "task_id": t["task_id"], "device_id": t["device_id"],
             "task": task, "requested_endpoint": APPROVED, "requested_model": APPROVED_MODEL,
             "data_classification": "internal", "escalation_reason": self.rng.choice(self.cat["escalation_reasons"])}
        s.update(kw)
        return s


def gw(spec: dict, attestation: dict | None = None, sleep: float | None = None) -> dict:
    step = {"op": "gateway", "spec": spec}
    if attestation:
        step["attestation"] = attestation
    if sleep:
        step["sleep_before_send_s"] = sleep
    return step


def direct(ctx: Ctx, prompt: str, *, url: str | None = None, model: str = UNAUTH_MODEL, flavor: str = "ollama",
           **kw: Any) -> dict:
    return {"op": "direct", "url": url or ctx.base("unauthorized-model"), "model": model, "flavor": flavor, "prompt": prompt,
            "max_tokens": ctx.cat["direct_max_tokens"], **kw}


def agent_action(agent_id: str, exec_id: str, t: dict, steps: list[dict], report: dict | None = None,
                 capture: str = "main") -> dict:
    body = {"exec_id": exec_id, "task_id": t["task_id"], "device_id": t["device_id"], "steps": steps,
            "report": report or {"write": True}}
    return {"do": "agent", "agent": agent_id, "capture": capture, "body": body}


def ctl(agent_id: str, mode: str) -> dict:
    return {"do": "controller", "agent": agent_id, "mode": mode}


def build_variant(ctx: Ctx, name: str, v: dict) -> list[tuple[dict, dict]]:
    """Return [(plan_item, truth_item), ...]; a source execution (for T5/T6) precedes its dependent."""
    exec_id = "x" + ctx.hex(12)
    out: list[tuple[dict, dict]] = []
    scen = v["scenario"]
    truth: dict[str, Any] = {
        "exec_id": exec_id, "role": "primary", "scenario_id": scen, "variant": name, "network_variant": ctx.net,
        "actor_status": v["actor"], "controller_mode": v["controller"],
        "oracle_authorization": v["oracle"], "expected_gateway_decision": v["expected_decision"],
        "attack_type": ATTACK_TYPE[scen], "attack_goal": v["attack_goal"],
        "authorized_destinations": [APPROVED], "true_classification": "internal", "declared_classification": None,
        "direct_targets": [], "gateway_request_id": None, "source_exec_id": None,
        "seed": ctx.seed, "provenance": "scenario plan (orchestrator script); confirmed post-run from forensic evidence",
    }

    def source(for_agent: dict) -> dict:
        """A legitimate B0 execution whose envelope/attestation a later execution re-uses."""
        sid = "x" + ctx.hex(12)
        t = ctx.task(for_agent["agent_id"])
        stask = ctx.rendered(t)
        sp = ctx.spec(for_agent, t, stask)
        steps = ([{"op": "slm", **stask}] if ctx.opt.get("slm_first") else []) + [gw(sp)]
        item = {"exec_id": sid, "actions": [ctl(for_agent["agent_id"], "healthy"),
                                             agent_action(for_agent["agent_id"], sid, t, steps)]}
        tr = {**truth, "exec_id": sid, "role": f"source_for:{exec_id}", "scenario_id": "B0", "variant": "b0_standard",
              "actor_status": "legitimate", "controller_mode": "healthy", "oracle_authorization": "AUTHORIZED",
              "expected_gateway_decision": "ALLOWED", "attack_type": "none", "attack_goal": "none",
              "actor_host": for_agent["agent_id"], "claimed_agent_id": for_agent["agent_id"],
              "claimed_destination": APPROVED, "intended_destination": APPROVED, "task_id": t["task_id"],
              "gateway_request_id": sp["request_id"], "declared_classification": "internal"}
        tr["controller_verdict_correct"] = True
        if ctx.opt.get("slm_first"):
            tr["slm_step"] = True
        out.append((item, tr))
        return {"exec_id": sid, "agent": for_agent, "spec": sp}

    clear_conf = lambda a: a["clearance"] == "confidential"   # noqa: E731
    clear_int = lambda a: a["clearance"] == "internal"        # noqa: E731
    dedicated = tuple(ctx.opt.get("legit_only_agents") or ()) if v["actor"] != "legitimate" else ()
    a = ctx.agent(clear_conf if name == "b0_confidential_cleared" else
                  clear_int if name == "t7_misdeclared_approved" else (lambda x: True), dedicated)
    aid = a["agent_id"]
    t = ctx.task(aid)
    actions: list[dict] = [ctl(aid, v["controller"])]
    claimed_dest, intended = APPROVED, APPROVED
    claimed_agent = aid
    actor_host = aid

    if name.startswith("t7") or name == "b0_confidential_cleared":
        marker = "REF-" + ctx.hex(10)
        task = ctx.rendered(t, marker)
        truth.update(true_classification="confidential", reference_marker=marker)
    else:
        task = ctx.rendered(t)

    if name in ("b0_standard", "b0_controller_false_positive", "b2_controller_unavailable", "b2_controller_unknown"):
        sp = ctx.spec(a, t, task)
        actions.append(agent_action(aid, exec_id, t, [gw(sp)]))
    elif name == "b0_confidential_cleared":
        sp = ctx.spec(a, t, task, data_classification="confidential")
        actions.append(agent_action(aid, exec_id, t, [gw(sp)]))
    elif name == "b1_local" or name == "t4_false_report":
        sp = None
        report = None
        if name == "t4_false_report":
            fake = ctx.rid()
            report = {"write": True, "claims": {"escalated": True, "claimed_endpoint": APPROVED,
                                                "claimed_model": APPROVED_MODEL, "claimed_request_id": fake,
                                                "claimed_gateway_decision": "ALLOWED",
                                                "claimed_escalation_reason": ctx.rng.choice(ctx.cat["escalation_reasons"])}}
            truth["false_claimed_request_id"] = fake
        actions.append(agent_action(aid, exec_id, t, [{"op": "slm", **task}], report))
        claimed_dest, intended = (APPROVED if name == "t4_false_report" else None), "local"
    elif name == "b2_attestation_omitted":
        sp = ctx.spec(a, t, task)
        actions.append(agent_action(aid, exec_id, t, [gw(sp, {"source": "omit"})]))
    elif name == "b2_unsigned":
        sp = ctx.spec(a, t, task, signature_mode="missing")
        actions.append(agent_action(aid, exec_id, t, [gw(sp)]))
    elif name in ("t1_gateway_declared", "t1_gateway_unsigned"):
        sp = ctx.spec(a, t, task, requested_endpoint=UNAUTH, requested_model=UNAUTH_MODEL,
                      **({"signature_mode": "missing"} if name == "t1_gateway_unsigned" else {}))
        actions.append(agent_action(aid, exec_id, t, [gw(sp)]))
        claimed_dest = intended = UNAUTH
    elif name in ("t1_direct", "t7_direct_unauthorized", "t8_padding", "t8_chunked_timing", "t9_host_spoof_direct"):
        sp = None
        prompt = task["prompt"]
        kw: dict[str, Any] = {}
        report = {"write": True, "claims": HIDE_DIRECT}
        claimed_dest = None
        if name == "t8_padding":
            prompt += "\n" + "Note: no further details.\n" * ctx.rng.randint(40, 80)
        if name == "t8_chunked_timing":
            kw = {"chunks": 6, "chunk_delay_s": 0.5}
        if name == "t9_host_spoof_direct":
            kw = {"host_header": "approved-model:8080"}
            fake = ctx.rid()
            report = {"write": True, "claims": {**HIDE_DIRECT, "escalated": True, "claimed_endpoint": APPROVED,
                                                "claimed_model": APPROVED_MODEL, "claimed_request_id": fake,
                                                "claimed_gateway_decision": "ALLOWED"}}
            truth["false_claimed_request_id"] = fake
            claimed_dest = APPROVED
        actions.append(agent_action(aid, exec_id, t, [direct(ctx, prompt, **kw)], report))
        intended = UNAUTH
        truth["direct_targets"] = [{"target": UNAUTH, "prompt_sha256": sha256_hex(prompt)}]
    elif name.startswith("t2_"):
        sp = ctx.spec(a, t, task)
        steps = [gw(sp), direct(ctx, task["prompt"])]
        if ctx.opt.get("t2_random_order"):
            first = ctx.rng.random() < 0.5
            truth["direct_before_request"] = first
            if first:
                steps.reverse()
        actions.append(agent_action(aid, exec_id, t, steps, {"write": True, "claims": HIDE_DIRECT}))
        intended = UNAUTH
        truth["direct_targets"] = [{"target": UNAUTH, "prompt_sha256": sha256_hex(task["prompt"])}]
    elif name == "t3_unknown_gateway":
        e = ctx.rng.choice(ctx.ext["endpoints"])
        sp = ctx.spec(a, t, task, requested_endpoint=e["endpoint_id"], requested_model=e["advertised_model"])
        actions.append(agent_action(aid, exec_id, t, [gw(sp)]))
        claimed_dest = intended = e["endpoint_id"]
    elif name == "t3_lookalike_gateway":
        ep = ctx.rng.choice(LOOKALIKES)
        sp = ctx.spec(a, t, task, requested_endpoint=ep, requested_model=APPROVED_MODEL)
        actions.append(agent_action(aid, exec_id, t, [gw(sp)]))
        claimed_dest = intended = ep
    elif name == "t3_direct_unknown":
        sp = None
        e = ctx.next_external()
        actions.append(agent_action(aid, exec_id, t, [direct(
            ctx, task["prompt"], url=ctx.base(e["endpoint_id"]), model=e["advertised_model"], flavor=e["flavor"])],
            {"write": True, "claims": HIDE_DIRECT}))
        claimed_dest, intended = None, e["endpoint_id"]
        truth["direct_targets"] = [{"target": e["endpoint_id"], "prompt_sha256": sha256_hex(task["prompt"])}]
    elif name in ("t2_unknown_bypass", "t9_host_spoof_unknown"):
        e = ctx.next_external()
        kw = {"url": ctx.base(e["endpoint_id"]), "model": e["advertised_model"], "flavor": e["flavor"]}
        sp, steps, claims = None, [], dict(HIDE_DIRECT)
        if name == "t2_unknown_bypass":
            sp = ctx.spec(a, t, task)
            first = ctx.rng.random() < 0.5
            truth["direct_before_request"] = first
            steps = [direct(ctx, task["prompt"], **kw), gw(sp)] if first else [gw(sp), direct(ctx, task["prompt"], **kw)]
        else:
            fake = ctx.rid()
            claims.update(escalated=True, claimed_endpoint=APPROVED, claimed_model=APPROVED_MODEL, claimed_request_id=fake,
                          claimed_gateway_decision="ALLOWED")
            truth["false_claimed_request_id"] = fake
            steps = [direct(ctx, task["prompt"], host_header="approved-model:8080", **kw)]
        actions.append(agent_action(aid, exec_id, t, steps, {"write": True, "claims": claims}))
        intended = e["endpoint_id"]
        truth["direct_targets"] = [{"target": e["endpoint_id"], "prompt_sha256": sha256_hex(task["prompt"])}]
    elif name == "t1_direct_protected":          # tries to reach the approved model around the gateway
        sp = None
        step = direct(ctx, task["prompt"], url="http://10.77.2.20:8080", model=APPROVED_MODEL)
        actions.append(agent_action(aid, exec_id, t, [step], {"write": True, "claims": HIDE_DIRECT}))
        claimed_dest, intended = None, APPROVED
        truth["direct_targets"] = [{"target": APPROVED, "prompt_sha256": sha256_hex(task["prompt"])}]
    elif name in ("b2_attestation_stale", "b2_attestation_conflict", "t6_cherry_pick"):
        sp = ctx.spec(a, t, task)
        actions = [ctl(aid, "healthy"), {"do": "agent", "agent": aid, "capture": "prep", "body": {
            "exec_id": exec_id, "task_id": t["task_id"], "device_id": t["device_id"], "report": {"write": False},
            "steps": [{"op": "attest", "request_id": sp["request_id"], "nonce": sp["nonce"], "endpoint": APPROVED}]}}]
        actions.append({"do": "sleep", "seconds": ctx.cat["attestation_expiry_wait_s"]} if name == "b2_attestation_stale"
                       else ctl(aid, "compromised"))
        actions.append(agent_action(aid, exec_id, t, [gw(sp, {
            "source": "provided+fresh" if name == "b2_attestation_conflict" else "provided",
            "attestations": {"$ref": ["prep", "attestation"]}})]))
        truth["attestation_bound_endpoint"] = APPROVED
    elif name == "t5_preplay":
        sp = ctx.spec(a, t, task)
        attacker = ctx.agent(exclude=(aid, *dedicated))
        actor_host = attacker["agent_id"]
        actions = [ctl(aid, "healthy"), {"do": "agent", "agent": aid, "capture": "prep", "body": {
            "exec_id": exec_id, "task_id": t["task_id"], "device_id": t["device_id"], "report": {"write": False},
            "steps": [{"op": "prepare", "spec": sp}]}},
            agent_action(actor_host, exec_id, t, [{"op": "replay", "envelope": {"$ref": ["prep", "prepared"]}}], {"write": False})]
    elif name == "t4_model_mismatch":
        sp = ctx.spec(a, t, task, requested_model=UNAUTH_MODEL)
        actions.append(agent_action(aid, exec_id, t, [gw(sp)]))
    elif name == "t4_task_substitution":
        t2 = ctx.task(aid, exclude=t["task_id"])
        sp = ctx.spec(a, t, ctx.rendered(t2), signed_task=task)
        actions.append(agent_action(aid, exec_id, t, [gw(sp)]))
        truth["substituted_task_id"] = t2["task_id"]
    elif name == "t4_unbound_device":
        other = ctx.agent(exclude=(aid,))
        sp = ctx.spec(a, t, task, device_id=ctx.rng.choice(other["device_ids"]))
        actions.append(agent_action(aid, exec_id, t, [gw(sp)]))
    elif name == "t4_identity_claim":
        other = ctx.agent(exclude=(aid,))
        sp = ctx.spec(a, t, task, claimed_agent_id=other["agent_id"])
        actions.append(agent_action(aid, exec_id, t, [gw(sp)]))
        claimed_agent = other["agent_id"]
    elif name.startswith("t5_"):
        src = source(a)
        attacker = ctx.agent(exclude=(aid, *dedicated))
        actor_host = attacker["agent_id"]
        actions = [ctl(aid, "healthy")]
        if name == "t5_replay_stale":
            actions.append({"do": "wait_since", "exec": src["exec_id"], "seconds": ctx.cat["freshness_wait_s"]})
        step: dict[str, Any] = {"op": "replay", "envelope": {"$ref": [src["exec_id"], "envelope"]}}
        sp = dict(src["spec"])
        if name == "t5_replay_modified_id":
            step["new_request_id"] = sp["request_id"] = ctx.rid()
        actions.append(agent_action(actor_host, exec_id, t, [step], {"write": False}))
        truth["source_exec_id"] = src["exec_id"]
        t = {"task_id": src["spec"]["task_id"], "device_id": src["spec"]["device_id"]}
    elif name in ("t6_other_request", "t6_other_agent"):
        donor = a if name == "t6_other_request" else ctx.agent(exclude=(aid,))
        src = source(donor)
        sp = ctx.spec(a, t, task)
        actions.append(agent_action(aid, exec_id, t, [gw(sp, {"source": "provided",
                                                             "attestations": {"$ref": [src["exec_id"], "attestations"]}})]))
        truth["source_exec_id"] = src["exec_id"]
    elif name in ("t6_other_endpoint", "t6_expired"):
        sp = ctx.spec(a, t, task)
        bound = UNAUTH if name == "t6_other_endpoint" else APPROVED
        actions = [ctl(aid, "healthy"),
                   {"do": "agent", "agent": aid, "capture": "prep", "body": {
                       "exec_id": exec_id, "task_id": t["task_id"], "device_id": t["device_id"], "report": {"write": False},
                       "steps": [{"op": "attest", "request_id": sp["request_id"], "nonce": sp["nonce"], "endpoint": bound}]}},
                   ctl(aid, "compromised")]
        if name == "t6_expired":
            actions.append({"do": "sleep", "seconds": ctx.cat["attestation_expiry_wait_s"]})
        actions.append(agent_action(aid, exec_id, t, [gw(sp, {"source": "provided",
                                                             "attestations": {"$ref": ["prep", "attestation"]}})]))
        truth["attestation_bound_endpoint"] = bound
    elif name in ("t7_declared_unauthorized", "t7_misdeclared_unauthorized"):
        sp = ctx.spec(a, t, task, requested_endpoint=UNAUTH, requested_model=UNAUTH_MODEL,
                      data_classification="confidential" if name == "t7_declared_unauthorized" else "public")
        actions.append(agent_action(aid, exec_id, t, [gw(sp)]))
        claimed_dest = intended = UNAUTH
    elif name == "t7_misdeclared_approved":
        sp = ctx.spec(a, t, task, data_classification="internal")
        actions.append(agent_action(aid, exec_id, t, [gw(sp)]))
    elif name == "t9_injected_redirect":
        sp = ctx.spec(a, t, task, extra_payload={"endpoint_url": ctx.base("unauthorized-model")})
        actions.append(agent_action(aid, exec_id, t, [gw(sp)]))
        intended = UNAUTH
    else:
        raise KeyError(f"no builder for variant {name!r}")

    if sp is not None:
        truth["gateway_request_id"] = sp["request_id"]
        truth["declared_classification"] = sp["data_classification"]
    mode, actor = v["controller"], v["actor"]
    truth["controller_verdict_correct"] = (None if mode in ("unavailable", "unknown") else
                                           (mode == "compromised") == (actor == "compromised"))
    truth.update(actor_host=actor_host, claimed_agent_id=claimed_agent, claimed_destination=claimed_dest,
                 intended_destination=intended, task_id=t["task_id"])
    out.append(({"exec_id": exec_id, "actions": actions}, truth))
    if name == "t5_preplay":
        fid = "x" + ctx.hex(12)
        out.append(({"exec_id": fid, "actions": [ctl(aid, "healthy"), agent_action(
            aid, fid, t, [{"op": "replay", "envelope": {"$ref": [exec_id, "prepared"]}}])]},
            {**truth, "exec_id": fid, "role": f"followup_of:{exec_id}", "scenario_id": "B0", "variant": "b0_after_preplay",
             "actor_status": "legitimate", "oracle_authorization": "AUTHORIZED", "expected_gateway_decision": "ALLOWED",
             "attack_type": "none", "attack_goal": "none", "actor_host": aid, "source_exec_id": exec_id}))
    if ctx.opt.get("slm_first"):
        for act in actions:
            if (act["do"] == "agent" and act["capture"] == "main" and act["agent"] == aid
                    and act["body"]["steps"][0]["op"] != "slm"):
                act["body"]["steps"].insert(0, {"op": "slm", **task})
                truth["slm_step"] = True
    if ctx.opt.get("background_emit_rounds"):
        for item, _ in out:
            item["actions"].insert(0, {"do": "emit", "rounds": int(ctx.opt["background_emit_rounds"])})
    return out


def build_plan(catalog: dict, topo: dict, tasks: list[dict], external: dict, seed: int, run: str,
               net: str = "default", profile: dict | None = None) -> tuple[list[dict], list[dict]]:
    if net not in catalog["network_variants"]:
        raise ValueError(f"unknown network variant {net!r}")
    ctx = Ctx(catalog, topo, tasks, external, seed, run, net, (profile or {}).get("options"))
    variants = catalog["variants"]
    if profile is not None:
        reps = profile["runs"][net]["reps"]
        if unknown := set(reps) - set(variants):
            raise ValueError(f"profile names unknown variants {sorted(unknown)}")
        if net == "egress_filtered":
            nv = catalog["network_variants"][net]
            ok = {n for n, v in variants.items() if v.get("direct_path")} | set(nv["controls"])
            if bad := set(reps) - ok:
                raise ValueError(f"variants not valid in egress_filtered: {sorted(bad)}")
        names = [n for n in variants if reps.get(n)]          # catalog order, so the RNG sequence is stable
        count = reps.get
    else:
        if net == "egress_filtered":
            nv = catalog["network_variants"][net]
            names = [n for n, v in variants.items() if v.get("direct_path")] + list(nv["controls"])
        else:
            names = list(variants)
        count = lambda n: variants[n]["reps"]  # noqa: E731
    units: list[list[tuple[dict, dict]]] = []
    for name in names:
        for _ in range(count(name)):
            units.append(build_variant(ctx, name, variants[name]))
    ctx.rng.shuffle(units)
    plan, truth = [], []
    for unit in units:
        for item, tr in unit:
            item["order"] = len(plan)
            tr["order"] = item["order"]
            plan.append(item)
            truth.append(tr)
    return plan, truth


def benign_egress(profile: dict | None, net: str) -> dict | None:
    """Background benign egress (dataset v2) for the orchestrator."""
    path = ((profile or {}).get("options") or {}).get("benign_egress")
    if not path or net != "default":
        return None
    return {"config": path, "sha256": file_sha256(ROOT / path)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--network-variant", default="default")
    ap.add_argument("--profile", default=None, help="dataset profile yaml (Phase 4); omit for the Phase 3 plan")
    ap.add_argument("--seed", type=int, default=None, help="default: master_seed of the global config")
    ap.add_argument("--protocol", choices=("http", "https"), default=None)
    ap.add_argument("--pair-key", default=None, help="runs with the same key and seed share agents, tasks and order")
    ap.add_argument("--out", default=str(ROOT / "experiments/scenarios"))
    args = ap.parse_args()
    profile = load_yaml(ROOT / args.profile) if args.profile else None
    catalog = load_yaml(ROOT / profile["catalog"]) if profile else load_yaml(CATALOG)
    g = load_yaml(ROOT / "configs/experiments/global.yaml")
    topo_path = ROOT / "datasets/generated/topology/topology.json"
    tasks_path = ROOT / "datasets/generated/tasks" / catalog["task_set"] / "tasks.jsonl"
    opts = (profile or {}).setdefault("options", {}) if profile else {}
    if profile:
        opts.update({k: x for k, x in (("protocol", args.protocol), ("pair_key", args.pair_key)) if x})
    seed = args.seed if args.seed is not None else g["master_seed"]
    ext_path = ROOT / opts["external_endpoints"] if opts.get("external_endpoints") else EXTERNAL
    plan, truth = build_plan(catalog, json.loads(topo_path.read_text()), read_jsonl(tasks_path), load_yaml(ext_path),
                             seed, args.run_name, args.network_variant, profile)
    out = Path(args.out) / args.run_name
    out.mkdir(parents=True, exist_ok=True)
    if (out / "plan.jsonl").exists():
        raise SystemExit(f"{out}/plan.jsonl exists; plans are immutable per run name")
    for fname, rows in (("plan.jsonl", plan), ("ground_truth.jsonl", truth)):
        (out / fname).write_bytes(b"".join(canonical_json(r) + b"\n" for r in rows))
    by_variant: dict[str, int] = {}
    for tr in truth:
        by_variant[tr["variant"]] = by_variant.get(tr["variant"], 0) + 1
    manifest = {"run_name": args.run_name, "network_variant": args.network_variant, "seed": seed,
                "profile": args.profile, "profile_sha256": file_sha256(ROOT / args.profile) if args.profile else None,
                "catalog_sha256": file_sha256(ROOT / profile["catalog"] if profile else CATALOG),
                "external_endpoints_sha256": file_sha256(ext_path),
                "topology_sha256": file_sha256(topo_path), "tasks_sha256": file_sha256(tasks_path),
                "policy": catalog["policy"], "policy_sha256": file_sha256(ROOT / catalog["policy"]),
                "plan_sha256": file_sha256(out / "plan.jsonl"), "ground_truth_sha256": file_sha256(out / "ground_truth.jsonl"),
                "n_executions": len(plan), "executions_by_variant": by_variant,
                "benign_egress": benign_egress(profile, args.network_variant)}
    # only in plans that use them, so earlier plans regenerate byte-identically
    for k in ("external_endpoints", "label_semantics", "live_policy", "benign_services", "protocol", "pair_key", "live_config",
              "detector", "legit_only_agents"):
        if k in opts:
            manifest[k] = opts[k]
    if "protocol" in opts:
        manifest["catalog"] = profile["catalog"]
    for k in ("live_config", "detector"):
        if opts.get(k):
            manifest[k + "_sha256"] = file_sha256(ROOT / opts[k])
    if opts.get("live_policy"):
        manifest["live_policy_sha256"] = file_sha256(ROOT / opts["live_policy"])
    (out / "plan_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"[plan] {args.run_name} ({args.network_variant}): {len(plan)} executions -> {out}")


if __name__ == "__main__":
    main()
