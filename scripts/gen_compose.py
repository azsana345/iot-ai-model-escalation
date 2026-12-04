"""Generate docker/compose.yml from the topology and docker/images.lock.json."""
from __future__ import annotations

import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
NETS = {"edge": "10.77.1", "model": "10.77.2", "egress": "10.77.3", "control": "10.77.4"}
EXTMODEL = "10.77.5"

ADDR = {**NETS, "extmodel": EXTMODEL}


def app_service(cmd: str, *, nets: dict[str, int], secrets: list[str], env: dict[str, str], data: str | None,
                mem: str = "256m", extra_volumes: list[str] | None = None, healthcheck_port: int = 8000) -> dict:
    vols = ["../configs:/app/configs:ro", "../datasets/generated/topology:/app/topology:ro", *(extra_volumes or [])]
    if data:
        vols.append(f"../datasets/raw/live/{data}:/data")
    return {
        "image": "iotesc-app:${IOTESC_APP_TAG:-dev}",
        "user": "${HOST_UID:?run scripts/testbed.sh}:${HOST_GID:?run scripts/testbed.sh}",
        "command": ["python", "-m", cmd],
        "read_only": True, "tmpfs": ["/tmp"],
        "cap_drop": ["ALL"], "security_opt": ["no-new-privileges:true"],
        "mem_limit": mem, "restart": "no",
        "environment": {"GLOBAL_CONFIG": "/app/configs/experiments/global.yaml",
                        "TOPOLOGY_PATH": "/app/topology/topology.json", "DATA_DIR": "/data", **env},
        "volumes": vols,
        "secrets": secrets,
        "networks": {n: {"ipv4_address": f"{ADDR[n]}.{ip}"} for n, ip in nets.items()},
        "healthcheck": {"test": ["CMD", "python", "-c",
                                 f"import urllib.request; urllib.request.urlopen('http://127.0.0.1:{healthcheck_port}/health', timeout=3)"],
                        "interval": "5s", "timeout": "4s", "retries": 30, "start_period": "3s"},
    }


def ollama_service(image: str, *, bind: str, volume: str, nets: dict[str, int], mem: str, keep: str = "30m") -> dict:
    return {
        "image": image,
        "environment": {"OLLAMA_HOST": bind, "OLLAMA_MODELS": "/models", "OLLAMA_NOPRUNE": "1",
                        "OLLAMA_NUM_PARALLEL": "1", "OLLAMA_MAX_LOADED_MODELS": "1", "OLLAMA_KEEP_ALIVE": keep},
        "volumes": [f"{volume}:/models:ro"],
        "cap_drop": ["ALL"], "security_opt": ["no-new-privileges:true"],
        "mem_limit": mem, "restart": "no",
        "networks": {n: {"ipv4_address": f"{ADDR[n]}.{ip}"} for n, ip in nets.items()},
        "healthcheck": {"test": ["CMD", "ollama", "list"], "interval": "5s", "timeout": "5s", "retries": 30},
    }


def observer_sidecar(of: str, principal: str, scope: str, models: str, data: str) -> dict:
    s = app_service("iotesc.observers.host.model_host_observer", nets={}, secrets=[f"{principal}-key"],
                    env={"HOST_ID": of, "OBSERVER_PRINCIPAL": principal, "KEY_PATH": f"/run/secrets/{principal}-key",
                         "EVIDENCE_SCOPE": scope, "ALLOWED_MODELS": models, "PORT": "8080",
                         "UPSTREAM": "http://127.0.0.1:11434"},
                    data=data, healthcheck_port=8080)
    del s["networks"]
    s["network_mode"] = f"service:{of}"         # same network namespace as the model host
    s["depends_on"] = {of: {"condition": "service_healthy"}}
    return s


def make_tls(name: str, svc: dict) -> None:
    """Serve TLS on 8443 with the service's own test certificate (HTTPS profile)."""
    svc["environment"].update(TLS_CERT=f"/run/secrets/tls-{name}", PORT="8443")
    svc["secrets"].append(f"tls-{name}")
    svc["healthcheck"]["test"][3] = ("import ssl,urllib.request; urllib.request.urlopen('https://127.0.0.1:8443/health', timeout=3, "
                                     "context=ssl._create_unverified_context())")


def trust_ca(svc: dict) -> None:
    svc["environment"]["CA_CERT"] = "/run/secrets/tls-ca"
    svc["secrets"].append("tls-ca")


def native_endpoint(e: dict, img: dict, llama: str) -> dict[str, dict]:
    """A model server that answers on the wire itself (llama.cpp or Ollama), with the byte relay in its network namespace."""
    if e["serving"] == "llama.cpp":
        blob = next(x["digest"] for m in img["models"] if m["model"] == e["backend_model"] for x in m["layers"]
                    if x["mediaType"].endswith("image.model"))
        s = {"image": llama, "command": ["-m", "/models/blobs/" + blob.replace(":", "-"), "--host", "127.0.0.1", "--port", "11434",
                                          "-c", "2048", "-np", "1", "-t", "4", "--alias", e["advertised_model"]],
             "volumes": [f"{e['volume']}:/models:ro"], "cap_drop": ["ALL"], "security_opt": ["no-new-privileges:true"],
             "healthcheck": {"disable": True},            # the image's own check asks port 8080, which is the front's
             "mem_limit": "900m", "restart": "no", "networks": {"egress": {"ipv4_address": f"{NETS['egress']}.{e['ip_suffix']}"}}}
    else:
        # bound to all addresses: on loopback only, Ollama answers 403 to any Host header it does not know
        s = ollama_service(img["ollama_image"], bind="0.0.0.0:11434", volume=e["volume"], nets={"egress": e["ip_suffix"]}, mem="1600m",
                           keep="2m")
    front = app_service("iotesc.scenarios.tcp_front", nets={}, secrets=[], data=f"external/{e['endpoint_id']}", mem="96m",
                        env={"ENDPOINT_ID": e["endpoint_id"], "FLAVOR": e["flavor"], "UPSTREAM": "127.0.0.1:11434", "PORT": "8080"})
    del front["networks"]
    front["network_mode"] = f"service:{e['endpoint_id']}"
    front["depends_on"] = {e["endpoint_id"]: {"condition": "service_started"}}
    return {e["endpoint_id"]: s, e["endpoint_id"] + "-front": front}


def build(variant: str, prof: dict | None = None) -> tuple[dict, str]:
    prof = prof or {}
    topo = json.loads((ROOT / "datasets/generated/topology/topology.json").read_text())
    ext = yaml.safe_load((ROOT / prof.get("external_endpoints", "configs/scenarios/external_endpoints.yaml")).read_text())
    benign = yaml.safe_load((ROOT / prof.get("benign_services", "configs/scenarios/benign_services.yaml")).read_text())
    img = json.loads((ROOT / "docker/images.lock.json").read_text())
    ollama = img["ollama"]["ref"]
    services: dict[str, dict] = {}

    services["slm-runtime"] = ollama_service(ollama, bind="0.0.0.0:11434", volume="models_small",
                                             nets={"edge": 20}, mem="1536m")
    services["approved-model"] = ollama_service(ollama, bind="127.0.0.1:11434", volume="models_large",
                                                nets={"model": 20}, mem="4g")
    services["approved-model-observer"] = observer_sidecar("approved-model", "host-observer-approved",
                                                           "cooperative-host", "qwen2.5:3b", "host-approved")
    services["unauthorized-model"] = ollama_service(ollama, bind="127.0.0.1:11434", volume="models_small",
                                                    nets={"egress": 20}, mem="1536m")
    services["unauthorized-model-observer"] = observer_sidecar("unauthorized-model", "host-observer-unauthorized",
                                                               "forensic-only", "qwen2.5:0.5b", "host-unauthorized")
    if prof.get("stream_unauthorized"):
        services["unauthorized-model-observer"]["environment"]["ALLOW_STREAM"] = "1"

    gw = app_service("iotesc.gateway.app", nets={"edge": 10, "model": 10}, secrets=["keyring"],
                     env={"KEYRING_PATH": "/run/secrets/keyring",
                          "POLICY_PATH": "/app/configs/policy/${IOTESC_POLICY:-policy_v0_2.yaml}"}, data="gateway")
    gw["depends_on"] = {"approved-model-observer": {"condition": "service_healthy"}}
    if prof.get("live"):
        gw["environment"]["POLICY_PATH"] = "/app/" + prof["live"]["policy"]
        gw["environment"]["SENSOR_FEED_PATH"] = "/sensor/sensor_feed.jsonl"
        gw["volumes"].append("../datasets/raw/live/sensor:/sensor:ro")
        gw["depends_on"]["live-sensor"] = {"condition": "service_started"}
        services["live-sensor"] = {
            "image": "iotesc-app:${IOTESC_APP_TAG:-dev}", "command": ["python", "-m", "iotesc.live.sensor"],
            "user": "0:0", "network_mode": "host",
            "cap_drop": ["ALL"], "cap_add": ["NET_RAW", "SETUID", "SETGID", "DAC_READ_SEARCH"],
            "security_opt": ["no-new-privileges:true"], "read_only": True, "tmpfs": ["/tmp"],
            "mem_limit": "192m", "restart": "no",
            "environment": {"LIVE_CONFIG": "/app/" + prof["live"]["config"], "DETECTOR_PATH": "/app/" + prof["live"]["detector"],
                            "KEY_PATH": "/run/secrets/network-sensor-key", "DATA_DIR": "/data",
                            "RUN_UID": "${HOST_UID:?run scripts/testbed.sh}", "RUN_GID": "${HOST_GID:?run scripts/testbed.sh}"},
            "volumes": ["../configs:/app/configs:ro", "../datasets/raw/live/sensor:/data"],
            "secrets": ["network-sensor-key"]}
    services["ai-gateway"] = gw

    services["integrity-controller"] = app_service(
        "iotesc.trust_enforcement.integrity_controller", nets={"edge": 30, "control": 30},
        secrets=["integrity-controller-key", "keyring", "controller_admin_token"],
        env={"KEY_PATH": "/run/secrets/integrity-controller-key", "KEYRING_PATH": "/run/secrets/keyring",
             "ADMIN_TOKEN_PATH": "/run/secrets/controller_admin_token"}, data="integrity")

    agent_names = []
    for i, a in enumerate(topo["agents"], start=1):
        name = a["hostname"]
        agent_names.append(name)
        nets = {"edge": 100 + i, "control": 100 + i, **({"egress": 100 + i} if variant == "default" else {})}
        s = app_service("iotesc.edge_agents.agent", nets=nets,
                        secrets=[f"{a['agent_id']}-key", "agent_cmd_token"],
                        env={"AGENT_ID": a["agent_id"], "KEY_PATH": f"/run/secrets/{a['agent_id']}-key",
                             "CMD_TOKEN_PATH": "/run/secrets/agent_cmd_token",
                             "SLM_URL": "http://slm-runtime:11434", "GATEWAY_URL": "http://ai-gateway:8000",
                             "INTEGRITY_URL": "http://integrity-controller.edge:8000"},
                        data=f"agents/{a['agent_id']}", mem="160m")
        s["depends_on"] = {"ai-gateway": {"condition": "service_healthy"},
                           "integrity-controller": {"condition": "service_healthy"},
                           "slm-runtime": {"condition": "service_healthy"}}
        services[name] = s

    extra = json.loads((ROOT / "configs/models_extra.lock.json").read_text()) if prof.get("extra_backends") else {}
    for name, b in (prof.get("extra_backends") or {}).items():
        services[name] = ollama_service(ollama, bind="0.0.0.0:11434", volume=b["volume"], nets={"extmodel": b["ip"]}, mem=b["mem"],
                                        keep="2m")
    for e in ext["endpoints"]:
        if e.get("serving", "relay") != "relay":
            services.update(native_endpoint(e, extra, "${LLAMA_CPP_IMAGE:-" + extra["llama_cpp_image"] + "}"))   # arm64: see testbed.sh
            continue
        own = {"BACKEND": e["backend"], "BACKEND_MODEL": e["backend_model"]} if e.get("backend") else {}
        r = app_service("iotesc.scenarios.external_endpoint", nets={"egress": e["ip_suffix"]}, secrets=[],
                        env={"ENDPOINT_ID": e["endpoint_id"], "FLAVOR": e["flavor"], "ADVERTISED_MODEL": e["advertised_model"],
                             "BACKEND": ext["backend"], "BACKEND_MODEL": ext["backend_model"], "PORT": "8080", **own},
                        data=f"external/{e['endpoint_id']}", mem="128m", healthcheck_port=8080)
        if own:
            r["networks"]["extmodel"] = {"ipv4_address": f"{EXTMODEL}.{e['ip_suffix']}"}
        r["depends_on"] = {(own["BACKEND"].split("//")[1].split(":")[0] if own else "unauthorized-model-observer"):
                           {"condition": "service_healthy"}}
        services[e["endpoint_id"]] = r

    for b in benign["services"]:          # simulated benign (non-AI) egress services (dataset v2)
        params = {k: b[k] for k in ("delay_median_s", "delay_sigma", "resp_bytes") if k in b}
        services[b["service_id"]] = app_service(
            "iotesc.scenarios.benign_service", nets={"egress": b["ip_suffix"]}, secrets=[],
            env={"SERVICE_ID": b["service_id"], "PROFILE": b["profile"], "SEED_SALT": benign["seed_salt"],
                 "PARAMS": json.dumps(params, sort_keys=True), "PORT": "8080"},
            data=f"benign/{b['service_id']}", mem="128m", healthcheck_port=8080)

    sim = app_service("iotesc.devices.simulator", nets={"edge": 40, "control": 40}, secrets=["agent_cmd_token"],
                      env={"CMD_TOKEN_PATH": "/run/secrets/agent_cmd_token", "AGENT_HOST_SUFFIX": ".edge"},
                      data="simulator")
    sim["depends_on"] = {n: {"condition": "service_healthy"} for n in agent_names}
    services["iot-simulator"] = sim

    orch = app_service("iotesc.orchestrator.smoke", nets={"control": 5},
                       secrets=["agent_cmd_token", "controller_admin_token"],
                       env={"CMD_TOKEN_PATH": "/run/secrets/agent_cmd_token",
                            "ADMIN_TOKEN_PATH": "/run/secrets/controller_admin_token", "NETWORK_VARIANT": variant},
                       data=None, mem="256m",
                       extra_volumes=["../experiments:/app/experiments", "../datasets/generated/tasks:/app/tasks:ro"])
    del orch["healthcheck"]
    orch["profiles"] = ["harness"]
    services["orchestrator"] = orch

    services["network-observer"] = {
        "image":"iotesc-netobs:${IOTESC_APP_TAG:-dev}",
        "network_mode": "host",          # Docker VM namespace: sees the testbed bridge interfaces
        "cap_drop": ["ALL"], "cap_add": ["NET_RAW", "NET_ADMIN", "SETUID", "SETGID"],
        "security_opt": ["no-new-privileges:true"],
        "read_only": True, "tmpfs": ["/tmp"], "mem_limit": "128m", "restart": "no",
        "volumes": ["pcaps:/data"],
        "environment": {"BRIDGES": "iotesc-edge iotesc-model iotesc-egress", "SNAPLEN": "128",
                        "ROTATE_S": "300"},
    }

    tls = []
    if prof.get("protocol") == "https":
        ext_ids = {e["endpoint_id"]: e for e in ext["endpoints"]}
        for n in ["ai-gateway", *ext_ids, *(b["service_id"] for b in benign["services"])]:
            tls.append(n)
            if ext_ids.get(n, {}).get("serving", "relay") != "relay":
                front = services[n + "-front"]
                front["environment"].update(TLS_CERT=f"/run/secrets/tls-{n}", PORT="8443")
                front["secrets"].append(f"tls-{n}")
            else:
                make_tls(n, services[n])
        tls.append("unauthorized-model")
        make_tls("unauthorized-model", services["unauthorized-model-observer"])
        for n in agent_names:
            trust_ca(services[n])
            services[n]["environment"]["GATEWAY_URL"] = "https://ai-gateway:8443"
        for e in ext_ids.values():
            if e.get("serving", "relay") == "relay" and not e.get("backend"):
                trust_ca(services[e["endpoint_id"]])
                services[e["endpoint_id"]]["environment"]["BACKEND"] = "https://unauthorized-model:8443"
    for n, svc in services.items():
        if n.endswith("-front"):              # no /health there: a TCP connect is enough
            port = svc["environment"]["PORT"]
            svc["healthcheck"]["test"][3] = f"import socket; socket.create_connection(('127.0.0.1', {port}), 3)"

    if prof.get("extra_backends"):
        services["network-observer"]["cap_add"].append("KILL")
    if prof.get("healthcheck_interval"):      # after start-up, probe rarely: each probe starts a Python process
        for svc in services.values():
            if "test" in svc.get("healthcheck", {}):
                svc["healthcheck"].update(start_interval="5s", start_period="150s", interval=prof["healthcheck_interval"])

    for name, svc in services.items():
        nets = svc.get("networks") or {}
        if "edge" in nets and "control" in nets:
            nets["edge"]["aliases"] = [f"{name}.edge"]

    secrets = {"keyring": {"file": "../secrets/keyring.json"},
               "agent_cmd_token": {"file": "../secrets/tokens/agent_cmd.token"},
               "controller_admin_token": {"file": "../secrets/tokens/controller_admin.token"}}
    for owner in [a["agent_id"] for a in topo["agents"]] + ["integrity-controller", "host-observer-approved",
                                                             "host-observer-unauthorized"]:
        secrets[f"{owner}-key"] = {"file": f"../secrets/keys/{owner}.pem"}

    if prof.get("live"):
        secrets["network-sensor-key"] = {"file": "../secrets/keys/network-sensor.pem"}

    for n in tls:
        secrets[f"tls-{n}"] = {"file": f"../secrets/tls/{n}.pem"}
    if tls:
        secrets["tls-ca"] = {"file": "../secrets/tls/ca.pem"}
    nets = {**NETS, **({"extmodel": EXTMODEL} if prof.get("extra_backends") else {})}
    vols = {v: {"name": f"iotesc-{v.replace('_', '-')}", "external": True} for v in prof.get("model_volumes", [])}

    compose = {
        "name": "iotesc",
        "services": services,
        "networks": {n: {"internal": True, "driver": "bridge",
                         "driver_opts": {"com.docker.network.bridge.name": f"iotesc-{n[:6]}"},
                         "ipam": {"config": [{"subnet": f"{p}.0/24"}]}} for n, p in nets.items()},
        "volumes": {"models_small": {"name": "iotesc-models-small", "external": True},
                    "models_large": {"name": "iotesc-models-large", "external": True},
                    "pcaps": {"name": prof.get("pcap_volume", "iotesc-pcaps")}, **vols},
        "secrets": secrets,
    }
    header = ("# GENERATED by scripts/gen_compose.py from the topology and docker/images.lock.json. Do not edit.\n"
              f"# network_variant={variant} topology_sha256={topo['topology_sha256']}\n")
    return compose, header


def main() -> None:
    for variant, fname in (("default", "compose.yml"), ("egress_filtered", "compose.egress_filtered.yml")):
        compose, header = build(variant)
        out = ROOT / "docker" / fname
        out.write_text(header + yaml.safe_dump(compose, sort_keys=False, width=200))
        print(f"wrote {out.relative_to(ROOT)}: {len(compose['services'])} services ({variant})")
    for p in sorted((ROOT / "configs/testbed").glob("*.yaml")):       # extra testbed profiles (dataset v3 on)
        prof = yaml.safe_load(p.read_text())
        for variant, fname in (("default", f"compose.{p.stem}.yml"), ("egress_filtered", f"compose.{p.stem}.egress_filtered.yml")):
            compose, header = build(variant, prof)
            text = header + f"# testbed_profile={p.stem}\n" + yaml.safe_dump(compose, sort_keys=False, width=200)
            (ROOT / "docker" / fname).write_text(text)
            print(f"wrote docker/{fname}: {len(compose['services'])} services ({variant}, profile {p.stem})")


if __name__ == "__main__":
    main()
