"""Tests of the external-validation extension. Unit tests use synthetic packet captures; integration tests skip when data is absent."""
from __future__ import annotations

import io
import json
import pickle
import zipfile
from pathlib import Path

import dpkt
import numpy as np
import pandas as pd
import pytest

from extval import common
from extval.common import BASELINE, EXTERNAL, RESULTS, guard, load_cfg
from extval.data import FEATURES, NOT_FEATURES, external_partition

CLIENT, SERVER = "10.0.0.2", "10.0.0.1"


def pkt(ts, src, dst, sport, dport, flags, payload=b""):
    tcp = dpkt.tcp.TCP(sport=sport, dport=dport, flags=flags, data=payload, off=5)
    ip = dpkt.ip.IP(src=bytes(map(int, src.split("."))), dst=bytes(map(int, dst.split("."))), p=dpkt.ip.IP_PROTO_TCP, data=tcp)
    ip.len = 20 + len(tcp)
    eth = dpkt.ethernet.Ethernet(src=b"\x00" * 6, dst=b"\x00" * 6, type=dpkt.ethernet.ETH_TYPE_IP, data=ip)
    return ts, bytes(eth)


def capture(get=True, post_resp_chunks=(100, 200, 300)) -> bytes:
    """GET /health then a streamed POST /generate on one connection, port 8000."""
    buf = io.BytesIO()
    w = dpkt.pcap.Writer(buf)
    S, A = dpkt.tcp.TH_SYN, dpkt.tcp.TH_ACK
    seq = [pkt(0.000, CLIENT, SERVER, 50000, 8000, S), pkt(0.001, SERVER, CLIENT, 8000, 50000, S | A), pkt(0.002, CLIENT, SERVER, 50000, 8000, A)]
    t = 0.010
    if get:
        seq += [pkt(t, CLIENT, SERVER, 50000, 8000, A, b"GET /health HTTP/1.1\r\n\r\n"), pkt(t + 0.003, SERVER, CLIENT, 8000, 50000, A, b"H" * 181)]
        t += 0.1
    seq += [pkt(t, CLIENT, SERVER, 50000, 8000, A, b"POST /generate HTTP/1.1\r\n" + b"x" * 100),
            pkt(t + 0.001, CLIENT, SERVER, 50000, 8000, A, b"{" + b"y" * 49)]
    for i, n in enumerate(post_resp_chunks):
        seq.append(pkt(t + 0.02 + i * 0.5, SERVER, CLIENT, 8000, 50000, A, b"5" * n))
    seq.append(pkt(t + 2.0, CLIENT, SERVER, 50000, 8000, dpkt.tcp.TH_FIN | A))
    for ts, b in seq:
        w.writepkt(b, ts=ts)
    return buf.getvalue()


@pytest.fixture
def capture_zip(tmp_path):
    z = tmp_path / "caps.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("caps/M3-C2-P14-S007.pcap", capture())
    return z


def test_original_extractor_on_synthetic_capture(tmp_path):
    from iotesc.dataset import netflow
    (tmp_path / "c.pcap").write_bytes(capture())
    ex = netflow.exchanges(netflow.read_pcaps(tmp_path))
    assert len(ex) == 2
    get, post = ex
    assert get["req_payload_bytes"] == len(b"GET /health HTTP/1.1\r\n\r\n") and get["resp_payload_bytes"] == 181
    assert post["req_packets"] == 2 and post["req_payload_bytes"] == 25 + 100 + 50
    assert post["resp_packets"] == 3 and post["resp_payload_bytes"] == 600
    assert post["time_to_first_response_s"] == pytest.approx(0.02, abs=1e-6)
    assert post["duration_s"] == pytest.approx(1.02, abs=1e-6)       # last data packet - first request packet


def test_feature_transformations_match_original_definitions():
    from iotesc.ml.features import add_features
    x = pd.DataFrame([{"duration_s": 1.02, "time_to_first_response_s": 0.02, "req_payload_bytes": 175, "resp_payload_bytes": 600, "req_packets": 2,
                       "resp_packets": 3, "dst_ip": SERVER, "new_connection": True, "tcp_flags_seen": "FIN"}])
    f = add_features(x, {"known_unauthorized": set(), "sanctioned": set(), "approved": set()}).iloc[0]
    assert f.log_duration == pytest.approx(np.log1p(1.02)) and f.log_ttfr == pytest.approx(np.log1p(0.02))
    assert f.log_tail == pytest.approx(np.log1p(1.0)) and f.log_resp_req_ratio == pytest.approx(np.log1p(600) - np.log1p(175))


def test_extract_member_method_and_names(capture_zip):
    from extval import extract
    extract._init(str(capture_zip), 8000)
    info, rows = extract._one("caps/M3-C2-P14-S007.pcap")
    assert info["exchanges"] == 2 and [r["method"] for r in rows] == ["GET", "POST"]
    assert (info["model_id"], info["category"], info["prompt"], info["sample"]) == (3, 2, 14, 7)
    assert len(info["member_sha256"]) == 64


def test_packet_direction_only_server_data_counts_as_response(tmp_path):
    from iotesc.dataset import netflow
    (tmp_path / "c.pcap").write_bytes(capture(get=False, post_resp_chunks=(10,)))
    post = netflow.exchanges(netflow.read_pcaps(tmp_path))[0]
    assert post["req_packets"] == 2 and post["resp_packets"] == 1 and post["resp_payload_bytes"] == 10


def test_features_never_include_identity_or_labels():
    assert not set(FEATURES) & NOT_FEATURES
    assert FEATURES == ["log_duration", "log_ttfr", "log_tail", "req_packets", "resp_packets", "log_req_bytes", "log_resp_bytes", "log_resp_req_ratio"]


def test_external_partition_is_grouped_deterministic_and_disjoint():
    h = pd.DataFrame({"condition": "main", "category": np.repeat(range(1, 7), 10), "prompt": range(1, 61)})
    p1, p2 = external_partition(h), external_partition(h)
    assert p1 == p2
    per = pd.Series(p1).groupby((np.array(list(p1)) - 1) // 10).value_counts().unstack()
    assert (per["train"] == 6).all() and (per["validation"] == 2).all() and (per["test"] == 2).all()


def test_config_is_complete():
    c = load_cfg()
    assert len(c["seeds"]) == 5 and sum(c["split"]["per_category"].values()) == 10
    assert set(c["t1_ai_classes"]) == {"approved", "known_unauthorized", "unknown"}
    assert c["external"]["service_port"] == 8000


def test_unsupported_metrics_are_none_for_one_class():
    from iotesc.official import metrics as M
    y = np.ones(20, int); p = np.r_[np.ones(15, int), np.zeros(5, int)]
    b = M.binary(y, p, np.linspace(0, 1, 20))
    assert b["recall"] == 0.75 and b["macro_f1"] is None and b["roc_auc"] is None and b["fpr"] is None


def test_cluster_bootstrap_and_mcnemar():
    from extval import experiments as E
    r = E.rate(np.r_[np.ones(50), np.zeros(50)], np.repeat(np.arange(10), 10))
    assert r["rate"] == 0.5 and r["ci95"][0] <= 0.5 <= r["ci95"][1]
    m = E.mcnemar(np.array([True] * 10 + [False] * 5), np.array([True] * 10 + [True] * 5))
    assert m["a_only_correct"] == 0 and m["b_only_correct"] == 5 and m["exact_p"] < 0.1


def test_numeric_string_labels_are_avoided():
    from extval.experiments import lab
    assert lab(pd.Series([1, 10])).dtype == object and list(lab(pd.Series([1, 10]))) == ["1", "10"]


def test_compare_tolerance_and_identity(tmp_path):
    from extval.compare import close, compare
    assert close(1.0, 1.0 + 1e-12) and not close(1.0, 1.0001) and close("a", "a")
    for d in ("a", "b"):
        (tmp_path / d).mkdir()
        (tmp_path / d / "metrics.json").write_text(json.dumps({"x": 0.1, "train_s": float(len(d))}))
        pd.DataFrame({"p": [1, 0]}).to_csv(tmp_path / d / "pred.csv", index=False)
    assert compare(tmp_path / "a", tmp_path / "b")["identical_within_tolerance"]
    # missing values on both sides are equal; a real change is detected
    pd.DataFrame({"f": ["FIN", None]}).to_csv(tmp_path / "a" / "s.csv", index=False)
    pd.DataFrame({"f": ["FIN", None]}).to_csv(tmp_path / "b" / "s.csv", index=False)
    assert compare(tmp_path / "a", tmp_path / "b")["identical_within_tolerance"]
    pd.DataFrame({"f": ["RST", None]}).to_csv(tmp_path / "b" / "s.csv", index=False)
    assert not compare(tmp_path / "a", tmp_path / "b")["identical_within_tolerance"]


def test_guard_refuses_baseline_and_raw():
    with pytest.raises(SystemExit):
        guard(BASELINE / "results" / "x.json")
    with pytest.raises(SystemExit):
        guard(EXTERNAL / "raw" / "x.zip")


def test_download_verify_detects_corruption(tmp_path):
    from extval.download import digest, verify
    p = tmp_path / "f.bin"; p.write_bytes(b"abc")
    f = {"size_bytes": 3, "publisher_md5": digest(p, "md5"), "sha256": digest(p, "sha256")}
    assert verify(f, p)
    p.write_bytes(b"abd")
    assert not verify(f, p)


def test_model_serialization_roundtrip():
    from iotesc.official.eval_ml import make
    from extval.common import load_orig_cfg
    rng = np.random.default_rng(0)
    Xs, y = rng.normal(size=(200, 8)), rng.integers(0, 2, 200)
    m = make("gradient_boosting", load_orig_cfg(), 1).fit(Xs, y)
    assert np.array_equal(pickle.loads(pickle.dumps(m)).predict_proba(Xs), m.predict_proba(Xs))


# ---------------------------------------------------------------- integration (skip when the baseline or data are missing)
needs_baseline = pytest.mark.skipif(not (BASELINE / "CHECKSUMS.sha256").exists(), reason="original baseline not present")
needs_data = pytest.mark.skipif(not (EXTERNAL / "harmonized/external_exchanges.csv.gz").exists(), reason="external data not extracted")


@needs_baseline
def test_baseline_manifests_and_read_only():
    assert sum(1 for _ in open(BASELINE / "CHECKSUMS.sha256")) == 2001
    assert sum(1 for _ in open(BASELINE / "datasets/IoT-AI-Escalation-Dataset-v1.0/manifests/checksums.sha256")) == 914
    assert not any(p.stat().st_mode & 0o222 for p in (BASELINE / "results/official/tables").iterdir())


@needs_baseline
def test_frozen_gradient_boosting_reproduces_official_predictions():
    from extval.data import X, load_original
    d, r = load_original()
    te = d[r == "test"]
    est = pickle.loads((BASELINE / "results/official/models/gradient_boosting.pkl").read_bytes())
    off = pd.read_csv(BASELINE / "results/official/predictions/detection_predictions.csv.gz")
    off = off[(off.protocol_name == "cross_run") & (off.model == "gradient_boosting")].set_index("exchange_id").reindex(te.exchange_id)
    assert np.allclose(np.round(est.predict_proba(X(te))[:, 1], 6), off.score.to_numpy(), atol=0)


@needs_data
def test_external_splits_independent_on_real_data():
    from extval.data import load_external
    h = load_external()
    m = h[(h.condition == "main") & (h.method == "POST")]
    parts = {k: set(m.prompt[m.partition == k]) for k in ("train", "validation", "test")}
    assert not (parts["train"] & parts["test"]) and not (parts["validation"] & parts["test"]) and len(parts["test"]) == 12
    assert set(m.member[m.partition == "train"]).isdisjoint(m.member[m.partition == "test"])


@needs_data
def test_local_prompt_mapping_matches_byte_identical_copies():
    files = pd.concat([pd.read_csv(p) for p in sorted((EXTERNAL / "intermediate").glob("files_*.csv.gz")) if "smoke" not in p.name])
    dup = files[files.member_sha256.duplicated(keep=False)]
    g = dup.groupby("member_sha256")
    ok = 0
    for _, q in g:
        main = q[q.condition == "main"].iloc[0]; sca = q[q.condition == "scalability"].iloc[0]
        ok += int((sca.category - 1) * 10 + sca.prompt == main.prompt and sca.model_id == main.model_id and sca["sample"] == main["sample"])
    assert ok == g.ngroups


@needs_data
def test_leakage_audit_passed():
    a = json.loads((RESULTS / "validation" / "leakage_audit.json").read_text())
    assert a["all_pass"]
