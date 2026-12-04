"""Phase 5: features, leakage audit, splits, metrics, rules and open-set rejection (synthetic data + release check)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from iotesc.common.util import load_yaml
from iotesc.ml import features as F
from iotesc.ml import metrics as M
from iotesc.ml import splits as S
from iotesc.ml.detection import fit, youden_tau
from iotesc.ml.openset import fit_openset

from .conftest import ROOT

CFG = load_yaml(ROOT / "configs/ml/phase5.yaml")
REG = {"known_unauthorized": {"10.77.3.20"}, "sanctioned": {"10.77.3.41"}, "approved": {"10.77.2.20"}}


def synth(n_per=40, seed=0) -> pd.DataFrame:
    """Exchanges to: known unauthorized (slow AI), unknown AI (slow), sanctioned (fast), unregistered benign (fast)."""
    rng = np.random.default_rng(seed)
    spec = [("10.77.3.20", "known_unauthorized", "llm-unauthorized", None, 1, 6.0),
            ("10.77.3.31", "unknown", "ext-ai-01", "seen", 1, 6.0), ("10.77.3.34", "unknown", "ext-ai-04", "heldout", 1, 6.0),
            ("10.77.3.41", "benign_sanctioned", "svc-telemetry", None, 0, 0.05),
            ("10.77.3.44", "benign_unregistered", "svc-api-a", "seen", 0, 0.3),
            ("10.77.3.46", "benign_unregistered", "svc-api-b", "heldout", 0, 0.4)]
    rows = []
    t0 = pd.Timestamp("2026-11-13T00:00:00Z")
    for i in range(n_per):
        for j, (ip, cls, eid, split, y, med) in enumerate(spec):
            d = float(med * rng.lognormal(0, 0.3))
            rows.append({"run_id": "r", "exchange_id": f"e{i}-{j}", "bridge": "iotesc-egress", "src_ip": f"10.77.3.10{i % 4}",
                         "src_inventory_name": f"agent-0{i % 4 + 1}", "dst_ip": ip, "duration_s": d,
                         "time_to_first_response_s": d * 0.99, "req_packets": 2, "req_payload_bytes": int(rng.integers(500, 1500)),
                         "resp_packets": 2, "resp_payload_bytes": int(rng.integers(150, 3000)), "new_connection": True,
                         "tcp_flags_seen": "FIN", "harness_event_id": f"x{i}", "truth_class": cls, "truth_endpoint": eid,
                         "truth_split": split, "y_ai": y, "variant": "t1_direct" if cls == "known_unauthorized" else
                         ("t3_direct_unknown" if y else "b0_standard"), "agent": f"agent-0{i % 4 + 1}",
                         "cluster": f"r|x{i}", "t": t0 + pd.Timedelta(seconds=10 * i + j)})
    return F.add_features(pd.DataFrame(rows), REG)


def test_features_are_header_derived_and_ttfr_falls_back_to_duration():
    x = synth(2)
    x.loc[0, "time_to_first_response_s"] = np.nan
    x = F.add_features(x, REG)
    assert x.loc[0, "log_ttfr"] == pytest.approx(np.log1p(x.loc[0, "duration_s"]))
    assert x.loc[0, "log_tail"] == pytest.approx(0.0)
    assert set(x.loc[x.dst_ip == "10.77.3.20", "dst_known_unauthorized"]) == {1.0}
    assert set(x.loc[x.dst_ip == "10.77.3.44", "dst_unregistered"]) == {1.0}


def test_leakage_audit_passes_and_catches_forbidden_or_undocumented_features(monkeypatch):
    x = synth(5)
    assert F.leakage_audit(x)["passed"]
    monkeypatch.setitem(F.FEATURE_SETS, "bad", [*F.BEHAVIOURAL, "dst_ip"])
    with pytest.raises(AssertionError, match="forbidden column dst_ip"):
        F.leakage_audit(x)
    monkeypatch.setitem(F.FEATURE_SETS, "bad", [*F.BEHAVIOURAL, "mystery"])
    with pytest.raises(AssertionError, match="undocumented feature mystery"):
        F.leakage_audit(x)


def test_leakage_audit_catches_a_discrete_label_proxy(monkeypatch):
    x = synth(5)
    x["new_connection"] = x["y_ai"].astype(float)          # artifact that perfectly encodes the label
    with pytest.raises(AssertionError, match="new_connection alone separates"):
        F.leakage_audit(x)


def test_leakage_audit_checks_schema_availability():
    x = synth(3)
    cols = [{"name": c, "availability": "timestamped"} for c in
            ("duration_s", "time_to_first_response_s", "req_packets", "resp_packets", "req_payload_bytes",
             "resp_payload_bytes", "new_connection", "tcp_flags_seen")]
    schema = {"files": {"network_evidence.csv": {"columns": cols}}}
    assert F.leakage_audit(x, schema)["passed"]
    cols[0]["availability"] = "forensic_only"
    with pytest.raises(AssertionError, match="duration_s has availability forensic_only"):
        F.leakage_audit(x, schema)


def test_splits_are_disjoint_and_cover_what_they_claim():
    x = synth(20)
    seen = []
    for _, tr, te in S.agent_heldout(x, 2):
        S.check_disjoint(x, tr, te, "agent")
        seen.extend(te)
    assert sorted(seen) == list(range(len(x)))                # every row tested exactly once
    tr, te, cut = S.temporal(x, 0.6)
    assert x.iloc[tr]["t"].max() < x.iloc[te]["t"].min()
    tr, te = S.endpoint_heldout(x)
    S.check_disjoint(x, tr, te, "truth_endpoint")
    assert set(x.iloc[te]["truth_split"]) == {"heldout"}
    for v, tr, te in S.variant_heldout(x, 0.6):
        pos_tr = x.iloc[tr].query("y_ai == 1")["variant"]
        assert v not in set(pos_tr) and set(x.iloc[te].query("y_ai == 1")["variant"]) == {v}
    with pytest.raises(AssertionError):
        S.check_disjoint(x, np.array([0, 1]), np.array([1, 2]))


def test_binary_metrics_by_hand():
    y = np.array([1, 1, 1, 0, 0, 0, 0, 0])
    p = np.array([1, 1, 0, 1, 0, 0, 0, 0])
    m = M.binary(y, p)
    assert m["confusion"] == {"tp": 2, "fp": 1, "fn": 1, "tn": 4}
    assert m["recall"]["p"] == pytest.approx(2 / 3) and m["fpr"]["p"] == pytest.approx(1 / 5)
    assert m["macro_f1"] == pytest.approx((2 * 2 / (4 + 2) + 2 * 4 / (8 + 2)) / 2)
    assert M.macro_f1_from_counts(np.array([2, 1, 1, 4])) == pytest.approx(m["macro_f1"])


def test_cluster_bootstrap_is_deterministic_and_brackets_the_estimate():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 400); p = np.where(rng.random(400) < 0.85, y, 1 - y)
    cl = np.repeat(np.arange(100), 4)
    a = M.macro_f1_ci(y, p, cl, 300, 7); b = M.macro_f1_ci(y, p, cl, 300, 7)
    assert a == b and a["n_clusters"] == 100
    assert a["ci95_lo"] <= M.binary(y, p)["macro_f1"] <= a["ci95_hi"]
    # one cluster: every replicate is the full sample, so the interval collapses
    one = M.macro_f1_ci(y, p, np.zeros(400), 50, 0)
    assert one["ci95_lo"] == pytest.approx(one["ci95_hi"])


def test_open_set_metrics_and_risk_coverage():
    truth = np.array(["approved", "approved", "known_unauthorized", "unknown", "unknown"], dtype=object)
    pred = np.array(["approved", "unknown", "known_unauthorized", "unknown", "approved"], dtype=object)
    r = M.open_set(truth, pred, ["approved", "known_unauthorized"])
    assert (r["known_class_accuracy"]["k"], r["known_class_accuracy"]["n"]) == (2, 3)
    assert (r["unknown_recall"]["k"], r["open_set_false_acceptance"]["k"]) == (1, 1)
    assert r["known_rejection_rate"]["k"] == 1 and r["confusion"]["unknown"]["approved"] == 1
    rc = M.risk_coverage(np.array([1, 1, 0, 0]), np.array([0.9, 0.8, 0.2, 0.1]))
    assert rc["risk"][:2] == [0.0, 0.0] and rc["risk"][-1] == 0.5
    worst = M.risk_coverage(np.array([0, 0, 1, 1]), np.array([0.9, 0.8, 0.2, 0.1]))
    assert worst["aurc"] > rc["aurc"]


def test_youden_tau_and_rules():
    x = synth(30)
    tau = youden_tau(x, CFG["rules"]["r1_tau_grid_s"])
    assert 0.5 <= tau <= 5.0
    r0 = fit("R0_destination_only", x, [], 0, CFG).score(x, [])
    assert set(x.loc[r0 == 1, "truth_endpoint"]) == {"llm-unauthorized"}
    r1 = fit("R1_registry_timing", x, [], 0, CFG).score(x, [])
    assert r1[x["dst_sanctioned"].to_numpy() == 1].max() == 0      # sanctioned services are never flagged by R1


@pytest.mark.parametrize("model", ["logistic_regression", "random_forest", "gradient_boosting"])
def test_models_learn_a_separable_problem(model):
    x = synth(40)
    tr, te = S.endpoint_heldout(x)
    f = fit(model, x.iloc[tr], F.BEHAVIOURAL, 0, CFG)
    pred = (f.score(x.iloc[te], F.BEHAVIOURAL) >= 0.5).astype(int)
    assert M.binary(x.iloc[te]["y_ai"].to_numpy(), pred)["macro_f1"] > 0.9


def test_open_set_rejects_a_far_unknown_and_closed_set_never_rejects():
    rng = np.random.default_rng(0)
    known = np.vstack([rng.normal(0, 0.3, (200, 3)), rng.normal(3, 0.3, (200, 3))])
    ky = np.array(["a"] * 200 + ["b"] * 200, dtype=object)
    unk = rng.normal(-6, 0.3, (50, 3))
    for meth in ("msp_rf", "knn_distance"):
        m = fit_openset(meth, known[::2], ky[::2], known[1::2], 0, CFG)
        pk, _ = m.predict(known[1::2])
        pu, _ = m.predict(unk)
        assert (pk != "unknown").mean() >= 0.85, meth
        if meth == "knn_distance":                 # distance-based rejection must catch a far-away cluster
            assert (pu == "unknown").mean() == 1.0
    m = fit_openset("closed_set_rf", known[::2], ky[::2], known[1::2], 0, CFG)
    assert not (m.predict(unk)[0] == "unknown").any()


@pytest.mark.skipif(not (ROOT / "datasets/releases/v2/network_evidence.csv").exists(), reason="release v2 not built")
def test_release_v2_population_and_audit():
    rel = F.load_release(ROOT / "datasets/releases/v2")
    x = F.exchanges(rel)
    s1 = x[x["path"] == "agent_egress"]
    assert not s1["src_inventory_name"].isna().any()              # relay -> backend traffic is excluded
    assert set(s1["truth_class"]) == {"benign_sanctioned", "benign_unregistered", "known_unauthorized", "unknown"}
    assert set(x.loc[x["path"] == "gateway_approved", "truth_class"]) == {"approved"}
    schema = json.loads((ROOT / "datasets/releases/v2/schema.json").read_text())
    assert F.leakage_audit(s1, schema)["passed"]
