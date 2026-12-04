"""Regression tests for the result comparator: every case below was either a real bug or a rule that must not change."""
import json
import math

import pandas as pd
import pytest

from iotesc.official import compare_results as cr

DET = "detection_predictions.csv.gz"


def make(d, metrics=None, preds=None):
    (d / "metrics").mkdir(parents=True, exist_ok=True)
    (d / "predictions").mkdir(exist_ok=True)
    for name, v in (metrics or {"detection.json": {"results": {"auc": 0.9}}}).items():
        (d / "metrics" / name).write_text(json.dumps(v))      # json writes NaN and Infinity, as the evaluation does
    for name, rows in (preds or {}).items():
        pd.DataFrame(rows).to_csv(d / "predictions" / name, index=False)
    return d


def det_rows(scores=(0.1, 0.9), labels=(0, 1)):
    return [{"protocol_name": "cross_run", "model": "svm", "exchange_id": f"nx-{i}", "run_id": "r", "y_true": y,
             "score": s, "y_pred": y} for i, (s, y) in enumerate(zip(scores, labels, strict=True))]


def run(tmp_path, ref, new, *extra):
    code = cr.main([str(ref), str(new), "--out-dir", str(tmp_path / "out"), *extra])
    reports = sorted((tmp_path / "out").glob("comparison_*.json"))
    return code, json.loads(reports[-1].read_text()), reports


def test_identical_folders(tmp_path):
    a = make(tmp_path / "a", preds={DET: det_rows()})
    b = make(tmp_path / "b", preds={DET: det_rows()})
    code, s, _ = run(tmp_path, a, b)
    assert code == 0 and s["result"] == "same" and s["differences"] == 0
    assert s["predictions"][DET]["prediction_agreement_percent"] == 100.0


@pytest.mark.parametrize("ref,new,differs", [
    (math.nan, math.nan, False), (math.nan, 0.5, True), (0.5, math.nan, True),
    (math.inf, math.inf, False), (-math.inf, -math.inf, False), (math.inf, -math.inf, True), (math.inf, 1e308, True),
    (0.5, 0.5 + 1e-10, False), (0.5, 0.5 + 1e-8, True), (1e6, 1e6 * (1 + 5e-10), False), (1e6, 1e6 * (1 + 5e-9), True),
])
def test_number_rules(ref, new, differs):
    assert cr.num_differs(ref, new) is differs


def test_nan_against_a_number_in_a_metric_file(tmp_path):
    a = make(tmp_path / "a", {"detection.json": {"results": {"auc": math.nan, "f1": math.inf}}})
    b = make(tmp_path / "b", {"detection.json": {"results": {"auc": 0.7, "f1": math.inf}}})
    code, s, _ = run(tmp_path, a, b)
    assert code == cr.EXIT_DIFFERENT and s["metric_differences"] == 1


def test_tolerance_is_the_official_one():
    assert cr.TOL == 1e-9 and cr.PRED_ABS == 1e-12


def test_missing_required_metric_file_fails(tmp_path):
    a = make(tmp_path / "a", {"detection.json": {"x": 1}, "openset.json": {"x": 1}})
    b = make(tmp_path / "b", {"detection.json": {"x": 1}})
    code, s, _ = run(tmp_path, a, b)
    assert code == cr.EXIT_INVALID and s["result"] == "FAILED" and s["files"]["openset.json"]["status"].startswith("FAILED")


def test_expected_unavailable_file_is_reported_not_failed(tmp_path):
    a = make(tmp_path / "a", {"detection.json": {"x": 1}, "reproducibility.json": {"x": 1}})
    b = make(tmp_path / "b", {"detection.json": {"x": 1}})
    code, s, _ = run(tmp_path, a, b)
    assert code == 0 and s["files"]["reproducibility.json"]["status"] == "not reproduced (expected)"


def test_missing_prediction_file_fails(tmp_path):
    a = make(tmp_path / "a", preds={DET: det_rows()})
    b = make(tmp_path / "b")
    code, s, _ = run(tmp_path, a, b)
    assert code == cr.EXIT_INVALID and s["predictions"][DET]["status"].startswith("FAILED")


def test_rows_are_aligned_by_key_not_order(tmp_path):
    a = make(tmp_path / "a", preds={DET: det_rows()})
    b = make(tmp_path / "b", preds={DET: det_rows()[::-1]})
    code, s, _ = run(tmp_path, a, b)
    assert code == 0 and s["final_prediction_differences"] == 0


def test_duplicate_keys_fail(tmp_path):
    a = make(tmp_path / "a", preds={DET: det_rows()})
    b = make(tmp_path / "b", preds={DET: det_rows() + det_rows()[:1]})
    code, s, _ = run(tmp_path, a, b)
    assert code == cr.EXIT_INVALID and any("duplicated keys" in x for x in s["failures"])


def test_missing_and_unexpected_records_fail(tmp_path):
    rows = det_rows()
    other = [dict(rows[0]), dict(rows[1], exchange_id="nx-new")]
    a = make(tmp_path / "a", preds={DET: rows})
    b = make(tmp_path / "b", preds={DET: other})
    code, s, _ = run(tmp_path, a, b)
    p = s["predictions"][DET]
    assert code == cr.EXIT_INVALID and p["missing_in_reproduction"] == 1 and p["unexpected_in_reproduction"] == 1


def test_scores_and_final_labels_are_counted_apart(tmp_path):
    a = make(tmp_path / "a", preds={DET: det_rows((0.1, 0.9), (0, 1))})
    b = make(tmp_path / "b", preds={DET: [dict(r) for r in det_rows((0.1000001, 0.9), (0, 1))]})
    code, s, _ = run(tmp_path, a, b)
    assert code == cr.EXIT_DIFFERENT and s["prediction_score_differences"] == 1 and s["final_prediction_differences"] == 0

    rows = det_rows()
    rows[1]["y_pred"] = 0
    c = make(tmp_path / "c", preds={DET: rows})
    code, s, _ = run(tmp_path, a, c)
    assert s["final_prediction_differences"] == 1 and s["prediction_agreement_percent"] == 50.0


def test_text_labels_are_not_read_as_missing(tmp_path):
    rows = [{"model": "m", "exchange_id": "nx-1", "y_true": "None", "y_pred": "NA"}]
    a = make(tmp_path / "a", {"identification.json": {"x": 1}}, {"identification_predictions.csv.gz": rows})
    b = make(tmp_path / "b", {"identification.json": {"x": 1}}, {"identification_predictions.csv.gz": [dict(rows[0], y_pred="")]})
    code, s, _ = run(tmp_path, a, b)
    assert code == cr.EXIT_DIFFERENT and s["final_prediction_differences"] == 1


def test_reports_are_never_overwritten(tmp_path):
    a = make(tmp_path / "a")
    b = make(tmp_path / "b")
    run(tmp_path, a, b)
    first = sorted((tmp_path / "out").glob("comparison_*.json"))[0].read_text()
    _, _, reports = run(tmp_path, a, b)
    assert len(reports) == 2 and reports[0].read_text() == first and reports[1].name.endswith("_2.json")


def test_refuses_to_write_into_the_reference(tmp_path):
    a = make(tmp_path / "a")
    b = make(tmp_path / "b")
    with pytest.raises(SystemExit, match="refusing"):
        cr.main([str(a), str(b), "--out-dir", str(a / "x")])


def test_structure_differences_are_differences():
    out = []
    n = cr.walk({"a": 1, "b": [1, 2], "c": "x"}, {"a": "1", "b": [1], "d": 2}, "m", out)
    kinds = sorted(x["kind"] for x in out)
    assert n == 2 and kinds == ["length differs", "missing in reproduction", "not in reference", "type differs"]


def test_model_and_protocol_are_reported():
    assert cr.context("detection/results/protocols/cross_run/models/svm_rbf/at_0.5/auc") == ("cross_run", "svm_rbf")
    assert cr.context("identification/results/random_forest/per_class/unknown/f1") == ("", "random_forest")


def test_unknown_only_file_is_an_error(tmp_path):
    a = make(tmp_path / "a")
    with pytest.raises(SystemExit, match="does not have"):
        cr.main([str(a), str(a), "--only", "nope.json", "--out-dir", str(tmp_path / "o")])


def cli(*args):
    import subprocess
    import sys
    cmd = [sys.executable, "-m", "iotesc.official.compare_results", *map(str, args)]
    return subprocess.run(cmd, capture_output=True, text=True, timeout=120)


def test_exit_codes_are_distinct():
    assert len({cr.EXIT_SAME, cr.EXIT_DIFFERENT, cr.EXIT_INVALID, cr.EXIT_USAGE, 1}) == 5
    assert cr.EXIT_OF == {"same": 0, "DIFFERENT": 3, "FAILED": 4}


def test_command_line_exit_status_and_report(tmp_path):
    a = make(tmp_path / "a", preds={DET: det_rows()})
    same = make(tmp_path / "same", preds={DET: det_rows()})
    diff = make(tmp_path / "diff", {"detection.json": {"results": {"auc": 0.8}}}, preds={DET: det_rows()})
    bad = make(tmp_path / "bad")
    for b, code, result in ((same, 0, "same"), (diff, 3, "DIFFERENT"), (bad, 4, "FAILED")):
        r = cli(a, b, "--out-dir", tmp_path / f"o_{b.name}")
        assert r.returncode == code, (b.name, r.stdout[-400:], r.stderr[-400:])
        s = json.loads(next((tmp_path / f"o_{b.name}").glob("comparison_*.json")).read_text())
        assert s["result"] == result and s["exit_status"] == code and s["result_meaning"] == cr.MEANING[result]


def test_command_line_setup_errors_are_not_differences(tmp_path):
    a = make(tmp_path / "a")
    r = cli(a, tmp_path / "nowhere", "--out-dir", tmp_path / "o")
    assert r.returncode == cr.EXIT_USAGE and "folder not found" in r.stderr
    r = cli(a, a, "--out-dir", a / "x")                       # refused output folder
    assert r.returncode == cr.EXIT_USAGE and "refusing" in r.stderr
    r = cli(a)                                                # argparse: missing argument
    assert r.returncode == cr.EXIT_USAGE
    assert not (tmp_path / "o").exists()
