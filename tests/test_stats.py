import math

from iotesc.analysis.stats import mcnemar_exact, prf, wilson


def test_wilson_known_values():
    lo, hi = wilson(8, 10)                  # textbook: 0.4902, 0.9433
    assert math.isclose(lo, 0.4902, abs_tol=1e-3) and math.isclose(hi, 0.9433, abs_tol=1e-3)
    assert math.isclose(wilson(0, 10)[0], 0.0, abs_tol=1e-12) and math.isclose(wilson(10, 10)[1], 1.0, abs_tol=1e-12)
    assert all(math.isnan(x) for x in wilson(0, 0))


def test_mcnemar_and_prf():
    assert mcnemar_exact(0, 0) == 1.0
    assert math.isclose(mcnemar_exact(0, 10), 2 * 0.5 ** 10)
    d = prf(tp=8, fp=2, fn=8)
    assert d["precision"] == 0.8 and d["recall"] == 0.5 and math.isclose(d["f1"], 2 * 0.8 * 0.5 / 1.3)
    assert math.isnan(prf(0, 0, 3)["precision"])
