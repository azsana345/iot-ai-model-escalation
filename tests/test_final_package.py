"""Phase 10: the final package regenerates every figure and table from stored results, completely and identically."""
from __future__ import annotations

import hashlib
import json

import pytest

from iotesc.analysis import final_package as FP

from .conftest import ROOT

needed = [v for k, v in FP.INPUTS.items() if k not in FP.OPTIONAL]
pytestmark = pytest.mark.skipif(not all((ROOT / p).exists() for p in needed), reason="phase outputs not generated")


def test_package_is_complete_traceable_and_deterministic(tmp_path):
    a = FP.build(tmp_path / "a")
    b = FP.build(tmp_path / "b")
    figs = sorted(p.name for p in (tmp_path / "a/figures").glob("*.png"))
    tables = sorted(p.name for p in (tmp_path / "a/tables").glob("*.md"))
    assert len(figs) == 15 and figs[0].startswith("F01") and figs[-1].startswith("F15")
    assert len(tables) == 14 and tables[0].startswith("T01") and tables[-1].startswith("T14")
    ma = json.loads((tmp_path / "a/MANIFEST.json").read_text())
    mb = json.loads((tmp_path / "b/MANIFEST.json").read_text())
    for rel, h in ma["outputs"].items():                      # the manifest describes the files on disk
        assert hashlib.sha256((tmp_path / "a" / rel).read_bytes()).hexdigest() == h
    assert ma["outputs"] == mb["outputs"]                       # byte-identical rebuild
    assert set(ma["inputs"]) == {FP.INPUTS[k] for k in FP.INPUTS if (ROOT / FP.INPUTS[k]).exists()}
    s = json.loads((tmp_path / "a/summary.json").read_text())
    assert s["dataset_v2"]["replay_mismatches"] == 0
    assert s["enforcement_e6"]["invocations_without_allowed"] == 0
    assert a.written and b.written
