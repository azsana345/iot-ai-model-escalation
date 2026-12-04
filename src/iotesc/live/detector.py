"""The network detector as a frozen JSON file."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from ..common.util import file_sha256, load_yaml

from ..common.paths import ROOT  # noqa: E402


def features(o: dict[str, Any], known: bool, sanctioned: bool) -> dict[str, float]:
    """Same definitions as ml.features.add_features, for one observation."""
    d = max(0.0, float(o["duration_s"]))
    t = o.get("time_to_first_response_s")
    ttfr = max(0.0, d if t is None else float(t))
    rq, rs = max(0.0, float(o["req_payload_bytes"])), max(0.0, float(o["resp_payload_bytes"]))
    return {"log_duration": math.log1p(d), "log_ttfr": math.log1p(ttfr), "log_tail": math.log1p(max(0.0, d - ttfr)),
            "req_packets": float(o["req_packets"]), "resp_packets": float(o["resp_packets"]),
            "log_req_bytes": math.log1p(rq), "log_resp_bytes": math.log1p(rs),
            "log_resp_req_ratio": math.log1p(rs) - math.log1p(rq),
            "dst_known_unauthorized": float(known), "dst_sanctioned": float(sanctioned),
            "dst_unregistered": float(not known and not sanctioned)}


class Detector:
    def __init__(self, doc: dict[str, Any]):
        self.cols, self.base, self.trees = doc["features"], doc["baseline"], doc["trees"]
        self.threshold = doc["threshold"]
        self.meta = doc["provenance"]

    @classmethod
    def load(cls, path: str | Path) -> "Detector":
        return cls(json.loads(Path(path).read_text()))

    def score(self, f: dict[str, float]) -> float:
        v = [f[c] for c in self.cols]
        s = self.base
        for t in self.trees:
            i = 0
            while t[i][0] >= 0:                                  # [feature, threshold, left, right] or [-1, value]
                i = t[i][2] if v[t[i][0]] <= t[i][1] else t[i][3]
            s += t[i][1]
        return 1.0 / (1.0 + math.exp(-s))


def export(release: Path, p5: dict[str, Any], seed: int) -> tuple[dict[str, Any], float]:
    import numpy as np

    from ..ml import detection as det
    from ..ml.features import FEATURE_SETS, exchanges, load_release
    x = exchanges(load_release(release))
    x = x[x["path"] == "agent_egress"].reset_index(drop=True)
    cols = FEATURE_SETS["behavioural+registry"]
    fitted = det.fit("gradient_boosting", x, cols, seed, p5)
    est = fitted.est
    trees = []
    for stage in est._predictors:
        nodes = stage[0].nodes
        trees.append([[-1, float(n["value"])] if n["is_leaf"] else
                      [int(n["feature_idx"]), float(n["num_threshold"]), int(n["left"]), int(n["right"])] for n in nodes])
    base = float(np.ravel(est._baseline_prediction)[0])
    doc = {"model": "HistGradientBoostingClassifier", "features": cols, "baseline": base, "trees": trees,
           "threshold": p5["models"]["decision_threshold"],
           "provenance": {"trained_on": str(release.relative_to(ROOT)), "n_exchanges": int(len(x)), "n_ai": int(x["y_ai"].sum()),
                          "release_checksums_sha256": file_sha256(release / "checksums.sha256"), "seed": seed,
                          "phase5_config_sha256": file_sha256(ROOT / "configs/ml/phase5.yaml")}}
    d = Detector(doc)
    ours = np.array([d.score(r) for r in x[cols].to_dict("records")])
    diff = float(np.abs(ours - fitted.score(x, cols)).max())
    return doc, diff


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", default="datasets/releases/v2")
    ap.add_argument("--out", default="configs/live/detector_v2_gb.json")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = ROOT / a.out
    if out.exists():
        raise SystemExit(f"{out} exists; a deployed detector is never overwritten")
    doc, diff = export(ROOT / a.release, load_yaml(ROOT / "configs/ml/phase5.yaml"), a.seed)
    if diff > 1e-9:
        raise SystemExit(f"exported scores differ from scikit-learn by {diff}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, separators=(",", ":")) + "\n")
    print(f"wrote {a.out}: {len(doc['trees'])} trees, max score difference {diff:.1e}")


if __name__ == "__main__":
    main()
