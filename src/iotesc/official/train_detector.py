"""Train the detector that the final runs deploy."""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from ..common.util import file_sha256, load_yaml
from ..common.paths import project_path
from ..dataset.common import ROOT
from ..live.detector import Detector
from ..ml.features import FEATURE_SETS


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default="configs/evaluation/official_v1.yaml")
    a = ap.parse_args()
    out, ds, cfg = ROOT / a.out, project_path(a.dataset, "dataset"), load_yaml(project_path(a.config, "configuration file"))
    if out.exists():
        raise SystemExit(f"{out} exists; a deployed detector is never overwritten")
    cols = FEATURE_SETS["behavioural+registry"]
    d = pd.read_csv(ds / "ml_ready/escalation_detection.csv", low_memory=False)
    sp = pd.read_csv(ds / "ml_ready/splits/escalation_detection_splits.csv", dtype=str)
    tr, va = d[sp.cross_run == "train"], d[sp.cross_run == "validation"]
    est = HistGradientBoostingClassifier(class_weight="balanced", random_state=cfg["seed"], **cfg["models"]["gradient_boosting"])
    est.fit(tr[cols].to_numpy(float), tr.y_ai_escalation.to_numpy())
    trees = [[[-1, float(n["value"])] if n["is_leaf"] else [int(n["feature_idx"]), float(n["num_threshold"]), int(n["left"]), int(n["right"])]
              for n in stage[0].nodes] for stage in est._predictors]
    doc = {"model": "HistGradientBoostingClassifier", "features": cols, "baseline": float(np.ravel(est._baseline_prediction)[0]), "trees": trees,
           "threshold": 0.5, "provenance": {"trained_on": sorted(tr.run_id.unique()), "n_exchanges": len(tr), "n_ai": int(tr.y_ai_escalation.sum()),
                                            "dataset_manifest_sha256": file_sha256(ds / "manifests/dataset_manifest.json"), "seed": cfg["seed"],
                                            "config_sha256": file_sha256(project_path(a.config, "configuration file"))}}
    det = Detector(doc)
    ours = np.array([det.score(r) for r in va[cols].to_dict("records")])
    diff = float(np.abs(ours - est.predict_proba(va[cols].to_numpy(float))[:, 1]).max())
    if diff > 1e-9:
        raise SystemExit(f"exported scores differ from scikit-learn by {diff}")
    out.write_text(json.dumps(doc, separators=(",", ":")) + "\n")
    u = (va.y_ai_escalation == 1) & (va.dst_known_unauthorized == 0)
    b = va.y_ai_escalation == 0
    print(f"wrote {a.out}: trained on {len(tr)} exchanges; validation run: unknown-AI recall {(ours[u] >= 0.5).mean():.3f} ({int(u.sum())}), "
          f"benign flagged {(ours[b] >= 0.5).mean():.4f} ({int(b.sum())})")


if __name__ == "__main__":
    main()
