"""Stage 2."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from .metrics import UNKNOWN

METHODS = ("closed_set_rf", "msp_rf", "knn_distance")


def identity_truth(x: pd.DataFrame, known: list[str]) -> np.ndarray:
    return np.where(x["truth_class"].isin(known), x["truth_class"], UNKNOWN).astype(object)


@dataclass
class OpenSet:
    method: str
    classes: np.ndarray
    tau: float
    rf: Any = None
    scaler: Any = None
    nn: Any = None
    train_y: np.ndarray | None = None
    k: int = 5

    def raw(self, f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(predicted known class, confidence score; higher = more like a known class)."""
        if self.method in ("closed_set_rf", "msp_rf"):
            p = self.rf.predict_proba(f)
            return self.classes[p.argmax(1)], p.max(1)
        z = self.scaler.transform(f)
        dist, idx = self.nn.kneighbors(z, n_neighbors=self.k)
        lab = self.train_y[idx]
        pred = np.array([pd.Series(r).mode().sort_values().iloc[0] for r in lab], dtype=object)
        return pred, -dist.mean(1)

    def predict(self, f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pred, conf = self.raw(f)
        if self.method == "closed_set_rf":
            return pred, conf                                   # baseline: forced into a known class
        return np.where(conf >= self.tau, pred, UNKNOWN).astype(object), conf


def fit_openset(method: str, fit_x: np.ndarray, fit_y: np.ndarray, val_x: np.ndarray, seed: int, cfg: dict[str, Any]) -> OpenSet:
    os_cfg, rf_cfg = cfg["open_set"], cfg["models"]["random_forest"]
    classes = np.array(sorted(set(fit_y)), dtype=object)
    if method in ("closed_set_rf", "msp_rf"):
        rf = RandomForestClassifier(n_estimators=rf_cfg["n_estimators"], min_samples_leaf=rf_cfg["min_samples_leaf"],
                                    class_weight=cfg["models"]["class_weight"], random_state=seed, n_jobs=-1)
        rf.fit(fit_x, fit_y)
        rf.n_jobs = 1
        m = OpenSet(method, rf.classes_.astype(object), float("-inf"), rf=rf)
    elif method == "knn_distance":
        sc = StandardScaler().fit(fit_x)
        nn = NearestNeighbors(n_neighbors=os_cfg["knn_k"]).fit(sc.transform(fit_x))
        m = OpenSet(method, classes, float("-inf"), scaler=sc, nn=nn, train_y=np.asarray(fit_y, dtype=object),
                    k=os_cfg["knn_k"])
    else:
        raise ValueError(method)
    if method != "closed_set_rf":
        _, conf = m.raw(val_x)
        m.tau = float(np.quantile(conf, 1 - os_cfg["known_acceptance_target"]))
    return m
