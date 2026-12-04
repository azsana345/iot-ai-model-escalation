"""Stage 1: is an agent's egress exchange AI inference outside the gateway? Rules and supervised detectors."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

RULES = ("R0_destination_only", "R1_registry_timing")
MODELS = ("logistic_regression", "random_forest", "gradient_boosting")
SEEDED = ("random_forest", "gradient_boosting")


@dataclass
class Fitted:
    name: str
    params: dict[str, Any]
    est: Any = None

    def score(self, x: pd.DataFrame, cols: list[str]) -> np.ndarray:
        if self.name == "R0_destination_only":
            return x["dst_known_unauthorized"].to_numpy(float)
        if self.name == "R1_registry_timing":
            ttfr = np.expm1(x["log_ttfr"].to_numpy())
            hit = (x["dst_sanctioned"].to_numpy() == 0) & (ttfr >= self.params["tau_s"])
            return np.maximum(x["dst_known_unauthorized"].to_numpy(float), hit.astype(float))
        return self.est.predict_proba(x[cols].to_numpy(float))[:, 1]


def youden_tau(x: pd.DataFrame, grid: list[float]) -> float:
    """tau maximising TPR - FPR of `ttfr >= tau` among unregistered-destination training exchanges (first max wins)."""
    u = x[x["dst_unregistered"] == 1]
    y = u["y_ai"].to_numpy()
    ttfr = np.expm1(u["log_ttfr"].to_numpy())
    if y.min() == y.max():
        return float(grid[len(grid) // 2])
    best, tau = -2.0, float(grid[0])
    for g in grid:
        p = ttfr >= g
        j = p[y == 1].mean() - p[y == 0].mean()
        if j > best + 1e-12:
            best, tau = j, float(g)
    return tau


def make(name: str, seed: int, cfg: dict[str, Any]) -> Any:
    m, cw = cfg["models"], cfg["models"]["class_weight"]
    if name == "logistic_regression":
        lr = m["logistic_regression"]
        return make_pipeline(StandardScaler(), LogisticRegression(C=lr["C"], max_iter=lr["max_iter"], class_weight=cw))
    if name == "random_forest":
        rf = m["random_forest"]
        return RandomForestClassifier(n_estimators=rf["n_estimators"], min_samples_leaf=rf["min_samples_leaf"],
                                      class_weight=cw, random_state=seed, n_jobs=-1)
    if name == "gradient_boosting":
        gb = m["gradient_boosting"]
        return HistGradientBoostingClassifier(max_iter=gb["max_iter"], learning_rate=gb["learning_rate"],
                                              max_leaf_nodes=gb["max_leaf_nodes"], class_weight=cw, random_state=seed)
    raise ValueError(name)


def fit(name: str, x: pd.DataFrame, cols: list[str], seed: int, cfg: dict[str, Any]) -> Fitted:
    if name == "R0_destination_only":
        return Fitted(name, {})
    if name == "R1_registry_timing":
        return Fitted(name, {"tau_s": youden_tau(x, cfg["rules"]["r1_tau_grid_s"])})
    est = make(name, seed, cfg)
    est.fit(x[cols].to_numpy(float), x["y_ai"].to_numpy())
    if isinstance(est, RandomForestClassifier):
        est.n_jobs = 1
    return Fitted(name, {"seed": seed}, est)
