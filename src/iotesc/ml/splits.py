"""Leakage-controlled splits. Each yields (name, train_index, test_index) over a DataFrame's positional index."""
from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pandas as pd

HELDOUT = "heldout"


def agent_heldout(x: pd.DataFrame, folds: int) -> Iterator[tuple[str, np.ndarray, np.ndarray]]:
    """GroupKFold-style over agents, deterministic: sorted agents assigned round-robin to folds."""
    agents = sorted(x["agent"].unique())
    for f in range(folds):
        test_agents = agents[f::folds]
        te = np.flatnonzero(x["agent"].isin(test_agents).to_numpy())
        tr = np.flatnonzero(~x["agent"].isin(test_agents).to_numpy())
        yield f"agents_out={'+'.join(test_agents)}", tr, te


def temporal(x: pd.DataFrame, train_fraction: float) -> tuple[np.ndarray, np.ndarray, pd.Timestamp]:
    """Train on exchanges that START before the cut; test on those that start at or after it."""
    cut = x["t"].quantile(train_fraction)
    tr = np.flatnonzero((x["t"] < cut).to_numpy())
    te = np.flatnonzero((x["t"] >= cut).to_numpy())
    return tr, te, cut


def endpoint_heldout(x: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Train never sees a held-out endpoint; test is held-out endpoints only (ext-ai-04..06, svc-api-b, svc-cdn)."""
    held = (x["truth_split"] == HELDOUT).to_numpy()
    return np.flatnonzero(~held), np.flatnonzero(held)


def variant_heldout(x: pd.DataFrame, train_fraction: float) -> Iterator[tuple[str, np.ndarray, np.ndarray]]:
    """Leave one positive variant out."""
    tr_t, te_t, _ = temporal(x, train_fraction)
    in_tr_t = np.zeros(len(x), bool); in_tr_t[tr_t] = True
    pos = (x["y_ai"] == 1).to_numpy()
    var = x["variant"].fillna("").to_numpy()
    for v in sorted(set(var[pos])):
        tr = np.flatnonzero((~pos & in_tr_t) | (pos & (var != v)))
        te = np.flatnonzero((~pos & ~in_tr_t) | (pos & (var == v)))
        yield v, tr, te


def check_disjoint(x: pd.DataFrame, tr: np.ndarray, te: np.ndarray, by: str | None = None) -> None:
    if set(tr) & set(te):
        raise AssertionError("train/test overlap in rows")
    if by is not None:
        a, b = set(x.iloc[tr][by].dropna()), set(x.iloc[te][by].dropna())
        if a & b:
            raise AssertionError(f"train/test share {by}: {sorted(a & b)[:5]}")
