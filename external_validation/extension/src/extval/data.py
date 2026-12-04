"""Loaders for the original detection view (read-only) and the harmonized external exchanges, plus the grouped external partition."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from .common import DATA_OUT, ORIG_DS, load_cfg, load_orig_cfg

FEATURES = load_orig_cfg()["features"]["behavioural"]         # the original eight, in the original order
# never model inputs: identities, times, file and group keys, labels, and the HTTP method used only to select the unit
NOT_FEATURES = {"prompt_local", "name", "cluster", "source_id", "condition", "archive", "member", "exchange_index", "model_id", "category", "prompt", "sample", "method", "partition",
                "prompt_partition", "exchange_id", "run_id", "meta_event", "protocol", "endpoint_class", "meta_endpoint_id", "y_ai_escalation", "t1",
                "src_ip", "dst_ip", "src_port", "dst_port", "start_ts", "end_ts", "outcome", "tcp_flags_seen", "new_connection"}


def smoke_tag() -> str:
    n = os.environ.get("EXT_SMOKE")
    return f"_smoke{n}" if n else ""


def load_original() -> tuple[pd.DataFrame, pd.Series]:
    """The original detection view exactly as the official evaluation reads it (eval_ml.main), with the shared-task label T1 added."""
    d = pd.read_csv(ORIG_DS / "ml_ready/escalation_detection.csv", low_memory=False)
    e = pd.read_csv(ORIG_DS / "ml_ready/endpoint_identification.csv", usecols=["exchange_id", "endpoint_class"])
    d = d.merge(e, on="exchange_id", validate="one_to_one")
    sp = pd.read_csv(ORIG_DS / "ml_ready/splits/escalation_detection_splits.csv", dtype=str)
    assert (sp.exchange_id == d.exchange_id).all()
    d["t1"] = d.endpoint_class.isin(load_cfg()["t1_ai_classes"]).astype(int)
    d["cluster"] = d.run_id + "|" + d.meta_event.fillna("none").astype(str)
    return d, sp["cross_run"].fillna("")


def external_partition(h: pd.DataFrame) -> dict[int, str]:
    """prompt id -> train/validation/test, decided only from the prompt ids of the main condition (never from results)."""
    cfg = load_cfg()["split"]
    rng = np.random.default_rng(cfg["seed"])
    main = h[h.condition == "main"]
    part = {}
    for cat in sorted(main.category.unique()):
        prompts = np.array(sorted(main.prompt[main.category == cat].unique()))
        order = rng.permutation(prompts)
        n_tr, n_va = cfg["per_category"]["train"], cfg["per_category"]["validation"]
        for i, p in enumerate(order):
            part[int(p)] = "train" if i < n_tr else ("validation" if i < n_tr + n_va else "test")
    return part


LOCAL_PROMPT_CONDITIONS = ("crafted", "delay", "scalability")   # these number prompts 1-10 inside one category


def load_external() -> pd.DataFrame:
    h = pd.read_csv(DATA_OUT / "harmonized" / f"external_exchanges{smoke_tag()}.csv.gz", low_memory=False)
    part = external_partition(h)
    # The main set numbers prompts 1-60 (category c holds 10c-9 .. 10c). Crafted, delay and scalability number them 1-10 inside one category;
    # 800 scalability captures are byte-identical to main captures with prompt p+10(c-1), which confirms the mapping. Crafted prompts may be new
    # texts; they are mapped the same way, which can only make the "unseen prompt" subsets smaller, never leak.
    h["prompt_local"] = h.prompt
    loc = h.condition.isin(LOCAL_PROMPT_CONDITIONS)
    h.loc[loc, "prompt"] = (h.category[loc] - 1) * 10 + h.prompt[loc]
    h["prompt_partition"] = h.prompt.map(part).fillna("none")           # where this prompt id sits in the main partition
    h["partition"] = np.where(h.condition == "main", h.prompt_partition, "robustness")
    h["cluster"] = h.condition + "|P" + h.prompt.astype(str)
    return h


def X(d: pd.DataFrame, cols: list[str] | None = None) -> np.ndarray:
    """Same conversion as the original eval_ml.feats."""
    return d[cols or FEATURES].astype(float).fillna(0.0).to_numpy()
