"""Inference used by the dashboard. It applies EXACTLY the training-time pipeline: the saved
Preprocessor (fitted on the run's training units) and the same window builder."""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from .prep import Preprocessor, make_windows


def prepare_upload(df: pd.DataFrame, pre: Preprocessor, window: int):
    """df: one or more units with columns unit, t, domain and the raw feature columns used in training.
    Returns the last window of each unit, preprocessed with the training statistics."""
    missing = [f for f in pre.kept if f not in df.columns]
    if missing:
        raise ValueError(f"uploaded data lacks training features: {missing}")
    d = df.copy()
    for c in ("rul", "life_frac", "health"):
        d[c] = np.nan
    if pre.group_col == "norm_group" and "norm_group" not in d:
        d["norm_group"] = d.domain + "_oc" + d.os1.round(0).astype(int).astype(str)
    d = d.sort_values(["unit", "t"])
    X, M = make_windows(pre.transform(d), pre.kept, window, last_only=True)
    return X, M


def load_run(run_dir: str):
    """Rebuild a trained model from a results run directory."""
    from .models import build_model
    spec = json.load(open(os.path.join(run_dir, "model_spec.json")))
    cfg = json.load(open(os.path.join(run_dir, "config_resolved.json")))
    model = build_model(spec["kind"], spec["T"], spec["F"], spec["n_domains"], spec["adapters"])
    model.load_weights(os.path.join(run_dir, "model.weights.h5"))
    pre = Preprocessor.from_json(os.path.join(run_dir, "preprocessor.json"))
    metrics = json.load(open(os.path.join(run_dir, "metrics.json")))
    return model, pre, cfg, spec, metrics


def predict_upload(df, run_dir):
    from .train import predict
    model, pre, cfg, spec, _ = load_run(run_dir)
    X, M = prepare_upload(df, pre, spec["T"])
    M["y"] = np.nan; M["mask_y"] = 0.0; M["domain_id"] = 0
    p = predict(model, X, M, cfg, spec["adapters"])
    out = M[["unit", "t_end"]].copy()
    out["pred_rul"] = p["rul"]
    if "health_proba" in p:
        out["pred_health"] = p["health_proba"].argmax(1)
        out["health_confidence"] = p["health_proba"].max(1)
    return out
