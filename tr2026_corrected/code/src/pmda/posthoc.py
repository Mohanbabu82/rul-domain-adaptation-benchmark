"""Post-hoc access to a finished run WITHOUT refitting anything: the run's saved Preprocessor, split
(re-derived from config + seed, then checked against split_units.csv) and weights are reused."""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd


def load_prepared(run_dir):
    from .inference import load_run
    from .run import prepare
    from .prep import Preprocessor
    cfg = json.load(open(os.path.join(run_dir, "config_resolved.json")))
    spec = json.load(open(os.path.join(run_dir, "model_spec.json")))
    pre = Preprocessor.from_json(os.path.join(run_dir, "preprocessor.json"))
    prep = prepare(cfg, cfg["seed"], cfg.get("fold"), pre=pre)
    saved = pd.read_csv(os.path.join(run_dir, "split_units.csv"))
    from .prep import split_table
    re = set(map(tuple, split_table(prep["split"])[["unit", "set"]].values.tolist()))
    sv = set(map(tuple, saved[["unit", "set"]].values.tolist()))
    if re != sv:
        raise RuntimeError(f"split mismatch for {run_dir}: re-derived split differs from split_units.csv")
    model = None
    if spec["kind"] not in ("const", "ridge"):
        from .models import build_model
        model = build_model(spec["kind"], spec["T"], spec["F"], spec["n_domains"], spec["adapters"])
        model.load_weights(os.path.join(run_dir, "model.weights.h5"))
    return {**prep, "cfg": cfg, "spec": spec, "model": model}


def predictor(P):
    """Returns f(X, M) -> dict(rul=..., [health_proba=...]) for a loaded run."""
    from .train import predict
    from .run import run_reference
    if P["model"] is not None:
        return lambda X, M: predict(P["model"], X, M, P["cfg"], P["adapters"])
    f = run_reference(P["spec"]["kind"], P["W"], P["cfg"])      # deterministic refit on the same train windows
    return lambda X, M: {"rul": f(X)}


def ensure_val_predictions(run_dir):
    path = os.path.join(run_dir, "predictions_val.csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    P = load_prepared(run_dir)
    X, M = P["W"]["val"]
    p = predictor(P)(X, M)
    out = M[["unit", "domain", "t_start", "t_end", "rul", "life_frac", "health", "mask_y", "mask_health"]].copy()
    out["target"] = M.y.astype(float).values
    out["pred"] = p["rul"]
    if "health_proba" in p:
        out["pred_health"] = p["health_proba"].argmax(1)
        for c in range(3):
            out[f"p_health_{c}"] = p["health_proba"][:, c]
    out.to_csv(path, index=False)
    return out


def shared_features(P, key):
    """Output of the shared 'feature' layer for windows of role `key` (None if the model has none)."""
    from .train import _arrays, model_inputs
    m = P["model"]
    if m is None or "feature" not in m.output:
        return None, None
    X, M = P["W"][key]
    fe = m.predict(model_inputs(m, _arrays(X, M, P["adapters"])), batch_size=1024, verbose=0)["feature"]
    return fe, M
