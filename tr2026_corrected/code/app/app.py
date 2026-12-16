"""Corrected Streamlit dashboard.

  PYTHONPATH=src streamlit run app/app.py -- --results results

Changes from the original FINAL_PREDICTION_SYSTEM/app.py:
* no hard-coded performance numbers: every metric shown is read from the selected run's metrics.json
  (and, if present, results/summary/*.csv written by pmda.aggregate);
* uploaded CSVs are transformed with the run's saved Preprocessor (fitted on that run's training units)
  and the same window builder used in training (pmda.inference.prepare_upload);
* only C-MAPSS RUL runs produce maintenance recommendations; naval runs output a decay estimate and
  IMS runs a life fraction, never an RUL in cycles;
* demo inputs are taken from the run's official TEST engines (never from training units).
"""
import argparse
import glob
import json
import os
import sys

import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from pmda.inference import load_run, predict_upload  # noqa: E402

# Maintenance POLICY thresholds (decision rule inherited from the original app, in cycles).
# These are user-set policy values, not model performance metrics.
POLICY = {"critical_rul": 20, "warning_rul": 60}
HEALTH = {0: "HEALTHY", 1: "DEGRADED", 2: "CRITICAL"}

ap = argparse.ArgumentParser()
ap.add_argument("--results", default="results")
args, _ = ap.parse_known_args()

st.set_page_config(page_title="Predictive maintenance (corrected)", layout="wide")
st.title("Predictive maintenance dashboard (corrected pipeline)")

runs = sorted(os.path.dirname(p) for p in glob.glob(os.path.join(args.results, "*", "*", "*", "seed*", "model.weights.h5")))
if not runs:
    st.warning("No trained runs found. Run the experiments first (see README).")
    st.stop()
run = st.selectbox("Trained run", runs)
model, pre, cfg, spec, metrics = load_run(run)

st.subheader("Recorded performance of this run (read from metrics.json)")
if metrics.get("smoke"):
    st.error("This run is a SMOKE test (2 epochs). Its metrics are not results.")
rows = [dict(split=k, **{m: v for m, v in d.items() if isinstance(v, (int, float))})
        for k, d in metrics.items() if isinstance(d, dict)]
st.dataframe(pd.DataFrame(rows))
summary = os.path.join(args.results, "summary", f"{cfg['name']}_models.csv")
if os.path.exists(summary):
    st.subheader("Seed-ensemble summary with unit-level 95 % bootstrap CI")
    st.dataframe(pd.read_csv(summary))
probe = os.path.join(run, "probe.json")
if os.path.exists(probe):
    st.caption(f"Domain probe on held-out units: {json.load(open(probe))}")

st.subheader("Predict from data")
st.markdown(f"Required columns: `unit`, `t`, `domain`, and the training features: `{', '.join(pre.kept)}`. "
            f"At least {spec['T']} time steps per unit (shorter units are padded as in training).")
src = st.radio("Input", ["Upload CSV", "Official test engines of this run"])
df = None
if src == "Upload CSV":
    up = st.file_uploader("CSV", type="csv")
    if up is not None:
        df = pd.read_csv(up)
else:
    pred_file = os.path.join(run, "predictions_test.csv")
    split = pd.read_csv(os.path.join(run, "split_units.csv"))
    test_units = split[split.set == "test"].unit.tolist()
    if cfg["level"] in ("within_domain", "cross_asset"):
        from pmda.run import build_cmapss
        subs = cfg["subsets"]
        full, _ = build_cmapss(cfg, subs)
        pick = st.multiselect("Test engines", test_units, default=test_units[:5])
        df = full[full.unit.isin(pick)]
    else:
        st.info("Demo from raw data is available for C-MAPSS runs; for other levels upload a CSV.")
if df is not None and len(df):
    try:
        out = predict_upload(df, run)
    except ValueError as e:
        st.error(str(e)); st.stop()
    if cfg["target"] == "rul":
        def rec(r):
            if r.get("pred_health") == 2 or r.pred_rul <= POLICY["critical_rul"]:
                return "CRITICAL: plan immediate maintenance"
            if r.get("pred_health") == 1 or r.pred_rul <= POLICY["warning_rul"]:
                return "WARNING: schedule maintenance"
            return "NORMAL"
        out["recommendation"] = out.apply(rec, axis=1)
        if "pred_health" in out:
            out["pred_health"] = out.pred_health.map(HEALTH)
        st.caption("Health confidence is the softmax probability and is NOT calibrated unless the run's "
                   "metrics report a low ECE.")
    else:
        out = out.rename(columns={"pred_rul": f"pred_{cfg['target']}"})
        st.caption(f"This run predicts {cfg['target']}, not remaining cycles; no maintenance rule is applied.")
    st.dataframe(out)
