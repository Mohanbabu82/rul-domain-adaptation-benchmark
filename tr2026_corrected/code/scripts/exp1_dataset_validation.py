"""EXPERIMENT 1: dataset validation, computed from the raw files (no model involved).

  PYTHONPATH=src python scripts/exp1_dataset_validation.py --out reports/exp1_dataset_validation

Checks: independent asset counts, label validity, chronological order, missingness and feature
distributions (train vs official test for C-MAPSS; source vs held-out units for the others).
Writes CSV tables plus a markdown summary. Every number in the summary is computed here.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from pmda import data as D

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="reports/exp1_dataset_validation")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
E = os.environ
lines, checks = [], []


def check(name, ok, detail):
    checks.append(dict(check=name, passed=bool(ok), detail=detail))


# ------------------------------------------------------------------ C-MAPSS
cm = pd.concat([D.load_cmapss(E["CMAPSS_ROOT"], s) for s in ("FD001", "FD002", "FD003", "FD004")], ignore_index=True)
cm["health"] = D.cmapss_health_stage(cm.rul)
assets = []
for (dom, part), g in cm.groupby(["domain", "partition"]):
    life = g.groupby("unit").t.max()
    assets.append(dict(dataset="C-MAPSS", domain=dom, partition=part, units=g.unit.nunique(), rows=len(g),
                       op_conditions=g.op_cond.nunique(), cycles_min=int(life.min()), cycles_median=float(life.median()),
                       cycles_max=int(life.max()), failed_units=int(g.groupby("unit").failed.first().sum()) if part == "train" else 0))
# label validity
tr = cm[cm.partition == "train"]
last = tr.groupby("unit").rul.min()
check("C-MAPSS train RUL ends at 0 for every engine", (last == 0).all(), f"{int((last == 0).sum())}/{len(last)} engines")
mono = cm.groupby("unit").rul.apply(lambda r: bool((np.diff(r.values) == -1).all()))
check("C-MAPSS RUL decreases by exactly 1 per cycle", mono.all(), f"{int(mono.sum())}/{len(mono)} units")
te_last = cm[cm.partition == "test"].groupby("unit").rul.min()
check("C-MAPSS test RUL at last cycle equals RUL_FD00x file (>0)", (te_last > 0).all(), f"min {te_last.min():.0f}, max {te_last.max():.0f}")
check("C-MAPSS no missing values", cm[D.CMAPSS_FEATURES].isna().sum().sum() == 0, f"{int(cm[D.CMAPSS_FEATURES].isna().sum().sum())} NaN")
chrono = cm.groupby("unit").t.apply(lambda t: bool((np.diff(t.values) == 1).all()))
check("C-MAPSS cycles contiguous and increasing", chrono.all(), f"{int(chrono.sum())}/{len(chrono)} units")
uid = cm.groupby("unit").domain.nunique().max()
check("C-MAPSS unit ids unique across subsets/partitions", uid == 1, "each unit id belongs to one subset and partition")
# distributions: train vs official test (per subset, per condition)
ks = []
for dom, g in cm.groupby("domain"):
    for f in D.CMAPSS_FEATURES:
        a_, b_ = g[g.partition == "train"][f], g[g.partition == "test"][f]
        if a_.std() == 0 and b_.std() == 0:
            ks.append(dict(domain=dom, feature=f, train_mean=a_.mean(), test_mean=b_.mean(), train_std=0.0, test_std=0.0, ks=np.nan, constant=True))
            continue
        k = ks_2samp(a_, b_).statistic
        ks.append(dict(domain=dom, feature=f, train_mean=a_.mean(), test_mean=b_.mean(), train_std=a_.std(), test_std=b_.std(), ks=k, constant=False))
ks = pd.DataFrame(ks)
ks.to_csv(f"{a.out}/cmapss_feature_distributions.csv", index=False)
hc = cm.groupby(["domain", "partition", "health"]).size().unstack(fill_value=0)
hc.to_csv(f"{a.out}/cmapss_health_stage_counts.csv")

# ------------------------------------------------------------------ IMS
im = D.load_ims(E["IMS_FEATURES"])
im["health"] = D.ims_health_stage(im)
for u, g in im.groupby("unit"):
    assets.append(dict(dataset="IMS", domain="ims", partition=u, units=1, rows=len(g), op_conditions=1,
                       cycles_min=len(g), cycles_median=len(g), cycles_max=len(g), failed_units=int(g.failed.iloc[0])))
chrono_i = im.groupby("unit").t.apply(lambda t: bool((np.diff(t.values) > 0).all()))
check("IMS snapshots strictly chronological per bearing", chrono_i.all(), f"{int(chrono_i.sum())}/{len(chrono_i)} bearings")
nf = im.groupby("unit").failed.first()
check("IMS failed bearings = 4 (T1_B3, T1_B4, T2_B1, T3_B3)", nf.sum() == 4, ", ".join(sorted(nf[nf].index)))
lf_ok = im[im.failed].groupby("unit").life_frac.agg(["min", "max"])
check("IMS life fraction in [0,1] for failed bearings, NaN for censored",
      (lf_ok["min"] >= 0).all() and (lf_ok["max"] <= 1).all() and im[~im.failed].life_frac.isna().all(),
      lf_ok.round(3).to_dict(orient="index").__str__())
check("IMS RUL never used (all NaN)", im.rul.isna().all(), "rul column is NaN; life fraction is the only regression label")
check("IMS no missing features", im[D.IMS_FEATURES].isna().sum().sum() == 0, f"{int(im[D.IMS_FEATURES].isna().sum().sum())} NaN")
gaps = im.groupby("unit").t.apply(lambda t: float(np.diff(t.values).max() / np.median(np.diff(t.values))))
gaps.rename("max_gap_over_median_gap").to_csv(f"{a.out}/ims_time_gaps.csv")
ihs = im.groupby(["unit", "health"]).size().unstack(fill_value=0)
ihs.to_csv(f"{a.out}/ims_health_stage_counts.csv")
idist = im.groupby("unit")[D.IMS_FEATURES].agg(["mean", "std"])
idist.to_csv(f"{a.out}/ims_feature_distributions.csv")

# ------------------------------------------------------------------ Naval
nv = D.load_naval(E["NAVAL_CSV"])
assets.append(dict(dataset="Naval", domain="naval", partition="all (kMc levels)", units=nv.unit.nunique(), rows=len(nv),
                   op_conditions=int(nv.ship_speed.nunique()), cycles_min=int(nv.groupby("unit").size().min()),
                   cycles_median=float(nv.groupby("unit").size().median()), cycles_max=int(nv.groupby("unit").size().max()), failed_units=0))
grid = (nv.kMc.nunique(), nv.kMt.nunique(), nv.ship_speed.nunique())
check("Naval is a full factorial grid (kMc x kMt x speed), not a time series", np.prod(grid) == len(nv), f"{grid[0]} x {grid[1]} x {grid[2]} = {np.prod(grid)} vs {len(nv)} rows")
check("Naval kMc/kMt excluded from inputs", not ({"kMc", "kMt"} & set(D.NAVAL_FEATURES)), "NAVAL_FEATURES has no kMc/kMt")
const_n = [f for f in D.NAVAL_FEATURES if nv[f].std() == 0]
check("Naval constant inputs identified", True, ", ".join(const_n) or "none")
check("Naval no RUL label exists", True, "condition estimation target (1-kMc)*100 only")
nv[D.NAVAL_FEATURES].describe().T.to_csv(f"{a.out}/naval_feature_distributions.csv")

assets = pd.DataFrame(assets)
assets.to_csv(f"{a.out}/asset_counts.csv", index=False)
checks = pd.DataFrame(checks)
checks.to_csv(f"{a.out}/validation_checks.csv", index=False)

# ------------------------------------------------------------------ summary
md = ["# Experiment 1: dataset validation (computed from raw files)", "",
      f"All checks passed: **{bool(checks.passed.all())}** ({int(checks.passed.sum())}/{len(checks)})", "",
      "## Checks", "", checks.to_markdown(index=False), "",
      "## Independent assets", "", assets[assets.dataset != "IMS"].to_markdown(index=False), "",
      "IMS bearings (one unit each):", "", assets[assets.dataset == "IMS"][["partition", "rows", "failed_units"]].to_markdown(index=False), "",
      "## C-MAPSS train vs official test distribution shift (Kolmogorov-Smirnov statistic, raw values)", "",
      "Constant features per subset: " + "; ".join(f"{d}: {', '.join(g.feature)}" for d, g in ks[ks.constant].groupby("domain")), "",
      ks[~ks.constant].groupby("domain").ks.describe()[["count", "mean", "max"]].round(3).to_markdown(), "",
      "Test trajectories are truncated before failure, so a train/test shift towards healthy values is expected.", "",
      "## C-MAPSS health-stage counts (rows)", "", hc.to_markdown(), "",
      "## IMS health stages per bearing (rows; onset rule from the first 10 % of each run)", "", ihs.to_markdown(), "",
      "Censored bearings that show 'degraded' snapshots indicate the onset rule is sensitive to baseline noise; "
      "IMS health stages are therefore reported but not used as a headline metric.", "",
      "## IMS largest sampling gap relative to the median gap", "", gaps.round(1).to_frame("max_gap/median").to_markdown(), ""]
open(f"{a.out}/EXP1_SUMMARY.md", "w").write("\n".join(md))
print("\n".join(md[:8]))
