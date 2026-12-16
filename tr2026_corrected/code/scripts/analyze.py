"""Post-run analysis for the complete experimental protocol (Experiments 2-8 + outputs 1-11).

  PYTHONPATH=src python scripts/analyze.py --results results --out reports [--skip-xai] [--skip-embed]

Uses only finished, non-smoke runs. Nothing here trains or refits a model: predictions are read from
the run folders; post-hoc quantities (validation predictions, embeddings, attributions) are computed
with the saved weights and the saved training-only Preprocessor.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import platform
import subprocess
import sys
from itertools import combinations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from pmda import metrics as MET  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--results", default="results")
ap.add_argument("--out", default="reports")
ap.add_argument("--skip-xai", action="store_true")
ap.add_argument("--skip-embed", action="store_true")
ap.add_argument("--skip-val", action="store_true")
a = ap.parse_args()
R, O = a.results, a.out
for d in ("tables", "plots/rul_error", "plots/confusion", "plots/domain_representation", "plots/uncertainty",
          "plots/xai", "uncertainty", "xai", "ablations", "per_seed", "raw_logs"):
    os.makedirs(os.path.join(O, d), exist_ok=True)
MODEL_ORDER = ["const", "ridge", "mlp_mt", "gru", "lstm", "gru_mt", "dann_l0", "dann"]
LABEL = {"const": "Constant (train mean)", "ridge": "Ridge (window stats)", "mlp_mt": "MLP multitask",
         "gru": "GRU single-task", "lstm": "LSTM single-task", "gru_mt": "GRU multitask (no domain head)",
         "dann_l0": "GRU-DANN, lambda = 0", "dann": "GRU-DANN (adversarial)"}


def rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(p) - np.asarray(y)) ** 2)))


# ------------------------------------------------------------------ 0. inventory
runs = []
for f in glob.glob(os.path.join(R, "*", "*", "*", "seed*", "metrics.json")):
    d = os.path.dirname(f)
    if os.path.basename(os.path.dirname(os.path.dirname(os.path.dirname(d)))) == "summary":
        continue
    m = json.load(open(f))
    exp, fold, model, seed = d.split(os.sep)[-4:]
    runs.append(dict(exp=exp, fold=fold, model=model, seed=int(seed[4:]), dir=d, smoke=bool(m.get("smoke")), metrics=m))
runs = [r for r in runs if not r["smoke"]]
print(f"{len(runs)} finished non-smoke runs")

# ------------------------------------------------------------------ 1+2. per-seed metrics (output 2)
rows = []
for r in runs:
    base = dict(experiment=r["exp"], fold=r["fold"], model=r["model"], seed=r["seed"])
    for key, v in r["metrics"].items():
        if not isinstance(v, dict):
            continue
        row = dict(base, split=key)
        for k, x in v.items():
            if isinstance(x, (int, float)) and not isinstance(x, bool):
                row[k] = x
            elif k == "RMSE_ci95_unit" and isinstance(x, (list, tuple)):
                row["RMSE_ci95_unit_lo"], row["RMSE_ci95_unit_hi"] = x
        rows.append(row)
    pj = os.path.join(r["dir"], "probe.json")
    hj = os.path.join(r["dir"], "history.csv")
    extra = dict(base, split="diagnostics")
    if os.path.exists(pj):
        extra.update({f"probe_{k}": v for k, v in json.load(open(pj)).items()})
    try:
        h = pd.read_csv(hj)
        extra["epochs_run"] = len(h)
    except Exception:
        extra["epochs_run"] = 0
    rows.append(extra)
PS = pd.DataFrame(rows).sort_values(["experiment", "fold", "split", "model", "seed"])
PS.to_csv(f"{O}/per_seed/per_seed_metrics.csv", index=False)

# mean +- SD across seeds for the headline split
HEAD = ["RMSE", "MAE", "R2", "bias", "phm08", "eol30_RMSE", "eol30_bias", "over_pred_share", "late_gt_tol_share",
        "macro_f1", "accuracy", "ece", "brier"]
msd = []
for (e, fo, sp, mo), g in PS[PS.split.isin(["test", "test_health", "traj", "diagnostics"])].groupby(["experiment", "fold", "split", "model"]):
    row = dict(experiment=e, fold=fo, split=sp, model=mo, n_seeds=g.seed.nunique())
    for c in HEAD + ["alpha_lambda_0.5", "prognostic_horizon_mean", "probe_domain_probe_acc", "epochs_run"]:
        if c in g and g[c].notna().any():
            row[f"{c}_mean"], row[f"{c}_sd"] = g[c].mean(), g[c].std(ddof=1) if len(g) > 1 else np.nan
    msd.append(row)
MSD = pd.DataFrame(msd)
MSD.to_csv(f"{O}/tables/mean_sd_over_seeds.csv", index=False)

# ------------------------------------------------------------------ 3. aggregated tables (output 3)
from pmda import aggregate as AGG  # noqa: E402
exps = sorted({r["exp"] for r in runs})
agg = []
for e in exps:
    for fold_dir in sorted(glob.glob(os.path.join(R, e, "*"))):
        name = e if os.path.basename(fold_dir) == "all" else f"{e}/{os.path.basename(fold_dir)}"
        try:
            S, T = AGG.summarise(fold_dir, name)
        except AssertionError as ex:
            print("AGG REFUSED", ex); continue
        if S is not None:
            S.to_csv(f"{O}/tables/{name.replace('/', '__')}_ensemble.csv", index=False)
            if T is not None and len(T):
                T.to_csv(f"{O}/tables/{name.replace('/', '__')}_tests.csv", index=False)
            agg.append(S)
AGGS = pd.concat(agg, ignore_index=True) if agg else pd.DataFrame()
AGGS.to_csv(f"{O}/tables/all_ensemble_results.csv", index=False)


# ensemble predictions per experiment/fold/model with common seeds (used below)
def ensemble(exp, fold, models=None, key="test"):
    sub = [r for r in runs if r["exp"] == exp and r["fold"] == fold and (models is None or r["model"] in models)]
    by = {}
    for r in sub:
        by.setdefault(r["model"], {})[r["seed"]] = r["dir"]
    if not by:
        return {}, []
    seeds = sorted(set.intersection(*[set(v) for v in by.values()]))
    out = {}
    for m, sd in by.items():
        P = [pd.read_csv(os.path.join(sd[s], f"predictions_{key}.csv")) for s in seeds if os.path.exists(os.path.join(sd[s], f"predictions_{key}.csv"))]
        if len(P) != len(seeds) or not P:
            continue
        b = P[0].copy()
        st = np.stack([p.pred.values for p in P])
        b["pred"], b["pred_sd"] = st.mean(0), (st.std(0, ddof=1) if len(P) > 1 else 0.0)
        hc = [c for c in b.columns if c.startswith("p_health_")]
        if hc:
            b[hc] = np.mean([p[hc].values for p in P], 0)
        out[m] = b
    return out, seeds


# IMS LOBO pooled over the 4 held-out bearings (one row per bearing x model)
ims = []
for r in runs:
    if r["exp"] != "ims_lobo":
        continue
for fold in sorted({r["fold"] for r in runs if r["exp"] == "ims_lobo"}):
    E, seeds = ensemble("ims_lobo", fold)
    for m, b in E.items():
        v = b[b.mask_y > 0]
        ps = PS[(PS.experiment == "ims_lobo") & (PS.fold == fold) & (PS.model == m) & (PS.split == "test")]
        ims.append(dict(bearing=fold, model=m, n_seeds=len(seeds), n_snapshots=len(v), RMSE_ensemble=rmse(v.target, v.pred),
                        MAE_ensemble=float(np.mean(np.abs(v.pred - v.target))),
                        RMSE_seed_mean=ps.RMSE.mean(), RMSE_seed_sd=ps.RMSE.std(ddof=1),
                        last10pct_RMSE=rmse(v[v.target <= 0.1].target, v[v.target <= 0.1].pred) if (v.target <= 0.1).any() else np.nan))
IMS = pd.DataFrame(ims)
if len(IMS):
    IMS.to_csv(f"{O}/tables/ims_lobo_per_bearing.csv", index=False)
    pooled = IMS.groupby("model").agg(bearings=("bearing", "nunique"), RMSE_mean_over_bearings=("RMSE_ensemble", "mean"),
                                      RMSE_sd_over_bearings=("RMSE_ensemble", "std"), last10pct_RMSE_mean=("last10pct_RMSE", "mean")).reset_index()
    pooled.to_csv(f"{O}/tables/ims_lobo_pooled.csv", index=False)

# ------------------------------------------------------------------ 7. ablation tables (output 7)
ABL = [("adversarial training (dann vs dann_l0)", "dann", "dann_l0"),
       ("domain head without reversal (dann_l0 vs gru_mt)", "dann_l0", "gru_mt"),
       ("multitask vs single-task (gru_mt vs gru)", "gru_mt", "gru"),
       ("GRU vs LSTM single-task", "gru", "lstm")]


def paired(exp, fold, m1, m2, key="test"):
    E, seeds = ensemble(exp, fold, [m1, m2], key)
    if m1 not in E or m2 not in E:
        return None
    j = E[m1][["unit", "t_end", "target", "pred", "mask_y"]].merge(E[m2][["unit", "t_end", "pred"]], on=["unit", "t_end"], suffixes=("_a", "_b"))
    j = j[j.mask_y > 0]
    d = rmse(j.target, j.pred_a) - rmse(j.target, j.pred_b)
    units = j.unit.unique()
    res = dict(n_seeds=len(seeds), n_units=len(units), RMSE_a=rmse(j.target, j.pred_a), RMSE_b=rmse(j.target, j.pred_b), dRMSE=d)
    ps = PS[(PS.experiment == exp) & (PS.fold == fold) & (PS.split == key)]
    pa = ps[ps.model == m1].set_index("seed").RMSE; pb = ps[ps.model == m2].set_index("seed").RMSE
    common = pa.index.intersection(pb.index)
    dd = (pa.loc[common] - pb.loc[common])
    res["dRMSE_per_seed_mean"], res["dRMSE_per_seed_sd"] = float(dd.mean()), float(dd.std(ddof=1)) if len(dd) > 1 else np.nan
    if len(units) >= 6:
        rng = np.random.RandomState(0); idx = {u: np.where(j.unit.values == u)[0] for u in units}
        bs = []
        for _ in range(2000):
            s = j.iloc[np.concatenate([idx[u] for u in rng.choice(units, len(units))])]
            bs.append(rmse(s.target, s.pred_a) - rmse(s.target, s.pred_b))
        res["dRMSE_ci95_lo"], res["dRMSE_ci95_hi"] = np.percentile(bs, [2.5, 97.5])
        ua = j.assign(e=(j.pred_a - j.target).abs()).groupby("unit").e.mean()
        ub = j.assign(e=(j.pred_b - j.target).abs()).groupby("unit").e.mean()
        res["wilcoxon_p_unit_MAE"] = float(wilcoxon(ua, ub).pvalue) if (ua != ub).any() else np.nan
    return res


abl = []
for e in exps:
    for fold in sorted({r["fold"] for r in runs if r["exp"] == e}):
        for name, m1, m2 in ABL:
            r_ = paired(e, fold, m1, m2)
            if r_:
                abl.append(dict(experiment=e, fold=fold, ablation=name, a=m1, b=m2, **r_))
# feature-representation ablations (same model, different input representation)
REP = [("input representation: per-asset adapters vs union + median fill", "cross_machine_adapters", "cross_machine_union_median"),
       ("normalisation: per operating condition vs per subset only", "cross_condition_FD001_to_FD002", "cross_condition_FD001_to_FD002_globalnorm")]
for name, e1, e2 in REP:
    for m in MODEL_ORDER:
        E1, s1 = ensemble(e1, "all", [m]); E2, s2 = ensemble(e2, "all", [m])
        if m in E1 and m in E2:
            j = E1[m][["unit", "t_end", "target", "pred", "mask_y"]].merge(E2[m][["unit", "t_end", "pred"]], on=["unit", "t_end"], suffixes=("_a", "_b"))
            j = j[j.mask_y > 0]
            row = dict(experiment=f"{e1} vs {e2}", fold="all", ablation=name, a=f"{m} ({e1})", b=f"{m} ({e2})",
                       n_seeds=min(len(s1), len(s2)), n_units=j.unit.nunique(), RMSE_a=rmse(j.target, j.pred_a),
                       RMSE_b=rmse(j.target, j.pred_b), dRMSE=rmse(j.target, j.pred_a) - rmse(j.target, j.pred_b))
            pa = PS[(PS.experiment == e1) & (PS.model == m) & (PS.split == "test")].set_index("seed").RMSE
            pb = PS[(PS.experiment == e2) & (PS.model == m) & (PS.split == "test")].set_index("seed").RMSE
            c = pa.index.intersection(pb.index)
            if len(c):
                row["dRMSE_per_seed_mean"], row["dRMSE_per_seed_sd"] = float((pa[c] - pb[c]).mean()), float((pa[c] - pb[c]).std(ddof=1)) if len(c) > 1 else np.nan
            abl.append(row)
ABLT = pd.DataFrame(abl)
ABLT.to_csv(f"{O}/ablations/ablation_table.csv", index=False)

# ------------------------------------------------------------------ 4+6. predictions, RUL error plots (outputs 4, 6)
pred_index = []
for e in exps:
    for fold in sorted({r["fold"] for r in runs if r["exp"] == e}):
        E, seeds = ensemble(e, fold, key="test_all" if e.startswith(("within", "cross_FD", "cross_condition")) else "test")
        if not E:
            continue
        tag = e if fold == "all" else f"{e}__{fold}"
        allp = pd.concat([b.assign(model=m) for m, b in E.items()], ignore_index=True)
        allp.to_csv(f"{O}/tables/predictions_ensemble_{tag}.csv.gz", index=False, compression="gzip")
        pred_index.append(dict(experiment=tag, file=f"tables/predictions_ensemble_{tag}.csv.gz", models=",".join(E), seeds=",".join(map(str, seeds))))
        ms = [m for m in MODEL_ORDER if m in E]
        is_rul = "rul" in json.load(open(os.path.join([r for r in runs if r["exp"] == e and r["fold"] == fold][0]["dir"], "config_resolved.json")))["target"]
        unit = "cycles" if is_rul else ("life fraction" if e.startswith(("ims", "cross_machine")) else "% decay")
        fig, ax = plt.subplots(2, len(ms), figsize=(3.0 * len(ms), 6.0), squeeze=False)
        for i, m in enumerate(ms):
            v = E[m][E[m].mask_y > 0]
            ax[0, i].scatter(v.target, v.pred, s=3, alpha=0.3, color="#2a6f97")
            lim = [min(v.target.min(), v.pred.min()), max(v.target.max(), v.pred.max())]
            ax[0, i].plot(lim, lim, color="#444", lw=0.8)
            ax[0, i].set_title(f"{m}\nRMSE {rmse(v.target, v.pred):.3g}", fontsize=8)
            ax[0, i].set_xlabel(f"true ({unit})", fontsize=7); ax[0, i].set_ylabel("predicted", fontsize=7)
            err = v.pred - v.target
            bins = pd.cut(v.target, 5)
            data = [err[bins == b].values for b in bins.cat.categories]
            ax[1, i].boxplot(data, showfliers=False)
            ax[1, i].axhline(0, color="#444", lw=0.8)
            ax[1, i].set_xticklabels([f"{b.left:.2g}-{b.right:.2g}" for b in bins.cat.categories], rotation=60, fontsize=6)
            ax[1, i].set_xlabel("true value bin", fontsize=7); ax[1, i].set_ylabel("error (pred - true)", fontsize=7)
        fig.suptitle(f"{tag}: seed-ensemble predictions on held-out units ({len(seeds)} seeds)", fontsize=9)
        fig.tight_layout(); fig.savefig(f"{O}/plots/rul_error/{tag}.png", dpi=130); plt.close(fig)
        # error distribution
        fig, axx = plt.subplots(figsize=(6, 3.2))
        axx.violinplot([(E[m][E[m].mask_y > 0].pred - E[m][E[m].mask_y > 0].target).values for m in ms], showmedians=True)
        axx.set_xticks(range(1, len(ms) + 1)); axx.set_xticklabels(ms, fontsize=7); axx.axhline(0, color="#444", lw=0.8)
        axx.set_ylabel(f"error ({unit}); >0 = over-prediction", fontsize=7); axx.set_title(f"{tag}: error distribution", fontsize=9)
        fig.tight_layout(); fig.savefig(f"{O}/plots/rul_error/{tag}_error_distribution.png", dpi=130); plt.close(fig)
        # confusion matrices (output 5)
        for m in ms:
            b = E[m]
            hc = [c for c in b.columns if c.startswith("p_health_")]
            if not hc or not (b.mask_health > 0).any():
                continue
            h = b[b.mask_health > 0]
            y, p = h.health.astype(int).values, h[hc].values.argmax(1)
            cm = pd.crosstab(pd.Series(y, name="true"), pd.Series(p, name="pred")).reindex(index=range(3), columns=range(3), fill_value=0)
            cm.to_csv(f"{O}/plots/confusion/{tag}__{m}.csv")
            fig, axc = plt.subplots(figsize=(3.2, 3))
            cmn = cm.values / np.maximum(cm.values.sum(1, keepdims=True), 1)
            axc.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
            for i_ in range(3):
                for j_ in range(3):
                    axc.text(j_, i_, f"{cm.values[i_, j_]}\n{cmn[i_, j_]:.2f}", ha="center", va="center", fontsize=7,
                             color="white" if cmn[i_, j_] > 0.6 else "black")
            axc.set_xticks(range(3)); axc.set_yticks(range(3)); axc.set_xlabel("predicted stage"); axc.set_ylabel("true stage")
            axc.set_title(f"{tag}\n{m} (seed ensemble)", fontsize=8)
            fig.tight_layout(); fig.savefig(f"{O}/plots/confusion/{tag}__{m}.png", dpi=130); plt.close(fig)
pd.DataFrame(pred_index).to_csv(f"{O}/tables/predictions_index.csv", index=False)

# ------------------------------------------------------------------ 8. uncertainty (output 10)
# (a) split conformal per seed: calibration = that seed's VALIDATION units (never used for fitting,
#     used for early stopping only), evaluation = held-out TEST units. Absolute-residual score, and a
#     Mondrian variant with separate quantiles per predicted-value bin (conditional coverage).
# (b) seed-ensemble interval mean +- z * SD (epistemic spread only).
# Softmax probabilities of the health head are reported only through ECE / Brier, never as uncertainty.
LEVELS = [0.5, 0.8, 0.9, 0.95]
if not a.skip_val:
    from pmda.posthoc import ensure_val_predictions
unc = []
for r in runs:
    if a.skip_val and not os.path.exists(os.path.join(r["dir"], "predictions_val.csv")):
        continue
    if r["model"] == "const":
        continue
    try:
        V = ensure_val_predictions(r["dir"]) if not a.skip_val else pd.read_csv(os.path.join(r["dir"], "predictions_val.csv"))
    except Exception as ex:
        print("val predictions failed", r["dir"], ex); continue
    key = "test_all" if os.path.exists(os.path.join(r["dir"], "predictions_test_all.csv")) else "test"
    T = pd.read_csv(os.path.join(r["dir"], f"predictions_{key}.csv"))
    V, T = V[V.mask_y > 0], T[T.mask_y > 0]
    if len(V) < 20 or not len(T):
        continue
    sV = np.abs(V.pred - V.target).values
    edges = np.quantile(V.pred, [0, 0.25, 0.5, 0.75, 1]); edges[0], edges[-1] = -np.inf, np.inf
    for lev in LEVELS:
        n = len(sV); q = np.quantile(sV, min(1.0, np.ceil((n + 1) * lev) / n), method="higher")
        cov = (np.abs(T.pred - T.target) <= q)
        row = dict(experiment=r["exp"], fold=r["fold"], model=r["model"], seed=r["seed"], method="split conformal",
                   nominal=lev, n_cal=n, n_cal_units=V.unit.nunique(), n_test=len(T), n_test_units=T.unit.nunique(),
                   coverage=float(cov.mean()), width=float(2 * q))
        tgt = json.load(open(os.path.join(r["dir"], "config_resolved.json")))["target"]
        eol = (T.target <= 30) if tgt == "rul" else ((T.target <= 0.1) if tgt == "life_frac" else pd.Series(False, index=T.index))
        row["coverage_near_eol"] = float(cov[eol].mean()) if eol.any() else np.nan
        # Mondrian by predicted-value bin
        bV, bT = np.digitize(V.pred, edges[1:-1]), np.digitize(T.pred, edges[1:-1])
        qb = {}
        for b in np.unique(bV):
            s = sV[bV == b]; nb = len(s)
            qb[b] = np.quantile(s, min(1.0, np.ceil((nb + 1) * lev) / nb), method="higher")
        qT = np.array([qb.get(b, q) for b in bT])
        covm = np.abs(T.pred - T.target).values <= qT
        unc.append(row)
        unc.append(dict(row, method="Mondrian conformal (pred. quartile bins)", coverage=float(covm.mean()), width=float(2 * qT.mean()),
                        coverage_near_eol=float(covm[eol.values].mean()) if eol.any() else np.nan))
U = pd.DataFrame(unc)
if len(U):
    U.to_csv(f"{O}/uncertainty/conformal_per_seed.csv", index=False)
    US = U.groupby(["experiment", "fold", "model", "method", "nominal"]).agg(
        n_seeds=("seed", "nunique"), coverage_mean=("coverage", "mean"), coverage_sd=("coverage", "std"),
        width_mean=("width", "mean"), width_sd=("width", "std"), coverage_near_eol_mean=("coverage_near_eol", "mean")).reset_index()
    US.to_csv(f"{O}/uncertainty/conformal_summary.csv", index=False)
    # calibration curves (nominal vs empirical coverage) for the 90% table models
    for (e, fo), g in US.groupby(["experiment", "fold"]):
        fig, axu = plt.subplots(figsize=(4, 3.4))
        for (m, meth), gg in g.groupby(["model", "method"]):
            if meth != "split conformal":
                continue
            axu.errorbar(gg.nominal, gg.coverage_mean, yerr=gg.coverage_sd.fillna(0), marker="o", ms=3, lw=1, label=m, capsize=2)
        axu.plot([0.4, 1], [0.4, 1], color="#444", lw=0.8, ls="--")
        axu.set_xlabel("nominal coverage"); axu.set_ylabel("empirical coverage on test units")
        axu.set_title(f"{e}{'' if fo == 'all' else ' / ' + fo}: split conformal", fontsize=8); axu.legend(fontsize=6)
        fig.tight_layout(); fig.savefig(f"{O}/plots/uncertainty/{e}{'' if fo == 'all' else '__' + fo}_coverage.png", dpi=130); plt.close(fig)
ens_unc = []
for e in exps:
    for fold in sorted({r["fold"] for r in runs if r["exp"] == e}):
        E, seeds = ensemble(e, fold)
        if len(seeds) < 2:
            continue
        for m, b in E.items():
            v = b[b.mask_y > 0]
            if m in ("const", "ridge") or not len(v):
                continue
            for lev, z in ((0.8, 1.2816), (0.9, 1.6449), (0.95, 1.96)):
                c = MET.interval_coverage(v.target, v.pred - z * v.pred_sd, v.pred + z * v.pred_sd)
                ens_unc.append(dict(experiment=e, fold=fold, model=m, method="seed-ensemble mean +- z SD", n_seeds=len(seeds), nominal=lev, **c))
pd.DataFrame(ens_unc).to_csv(f"{O}/uncertainty/seed_ensemble_intervals.csv", index=False)
cal = PS[PS.split.str.endswith("_health") & PS.split.str.startswith("test")][["experiment", "fold", "model", "seed", "split", "ece", "brier", "macro_f1"]] \
    if "ece" in PS else pd.DataFrame()
cal.to_csv(f"{O}/uncertainty/health_softmax_calibration_per_seed.csv", index=False)

# ------------------------------------------------------------------ 8b. domain representation (output 8)
if not a.skip_embed:
    from pmda.posthoc import load_prepared, shared_features
    from sklearn.decomposition import PCA
    reps = []
    for e in ["within_cmapss", "cross_FD001_to_FD003", "cross_condition_FD001_to_FD002", "cross_machine_adapters", "cross_machine_union_median"]:
        ms = [m for m in ("gru_mt", "dann_l0", "dann") if any(r["exp"] == e and r["model"] == m and r["seed"] == 0 for r in runs)]
        if not ms:
            continue
        fig, axd = plt.subplots(1, len(ms), figsize=(3.4 * len(ms), 3.2), squeeze=False)
        for i, m in enumerate(ms):
            d = [r for r in runs if r["exp"] == e and r["model"] == m and r["seed"] == 0][0]["dir"]
            try:
                P = load_prepared(d)
                parts = []
                for k in ("val", "target_unlabelled", "test"):
                    if k in P["W"]:
                        fe, M = shared_features(P, k)
                        if fe is not None:
                            dom = M.domain.values
                            if "domain_pre" in P["df"]:
                                pass
                            parts.append(pd.DataFrame(fe).assign(domain=dom, role=k))
                F = pd.concat(parts, ignore_index=True)
                F.columns = [str(c) for c in F.columns]
                F = pd.concat([g.sample(min(len(g), 1500), random_state=0) for _, g in F.groupby("domain")], ignore_index=True)
                Z = PCA(2, random_state=0).fit_transform(F.drop(columns=["domain", "role"]).values)
                for dn in sorted(F.domain.unique()):
                    mm = F.domain.values == dn
                    axd[0, i].scatter(Z[mm, 0], Z[mm, 1], s=3, alpha=0.4, label=dn)
                pr = PS[(PS.experiment == e) & (PS.model == m) & (PS.split == "diagnostics")]
                pv = pr.get("probe_domain_probe_acc", pd.Series(dtype=float))
                axd[0, i].set_title(f"{m}\nlinear domain probe {pv.mean():.3f} (n={pv.notna().sum()} seeds)", fontsize=8)
                axd[0, i].legend(fontsize=6, markerscale=3)
                reps.append(dict(experiment=e, model=m, seed=0, n_points=len(F), domains=",".join(sorted(F.domain.unique()))))
            except Exception as ex:
                axd[0, i].set_title(f"{m}: failed ({type(ex).__name__})", fontsize=7)
                print("embedding failed", e, m, ex)
        fig.suptitle(f"{e}: PCA of the shared feature layer, held-out + target windows (seed 0)", fontsize=8)
        fig.tight_layout(); fig.savefig(f"{O}/plots/domain_representation/{e}.png", dpi=130); plt.close(fig)
    probe = PS[PS.split == "diagnostics"].dropna(subset=["probe_domain_probe_acc"]) if "probe_domain_probe_acc" in PS else pd.DataFrame()
    if len(probe):
        probe.groupby(["experiment", "fold", "model"]).agg(n_seeds=("seed", "nunique"), probe_mean=("probe_domain_probe_acc", "mean"),
                                                            probe_sd=("probe_domain_probe_acc", "std"), majority=("probe_majority", "mean")) \
            .reset_index().to_csv(f"{O}/tables/domain_probe.csv", index=False)

# ------------------------------------------------------------------ 9. XAI (output 9)
if not a.skip_xai:
    from pmda.xai import explain
    xai_rows, sanity = [], []
    for e, models in (("within_cmapss", ("gru", "lstm", "gru_mt", "dann_l0", "dann")), ("cross_FD001_to_FD003", ("gru_mt", "dann"))):
        for r in sorted([r for r in runs if r["exp"] == e and r["model"] in models], key=lambda r: (r["model"], r["seed"])):
            sj = os.path.join(r["dir"], "xai_sanity.json")
            if not (os.path.exists(sj) and "spearman_ig_vs_permutation" in json.load(open(sj))):
                try:
                    explain(r["dir"])
                except Exception as ex:
                    print("xai failed", r["dir"], ex); continue
            x = pd.read_csv(os.path.join(r["dir"], "xai_ig.csv")); s = json.load(open(sj))
            xai_rows.append(x.assign(experiment=e, model=r["model"], seed=r["seed"]))
            sanity.append(dict(experiment=e, model=r["model"], seed=r["seed"], **{k: v for k, v in s.items() if not isinstance(v, (list, dict))}))
    if xai_rows:
        X = pd.concat(xai_rows, ignore_index=True); X.to_csv(f"{O}/xai/ig_permutation_per_seed.csv", index=False)
        S = pd.DataFrame(sanity); S.to_csv(f"{O}/xai/sanity_per_seed.csv", index=False)
        stab = []
        for (e, m), g in X.groupby(["experiment", "model"]):
            piv = g.pivot(index="feature", columns="seed", values="ig_mean_baseline")
            piv_p = g.pivot(index="feature", columns="seed", values="perm_delta_rmse")
            rh = [spearmanr(piv[s1], piv[s2]).correlation for s1, s2 in combinations(piv.columns, 2)]
            rp = [spearmanr(piv_p[s1], piv_p[s2]).correlation for s1, s2 in combinations(piv_p.columns, 2)]
            top = [set(piv[s].nlargest(5).index) for s in piv.columns]
            jac = [len(t1 & t2) / len(t1 | t2) for t1, t2 in combinations(top, 2)]
            share = piv.div(piv.sum(0), axis=1)
            stab.append(dict(experiment=e, model=m, n_seeds=piv.shape[1], ig_rank_spearman_between_seeds_mean=np.mean(rh) if rh else np.nan,
                             perm_rank_spearman_between_seeds_mean=np.mean(rp) if rp else np.nan,
                             top5_jaccard_between_seeds_mean=np.mean(jac) if jac else np.nan,
                             top5_by_mean_ig=", ".join(share.mean(1).nlargest(5).index),
                             top5_by_mean_permutation=", ".join(piv_p.mean(1).nlargest(5).index)))
            fig, axx = plt.subplots(figsize=(5, 3.4))
            mean, sd = share.mean(1).sort_values(ascending=False), share.std(1)
            axx.bar(range(len(mean)), mean.values, yerr=sd[mean.index].values, color="#2a6f97", capsize=2)
            axx.set_xticks(range(len(mean))); axx.set_xticklabels(mean.index, rotation=70, fontsize=7)
            axx.set_ylabel("share of |IG| (mean +- SD over seeds)", fontsize=7); axx.set_title(f"{e} / {m}", fontsize=8)
            fig.tight_layout(); fig.savefig(f"{O}/plots/xai/{e}__{m}.png", dpi=130); plt.close(fig)
        pd.DataFrame(stab).to_csv(f"{O}/xai/stability.csv", index=False)

# ------------------------------------------------------------------ 1. raw logs (output 1)
for r in runs:
    lg = os.path.join(r["dir"], "run.log")
    if os.path.exists(lg):
        dst = os.path.join(O, "raw_logs", r["exp"], r["fold"], r["model"]); os.makedirs(dst, exist_ok=True)
        open(os.path.join(dst, f"seed{r['seed']}.log"), "w").write(open(lg).read())

# ------------------------------------------------------------------ 11. reproducibility manifest
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


root = os.path.join(os.path.dirname(__file__), "..")
man = dict(generated_by="scripts/analyze.py", python=sys.version, platform=platform.platform(),
           packages={}, code={}, configs={}, data={}, runs=[])
import importlib.metadata as im  # noqa: E402
for p in ("tensorflow", "keras", "numpy", "pandas", "scipy", "scikit-learn", "matplotlib"):
    try:
        man["packages"][p] = im.version(p)
    except Exception:
        pass
for f in sorted(glob.glob(os.path.join(root, "src", "pmda", "*.py")) + glob.glob(os.path.join(root, "scripts", "*.py"))):
    man["code"][os.path.relpath(f, root)] = sha(f)
for f in sorted(glob.glob(os.path.join(root, "configs", "*.yaml"))):
    man["configs"][os.path.relpath(f, root)] = sha(f)
E_ = os.environ
for k in ("CMAPSS_ROOT",):
    if E_.get(k):
        for f in sorted(glob.glob(os.path.join(E_[k], "*_FD00*.txt"))):
            man["data"][os.path.basename(f)] = sha(f)
for k in ("NAVAL_CSV", "IMS_FEATURES"):
    if E_.get(k) and os.path.exists(E_[k]):
        man["data"][os.path.basename(E_[k])] = sha(E_[k])
for r in sorted(runs, key=lambda r: (r["exp"], r["fold"], r["model"], r["seed"])):
    cfgp = os.path.join(r["dir"], "config_resolved.json")
    man["runs"].append(dict(experiment=r["exp"], fold=r["fold"], model=r["model"], seed=r["seed"],
                            command=f"python -m pmda.run --config configs/<{r['exp']}>.yaml --model {r['model']} --seed {r['seed']}"
                                    + ("" if r["fold"] == "all" else f" --fold {r['fold']}"),
                            config_resolved_sha256=sha(cfgp), split_units_sha256=sha(os.path.join(r["dir"], "split_units.csv"))))
json.dump(man, open(f"{O}/reproducibility_manifest.json", "w"), indent=1)
print("analysis written to", O)
