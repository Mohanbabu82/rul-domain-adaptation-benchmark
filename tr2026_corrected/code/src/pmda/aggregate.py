"""Seed aggregation and statistics (methodology §H).

  python -m pmda.aggregate --results results [--experiments within_cmapss ...]

For every experiment/fold:
* only seeds completed by EVERY model are used, and the (unit, t_end) keys of the test predictions
  must be identical across models (otherwise the script stops): comparisons use identical observations;
* point estimate = metric of the seed-ensemble mean prediction; spread = SD of per-seed metrics;
* 95 % CI = bootstrap over independent units (engines / bearings / naval levels);
* paired tests on per-unit absolute errors: Wilcoxon signed-rank, Holm-corrected, DANN vs each model;
* equivalence DANN vs gru_mt: TOST via 90 % unit-bootstrap CI of the RMSE difference, margin +-2 cycles;
* 90 % intervals from the seed ensemble (mean +- 1.645 SD) -> PICP / MPIW (epistemic spread only).
Smoke runs are ignored.
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from . import metrics as MET

TOST_MARGIN = 2.0


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i]); adj[i] = min(run, 1.0)
    return adj


def load(exp_dir):
    runs = {}
    for f in glob.glob(os.path.join(exp_dir, "*", "seed*", "metrics.json")):
        d = os.path.dirname(f)
        if json.load(open(f)).get("smoke"):
            continue
        model, seed = d.split(os.sep)[-2], int(d.split("seed")[-1])
        runs.setdefault(model, {})[seed] = d
    return runs


def summarise(exp_dir, name):
    runs = load(exp_dir)
    if not runs:
        return None, None
    seeds = sorted(set.intersection(*[set(v) for v in runs.values()]))
    if not seeds:
        return None, None
    cfg = json.load(open(os.path.join(next(iter(runs.values()))[seeds[0]], "config_resolved.json")))
    is_rul = cfg["target"] == "rul"
    keys, ens, rows = None, {}, []
    for model, sd in sorted(runs.items()):
        P = [pd.read_csv(os.path.join(sd[s], "predictions_test.csv")) for s in seeds]
        k = [tuple(zip(p.unit, p.t_end)) for p in P]
        if keys is None:
            keys = k[0]
        if any(x != keys for x in k):
            raise AssertionError(f"{name}: test observations differ for {model}; comparison refused")
        base = P[0].copy()
        stack = np.stack([p.pred.values for p in P])
        base["pred"] = stack.mean(0); base["pred_sd"] = stack.std(0, ddof=1) if len(P) > 1 else 0.0
        hcols = [c for c in P[0].columns if c.startswith("p_health_")]
        if hcols:
            base[hcols] = np.mean([p[hcols].values for p in P], 0)
        v = base[base.mask_y > 0]
        ens[model] = v
        r = dict(experiment=name, model=model, n_seeds=len(seeds), n_units=v.unit.nunique(), n_obs=len(v))
        r.update(MET.regression(v.target, v.pred))
        per_seed = [np.sqrt(((p[p.mask_y > 0].pred - p[p.mask_y > 0].target) ** 2).mean()) for p in P]
        r["RMSE_seed_mean"], r["RMSE_seed_sd"] = float(np.mean(per_seed)), float(np.std(per_seed, ddof=1)) if len(P) > 1 else 0.0
        lo, hi = MET.cluster_bootstrap(v, "unit", lambda d: np.sqrt(((d.pred - d.target) ** 2).mean()))
        r["RMSE_ci95_lo"], r["RMSE_ci95_hi"] = lo, hi
        if v.domain.nunique() > 1:
            for dn, g in v.groupby("domain"):
                r[f"RMSE_{dn}"] = float(np.sqrt(((g.pred - g.target) ** 2).mean()))
                l2, h2 = MET.cluster_bootstrap(g, "unit", lambda d: np.sqrt(((d.pred - d.target) ** 2).mean()), B=1000)
                r[f"RMSE_{dn}_ci95"] = f"[{l2:.2f}, {h2:.2f}]"
        if is_rul:
            r["phm08"] = MET.phm08_score(v.target, v.pred)
            r.update(MET.direction(v.target, v.pred)); r.update(MET.near_eol(v.target, v.pred))
        if len(P) > 1:
            r.update(MET.interval_coverage(v.target, v.pred - 1.645 * v.pred_sd, v.pred + 1.645 * v.pred_sd))
        if hcols and (base.mask_health > 0).any():
            h = base[base.mask_health > 0]
            c = MET.classification(h.health.astype(int).values, h[hcols].values)
            r.update({f"health_{a}": b for a, b in c.items() if a != "confusion"})
        pr = [json.load(open(os.path.join(sd[s], "probe.json")))["domain_probe_acc"] for s in seeds
              if os.path.exists(os.path.join(sd[s], "probe.json"))]
        if pr:
            r["domain_probe_acc"] = float(np.mean(pr))
        if is_rul and all(os.path.exists(os.path.join(sd[s], "predictions_traj.csv")) for s in seeds):
            T = [pd.read_csv(os.path.join(sd[s], "predictions_traj.csv")) for s in seeds]
            t = T[0].copy(); t["pred"] = np.mean([x.pred.values for x in T], 0)
            tr = pd.DataFrame(dict(unit=t.unit, t=t.t_end, true=t.rul.astype(float), pred=t.pred))
            r.update(MET.alpha_lambda(tr)); r.update(MET.prognostic_horizon(tr))
        rows.append(r)
    S = pd.DataFrame(rows)
    # paired tests vs DANN on per-unit mean absolute error
    tests = []
    if "dann" in ens:
        d = ens["dann"]
        ue = lambda v: v.assign(ae=(v.pred - v.target).abs()).groupby("unit").ae.mean()
        a = ue(d)
        for m, v in ens.items():
            if m == "dann":
                continue
            b = ue(v).loc[a.index]
            diff = (a - b)
            p = wilcoxon(a, b).pvalue if len(a) > 5 and (diff != 0).any() else np.nan
            tests.append(dict(experiment=name, comparison=f"dann vs {m}", n_units=len(a),
                              median_diff_abs_err=float(diff.median()), wilcoxon_p=float(p)))
        if tests:
            T = pd.DataFrame(tests)
            ok = T.wilcoxon_p.notna()
            T.loc[ok, "holm_p"] = holm(T.loc[ok, "wilcoxon_p"].values)
            if "gru_mt" in ens:
                j = d[["unit", "t_end", "target", "pred"]].merge(ens["gru_mt"][["unit", "t_end", "pred"]], on=["unit", "t_end"], suffixes=("_d", "_g"))
                f = lambda x: np.sqrt(((x.pred_d - x.target) ** 2).mean()) - np.sqrt(((x.pred_g - x.target) ** 2).mean())
                rng = np.random.RandomState(0); units = j.unit.unique(); idx = {u: np.where(j.unit.values == u)[0] for u in units}
                bs = [f(j.iloc[np.concatenate([idx[u] for u in rng.choice(units, len(units))])]) for _ in range(2000)]
                lo, hi = np.percentile(bs, [5, 95])
                T = pd.concat([T, pd.DataFrame([dict(experiment=name, comparison="TOST dann - gru_mt RMSE",
                                                      n_units=len(units), median_diff_abs_err=float(f(j)),
                                                      ci90_lo=lo, ci90_hi=hi,
                                                      equivalent_within_margin=bool(lo > -TOST_MARGIN and hi < TOST_MARGIN))])])
            tests = T
    return S, (tests if isinstance(tests, pd.DataFrame) else pd.DataFrame(tests))


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--results", default="results")
    ap.add_argument("--experiments", nargs="*")
    a = ap.parse_args(argv)
    out = os.path.join(a.results, "summary"); os.makedirs(out, exist_ok=True)
    exps = a.experiments or sorted(d for d in os.listdir(a.results) if d != "summary")
    for e in exps:
        allS, allT = [], []
        for fold_dir in sorted(glob.glob(os.path.join(a.results, e, "*"))):
            name = e if os.path.basename(fold_dir) == "all" else f"{e}/{os.path.basename(fold_dir)}"
            S, T = summarise(fold_dir, name)
            if S is not None:
                allS.append(S); allT.append(T)
        if allS:
            S = pd.concat(allS); S.to_csv(os.path.join(out, f"{e}_models.csv"), index=False)
            T = pd.concat(allT) if allT else pd.DataFrame()
            T.to_csv(os.path.join(out, f"{e}_tests.csv"), index=False)
            cols = [c for c in ["experiment", "model", "n_seeds", "n_units", "RMSE", "RMSE_ci95_lo", "RMSE_ci95_hi",
                                "RMSE_seed_sd", "MAE", "phm08", "eol30_RMSE", "late_gt_tol_share", "picp",
                                "health_macro_f1", "health_ece", "domain_probe_acc", "alpha_lambda_0.5",
                                "prognostic_horizon_mean"] if c in S.columns]
            print(S[cols].round(3).to_string(index=False)); print(T.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
