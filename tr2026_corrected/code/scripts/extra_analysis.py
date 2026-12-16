"""Extended-protocol analyses (approved 2026-12-14), computed from finished runs only.

  python scripts/extra_analysis.py --results results --out reports/extra [--skip-probe]

A  Leakage control: random-window vs unit split on the same engines (configs leakage_*_split).
B  Near-end-of-life error (true RUL <= 30, last test window per engine): unit-bootstrap CIs and
   paired tests (Wilcoxon signed-rank on per-engine |error| and on signed error, Holm per setting).
C  Domain probe redesign: balanced samples per domain, folds grouped by unit (GroupKFold),
   balanced accuracy, linear (logistic) and non-linear (MLP) probes, raw-input reference;
   plus the constant-lambda sweep table.
D  Second alignment family (Deep CORAL) vs gru_mt / dann_l0 / dann, with TOST (margin 2 cycles).
E  Signed error by true-RUL bin (for the error-profile figure).
Every number is computed from saved predictions / saved weights; nothing is refitted except the
probes themselves.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from pmda.aggregate import holm  # noqa: E402

B = 2000
MARGIN = 2.0
CMAPSS_SETTINGS = ["within_cmapss", "cross_FD001_to_FD003", "cross_FD003_to_FD001",
                   "cross_condition_FD001_to_FD002", "cross_condition_FD003_to_FD004"]


# ----------------------------------------------------------------------------- loading
def seed_dirs(res, exp, model, fold="all"):
    out = {}
    for f in glob.glob(os.path.join(res, exp, fold, model, "seed*", "metrics.json")):
        if json.load(open(f)).get("smoke"):
            continue
        d = os.path.dirname(f)
        out[int(d.split("seed")[-1])] = d
    return out


def ensemble(res, exp, model, key="test", fold="all"):
    """Seed-ensemble predictions on genuine targets. Returns (df[unit,t_end,target,pred], per-seed list)."""
    sd = seed_dirs(res, exp, model, fold)
    if not sd:
        return None, None
    P = []
    for s in sorted(sd):
        p = pd.read_csv(os.path.join(sd[s], f"predictions_{key}.csv"))
        p = p[p.mask_y > 0].sort_values(["unit", "t_end"]).reset_index(drop=True)
        P.append(p)
    base = P[0][["unit", "t_end", "target"]].copy()
    for p in P[1:]:
        if not (p.unit.values == base.unit.values).all() or not np.allclose(p.t_end.values, base.t_end.values):
            raise RuntimeError(f"key mismatch across seeds: {exp}/{model}")
    base["pred"] = np.mean([p.pred.values for p in P], 0)
    return base, P


def rmse(e):
    return float(np.sqrt(np.mean(np.square(e))))


def unit_boot(df, stat, b=B, seed=0):
    """Percentile CI of stat(df_resampled), resampling whole units."""
    rng = np.random.RandomState(seed)
    units = df.unit.unique()
    idx = {u: np.where(df.unit.values == u)[0] for u in units}
    vals = []
    for _ in range(b):
        pick = rng.choice(units, len(units), replace=True)
        ii = np.concatenate([idx[u] for u in pick])
        vals.append(stat(df.iloc[ii]))
    return np.array(vals)


def paired(a, b_, stat=lambda d: rmse(d.e), seeds_a=None, seeds_b=None, sel=None):
    """a, b_: ensemble frames on identical keys. Returns dict with delta, 95/90 % unit-bootstrap CI,
    Wilcoxon p on per-unit mean |error|, per-seed delta mean/sd."""
    m = a.merge(b_, on=["unit", "t_end", "target"], suffixes=("_a", "_b"))
    if len(m) != len(a) or len(m) != len(b_):
        raise RuntimeError("paired comparison on non-identical keys")
    if sel is not None:
        m = m[sel(m)]
    m["ea"], m["eb"] = m.pred_a - m.target, m.pred_b - m.target
    da = lambda d: stat(d.assign(e=d.ea)) - stat(d.assign(e=d.eb))
    delta = da(m)
    boots = unit_boot(m, da)
    u = m.assign(aa=m.ea.abs(), ab=m.eb.abs()).groupby("unit")[["aa", "ab"]].mean()
    try:
        p = float(wilcoxon(u.aa, u.ab).pvalue) if len(u) >= 6 else np.nan
    except ValueError:
        p = np.nan
    us = m.groupby("unit")[["ea", "eb"]].mean()
    try:
        p_signed = float(wilcoxon(us.ea, us.eb).pvalue) if len(us) >= 6 else np.nan
    except ValueError:
        p_signed = np.nan
    out = dict(n_units=int(m.unit.nunique()), delta=delta,
               ci95_lo=float(np.percentile(boots, 2.5)), ci95_hi=float(np.percentile(boots, 97.5)),
               ci90_lo=float(np.percentile(boots, 5)), ci90_hi=float(np.percentile(boots, 95)),
               wilcoxon_abs_p=p, wilcoxon_signed_p=p_signed)
    if seeds_a is not None and seeds_b is not None:
        ds = []
        for pa, pb in zip(seeds_a, seeds_b):
            ma = pa.merge(pb, on=["unit", "t_end", "target"], suffixes=("_a", "_b"))
            if sel is not None:
                ma = ma[sel(ma)]
            ds.append(stat(ma.assign(e=ma.pred_a - ma.target)) - stat(ma.assign(e=ma.pred_b - ma.target)))
        out.update(per_seed_mean=float(np.mean(ds)), per_seed_sd=float(np.std(ds, ddof=1)) if len(ds) > 1 else np.nan,
                   n_seeds=len(ds))
    return out


def model_exp(setting, model):
    """CORAL and constant-lambda runs live in their own experiment folders with identical splits."""
    if model == "coral":
        return f"{setting}_coral", "coral"
    if model.startswith("dann_const"):
        return f"{setting}_lamconst{model[len('dann_const'):]}", "dann"
    return setting, model


# ----------------------------------------------------------------------------- A leakage
def part_a(res, out):
    rows, seedrows = [], []
    models = ["const", "ridge", "gru", "lstm", "gru_mt", "dann_l0", "dann"]
    for mode in ("window", "unit"):
        for m in models:
            e, P = ensemble(res, f"leakage_{mode}_split", m)
            if e is None:
                continue
            e["e"] = e.pred - e.target
            bt = unit_boot(e, lambda d: rmse(d.e), b=1000)
            ps = [rmse(p.pred - p.target) for p in P]
            rows.append(dict(split=mode, model=m, n_seeds=len(P), n_units=e.unit.nunique(), n_windows=len(e),
                             RMSE=rmse(e.e), ci95_lo=np.percentile(bt, 2.5), ci95_hi=np.percentile(bt, 97.5),
                             seed_mean=np.mean(ps), seed_sd=np.std(ps, ddof=1) if len(ps) > 1 else np.nan,
                             eol30_RMSE=rmse(e.e[e.target <= 30]) if (e.target <= 30).any() else np.nan))
            for s, v in enumerate(ps):
                seedrows.append(dict(split=mode, model=m, seed_index=s, RMSE=v))
    T = pd.DataFrame(rows)
    if T.empty:
        return
    S = pd.DataFrame(seedrows)
    infl = []
    for m in models:
        w, u = S[(S.split == "window") & (S.model == m)], S[(S.split == "unit") & (S.model == m)]
        if len(w) and len(u) and len(w) == len(u):
            r = u.RMSE.values / w.RMSE.values
            ew = T[(T.split == "window") & (T.model == m)].RMSE.iloc[0]
            eu = T[(T.split == "unit") & (T.model == m)].RMSE.iloc[0]
            infl.append(dict(model=m, RMSE_window=ew, RMSE_unit=eu, delta=eu - ew, ratio_ensemble=eu / ew,
                             ratio_seed_mean=r.mean(), ratio_seed_sd=r.std(ddof=1) if len(r) > 1 else np.nan,
                             rank_window=None, rank_unit=None))
    I = pd.DataFrame(infl)
    if len(I):
        I["rank_window"] = I.RMSE_window.rank().astype(int)
        I["rank_unit"] = I.RMSE_unit.rank().astype(int)
    T.to_csv(f"{out}/A_leakage_rmse.csv", index=False)
    I.to_csv(f"{out}/A_leakage_inflation.csv", index=False)
    S.to_csv(f"{out}/A_leakage_per_seed.csv", index=False)
    # paired seed-level test unit vs window per model is not possible on different test sets: report descriptively
    return T, I


# ----------------------------------------------------------------------------- B near-EOL
EOL_PAIRS = [("dann", "dann_l0"), ("dann", "gru_mt"), ("dann", "gru"), ("gru_mt", "gru"), ("coral", "gru_mt"),
             ("coral", "dann")]


def part_b(res, out):
    rows, prs = [], []
    sel = lambda d: d.target <= 30
    for st in CMAPSS_SETTINGS:
        ens = {}
        for m in ["gru", "lstm", "gru_mt", "dann_l0", "dann", "coral"]:
            ex, mm = model_exp(st, m)
            e, P = ensemble(res, ex, mm)
            if e is None:
                continue
            ens[m] = (e, P)
            d = e[sel(e)].assign(e=lambda x: x.pred - x.target)
            if not len(d):
                continue
            bt_r = unit_boot(d, lambda x: rmse(x.e))
            bt_b = unit_boot(d, lambda x: float(x.e.mean()))
            rows.append(dict(setting=st, model=m, n_engines_rul_le30=int(d.unit.nunique()), RMSE=rmse(d.e),
                             RMSE_ci95_lo=np.percentile(bt_r, 2.5), RMSE_ci95_hi=np.percentile(bt_r, 97.5),
                             bias=float(d.e.mean()), bias_ci95_lo=np.percentile(bt_b, 2.5),
                             bias_ci95_hi=np.percentile(bt_b, 97.5), late_share=float((d.e > 0).mean()),
                             late_gt10_share=float((d.e > 10).mean())))
        fam = []
        for a, b_ in EOL_PAIRS:
            if a in ens and b_ in ens:
                r = paired(ens[a][0], ens[b_][0], seeds_a=ens[a][1], seeds_b=ens[b_][1], sel=sel)
                rb = paired(ens[a][0], ens[b_][0], stat=lambda d: float(d.e.mean()), sel=sel)
                fam.append(dict(setting=st, comparison=f"{a} - {b_}", n_engines=r["n_units"], dRMSE=r["delta"],
                                dRMSE_ci95_lo=r["ci95_lo"], dRMSE_ci95_hi=r["ci95_hi"],
                                dRMSE_per_seed_mean=r.get("per_seed_mean"), dRMSE_per_seed_sd=r.get("per_seed_sd"),
                                dbias=rb["delta"], dbias_ci95_lo=rb["ci95_lo"], dbias_ci95_hi=rb["ci95_hi"],
                                wilcoxon_abs_p=r["wilcoxon_abs_p"], wilcoxon_signed_p=r["wilcoxon_signed_p"]))
        if fam:
            F = pd.DataFrame(fam)
            for c in ("wilcoxon_abs_p", "wilcoxon_signed_p"):
                ok = F[c].notna()
                F.loc[ok, c.replace("_p", "_holm")] = holm(F.loc[ok, c].values)
            prs.append(F)
    T = pd.DataFrame(rows)
    T.to_csv(f"{out}/B_near_eol.csv", index=False)
    Pp = pd.concat(prs, ignore_index=True) if prs else pd.DataFrame()
    Pp.to_csv(f"{out}/B_near_eol_paired.csv", index=False)
    return T, Pp


# ----------------------------------------------------------------------------- D CORAL + C lambda sweep (RMSE)
def part_cd_rmse(res, out):
    rows = []
    for st in CMAPSS_SETTINGS:
        ens = {}
        cands = ["gru_mt", "dann_l0", "dann", "coral"] + [f"dann_const{t}" for t in ("0p1", "0p3", "1p0", "3p0")]
        for m in cands:
            ex, mm = model_exp(st, m)
            e, P = ensemble(res, ex, mm)
            if e is not None:
                ens[m] = (e, P)
        fam = []
        for m in cands:
            if m not in ens or m in ("gru_mt", "dann_l0"):
                continue
            e = ens[m][0].assign(e=lambda x: x.pred - x.target)
            bt = unit_boot(e, lambda x: rmse(x.e))
            ps = [rmse(p.pred - p.target) for p in ens[m][1]]
            row = dict(setting=st, model=m, n_seeds=len(ps), RMSE=rmse(e.e), ci95_lo=np.percentile(bt, 2.5),
                       ci95_hi=np.percentile(bt, 97.5), seed_mean=np.mean(ps), seed_sd=np.std(ps, ddof=1))
            for ref in ("gru_mt", "dann_l0", "dann"):
                if ref in ens and ref != m:
                    r = paired(ens[m][0], ens[ref][0], seeds_a=ens[m][1], seeds_b=ens[ref][1])
                    row.update({f"d_vs_{ref}": r["delta"], f"d_vs_{ref}_ci95": f"[{r['ci95_lo']:.2f}, {r['ci95_hi']:.2f}]",
                                f"d_vs_{ref}_ci90": f"[{r['ci90_lo']:.2f}, {r['ci90_hi']:.2f}]",
                                f"p_vs_{ref}": r["wilcoxon_abs_p"],
                                f"seed_d_vs_{ref}": f"{r['per_seed_mean']:.2f} +- {r['per_seed_sd']:.2f}"})
                    if ref == "gru_mt":
                        row["tost_equivalent_vs_gru_mt"] = bool(r["ci90_lo"] > -MARGIN and r["ci90_hi"] < MARGIN)
            fam.append(row)
        if fam:
            F = pd.DataFrame(fam)
            pc = [c for c in F.columns if c.startswith("p_vs_")]
            # Holm across all comparisons of this setting's extended family
            flat = [(i, c) for i in F.index for c in pc if pd.notna(F.loc[i, c])]
            if flat:
                adj = holm([F.loc[i, c] for i, c in flat])
                for (i, c), a in zip(flat, adj):
                    F.loc[i, c.replace("p_vs_", "holm_vs_")] = a
            rows.append(F)
    T = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    T.to_csv(f"{out}/CD_coral_and_lambda_sweep.csv", index=False)
    return T


# ----------------------------------------------------------------------------- C probe
PROBE_SETTINGS = ["within_cmapss", "cross_FD001_to_FD003", "cross_FD003_to_FD001", "cross_condition_FD001_to_FD002",
                  "cross_condition_FD003_to_FD004", "cross_condition_FD001_to_FD002_globalnorm",
                  "cross_machine_adapters", "cross_machine_union_median"]
PROBE_MODELS = ["gru_mt", "dann_l0", "dann", "coral", "dann_const0p1", "dann_const0p3", "dann_const1p0", "dann_const3p0"]


def _data_key(cfg):
    drop = {"name", "models", "lambda_max", "lambda_schedule", "loss_weights", "model", "smoke", "seed"}
    return json.dumps({k: v for k, v in cfg.items() if k not in drop}, sort_keys=True, default=str) + f"|{cfg['seed']}"


def probe_scores(Z, y, groups, seed=0):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.model_selection import GroupKFold
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    k = min(5, len(np.unique(groups)))
    res = {}
    for name, mk in (("linear", lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))),
                     ("mlp", lambda: make_pipeline(StandardScaler(), MLPClassifier((64,), max_iter=400, early_stopping=True,
                                                                                   random_state=seed)))):
        pred = np.empty_like(y)
        for tr, te in GroupKFold(k).split(Z, y, groups):
            if len(np.unique(y[tr])) < 2:
                pred[te] = np.unique(y[tr])[0]
                continue
            pred[te] = mk().fit(Z[tr], y[tr]).predict(Z[te])
        res[name] = float(balanced_accuracy_score(y, pred))
    return res


def part_c_probe(res, out, per_domain=1500, settings=None):
    from pmda.inference import load_run  # noqa: F401  (import check)
    from pmda.models import build_model
    from pmda.prep import Preprocessor
    from pmda.run import prepare
    from pmda.train import _arrays, model_inputs
    cache, rows = {}, []
    for st in settings or PROBE_SETTINGS:
        jobs = []
        for m in PROBE_MODELS:
            ex, mm = model_exp(st, m)
            jobs += [(s, m, d) for s, d in seed_dirs(res, ex, mm).items()]
        for s, m, d in sorted(jobs):
            if True:
                cfg = json.load(open(os.path.join(d, "config_resolved.json")))
                spec = json.load(open(os.path.join(d, "model_spec.json")))
                key = _data_key(cfg)
                if key not in cache:
                    pre = Preprocessor.from_json(os.path.join(d, "preprocessor.json"))
                    prep = prepare(cfg, cfg["seed"], cfg.get("fold"), pre=pre)
                    W = prep["W"]
                    parts = [W["val"], W.get("test_all", W["test"])]
                    X = np.concatenate([p[0] for p in parts]); M = pd.concat([p[1] for p in parts], ignore_index=True)
                    rng = np.random.RandomState(0)
                    ix = np.concatenate([rng.choice(np.where(M.domain_id.values == k)[0],
                                                    min(per_domain, int((M.domain_id.values == k).sum())), replace=False)
                                         for k in np.unique(M.domain_id.values)])
                    Xs, Ms = X[ix], M.iloc[ix].reset_index(drop=True)
                    y, g = Ms.domain_id.values.astype(int), Ms.unit.astype(str).values
                    raw = np.hstack([Xs[:, -1, :], Xs.mean(1)])
                    rp = probe_scores(raw, y, g)
                    rows.append(dict(setting=st, model="input (raw window)", seed=s, n=len(y), n_domains=len(np.unique(y)),
                                     probe_linear_bal_acc=rp["linear"], probe_mlp_bal_acc=rp["mlp"]))
                    cache = {key: (Xs, Ms, prep["adapters"], y, g)}   # keep one entry: memory
                Xs, Ms, adapters, y, g = cache[key]
                model = build_model(spec["kind"], spec["T"], spec["F"], spec["n_domains"], spec["adapters"])
                model.load_weights(os.path.join(d, "model.weights.h5"))
                Z = model.predict(model_inputs(model, _arrays(Xs, Ms, adapters)), batch_size=1024, verbose=0)["feature"]
                r = probe_scores(Z, y, g)
                rows.append(dict(setting=st, model=m, seed=s, n=len(y), n_domains=len(np.unique(y)),
                                 probe_linear_bal_acc=r["linear"], probe_mlp_bal_acc=r["mlp"]))
                print("probe", st, m, s, r, flush=True)
    T = pd.DataFrame(rows).drop_duplicates(["setting", "model", "seed"])
    T.to_csv(f"{out}/C_probe_per_seed.csv", index=False)
    S = T.groupby(["setting", "model"]).agg(n_seeds=("seed", "nunique"),
                                            linear_mean=("probe_linear_bal_acc", "mean"), linear_sd=("probe_linear_bal_acc", "std"),
                                            mlp_mean=("probe_mlp_bal_acc", "mean"), mlp_sd=("probe_mlp_bal_acc", "std")).reset_index()
    S.to_csv(f"{out}/C_probe_summary.csv", index=False)
    # paired (by seed) differences vs dann_l0
    pr = []
    for st in T.setting.unique():
        base = T[(T.setting == st) & (T.model == "dann_l0")].set_index("seed")
        for m in T[T.setting == st].model.unique():
            if m in ("dann_l0", "input (raw window)"):
                continue
            x = T[(T.setting == st) & (T.model == m)].set_index("seed")
            common = sorted(set(base.index) & set(x.index))
            if len(common) < 2:
                continue
            for c in ("probe_linear_bal_acc", "probe_mlp_bal_acc"):
                dd = x.loc[common, c].values - base.loc[common, c].values
                pr.append(dict(setting=st, model=m, probe=c, n_seeds=len(common), delta_vs_dann_l0_mean=dd.mean(),
                               delta_sd=dd.std(ddof=1), cohen_dz=dd.mean() / dd.std(ddof=1) if dd.std(ddof=1) > 0 else np.nan))
    pd.DataFrame(pr).to_csv(f"{out}/C_probe_paired_vs_dann_l0.csv", index=False)
    return S


# ----------------------------------------------------------------------------- E error profile
def part_e(res, out):
    rows = []
    bins = [(0, 30), (31, 60), (61, 90), (91, 125)]
    for st in CMAPSS_SETTINGS:
        for m in ["gru", "lstm", "gru_mt", "dann_l0", "dann", "coral"]:
            ex, mm = model_exp(st, m)
            e, _ = ensemble(res, ex, mm)
            if e is None:
                continue
            e["e"] = e.pred - e.target
            for lo, hi in bins:
                d = e[(e.target >= lo) & (e.target <= hi)]
                if not len(d):
                    continue
                bt = unit_boot(d, lambda x: float(x.e.mean()), b=1000)
                rows.append(dict(setting=st, model=m, bin=f"{lo}-{hi}", n_engines=len(d), mean_signed_error=float(d.e.mean()),
                                 ci95_lo=np.percentile(bt, 2.5), ci95_hi=np.percentile(bt, 97.5), RMSE=rmse(d.e)))
    pd.DataFrame(rows).to_csv(f"{out}/E_error_by_rul_bin.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results"); ap.add_argument("--out", default="reports/extra")
    ap.add_argument("--skip-probe", action="store_true")
    ap.add_argument("--probe-settings", nargs="*")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    for name, fn in (("A", part_a), ("B", part_b), ("CD", part_cd_rmse), ("E", part_e)):
        try:
            fn(a.results, a.out); print("done", name, flush=True)
        except Exception as ex:  # report, never hide
            print(f"PART {name} FAILED: {type(ex).__name__}: {ex}", flush=True)
    if not a.skip_probe:
        try:
            part_c_probe(a.results, a.out, settings=a.probe_settings); print("done C probe", flush=True)
        except Exception as ex:
            print(f"PART C probe FAILED: {type(ex).__name__}: {ex}", flush=True)


if __name__ == "__main__":
    main()
