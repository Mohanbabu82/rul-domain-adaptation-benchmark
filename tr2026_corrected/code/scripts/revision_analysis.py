"""Revision analyses (peer-review issues R2-01, R2-02, R2-08, with R2-04/R2-05 statistics).

  PYTHONPATH=src python scripts/revision_analysis.py --results RESULTS --out OUT

Reads the seed predictions of the original runs (v2 + extended) and of the revision runs, all on identical
test keys, and writes:
  R1_srcnorm_models.csv     RMSE of each model with source-only vs per-domain (target-statistics) preprocessing
  R1_srcnorm_contrasts.csv  model contrasts inside the source-only arm
  R2_ablation_controls.csv  one-factor contrasts: architecture, health loss, sampler, domain head, reversal (all + RUL<=30)
  R2_near_eol_models.csv    RMSE and bias at true RUL<=30 for every model incl. the controls
  R3_newpairs_models.csv    RMSE of every model on the four additional transfers
  R3_newpairs_contrasts.csv contrasts and TOST on the additional transfers
Statistics for every paired contrast: ensemble delta; 95/90 % engine bootstrap CI (B=2000); 90 % two-level
(seed x engine) bootstrap CI; bootstrap p for delta RMSE (primary); Wilcoxon on per-engine |error| (secondary);
Holm within each file x setting; TOST class with margin 2 cycles on both CIs.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from extra_analysis import ensemble, holm, paired, rmse, unit_boot  # noqa: E402

B = 2000
MARGIN = 2.0
ORIG = ["cross_FD001_to_FD003", "cross_FD003_to_FD001", "cross_condition_FD001_to_FD002", "cross_condition_FD003_to_FD004"]
ALL5 = ["within_cmapss"] + ORIG
NEW = ["cross_condition_FD002_to_FD001", "cross_condition_FD004_to_FD003", "cross_condition_FD002_to_FD004",
       "cross_condition_FD004_to_FD002"]


def get(res, exp, model):
    try:
        e, P = ensemble(res, exp, model)
    except Exception as ex:  # noqa: BLE001
        print("skip", exp, model, ex)
        return None
    return None if e is None else (e, P)


def hier_ci(Pa, Pb, sel=None, b=B, seed=1):
    """90 % CI of delta RMSE of the seed ensembles, resampling seeds (jointly, paired by seed) and engines."""
    key = ["unit", "t_end", "target"]
    A = [p[key + ["pred"]] for p in Pa]
    Bq = [p[key + ["pred"]] for p in Pb]
    base = A[0][key]
    for p in A + Bq:
        if len(p) != len(base) or not (p.unit.values == base.unit.values).all():
            raise RuntimeError("hier_ci: key mismatch")
    y = base.target.values
    keep = np.ones(len(y), bool) if sel is None else sel(base).values
    Ma = np.array([p.pred.values for p in A])[:, keep]
    Mb = np.array([p.pred.values for p in Bq])[:, keep]
    y, units = y[keep], base.unit.values[keep]
    S = min(len(Ma), len(Mb))
    Ma, Mb = Ma[:S], Mb[:S]
    uu = np.unique(units)
    idx = {u: np.where(units == u)[0] for u in uu}
    rng = np.random.RandomState(seed)
    out = []
    for _ in range(b):
        ss = rng.randint(0, S, S)
        rows = np.concatenate([idx[u] for u in rng.choice(uu, len(uu), replace=True)])
        ea = Ma[ss][:, rows].mean(0) - y[rows]
        eb = Mb[ss][:, rows].mean(0) - y[rows]
        out.append(rmse(ea) - rmse(eb))
    return float(np.percentile(out, 5)), float(np.percentile(out, 95))


def tost_class(lo, hi, m=MARGIN):
    if lo > -m and hi < m:
        return "equivalent" + (" (differs from 0)" if lo > 0 or hi < 0 else "")
    if hi < -m or lo > m:
        return "beyond margin"
    if lo > 0 or hi < 0:
        return "differs, not shown beyond margin"
    return "inconclusive"


def contrast(res_a, res_b, label, setting, sel=None, sel_name="all"):
    (ea, Pa), (eb, Pb) = res_a, res_b
    r = paired(ea, eb, seeds_a=Pa, seeds_b=Pb, sel=sel)
    m = ea.merge(eb, on=["unit", "t_end", "target"], suffixes=("_a", "_b"))
    if sel is not None:
        m = m[sel(m)]
    m = m.assign(e=0.0)
    bt = unit_boot(m, lambda d: rmse(d.pred_a - d.target) - rmse(d.pred_b - d.target), b=B, seed=2)
    p_boot = float(min(1.0, 2 * min((bt <= 0).mean(), (bt >= 0).mean()) + 1.0 / B))
    hlo, hhi = hier_ci(Pa, Pb, sel=sel)
    bias = float((m.pred_a - m.target).mean() - (m.pred_b - m.target).mean())
    return dict(setting=setting, subset=sel_name, contrast=label, n_units=r["n_units"], dRMSE=r["delta"],
                ci95=f"[{r['ci95_lo']:.2f}, {r['ci95_hi']:.2f}]", ci90=f"[{r['ci90_lo']:.2f}, {r['ci90_hi']:.2f}]",
                ci90_hier=f"[{hlo:.2f}, {hhi:.2f}]", tost_engine=tost_class(r["ci90_lo"], r["ci90_hi"]),
                tost_hier=tost_class(hlo, hhi), p_boot=p_boot, p_wilcoxon=r["wilcoxon_abs_p"], dbias=bias,
                seed_delta=f"{r.get('per_seed_mean', np.nan):.2f} +- {r.get('per_seed_sd', np.nan):.2f}")


def model_row(rr, setting, model, arm):
    e, P = rr
    e = e.assign(e=lambda x: x.pred - x.target)
    bt = unit_boot(e, lambda x: rmse(x.e))
    ps = [rmse(p.pred - p.target) for p in P]
    eol = e[e.target <= 30]
    return dict(setting=setting, arm=arm, model=model, n_seeds=len(P), n_units=int(e.unit.nunique()), RMSE=rmse(e.e),
                ci95=f"[{np.percentile(bt, 2.5):.2f}, {np.percentile(bt, 97.5):.2f}]",
                seed_mean=float(np.mean(ps)), seed_sd=float(np.std(ps, ddof=1)) if len(ps) > 1 else np.nan,
                n_eol30=int(eol.unit.nunique()), RMSE_eol30=rmse(eol.e) if len(eol) else np.nan,
                bias_eol30=float(eol.e.mean()) if len(eol) else np.nan, over_pred_share=float((e.e > 0).mean()))


def add_holm(T):
    if T.empty:
        return T
    T = T.copy()
    for (st, sub), g in T.groupby(["setting", "subset"]):
        for col in ("p_boot", "p_wilcoxon"):
            ok = g[col].notna()
            if ok.any():
                T.loc[g.index[ok], col + "_holm"] = holm(g.loc[ok, col].tolist())
    return T


EOL = (lambda d: d.target <= 30, "rul_le30")


def part_r1(res, out):
    rows, cons = [], []
    for st in ORIG:
        src = st + "_srcnorm"
        R = {}
        for m in ["const", "ridge", "gru", "gru_mt", "dann_l0", "dann"]:
            a, b = get(res, st, m), get(res, src, m)
            if b is not None:
                rows.append(model_row(b, st, m, "source statistics"))
                R[m] = b
            if a is not None:
                rows.append(model_row(a, st, m, "per-domain (target) statistics"))
            if a is not None and b is not None:
                cons.append(contrast(b, a, f"{m}: source-only - per-domain", st))
        for a_, b_ in [("dann", "gru_mt"), ("dann", "dann_l0"), ("gru_mt", "gru"), ("dann_l0", "gru_mt"), ("gru", "ridge")]:
            if a_ in R and b_ in R:
                cons.append(contrast(R[a_], R[b_], f"[source-only] {a_} - {b_}", st))
    pd.DataFrame(rows).to_csv(f"{out}/R1_srcnorm_models.csv", index=False)
    add_holm(pd.DataFrame(cons)).to_csv(f"{out}/R1_srcnorm_contrasts.csv", index=False)


def part_r2(res, out):
    cons, rows = [], []
    for st in ALL5:
        R = {}
        for m in ["gru", "lstm", "gru_mt", "dann_l0", "dann"]:
            r = get(res, st, m)
            if r is not None:
                R[m] = r
        c = get(res, st + "_coral", "coral")
        if c is not None:
            R["coral"] = c
        for m in ["gru_mt_noh", "gru_mt_bal"]:
            r = get(res, st + "_ablctrl", m)
            if r is not None:
                R[m] = r
        for m, rr in R.items():
            rows.append(model_row(rr, st, m, "main protocol"))
        pairs = [("gru_mt_noh", "gru", "architecture (MT network, no health loss) - GRU"),
                 ("gru_mt", "gru_mt_noh", "health loss (GRU-MT - same network without it)"),
                 ("gru_mt_bal", "gru_mt", "DANN sampler + target windows (no domain head)"),
                 ("dann_l0", "gru_mt_bal", "domain head without reversal (same sampler)"),
                 ("dann", "dann_l0", "gradient reversal"),
                 ("gru_mt", "gru", "old contrast: GRU-MT - GRU (confounded)"),
                 ("dann_l0", "gru_mt", "old contrast: lambda0 - GRU-MT (confounded)")]
        for a_, b_, lab in pairs:
            if a_ in R and b_ in R:
                cons.append(contrast(R[a_], R[b_], lab, st))
                cons.append(contrast(R[a_], R[b_], lab, st, sel=EOL[0], sel_name=EOL[1]))
    add_holm(pd.DataFrame(cons)).to_csv(f"{out}/R2_ablation_controls.csv", index=False)
    pd.DataFrame(rows).to_csv(f"{out}/R2_near_eol_models.csv", index=False)


def part_r3(res, out):
    rows, cons = [], []
    for st in NEW:
        R = {}
        for m in ["const", "ridge", "gru", "lstm", "gru_mt", "dann_l0", "dann"]:
            r = get(res, st, m)
            if r is not None:
                R[m] = r
        c = get(res, st + "_coral", "coral")
        if c is not None:
            R["coral"] = c
        for m, rr in R.items():
            rows.append(model_row(rr, st, m, "main protocol"))
        for a_, b_ in [("dann", "gru_mt"), ("coral", "gru_mt"), ("dann", "dann_l0"), ("gru_mt", "gru"),
                       ("dann", "gru"), ("dann", "lstm"), ("dann", "ridge"), ("coral", "dann")]:
            if a_ in R and b_ in R:
                cons.append(contrast(R[a_], R[b_], f"{a_} - {b_}", st))
        for a_, b_ in [("dann", "gru_mt"), ("dann", "dann_l0"), ("gru_mt", "gru")]:
            if a_ in R and b_ in R:
                cons.append(contrast(R[a_], R[b_], f"{a_} - {b_}", st, sel=EOL[0], sel_name=EOL[1]))
    pd.DataFrame(rows).to_csv(f"{out}/R3_newpairs_models.csv", index=False)
    add_holm(pd.DataFrame(cons)).to_csv(f"{out}/R3_newpairs_contrasts.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--parts", nargs="*", default=["r1", "r2", "r3"])
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for p in a.parts:
        try:
            {"r1": part_r1, "r2": part_r2, "r3": part_r3}[p](a.results, a.out)
            print("done", p, flush=True)
        except Exception as ex:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            print("FAILED", p, ex, flush=True)


if __name__ == "__main__":
    main()
