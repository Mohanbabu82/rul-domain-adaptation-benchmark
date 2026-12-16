"""Reliability-oriented metrics. All functions take arrays of genuine targets only."""
from __future__ import annotations

import numpy as np
import pandas as pd


def regression(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    e = p - y
    ss = ((y - y.mean()) ** 2).sum()
    return dict(n=int(len(y)), MAE=float(np.abs(e).mean()), RMSE=float(np.sqrt((e ** 2).mean())),
                R2=float(1 - (e ** 2).sum() / ss) if ss > 0 else float("nan"),
                bias=float(e.mean()))


def phm08_score(y, p):
    """d = predicted - true. Late predictions (d>0) are penalised more (a1=13 early, a2=10 late)."""
    d = np.asarray(p, float) - np.asarray(y, float)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13.0) - 1, np.exp(d / 10.0) - 1)))


def direction(y, p, late_tol=10.0):
    d = np.asarray(p, float) - np.asarray(y, float)
    return dict(over_pred_share=float((d > 0).mean()), late_gt_tol_share=float((d > late_tol).mean()),
                under_pred_share=float((d < 0).mean()))


def near_eol(y, p, thr=30.0):
    y, p = np.asarray(y, float), np.asarray(p, float)
    m = y <= thr
    if not m.any():
        return {}
    r = regression(y[m], p[m])
    r.update({f"{k}": v for k, v in direction(y[m], p[m]).items()})
    return {f"eol{int(thr)}_{k}": v for k, v in r.items()}


def classification(y, proba, n_classes=3, bins=15):
    y = np.asarray(y, int)
    pred = proba.argmax(1)
    rec, f1 = [], []
    for c in range(n_classes):
        tp = ((pred == c) & (y == c)).sum(); fn = ((pred != c) & (y == c)).sum(); fp = ((pred == c) & (y != c)).sum()
        r = tp / (tp + fn) if tp + fn else np.nan; pr = tp / (tp + fp) if tp + fp else np.nan
        rec.append(r); f1.append(2 * pr * r / (pr + r) if (pr + r) and np.isfinite(pr) and np.isfinite(r) else np.nan)
    conf = proba.max(1); correct = (pred == y).astype(float)
    edges = np.linspace(0, 1, bins + 1); ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    onehot = np.eye(n_classes)[y]
    return dict(acc=float(correct.mean()), macro_f1=float(np.nanmean(f1)),
                recall_healthy=float(rec[0]), recall_degraded=float(rec[1]), recall_critical=float(rec[2]),
                ece=float(ece), brier=float(((proba - onehot) ** 2).sum(1).mean()),
                confusion=pd.crosstab(pd.Series(y, name="true"), pd.Series(pred, name="pred")).to_dict())


def alpha_lambda(traj: pd.DataFrame, alpha=0.2, lambdas=(0.25, 0.5, 0.75)):
    """traj: rows of run-to-failure units with columns unit, t, true (uncapped RUL), pred.
    At time t_lambda = t0 + lambda*(EOL - t0) the prediction must be within +-alpha*true RUL."""
    out = {}
    for lam in lambdas:
        ok = []
        for _, g in traj.groupby("unit"):
            g = g.sort_values("t"); t0, eol = g.t.iloc[0], g.t.iloc[-1] + g.true.iloc[-1]
            r = g.iloc[(g.t - (t0 + lam * (eol - t0))).abs().argmin()]
            ok.append(abs(r.pred - r.true) <= alpha * r.true)
        out[f"alpha_lambda_{lam}"] = float(np.mean(ok))
    return out


def prognostic_horizon(traj: pd.DataFrame, alpha=0.05):
    """Saxena et al.: PH = EOL - first time after which every prediction stays within
    +-alpha*EOL of the true RUL. Returns mean PH (cycles) and share of units that ever enter."""
    ph = []
    for _, g in traj.groupby("unit"):
        g = g.sort_values("t"); eol = g.t.iloc[-1] + g.true.iloc[-1]
        inside = (np.abs(g.pred - g.true) <= alpha * eol).values
        tail_ok = np.flip(np.cumprod(np.flip(inside)))       # True from the point after which all are inside
        idx = np.argmax(tail_ok) if tail_ok.any() else None
        ph.append(eol - g.t.iloc[idx] if idx is not None and tail_ok[idx] else 0.0)
    return dict(prognostic_horizon_mean=float(np.mean(ph)), ph_unit_share=float(np.mean(np.array(ph) > 0)))


def cluster_bootstrap(df: pd.DataFrame, unit_col, fn, B=2000, seed=0):
    """95% CI of fn(df_resampled) resampling whole units (engines/bearings) with replacement."""
    rng = np.random.RandomState(seed)
    units = df[unit_col].unique()
    idx = {u: np.where(df[unit_col].values == u)[0] for u in units}
    vals = []
    for _ in range(B):
        s = rng.choice(units, len(units))
        vals.append(fn(df.iloc[np.concatenate([idx[u] for u in s])]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def interval_coverage(y, lo, hi):
    y = np.asarray(y, float)
    return dict(picp=float(((y >= lo) & (y <= hi)).mean()), mpiw=float(np.mean(hi - lo)))
