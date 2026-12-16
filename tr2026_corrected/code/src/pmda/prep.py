"""Unit-level splitting, train-only preprocessing and window generation.

Order enforced by the pipeline:  split units  ->  fit Preprocessor on training rows  ->  transform
-> generate windows inside each unit. Windows therefore never cross a unit boundary and no window of
a test unit can share a time step with a training window.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd


# --------------------------------------------------------------------------- splitting
def split_units(units, fractions: dict, seed: int) -> dict:
    """Assign whole units to named sets. `fractions` e.g. {'val': .2, 'train': .8}; the last key
    receives the remainder. Returns {set_name: sorted list of unit ids}."""
    units = np.array(sorted(set(units)))
    rng = np.random.RandomState(seed)
    rng.shuffle(units)
    out, start, names = {}, 0, list(fractions)
    for i, name in enumerate(names):
        n = len(units) - start if i == len(names) - 1 else int(round(fractions[name] * len(units)))
        out[name] = sorted(units[start:start + n].tolist())
        start += n
    return out


def assert_disjoint(split: dict):
    seen = {}
    for name, us in split.items():
        for u in us:
            if u in seen:
                raise AssertionError(f"unit {u} in both {seen[u]} and {name}")
            seen[u] = name


def split_table(split: dict) -> pd.DataFrame:
    return pd.DataFrame([(u, s) for s, us in split.items() for u in us], columns=["unit", "set"])


# --------------------------------------------------------------------------- preprocessing
class Preprocessor:
    """Variance filter, percentile clipping, median imputation and z-scoring, each fitted ONLY on
    the rows passed to fit() (training units). Optionally per-domain statistics, so that each asset
    is standardised with its own training data (no cross-asset statistics)."""

    def __init__(self, features, clip_q=(0.005, 0.995), min_std=1e-8, per_domain=True, keep_rule="all",
                 group_col="domain"):
        """keep_rule 'all': keep a feature only if it varies in every domain's training data
        (homogeneous feature space); 'any': keep if it varies in at least one domain (adapter slots)."""
        self.features = list(features)
        self.clip_q, self.min_std, self.per_domain, self.keep_rule = clip_q, min_std, per_domain, keep_rule
        # group_col: column whose groups get their own statistics ('domain'; or 'norm_group' =
        # domain x operating condition for multi-condition C-MAPSS subsets)
        self.group_col = group_col
        self.stats, self.kept, self.fitted_units = {}, None, []

    def _key(self, d):
        return d if self.per_domain else "__all__"

    def fit(self, df: pd.DataFrame):
        self.fitted_units = sorted(df.unit.unique().tolist())
        groups = df.groupby(self.group_col) if self.per_domain else [("__all__", df)]
        keep = None
        for dom, g in groups:
            x = g[self.features].astype(float)
            lo, hi = x.quantile(self.clip_q[0]), x.quantile(self.clip_q[1])
            xc = x.clip(lo, hi, axis=1)
            med = xc.median()
            mu, sd = xc.fillna(med).mean(), xc.fillna(med).std()
            k = sd > self.min_std
            keep = k if keep is None else ((keep & k) if self.keep_rule == "all" else (keep | k))
            self.stats[dom] = dict(lo=lo.to_dict(), hi=hi.to_dict(), med=med.to_dict(),
                                   mu=mu.to_dict(), sd=sd.to_dict())
        self.kept = [f for f in self.features if bool(keep[f])]
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out[self.kept] = out[self.kept].astype(float)
        gc = self.group_col
        doms = out[gc].unique() if self.per_domain else ["__all__"]
        for dom in doms:
            m = (out[gc] == dom) if self.per_domain else np.ones(len(out), bool)
            if self._key(dom) not in self.stats:
                raise KeyError(f"no training statistics for domain {dom}")
            s = self.stats[self._key(dom)]
            for f in self.kept:
                v = out.loc[m, f].astype(float).clip(s["lo"][f], s["hi"][f]).fillna(s["med"][f])
                sd = s["sd"][f] if s["sd"][f] > self.min_std else 1.0   # constant in this domain -> 0
                out.loc[m, f] = (v - s["mu"][f]) / sd
        return out

    def to_json(self, path):
        json.dump(dict(features=self.features, kept=self.kept, clip_q=self.clip_q, min_std=self.min_std,
                       per_domain=self.per_domain, keep_rule=self.keep_rule, group_col=self.group_col, stats=self.stats, fitted_units=self.fitted_units),
                  open(path, "w"), indent=1)

    @classmethod
    def from_json(cls, path):
        d = json.load(open(path))
        p = cls(d["features"], tuple(d["clip_q"]), d["min_std"], d["per_domain"], d.get("keep_rule", "all"),
                d.get("group_col", "domain"))
        p.kept, p.stats, p.fitted_units = d["kept"], d["stats"], d["fitted_units"]
        return p


# --------------------------------------------------------------------------- windows
def make_windows(df: pd.DataFrame, features, window: int, stride: int = 1, last_only=False,
                 pad_short=True, rul_cap: float | None = None, domain_index: dict | None = None,
                 target: str = "rul"):
    """Windows inside each unit, ordered by t. Target = value at the window's last step.
    Masks: mask_y = 1 only where genuine ground truth exists (never a filled placeholder)."""
    X, meta = [], []
    for unit, g in df.groupby("unit", sort=True):
        g = g.sort_values("t")
        if not np.all(np.diff(g.t.values) > 0):
            raise AssertionError(f"non-increasing time in unit {unit}")
        a = g[features].values.astype(np.float32)
        if len(a) < window:
            if not pad_short:
                continue
            a = np.vstack([np.repeat(a[:1], window - len(a), 0), a])
            g = pd.concat([g.iloc[[0]].iloc[[0] * (window - len(g))], g])
        ends = [len(a)] if last_only else list(range(window, len(a) + 1, stride))
        for e in ends:
            X.append(a[e - window:e])
            r = g.iloc[e - 1]
            meta.append(dict(unit=unit, domain=r.domain, t_end=float(r.t), t_start=float(g.iloc[e - window].t),
                             rul=r.rul, life_frac=r.life_frac, health=r.get("health", np.nan),
                             y_raw=r.get(target, np.nan)))
    M = pd.DataFrame(meta)
    y = M.y_raw.astype(float).values
    # mask_y = 1 only where genuine ground truth exists for the configured target (never a placeholder)
    M["mask_y"] = np.isfinite(y).astype(np.float32)
    M["y"] = np.where(np.isfinite(y), np.minimum(y, rul_cap) if (rul_cap and target == "rul") else y, np.nan)
    M["mask_health"] = np.isfinite(M.health.astype(float)).astype(np.float32)
    if domain_index is not None:
        M["domain_id"] = M.domain.map(domain_index).astype(int)
    return np.asarray(X, np.float32), M
