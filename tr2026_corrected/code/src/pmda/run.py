"""Config-driven experiment runner.

  python -m pmda.run --config configs/within_cmapss.yaml --model dann --seed 0 [--fold FOLD] [--smoke]

Writes results/<experiment>/<fold>/<model>/seed<k>/ :
  config_resolved.json, split_units.csv, preprocessor.json, model.weights.h5, model_spec.json,
  history.csv, predictions_test.csv, predictions_traj.csv (if any), metrics.json, env.json
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys

import numpy as np
import pandas as pd
import yaml

from . import data as D
from . import metrics as MET
from .prep import Preprocessor, assert_disjoint, make_windows, split_table, split_units

FIXED_HOLDOUT_SEED = 12345     # final test / trajectory hold-out units never change with the seed
DEEP = ("gru", "lstm", "gru_mt", "dann", "dann_l0", "mlp_mt", "coral", "gru_mt_noh", "gru_mt_bal", "vae_mmd")
USES_TARGET = ("dann", "dann_l0", "coral", "gru_mt_bal", "vae_mmd")   # models that see unlabelled target windows in training
TRANSDUCTIVE = ("ims_lobo", "cross_machine")   # target units are unlabelled training inputs AND test units


# --------------------------------------------------------------------------- data assembly
def _paths(cfg):
    p = cfg["paths"]
    return {k: os.path.expandvars(os.path.expanduser(v)) for k, v in p.items()}


def build_cmapss(cfg, subsets):
    P = _paths(cfg)
    df = pd.concat([D.load_cmapss(P["cmapss_root"], s) for s in subsets], ignore_index=True)
    df["health"] = D.cmapss_health_stage(df.rul)
    return df, D.CMAPSS_FEATURES


def assemble(cfg, seed, fold=None):
    """Returns dict with the long tables for each role, the feature list(s) and the split table."""
    lvl = cfg["level"]
    va = cfg["split"]["val_frac"]
    roles, split = {}, {}
    if lvl in ("within_domain", "cross_asset"):
        subs = cfg["subsets"] if lvl == "within_domain" else [cfg["source"], cfg["target_domain"]]
        df, feats = build_cmapss(cfg, subs)
        labelled = cfg["subsets"] if lvl == "within_domain" else [cfg["source"]]
        parts = []
        for s in labelled:
            tr_units = df[(df.domain == f"cmapss_{s}") & (df.partition == "train")].unit.unique()
            h = split_units(tr_units, {"traj_holdout": cfg["split"]["traj_holdout"] / len(tr_units), "rest": 1}, FIXED_HOLDOUT_SEED)
            v = split_units(h["rest"], {"val": va, "train": 1}, seed)
            parts.append(dict(train=v["train"], val=v["val"], traj_holdout=h["traj_holdout"]))
            test_subs = [s] if lvl == "within_domain" else []
            for t in test_subs:
                parts.append(dict(test=sorted(df[(df.domain == f"cmapss_{t}") & (df.partition == "test")].unit.unique())))
        if lvl == "cross_asset":
            t = cfg["target_domain"]
            parts.append(dict(target_unlabelled=sorted(df[(df.domain == f"cmapss_{t}") & (df.partition == "train")].unit.unique()),
                              test=sorted(df[(df.domain == f"cmapss_{t}") & (df.partition == "test")].unit.unique())))
        for p in parts:
            for k, us in p.items():
                split.setdefault(k, []).extend(us)
        return df, feats, split, None
    if lvl == "leakage":
        # RQ1 control: the SAME run-to-failure engines evaluated under two split protocols.
        #  split_mode=unit   : whole engines assigned to train/val/test (test engines fixed across seeds)
        #  split_mode=window : windows of all engines assigned at random (test windows fixed across seeds),
        #                      reproducing the random-window protocol of the original study
        df, feats = build_cmapss(cfg, cfg["subsets"])
        df = df[df.partition == "train"].copy()
        units = sorted(df.unit.unique())
        if cfg["split_mode"] == "unit":
            h = split_units(units, {"test": cfg["split"]["test_frac"], "rest": 1}, FIXED_HOLDOUT_SEED)
            v = split_units(h["rest"], {"val": va, "train": 1}, seed)
            split = dict(train=v["train"], val=v["val"], test=h["test"])
        elif cfg["split_mode"] == "window":
            split = dict(train=units)                          # windows are divided in windows_for()
        else:
            raise ValueError(cfg["split_mode"])
        return df, feats, split, None
    if lvl == "ims_lobo":
        P = _paths(cfg)
        df = D.load_ims(P["ims_features"])
        df["health"] = D.ims_health_stage(df)
        tgt = fold
        ttest = D.IMS_BEARINGS[tgt][0]
        src = df[df.unit.map(lambda u: D.IMS_BEARINGS[u][0] != ttest)]
        src_failed = sorted(src[src.failed].unit.unique())
        val = [src_failed[seed % len(src_failed)]] if len(src_failed) > 1 else []
        split = dict(train=sorted(set(src.unit.unique()) - set(val)), val=val,
                     target_unlabelled=[tgt], test=[tgt])
        return df, D.IMS_FEATURES, split, None
    if lvl == "cross_machine":
        P = _paths(cfg)
        cm, cfeats = build_cmapss(cfg, cfg["subsets"])
        cm = cm[cm.partition == "train"]                       # run-to-failure engines: genuine life fraction
        im = D.load_ims(P["ims_features"]); im["health"] = D.ims_health_stage(im)
        units = cm.unit.unique()
        v = split_units(units, {"val": va, "train": 1}, seed)
        failed = sorted(im[im.failed].unit.unique())
        # censored (never-failed) bearings are separate units: used ONLY to fit IMS input statistics
        split = dict(train=v["train"], val=v["val"], ims_scaler_units=sorted(im[~im.failed].unit.unique()),
                     target_unlabelled=failed, test=failed)
        return pd.concat([cm, im], ignore_index=True), {"cmapss": cfeats, "ims": D.IMS_FEATURES}, split, None
    if lvl == "naval":
        P = _paths(cfg)
        df = D.load_naval(P["naval_csv"])
        df["health"] = D.naval_health_stage(df)
        df["rul"] = np.nan                                     # never used
        df["kmc_decay_pct"] = (1 - df.kMc) * 100               # condition-estimation target (0-5 %)
        if cfg.get("naval_mode", "kmc_levels") == "kmc_levels":
            h = split_units(df.unit.unique(), {"test": 0.2, "rest": 1}, FIXED_HOLDOUT_SEED)
            v = split_units(h["rest"], {"val": va, "train": 1}, seed)
            split = dict(train=v["train"], val=v["val"], test=h["test"])
        else:  # held-out ship speeds: grouping unit becomes (kMc level, speed)
            df["unit"] = df.unit + "_v" + df.ship_speed.astype(int).astype(str)
            held = cfg["heldout_speeds"]
            test = sorted(df[df.ship_speed.isin(held)].unit.unique())
            rest = sorted(df[~df.ship_speed.isin(held)].unit.unique())
            v = split_units(rest, {"val": va, "train": 1}, seed)
            split = dict(train=v["train"], val=v["val"], test=test)
        df["t"] = df.groupby("unit").cumcount().astype(float)
        return df, D.NAVAL_FEATURES, split, None
    raise ValueError(lvl)


def windows_for(df, feats, split, cfg, pre, dom_index, seed=0):
    W, s = cfg["window"], cfg.get("stride", 1)
    cap = cfg.get("rul_cap")
    sel = lambda k: df[df.unit.isin(split.get(k, []))]
    out = {}
    tf_ = pre.transform
    tg = cfg["target"]
    mw = lambda k, st, **kw: make_windows(tf_(sel(k)), feats, W, st, rul_cap=cap, domain_index=dom_index, target=tg, **kw)
    if cfg["level"] == "leakage" and cfg["split_mode"] == "window":
        X, M = mw("train", 1)
        n = len(X)
        perm = np.random.RandomState(FIXED_HOLDOUT_SEED).permutation(n)
        n_te = int(round(cfg["split"]["test_frac"] * n))
        te, rest = perm[:n_te], perm[n_te:]
        rest = rest[np.random.RandomState(seed).permutation(len(rest))]
        n_va = int(round(cfg["split"]["val_frac"] * len(rest)))
        va_, tr_ = np.sort(rest[:n_va]), np.sort(rest[n_va:])
        te = np.sort(te)
        take = lambda ix: (X[ix], M.iloc[ix].reset_index(drop=True))
        return {"train": take(tr_), "val": take(va_), "test": take(te)}
    out["train"] = mw("train", s)
    out["val"] = mw("val", 1)
    if split.get("target_unlabelled"):
        X, M = mw("target_unlabelled", s)
        for c in ("mask_y", "mask_health"):
            M[c] = 0.0                                         # target labels are never used in training
        out["target_unlabelled"] = (X, M)
    last = cfg["level"] in ("within_domain", "cross_asset")
    out["test"] = mw("test", 1, last_only=last)
    if last:
        out["test_all"] = mw("test", 1)
    if split.get("traj_holdout"):
        out["traj"] = mw("traj_holdout", 1)
    return out


def _cat(a, b):
    return np.concatenate([a[0], b[0]]), pd.concat([a[1], b[1]], ignore_index=True)



def prepare(cfg, seed, fold=None, pre=None):
    """Assemble tables, split units, fit (or reuse) the training-only Preprocessor and build windows.
    Used by main() and by post-hoc analyses, which pass the run's saved Preprocessor (pre) so that
    nothing is refitted."""
    df, feats, split, _ = assemble(cfg, seed, fold)
    assert_disjoint({k: v for k, v in split.items() if k != "target_unlabelled" or cfg["level"] not in TRANSDUCTIVE})
    adapters = None
    if isinstance(feats, dict):              # heterogeneous sensor spaces
        enc = cfg.get("encoding", "adapters")
        doms = {"cmapss": [d for d in df.domain.unique() if d.startswith("cmapss")], "ims": ["ims"]}
        if enc == "adapters":
            Fmax = max(len(v) for v in feats.values())
            # each domain's own features are placed in the first len(feats) slots; the remaining slots
            # stay exactly 0 and only feed that domain's own adapter (no cross-domain equivalence)
            cols = [f"slot_{i}" for i in range(Fmax)]
            for g, fl in feats.items():
                m = df.domain.isin(doms[g])
                for i in range(Fmax):
                    df.loc[m, cols[i]] = df.loc[m, fl[i]].values if i < len(fl) else 0.0
            df["adapter_domain"] = np.where(df.domain.str.startswith("cmapss"), "cmapss", "ims")
            adapters = ["cmapss", "ims"]
            feat_list = cols
        else:  # 'union_median' negative control reproducing the original encoding
            feat_list = feats["cmapss"] + feats["ims"]
            tr = df[df.unit.isin(split["train"])]
            med = tr[feat_list].median()
            df[feat_list] = df[feat_list].fillna(med).fillna(0.0)
        df["domain_pre"] = df.domain
        df["domain"] = np.where(df.domain.str.startswith("cmapss"), "cmapss", "ims")
    else:
        feat_list = feats
    if cfg.get("norm_by_condition"):          # per (subset, operating condition) statistics
        df["norm_group"] = df.domain + "_oc" + df.op_cond.astype(str)
    if pre is None:
        # statistics from training units only (+ unlabelled target units for cross-asset UDA,
        # + censored IMS bearings for cross-machine input scaling)
        fit_units = split["train"] + (split.get("target_unlabelled", []) if cfg["level"] == "cross_asset" else [])
        fit_units += split.get("ims_scaler_units", [])
        union = cfg["level"] == "cross_machine" and not adapters
        if cfg.get("norm_stats", "per_domain") == "source":
            # revision control (R2-01): a genuine source-only preprocessor. One set of statistics, fitted on the
            # labelled SOURCE training units only, is applied unchanged to every domain; no target data is used.
            if cfg.get("norm_by_condition"):
                # round-4 revision (item 10): source-only PER-CONDITION statistics. Statistics for each
                # operating condition (deterministic altitude regime, shared by all subsets) are fitted on the
                # labelled SOURCE training units only and applied to the rows of that condition in every domain.
                # Defined only when every target condition also occurs in the source (FD002 <-> FD004).
                df["norm_group"] = "oc" + df.op_cond.astype(str)
                src_c = set(df[df.unit.isin(split["train"])].op_cond.unique())
                if not set(df.op_cond.unique()) <= src_c:
                    raise ValueError("source-only per-condition statistics need every target condition in the source")
                pre = Preprocessor(feat_list, per_domain=True, keep_rule="all",
                                   group_col="norm_group").fit(df[df.unit.isin(split["train"])])
            else:
                pre = Preprocessor(feat_list, per_domain=False, keep_rule="all").fit(df[df.unit.isin(split["train"])])
        else:
            pre = Preprocessor(feat_list, per_domain=not union, keep_rule="any" if adapters else "all",
                               group_col="norm_group" if cfg.get("norm_by_condition") else "domain").fit(df[df.unit.isin(fit_units)])
    if cfg["level"] in ("ims_lobo",):
        dom_index = {"ims": 0}
    else:
        dom_index = {d: i for i, d in enumerate(sorted(df.domain.unique()))}
    W = windows_for(df, pre.kept, split, cfg, pre, dom_index, seed)
    if cfg["level"] in ("ims_lobo",):         # DANN domains = source role vs target role
        W["train"][1]["domain_id"] = 0
        if "target_unlabelled" in W:
            W["target_unlabelled"][1]["domain_id"] = 1
        W["test"][1]["domain_id"] = 1
    if adapters:
        for k, (X, M) in W.items():
            M["domain"] = M.domain.map(lambda d: "cmapss" if d.startswith("cmapss") else "ims")
    return dict(df=df, split=split, pre=pre, W=W, adapters=adapters, dom_index=dom_index)

# --------------------------------------------------------------------------- non-deep references
def _flat(X):
    if X.shape[1] == 1:                     # steady-state records: the vector itself
        return X[:, 0, :]
    t = np.arange(X.shape[1]) - (X.shape[1] - 1) / 2
    slope = (X * t[None, :, None]).sum(1) / (t ** 2).sum()
    return np.hstack([X[:, -1, :], X.mean(1), slope])


def run_reference(kind, W, cfg):
    from sklearn.linear_model import Ridge
    Xtr, Mtr = W["train"]
    m = Mtr.mask_y.values > 0
    y = Mtr.y.astype(float).values[m]
    if kind == "const":
        f = lambda X: np.full(len(X), y.mean())
    else:
        r = Ridge(alpha=1.0).fit(_flat(Xtr[m]), y)
        f = lambda X: r.predict(_flat(X))
    return f


# --------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True); ap.add_argument("--model", required=True)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--fold", default=None)
    ap.add_argument("--hp", default=None, help="JSON object merged into the config (hyper-parameter search, "
                    "round-4 item 8); loss_weights are merged key by key; may also override 'name'")
    ap.add_argument("--out", default="results"); ap.add_argument("--smoke", action="store_true",
                    help="2 epochs, for pipeline checks only; outputs are flagged smoke=True")
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(open(a.config))
    if a.hp:
        hp = json.loads(a.hp)
        lw = {**cfg["loss_weights"], **hp.pop("loss_weights", {})}
        cfg = {**cfg, **hp, "loss_weights": lw}
    if a.smoke:
        cfg["max_epochs"], cfg["patience"] = 2, 2
    seed, kind = a.seed, a.model
    if kind == "gru_mt_noh":        # identical network to gru_mt, RUL loss only (revision control R2-02a)
        cfg = {**cfg, "loss_weights": {**cfg["loss_weights"], "health": 0.0}}
    np.random.seed(seed)
    import random; random.seed(seed)
    prep = prepare(cfg, seed, a.fold)
    df, split, pre, W, adapters = prep["df"], prep["split"], prep["pre"], prep["W"], prep["adapters"]
    feat_used = pre.kept
    # transductive levels (IMS LOBO, cross-machine) use the unlabelled target units as test units
    out_dir = os.path.join(a.out, cfg["name"], a.fold or "all", kind, f"seed{seed}")
    os.makedirs(out_dir, exist_ok=True)
    split_table(split).to_csv(os.path.join(out_dir, "split_units.csv"), index=False)
    pre.to_json(os.path.join(out_dir, "preprocessor.json"))
    train = W["train"]
    if "target_unlabelled" in W and kind in USES_TARGET:
        train = _cat(train, W["target_unlabelled"])
    T, F = train[0].shape[1], train[0].shape[2]
    n_dom = int(max(train[1].domain_id.max() + 1, 2))
    spec = dict(kind=kind, T=T, F=F, n_domains=n_dom, adapters=adapters, features=feat_used)
    json.dump(spec, open(os.path.join(out_dir, "model_spec.json"), "w"), indent=1)
    json.dump({**cfg, "seed": seed, "model": kind, "fold": a.fold, "smoke": a.smoke},
              open(os.path.join(out_dir, "config_resolved.json"), "w"), indent=1, default=str)

    if kind in DEEP:
        import tensorflow as tf
        from .models import build_model
        from .train import fit, predict
        tf.keras.utils.set_random_seed(seed)
        model = build_model(kind, T, F, n_dom, adapters, lambda_init=cfg.get("lambda_max", 1.0))
        hist, best = fit(model, train, W["val"], cfg, seed, adapters, log=lambda r: print(json.dumps(r), flush=True))
        hist.to_csv(os.path.join(out_dir, "history.csv"), index=False)
        model.save_weights(os.path.join(out_dir, "model.weights.h5"))
        pred = lambda X, M: predict(model, X, M, cfg, adapters)
        # invariance diagnostic: linear probe for the domain on the shared feature of HELD-OUT windows
        try:
            from .train import _arrays, model_inputs
            Xp = np.concatenate([W["val"][0], W["test"][0]]); Mp = pd.concat([W["val"][1], W["test"][1]], ignore_index=True)
            if "feature" in model.output and Mp.domain_id.nunique() > 1:
                from sklearn.linear_model import LogisticRegression
                from sklearn.model_selection import cross_val_score
                fe = model.predict(model_inputs(model, _arrays(Xp, Mp, adapters)), batch_size=1024, verbose=0)["feature"]
                yb = Mp.domain_id.values
                probe = float(cross_val_score(LogisticRegression(max_iter=2000), fe, yb, cv=5).mean())
                json.dump(dict(domain_probe_acc=probe, majority=float(np.bincount(yb).max() / len(yb)), n=int(len(yb))),
                          open(os.path.join(out_dir, "probe.json"), "w"))
        except Exception as e:  # diagnostic only; never blocks the run
            print("probe skipped:", e)
    else:
        f = run_reference(kind, W, cfg)
        pred = lambda X, M: {"rul": f(X)}
        pd.DataFrame().to_csv(os.path.join(out_dir, "history.csv"), index=False)

    tcol = cfg["target"]
    mcol = "mask_y"
    results = {"smoke": a.smoke}
    for key in ("test", "test_all", "traj", "val"):
        if key not in W:
            continue
        X, M = W[key]
        p = pred(X, M)
        P = M[["unit", "domain", "t_start", "t_end", "rul", "life_frac", "health", mcol, "mask_health"]].copy()
        P["target"] = M.y.astype(float).values
        P["pred"] = p["rul"]
        if "health_proba" in p:
            P["pred_health"] = p["health_proba"].argmax(1)
            for c in range(3):
                P[f"p_health_{c}"] = p["health_proba"][:, c]
        if key in ("test", "traj", "test_all", "val"):
            P.to_csv(os.path.join(out_dir, f"predictions_{key}.csv"), index=False)
        v = P[P[mcol] > 0]                                  # genuine ground truth only
        if len(v):
            r = MET.regression(v.target, v.pred)
            if tcol == "rul":
                r["phm08"] = MET.phm08_score(v.target, v.pred)
                r.update(MET.direction(v.target, v.pred))
                r.update(MET.near_eol(v.target, v.pred))
                r["RMSE_ci95_unit"] = MET.cluster_bootstrap(v, "unit", lambda d: np.sqrt(((d.pred - d.target) ** 2).mean()), B=500)
            results[key] = r
            if v.domain.nunique() > 1:
                for dname, g in v.groupby("domain"):
                    results[f"{key}__{dname}"] = MET.regression(g.target, g.pred)
        if "pred_health" in P and (P.mask_health > 0).any():
            h = P[P.mask_health > 0]
            results[key + "_health"] = MET.classification(h.health.astype(int).values, h[[f"p_health_{c}" for c in range(3)]].values)
        if key == "traj" and tcol == "rul":
            tr = pd.DataFrame(dict(unit=P.unit, t=P.t_end, true=P.rul.astype(float), pred=P.pred))
            results["traj"].update(MET.alpha_lambda(tr)); results["traj"].update(MET.prognostic_horizon(tr))
    json.dump(results, open(os.path.join(out_dir, "metrics.json"), "w"), indent=1, default=str)
    import importlib.metadata as im
    env = dict(python=sys.version, platform=platform.platform(),
               packages={p: im.version(p) for p in ("tensorflow", "keras", "numpy", "pandas", "scikit-learn") if _has(p)})
    json.dump(env, open(os.path.join(out_dir, "env.json"), "w"), indent=1)
    print("DONE", out_dir, json.dumps({k: v.get("RMSE") for k, v in results.items() if isinstance(v, dict) and "RMSE" in v}))


def _has(p):
    import importlib.metadata as im
    try:
        im.version(p); return True
    except Exception:
        return False


if __name__ == "__main__":
    main()
