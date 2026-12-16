"""EXPERIMENT 7: corrected explainability (replaces the original Phase 6B saliency).

  python -m pmda.xai --run results/within_cmapss/all/gru/seed0 [--n 400]

For one trained run (weights, Preprocessor and split are reused, nothing is refitted):
* sample = held-out TEST windows with valid ground truth, stratified by domain, fixed RNG
  (the original used the first 5,000 windows, all FD001);
* only features kept by the training-only variance filter are explained (no constant features);
* integrated gradients (IG, 32 steps) for the regression output with two baselines:
  'mean' (all zeros = training mean after z-scoring) and 'healthy' (mean of training windows whose
  target is at the RUL cap / life fraction >= 0.9, i.e. a healthy reference). Baseline sensitivity is
  reported as the Spearman correlation between the two feature rankings;
* independent, model-agnostic method: permutation importance (increase of RMSE on the sample when one
  feature's whole window is permuted across windows; 3 repeats);
* randomisation sanity check (Adebayo et al., 2018): IG of 3 re-initialised models of the same
  architecture. A trained-vs-random Spearman >= 0.3 means the ranking is largely input-driven
  (passes_sanity = False). It is reported as it comes out; nothing is tuned to pass it.
Writes xai_ig.csv and xai_sanity.json in the run directory.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import tensorflow as tf
from scipy.stats import spearmanr

from .posthoc import load_prepared
from .train import _arrays, model_inputs


def integrated_gradients(model, X, base, extra, steps=32):
    X = tf.convert_to_tensor(X, tf.float32)
    base = tf.broadcast_to(tf.convert_to_tensor(base, tf.float32), X.shape)
    total = tf.zeros_like(X)
    for a in np.linspace(1.0 / steps, 1.0, steps):
        xi = base + a * (X - base)
        with tf.GradientTape() as t:
            t.watch(xi)
            inp = xi if not extra else {"x": xi, **extra}
            y = tf.reduce_sum(model(inp, training=False)["rul"])
        total += t.gradient(y, xi)
    return ((X - base) * total / steps).numpy()


def _extra(model, M, adapters):
    d = _arrays(np.zeros((len(M), 1, 1), np.float32), M, adapters)
    names = [t.name.split(":")[0] for t in model.inputs]
    return {n: d[n] for n in names if n != "x"}


def explain(run_dir, n=400, seed=0):
    P = load_prepared(run_dir)
    model, cfg, pre = P["model"], P["cfg"], P["pre"]
    X, M = P["W"].get("test_all", P["W"]["test"])
    ok = np.where(M.mask_y.values > 0)[0]
    rng = np.random.RandomState(seed)
    doms = M.domain.iloc[ok].unique()
    idx = np.concatenate([rng.choice(ok[M.domain.values[ok] == d], min(n // len(doms), int((M.domain.values[ok] == d).sum())), replace=False)
                          for d in doms])
    Xs, Ms = X[idx], M.iloc[idx].reset_index(drop=True)
    extra = _extra(model, Ms, P["adapters"])
    # healthy reference baseline from TRAINING windows only
    Xtr, Mtr = P["W"]["train"]
    if cfg["target"] == "rul":
        h = (Mtr.mask_y > 0) & (Mtr.y.astype(float) >= float(cfg.get("rul_cap") or 125))
    else:
        h = (Mtr.mask_y > 0) & (Mtr.y.astype(float) >= 0.9)
    base_h = Xtr[h.values].mean(0) if h.sum() > 0 else np.zeros_like(Xs[0])
    ig0 = np.abs(integrated_gradients(model, Xs, np.zeros_like(Xs[0]), extra)).mean((0, 1))
    igh = np.abs(integrated_gradients(model, Xs, base_h, extra)).mean((0, 1))
    # permutation importance (model-agnostic)
    from .train import predict
    y = Ms.y.astype(float).values
    rmse = lambda p: float(np.sqrt(np.mean((p - y) ** 2)))
    r0 = rmse(predict(model, Xs, Ms, cfg, P["adapters"])["rul"])
    perm = np.zeros(Xs.shape[2])
    for f in range(Xs.shape[2]):
        d = []
        for rep in range(3):
            Xp = Xs.copy(); Xp[:, :, f] = Xs[rng.permutation(len(Xs)), :, f]
            d.append(rmse(predict(model, Xp, Ms, cfg, P["adapters"])["rul"]) - r0)
        perm[f] = np.mean(d)
    # randomisation sanity check
    from .models import build_model
    spec = P["spec"]
    rhos = []
    for k in range(3):
        tf.keras.utils.set_random_seed(1000 + k)
        rnd = build_model(spec["kind"], spec["T"], spec["F"], spec["n_domains"], spec["adapters"])
        att_r = np.abs(integrated_gradients(rnd, Xs, np.zeros_like(Xs[0]), extra)).mean((0, 1))
        rhos.append(float(spearmanr(ig0, att_r).correlation))
    feats = pre.kept
    res = pd.DataFrame(dict(feature=feats, ig_mean_baseline=ig0, ig_healthy_baseline=igh, perm_delta_rmse=perm))
    for c in ("ig_mean_baseline", "ig_healthy_baseline", "perm_delta_rmse"):
        res[c + "_rank"] = res[c].rank(ascending=False).astype(int)
    res = res.sort_values("ig_mean_baseline", ascending=False)
    res.to_csv(os.path.join(run_dir, "xai_ig.csv"), index=False)
    s = dict(n_windows=int(len(idx)), domains=Ms.domain.value_counts().to_dict(), n_features=len(feats),
             rmse_on_sample=r0,
             spearman_ig_mean_vs_healthy_baseline=float(spearmanr(ig0, igh).correlation),
             spearman_ig_vs_permutation=float(spearmanr(ig0, perm).correlation),
             spearman_trained_vs_random=rhos, spearman_trained_vs_random_mean=float(np.mean(rhos)),
             passes_sanity=bool(np.mean(rhos) < 0.3))
    json.dump(s, open(os.path.join(run_dir, "xai_sanity.json"), "w"), indent=1)
    return res, s


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--n", type=int, default=400)
    a = ap.parse_args(argv)
    res, s = explain(a.run, a.n)
    print(res.head(10).to_string(index=False)); print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
