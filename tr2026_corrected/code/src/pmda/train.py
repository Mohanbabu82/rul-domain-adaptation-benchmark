"""Custom training loop with masked multitask losses.

Loss per batch (each term averaged only over samples whose label exists):
  L = w_h * CE(health | mask_health) + w_r * MSE(y/scale | mask_y) + w_d * CE(domain)
The domain term reaches the encoder only through the GRL, i.e. multiplied by -lambda.
Model selection: best epoch by validation RUL RMSE on labelled VALIDATION units only.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import tensorflow as tf

from .models import ganin_lambda


def masked_mean(v, m):
    m = tf.cast(m, v.dtype)
    return tf.reduce_sum(v * m) / tf.maximum(tf.reduce_sum(m), 1.0)


def coral_loss(f, dom, n_domains):
    """Deep CORAL (Sun & Saenko, 2016): mean over domain pairs of ||C_i - C_j||_F^2 / (4 d^2),
    covariances of the shared feature computed within the batch for each domain."""
    d = tf.cast(tf.shape(f)[1], f.dtype)
    covs = []
    for k in range(n_domains):
        fk = tf.boolean_mask(f, tf.equal(dom, k))
        nk = tf.cast(tf.shape(fk)[0], f.dtype)
        fc = fk - tf.reduce_mean(fk, 0, keepdims=True)
        covs.append(tf.matmul(fc, fc, transpose_a=True) / tf.maximum(nk - 1.0, 1.0))
    terms = [tf.reduce_sum(tf.square(covs[i] - covs[j])) / (4.0 * d * d)
             for i in range(n_domains) for j in range(i + 1, n_domains)]
    return tf.add_n(terms) / float(len(terms)) if terms else tf.constant(0.0, f.dtype)


def mk_mmd(f, dom, n_domains, bandwidths=(0.25, 0.5, 1.0, 2.0, 4.0)):
    """Multi-kernel Gaussian MMD^2 (biased estimator) between the in-batch feature distributions of each
    pair of domains, averaged over pairs. Bandwidths are multiples of the median pairwise distance
    of the batch (median heuristic), so the term is scale-free."""
    d2 = tf.reduce_sum(tf.square(f[:, None, :] - f[None, :, :]), -1)
    med = tf.stop_gradient(tf.maximum(tfp_median(d2), 1e-6))
    K = tf.add_n([tf.exp(-d2 / (b * med)) for b in bandwidths]) / float(len(bandwidths))
    terms = []
    for i in range(n_domains):
        for j in range(i + 1, n_domains):
            mi = tf.cast(tf.equal(dom, i), f.dtype)
            mj = tf.cast(tf.equal(dom, j), f.dtype)
            ni, nj = tf.maximum(tf.reduce_sum(mi), 1.0), tf.maximum(tf.reduce_sum(mj), 1.0)
            kii = tf.reduce_sum(K * mi[:, None] * mi[None, :]) / (ni * ni)
            kjj = tf.reduce_sum(K * mj[:, None] * mj[None, :]) / (nj * nj)
            kij = tf.reduce_sum(K * mi[:, None] * mj[None, :]) / (ni * nj)
            terms.append(kii + kjj - 2.0 * kij)
    return tf.add_n(terms) / float(len(terms)) if terms else tf.constant(0.0, f.dtype)


def tfp_median(x):
    v = tf.sort(tf.reshape(x, [-1]))
    return v[tf.shape(v)[0] // 2]


def compute_loss(out, batch, cfg, n_coral_domains: int = 0):
    """Returns total loss and the components. Shared by training and tests."""
    w = cfg["loss_weights"]
    scale = float(cfg["target_scale"])
    comps = {}
    pred = tf.reshape(out["rul"], [-1])
    err = pred - tf.cast(batch["y_rul"], pred.dtype) / scale
    comps["rul"] = masked_mean(tf.square(err), batch["m_rul"])
    total = w["rul"] * comps["rul"]
    if "health" in out:
        ce = tf.keras.losses.sparse_categorical_crossentropy(tf.cast(batch["y_health"], tf.int32), out["health"])
        comps["health"] = masked_mean(ce, batch["m_health"])
        total += w["health"] * comps["health"]
    if "domain" in out:
        ce = tf.keras.losses.sparse_categorical_crossentropy(tf.cast(batch["y_domain"], tf.int32), out["domain"])
        comps["domain"] = tf.reduce_mean(ce)
        total += w["domain"] * comps["domain"]
    if "recon" in out:                     # vae_mmd: reconstruction + KL on every sample, MMD between domains
        xb = tf.reshape(tf.cast(batch["x"], out["recon"].dtype), [tf.shape(out["recon"])[0], -1])
        mu, lv = out["z_mu"], out["z_logvar"]
        rec = tf.reduce_mean(tf.square(out["recon"] - xb))
        kl = tf.reduce_mean(-0.5 * tf.reduce_sum(1.0 + lv - tf.square(mu) - tf.exp(lv), -1))
        total += w.get("recon", 1.0) * rec + w.get("kl", 1e-3) * kl
        if n_coral_domains > 1:
            comps["domain"] = mk_mmd(mu, tf.cast(batch["y_domain"], tf.int32), n_coral_domains)
            total += w.get("mmd", 1.0) * comps["domain"]
        return total, comps
    if n_coral_domains > 1:
        comps["domain"] = coral_loss(out["feature"], tf.cast(batch["y_domain"], tf.int32), n_coral_domains)
        total += w.get("coral", 1.0) * comps["domain"]
    return total, comps


def _arrays(X, M, adapters):
    d = dict(x=X,
             y_rul=np.nan_to_num(M.y.astype(float).values, nan=0.0).astype(np.float32),
             m_rul=M.mask_y.values.astype(np.float32),
             y_health=np.nan_to_num(M.health.astype(float).values, nan=0).astype(np.int32),
             m_health=M.mask_health.values.astype(np.float32),
             y_domain=M.domain_id.values.astype(np.int32))
    if adapters:
        oh = np.zeros((len(M), len(adapters)), np.float32)
        oh[np.arange(len(M)), [adapters.index(x) for x in M.domain]] = 1
        d["dom_onehot"] = oh
    return d


def model_inputs(model, d):
    names = [t.name.split(":")[0] for t in model.inputs]
    return {n: d[n] for n in names} if len(names) > 1 else d["x"]


def predict(model, X, M, cfg, adapters=None, batch=1024):
    d = _arrays(X, M, adapters)
    out = model.predict(model_inputs(model, d), batch_size=batch, verbose=0)
    res = {"rul": out["rul"].reshape(-1) * float(cfg["target_scale"])}
    if "health" in out:
        res["health_proba"] = out["health"]
    if "domain" in out:
        res["domain_proba"] = out["domain"]
    return res


def fit(model, train, val, cfg, seed: int, adapters=None, log=print):
    """train / val: (X, M) tuples. Training batches are domain-balanced when the model has a domain
    head and the training set has >1 domain (standard DANN sampling); otherwise plain shuffling
    over samples that carry at least one label."""
    tf.random.set_seed(seed)
    rng = np.random.RandomState(seed)
    X, M = train
    d = _arrays(X, M, adapters)
    kind = model.name
    # dann/dann_l0/coral use target inputs + balanced batches; gru_mt_bal uses the same sampler without
    # any domain or alignment loss (revision control R2-02b)
    has_dom = "domain" in model.output or kind in ("coral", "gru_mt_bal", "vae_mmd")
    if not has_dom:  # single-domain / no-adversary models only see labelled samples
        keep = (d["m_rul"] > 0) | (d["m_health"] > 0)
        d = {k: v[keep] for k, v in d.items()}
    by_dom = [np.where(d["y_domain"] == k)[0] for k in np.unique(d["y_domain"])]
    balanced = has_dom and len(by_dom) > 1
    opt = tf.keras.optimizers.Adam(cfg["lr"])
    bs, E, pat = cfg["batch_size"], cfg["max_epochs"], cfg["patience"]
    n = len(d["x"])
    steps = max(n // bs, 1)
    grl = model.get_layer("grl") if "domain" in model.output else None
    n_coral = int(d["y_domain"].max() + 1) if kind in ("coral", "vae_mmd") else 0
    lam_max = 0.0 if kind == "dann_l0" else float(cfg.get("lambda_max", 1.0))

    @tf.function(reduce_retracing=True)
    def step(batch):
        with tf.GradientTape() as tape:
            out = model(model_inputs(model, batch), training=True)
            loss, comps = compute_loss(out, batch, cfg, n_coral)
        g = tape.gradient(loss, model.trainable_variables)
        opt.apply_gradients([(gi, v) for gi, v in zip(g, model.trainable_variables) if gi is not None])
        return loss, comps

    Xv, Mv = val
    hist, best, best_w, wait = [], np.inf, None, 0
    for ep in range(E):
        t0 = time.time()
        if balanced:
            per = bs // len(by_dom)
            order = [np.concatenate([rng.choice(ix, per, replace=len(ix) < per) for ix in by_dom]) for _ in range(steps)]
        else:
            perm = rng.permutation(n)
            order = [perm[i * bs:(i + 1) * bs] for i in range(steps)]
        tot = []
        for s, idx in enumerate(order):
            if grl is not None:
                p = (ep * steps + s) / float(E * steps)
                lam = lam_max if cfg.get("lambda_schedule", "ganin") == "constant" else ganin_lambda(p, lam_max)
                grl.lam.assign(lam)
            loss, comps = step({k: v[idx] for k, v in d.items()})
            tot.append([float(loss)] + [float(comps.get(c, np.nan)) for c in ("rul", "health", "domain")])
        tr = np.nanmean(np.array(tot, dtype=float), 0)
        pv = predict(model, Xv, Mv, cfg, adapters)
        mv = Mv.mask_y.values > 0
        yv = Mv.y.astype(float).values
        v_rmse = float(np.sqrt(np.mean((pv["rul"][mv] - yv[mv]) ** 2))) if mv.any() else np.nan
        row = dict(epoch=ep + 1, loss=tr[0], loss_rul=tr[1], loss_health=tr[2], loss_domain=tr[3],
                   val_rmse=v_rmse, lambda_end=float(grl.lam.numpy()) if grl is not None else np.nan,
                   secs=round(time.time() - t0, 1))
        if "health_proba" in pv and (Mv.mask_health > 0).any():
            mh = Mv.mask_health.values > 0
            row["val_health_acc"] = float((pv["health_proba"][mh].argmax(1) == Mv.health.values[mh]).mean())
        hist.append(row)
        log(row)
        if v_rmse < best - 1e-6:
            best, best_w, wait = v_rmse, [w.copy() for w in model.get_weights()], 0
        else:
            wait += 1
            if wait >= pat:
                break
    if best_w is not None:
        model.set_weights(best_w)
    return pd.DataFrame(hist), best
