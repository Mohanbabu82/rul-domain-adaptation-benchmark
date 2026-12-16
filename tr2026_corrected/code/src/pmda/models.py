"""Models. The shared encoder and heads keep the original GRU-DANN layer sizes (audit 01 §1.3).

model types
  gru      : original single-task GRU baseline   GRU128-Drop.25-GRU64-Drop.25-Dense32-Dense1
  lstm     : original single-task LSTM baseline  (same with LSTM)
  gru_mt   : DANN encoder + health + RUL heads, no domain head
  dann     : gru_mt + GRL + domain head (lambda from a schedule)
  dann_l0  : identical to dann but lambda fixed at 0 (domain head trained, encoder receives
             no adversarial gradient) -- the essential ablation
  vae_mmd  : round-4 revision (item 9). Re-implementation, from the published abstract only, of the
             idea of Shu et al. (IEEE TR 2025): a variational encoder on the same GRU backbone, the RUL
             and health heads on the latent code, input reconstruction, and alignment of source and
             target latent distributions by a multi-kernel Gaussian MMD (distance of kernel mean
             embeddings in a reproducing kernel Hilbert space). NOT the authors' code or exact model.
Optional per-domain input adapters (Dense(adapter_dim)+LayerNorm per domain) map disjoint sensor
spaces into one latent space instead of union-of-columns imputation.
"""
from __future__ import annotations

import keras
import tensorflow as tf
from keras import layers


@keras.saving.register_keras_serializable(package="pmda")
class GradientReversal(layers.Layer):
    """Forward: identity. Backward: multiply the incoming gradient by -lambda.
    lambda is a non-trainable variable so a schedule can change it during training."""

    def __init__(self, lambda_init: float = 1.0, **kw):
        super().__init__(**kw)
        self.lambda_init = float(lambda_init)
        self.lam = tf.Variable(self.lambda_init, trainable=False, dtype=tf.float32, name="grl_lambda")

    def call(self, x):
        lam = self.lam

        @tf.custom_gradient
        def _rev(z):
            def grad(dy):
                return -tf.cast(lam, dy.dtype) * dy
            return tf.identity(z), grad

        return _rev(x)

    def get_config(self):
        return {**super().get_config(), "lambda_init": self.lambda_init}


@keras.saving.register_keras_serializable(package="pmda")
class Sampling(layers.Layer):
    """Reparameterisation z = mu + exp(logvar/2) * eps during training; z = mu at inference."""

    def call(self, inputs, training=None):
        mu, logvar = inputs
        if training:
            return mu + tf.exp(0.5 * logvar) * tf.random.normal(tf.shape(mu))
        return mu


def _vae_mmd(T, F, latent=64):
    x_in = keras.Input((T, F), name="x")
    h = layers.GRU(128, return_sequences=True, dropout=0.2, name="gru_1")(x_in)
    h = layers.GRU(64, dropout=0.2, name="gru_2")(h)
    h = layers.Dense(128, activation="relu", name="feature_dense")(h)
    mu = layers.Dense(latent, name="z_mu")(h)
    logvar = layers.Dense(latent, name="z_logvar")(h)
    z = Sampling(name="z")([mu, logvar])
    f = layers.Dropout(0.25, name="feature")(z)
    hh = layers.Dropout(0.2)(layers.Dense(64, activation="relu", name="health_dense")(f))
    rr = layers.Dropout(0.2)(layers.Dense(64, activation="relu", name="rul_dense")(f))
    dec = layers.Dense(128, activation="relu", name="dec_1")(z)
    rec = layers.Dense(T * F, name="recon")(dec)
    return keras.Model(x_in, {"health": layers.Dense(3, activation="softmax", name="health")(hh),
                              "rul": layers.Dense(1, name="rul")(rr), "feature": mu,
                              "z_mu": mu, "z_logvar": logvar, "recon": rec}, name="vae_mmd")


def _baseline(kind, T, F):
    rnn = layers.GRU if kind == "gru" else layers.LSTM
    x_in = keras.Input((T, F), name="x")
    h = rnn(128, return_sequences=True)(x_in)
    h = layers.Dropout(0.25)(h)
    h = rnn(64)(h)
    h = layers.Dropout(0.25)(h)
    h = layers.Dense(32, activation="relu")(h)
    rul = layers.Dense(1, name="rul")(h)
    return keras.Model(x_in, {"rul": rul}, name=f"{kind}_baseline")


def build_model(kind: str, T: int, F: int, n_domains: int = 1, adapters: list[str] | None = None,
                adapter_dim: int = 32, lambda_init: float = 1.0):
    """adapters: list of domain names -> per-domain input adapters selected by a one-hot `dom` input."""
    if kind == "mlp_mt":   # steady-state records (naval): no recurrence, same feature/heads design
        x_in = keras.Input((T, F), name="x")
        f = layers.Dropout(0.25, name="feature")(layers.Dense(128, activation="relu", name="feature_dense")(layers.Flatten()(x_in)))
        hh = layers.Dropout(0.2)(layers.Dense(64, activation="relu")(f))
        rr = layers.Dropout(0.2)(layers.Dense(64, activation="relu")(f))
        return keras.Model(x_in, {"health": layers.Dense(3, activation="softmax", name="health")(hh),
                                  "rul": layers.Dense(1, name="rul")(rr), "feature": f}, name="mlp_mt")
    if kind == "vae_mmd":
        if adapters:
            raise ValueError("vae_mmd is defined for a common sensor space")
        return _vae_mmd(T, F)
    if kind in ("gru", "lstm"):
        if adapters:
            raise ValueError("single-task baselines are single-domain models")
        return _baseline(kind, T, F)
    x_in = keras.Input((T, F), name="x")
    inputs = [x_in]
    x = x_in
    if adapters:
        d_in = keras.Input((len(adapters),), name="dom_onehot")
        inputs.append(d_in)
        outs = []
        for i, name in enumerate(adapters):
            a = layers.TimeDistributed(layers.Dense(adapter_dim), name=f"adapter_{name}")(x_in)
            a = layers.LayerNormalization(name=f"adapter_ln_{name}")(a)
            w = layers.Lambda(lambda d, i=i: d[:, i:i + 1][:, None, :])(d_in)
            outs.append(a * w)
        x = layers.Add()(outs) if len(outs) > 1 else outs[0]
    h = layers.GRU(128, return_sequences=True, dropout=0.2, name="gru_1")(x)
    h = layers.GRU(64, dropout=0.2, name="gru_2")(h)
    f = layers.Dense(128, activation="relu", name="feature_dense")(h)
    f = layers.Dropout(0.25, name="feature")(f)
    hh = layers.Dropout(0.2)(layers.Dense(64, activation="relu", name="health_dense")(f))
    rr = layers.Dropout(0.2)(layers.Dense(64, activation="relu", name="rul_dense")(f))
    out = {"health": layers.Dense(3, activation="softmax", name="health")(hh),
           "rul": layers.Dense(1, name="rul")(rr),
           "feature": f}
    if kind in ("dann", "dann_l0"):
        g = GradientReversal(0.0 if kind == "dann_l0" else lambda_init, name="grl")(f)
        dd = layers.Dropout(0.2)(layers.Dense(64, activation="relu", name="domain_dense")(g))
        out["domain"] = layers.Dense(max(n_domains, 2), activation="softmax", name="domain")(dd)
    elif kind not in ("gru_mt", "coral", "gru_mt_noh", "gru_mt_bal"):
        # coral = gru_mt + CORAL alignment loss on `feature` (train.py)
        # gru_mt_noh = gru_mt network trained with health-loss weight 0 (revision control, R2-02a)
        # gru_mt_bal = gru_mt trained with the DANN sampler (domain-balanced batches incl. unlabelled
        #              target windows) but no domain head and no alignment loss (revision control, R2-02b)
        raise ValueError(kind)
    return keras.Model(inputs, out, name=kind)


def ganin_lambda(progress: float, lambda_max: float, gamma: float = 10.0) -> float:
    import math
    return lambda_max * (2.0 / (1.0 + math.exp(-gamma * progress)) - 1.0)
