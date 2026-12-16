"""Automated checks for leakage, target validity, chronology, dimensions and model mechanics.

Run:  PYTHONPATH=src pytest -q tests
Tests that need the raw datasets read CMAPSS_ROOT / IMS_FEATURES / NAVAL_CSV and are skipped if absent.
"""
import os
import re

import numpy as np
import pandas as pd
import pytest
import yaml

from pmda import data as D
from pmda.prep import Preprocessor, assert_disjoint, make_windows, split_units

ROOT = os.path.dirname(os.path.dirname(__file__))
CM = os.environ.get("CMAPSS_ROOT", "")
IMS = os.environ.get("IMS_FEATURES", "")
NAV = os.environ.get("NAVAL_CSV", "")
need_cm = pytest.mark.skipif(not os.path.exists(os.path.join(CM, "train_FD001.txt")), reason="CMAPSS_ROOT not set")
need_ims = pytest.mark.skipif(not os.path.exists(IMS), reason="IMS_FEATURES not set")
need_nav = pytest.mark.skipif(not os.path.exists(NAV), reason="NAVAL_CSV not set")


def toy(n_units=6, length=50, seed=0):
    rng = np.random.RandomState(seed)
    rows = []
    for u in range(n_units):
        for t in range(1, length + 1):
            rows.append(dict(unit=f"U{u}", t=float(t), domain="toy", a=rng.randn() + u, b=rng.randn(),
                             rul=float(length - t), life_frac=(length - t) / length, health=0))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ leakage
def test_unit_split_disjoint_and_complete():
    us = [f"U{i}" for i in range(100)]
    s = split_units(us, {"test": 0.2, "val": 0.2, "train": 1}, seed=3)
    assert_disjoint(s)
    assert sorted(sum(s.values(), [])) == sorted(us)


def test_windows_never_cross_units_or_sets():
    df = toy()
    s = split_units(df.unit.unique(), {"test": 0.34, "train": 1}, seed=0)
    Xtr, Mtr = make_windows(df[df.unit.isin(s["train"])], ["a", "b"], 10)
    Xte, Mte = make_windows(df[df.unit.isin(s["test"])], ["a", "b"], 10)
    assert set(Mtr.unit) & set(Mte.unit) == set()
    # every window spans exactly 10 consecutive steps of one unit
    assert ((Mtr.t_end - Mtr.t_start) == 9).all()
    # no (unit, time step) appears in both a training and a test window
    steps = lambda M: {(u, t) for u, a, b in zip(M.unit, M.t_start, M.t_end) for t in np.arange(a, b + 1)}
    assert steps(Mtr).isdisjoint(steps(Mte))


def test_preprocessor_uses_training_rows_only():
    df = toy()
    tr, te = df[df.unit.isin(["U0", "U1", "U2"])], df[df.unit.isin(["U3", "U4", "U5"])]
    p = Preprocessor(["a", "b"]).fit(tr)
    te2 = te.copy(); te2["a"] += 1000.0                # changing test data must not change the statistics
    p2 = Preprocessor(["a", "b"]).fit(tr)
    assert p.stats == p2.stats
    assert p.fitted_units == ["U0", "U1", "U2"]
    z = p.transform(tr)
    assert abs(z.a.mean()) < 0.1 and abs(z.a.std() - 1) < 0.1


def test_preprocessor_roundtrip(tmp_path):
    df = toy()
    p = Preprocessor(["a", "b"]).fit(df)
    p.to_json(tmp_path / "p.json")
    q = Preprocessor.from_json(tmp_path / "p.json")
    pd.testing.assert_frame_equal(p.transform(df), q.transform(df))


@need_cm
def test_cmapss_config_split_has_no_shared_engines():
    from pmda.run import assemble
    cfg = yaml.safe_load(open(os.path.join(ROOT, "configs", "within_cmapss.yaml")))
    cfg["paths"]["cmapss_root"] = CM
    df, feats, split, _ = assemble(cfg, seed=0)
    assert_disjoint(split)
    tr = set(split["train"])
    assert not tr & set(split["test"]) and not tr & set(split["val"]) and not tr & set(split["traj_holdout"])
    # official test engines are the only test units
    assert all("_test_" in u for u in split["test"])
    # hold-out engines do not change with the seed
    _, _, split1, _ = assemble(cfg, seed=1)
    assert split1["traj_holdout"] == split["traj_holdout"] and split1["test"] == split["test"]


# ------------------------------------------------------------------ targets
@need_cm
def test_cmapss_rul_is_genuine():
    df = D.load_cmapss(CM, "FD001")
    tr = df[df.partition == "train"]
    last = tr.groupby("unit").cycle.transform("max")
    assert np.allclose(tr.rul, last - tr.cycle)
    te = df[df.partition == "test"]
    truth = pd.read_csv(os.path.join(CM, "RUL_FD001.txt"), header=None, sep=r"\s+")[0].values
    at_last = te.sort_values("cycle").groupby("unit_no").rul.last().values
    assert np.allclose(at_last, truth)
    assert df.rul.notna().all() and (df.rul >= 0).all()


@need_nav
def test_naval_has_no_rul_and_targets_not_inputs():
    df = D.load_naval(NAV)
    assert df.rul.isna().all() and df.life_frac.isna().all()
    assert "kMc" not in D.NAVAL_FEATURES and "kMt" not in D.NAVAL_FEATURES
    X, M = make_windows(df.assign(health=D.naval_health_stage(df)), D.NAVAL_FEATURES, 1, target="rul")
    assert (M.mask_y == 0).all()                       # no RUL target can enter a loss


@need_ims
def test_ims_rul_only_for_failed_bearings_and_never_zero_filled():
    df = D.load_ims(IMS)
    failed = df[df.failed]
    assert sorted(failed.unit.unique()) == ["IMS_T1_B3", "IMS_T1_B4", "IMS_T2_B1", "IMS_T3_B3"]
    assert failed.life_frac.notna().all() and df[~df.failed].life_frac.isna().all()
    assert df.rul.isna().all()
    X, M = make_windows(df.assign(health=0), D.IMS_FEATURES, 30, target="life_frac")
    assert (M[M.unit.isin(failed.unit.unique())].mask_y == 1).all()
    assert (M[~M.unit.isin(failed.unit.unique())].mask_y == 0).all()


def test_masked_targets_are_nan_not_zero():
    df = toy().assign(rul=np.nan)
    X, M = make_windows(df, ["a"], 5, target="rul")
    assert M.y.isna().all() and (M.mask_y == 0).all()


# ------------------------------------------------------------------ chronology
@need_ims
def test_ims_chronological_within_each_bearing():
    df = D.load_ims(IMS)
    for _, g in df.groupby("unit"):
        assert g.timestamp.is_monotonic_increasing and g.t.is_monotonic_increasing
        assert g.timestamp.dt.year.nunique() >= 1
    # each test campaign is kept separate: a bearing never spans two tests
    assert df.groupby("unit").test.nunique().max() == 1


def test_make_windows_orders_by_time_and_rejects_duplicates():
    df = toy(1, 20)
    shuffled = df.sample(frac=1, random_state=0)            # file/row order must not matter
    X1, M1 = make_windows(df, ["a"], 5)
    X2, M2 = make_windows(shuffled, ["a"], 5)
    np.testing.assert_array_equal(X1, X2)
    assert (np.diff(M2.t_end) > 0).all()
    dup = df.copy(); dup.loc[5, "t"] = dup.loc[4, "t"]       # duplicated time stamp = identity error
    with pytest.raises(AssertionError):
        make_windows(dup, ["a"], 5)


@need_cm
def test_cmapss_cycles_increase_by_one():
    df = D.load_cmapss(CM, "FD003")
    assert (df.sort_values(["unit", "t"]).groupby("unit").t.diff().dropna() == 1).all()


# ------------------------------------------------------------------ dimensions and models
@pytest.mark.parametrize("kind", ["gru", "lstm", "gru_mt", "dann", "dann_l0"])
def test_model_shapes(kind):
    from pmda.models import build_model
    m = build_model(kind, 30, 14, n_domains=2)
    out = m(np.zeros((4, 30, 14), np.float32))
    assert out["rul"].shape == (4, 1)
    if kind not in ("gru", "lstm"):
        assert out["health"].shape == (4, 3)
    if kind.startswith("dann"):
        assert out["domain"].shape == (4, 2)


def test_preprocessor_feature_count_matches_model_input():
    df = toy().assign(c=1.0)                           # constant column must be dropped
    p = Preprocessor(["a", "b", "c"]).fit(df)
    assert p.kept == ["a", "b"]
    X, _ = make_windows(p.transform(df), p.kept, 10)
    assert X.shape[1:] == (10, 2)


def test_grl_reverses_and_scales_gradient():
    import tensorflow as tf
    from pmda.models import GradientReversal
    g = GradientReversal(0.7)
    x = tf.constant([[1.0, -2.0]])
    with tf.GradientTape() as tape:
        tape.watch(x); y = tf.reduce_sum(3.0 * g(x))
    np.testing.assert_allclose(tape.gradient(y, x).numpy(), [[-2.1, -2.1]], rtol=1e-6)
    np.testing.assert_allclose(g(x).numpy(), x.numpy())
    g.lam.assign(0.0)
    with tf.GradientTape() as tape:
        tape.watch(x); y = tf.reduce_sum(3.0 * g(x))
    np.testing.assert_allclose(tape.gradient(y, x).numpy(), [[0.0, 0.0]])


def test_dann_l0_gives_encoder_no_domain_gradient():
    import tensorflow as tf
    from pmda.models import build_model
    m = build_model("dann_l0", 10, 3, n_domains=2)
    x = tf.random.normal((8, 10, 3))
    with tf.GradientTape() as tape:
        loss = tf.reduce_sum(m(x, training=False)["domain"][:, 0])
    gr = tape.gradient(loss, m.get_layer("gru_1").trainable_variables)
    assert all(g is None or float(tf.reduce_max(tf.abs(g))) == 0.0 for g in gr)


def test_masked_loss_ignores_unlabelled_samples():
    import tensorflow as tf
    from pmda.train import compute_loss
    cfg = dict(loss_weights=dict(rul=1.0, health=1.0, domain=1.0), target_scale=1.0)
    out = {"rul": tf.constant([[0.5], [9.0]]), "health": tf.constant([[0.9, 0.05, 0.05], [0.1, 0.1, 0.8]])}
    b1 = dict(y_rul=np.array([0.5, 0.0], np.float32), m_rul=np.array([1, 0], np.float32),
              y_health=np.array([0, 0]), m_health=np.array([1, 0], np.float32))
    b2 = dict(b1, y_rul=np.array([0.5, 123.0], np.float32), y_health=np.array([0, 2]))
    l1, c1 = compute_loss(out, b1, cfg); l2, c2 = compute_loss(out, b2, cfg)
    assert float(c1["rul"]) == 0.0 and float(l1) == pytest.approx(float(l2))


# ------------------------------------------------------------------ dashboard
def test_dashboard_has_no_hardcoded_metrics():
    src = open(os.path.join(ROOT, "app", "app.py")).read()
    assert not re.search(r"\d+\.\d+\s*%", src), "percentage literal found in app.py"
    for bad in ("91.22", "87.52", "99.91"):
        assert bad not in src


def test_dashboard_inference_uses_training_preprocessor(tmp_path):
    from pmda.inference import prepare_upload
    df = toy(3, 40)
    p = Preprocessor(["a", "b"]).fit(df[df.unit != "U2"])
    up = df[df.unit == "U2"][["unit", "t", "a", "b"]].assign(domain="toy")
    X, meta = prepare_upload(up, p, window=30)
    Xref, _ = make_windows(p.transform(up.assign(rul=np.nan, life_frac=np.nan, health=np.nan)), p.kept, 30, last_only=True)
    np.testing.assert_allclose(X, Xref)


# ---------------------------------------------------------------- operating-condition normalisation
def test_condition_normalisation_uses_train_units_only():
    import numpy as np, pandas as pd
    from pmda.prep import Preprocessor
    rng = np.random.default_rng(0)
    rows = []
    for u in range(6):
        for c, off in ((0, 0.0), (42, 100.0)):
            for t in range(20):
                rows.append(dict(unit=f"u{u}", t=float(t), domain="d", norm_group=f"d_oc{c}",
                                 a=off + rng.normal(), b=rng.normal()))
    df = pd.DataFrame(rows)
    tr = df[df.unit.isin(["u0", "u1", "u2"])]
    pre = Preprocessor(["a", "b"], group_col="norm_group").fit(tr)
    assert pre.fitted_units == ["u0", "u1", "u2"]
    assert set(pre.stats) == {"d_oc0", "d_oc42"}
    out = pre.transform(df)
    # the condition offset of 100 is removed by per-condition statistics
    assert abs(out.groupby("norm_group").a.mean().diff().iloc[-1]) < 0.5
    # statistics equal those of the training rows only
    assert abs(pre.stats["d_oc42"]["mu"]["a"] - tr[tr.norm_group == "d_oc42"].a.clip(
        *tr[tr.norm_group == "d_oc42"].a.quantile([0.005, 0.995])).mean()) < 1e-9


def test_cmapss_operating_condition_is_deterministic():
    import os
    import pytest
    from pmda import data as D
    root = os.environ.get("CMAPSS_ROOT")
    if not root or not os.path.exists(os.path.join(root, "train_FD002.txt")):
        pytest.skip("C-MAPSS not available")
    df = D.load_cmapss(root, "FD002")
    assert sorted(df.op_cond.unique()) == [0, 10, 20, 25, 35, 42]


# ---------------------------------------------------------------- additions for the extended protocol
def test_leakage_split_modes_are_well_formed():
    """unit mode: engines disjoint across sets; window mode: windows disjoint, engines shared (by design)."""
    import yaml
    from pmda.run import prepare
    for mode in ("unit", "window"):
        cfg = yaml.safe_load(open(os.path.join(ROOT, "configs", f"leakage_{mode}_split.yaml")))
        P = prepare(cfg, seed=1)
        W = P["W"]
        keys = {k: set(zip(W[k][1].unit, W[k][1].t_end)) for k in ("train", "val", "test")}
        assert not (keys["train"] & keys["test"]) and not (keys["val"] & keys["test"]) and not (keys["train"] & keys["val"])
        units = {k: set(W[k][1].unit) for k in keys}
        if mode == "unit":
            assert not (units["train"] & units["test"]) and not (units["val"] & units["test"])
        else:
            assert len(units["train"] & units["test"]) > 0.9 * len(units["test"])


def test_coral_loss_zero_for_identical_and_positive_for_shifted():
    import numpy as np, tensorflow as tf
    from pmda.train import coral_loss
    rng = np.random.RandomState(0)
    a = rng.randn(64, 8).astype("float32")
    f = tf.constant(np.vstack([a, a])); dom = tf.constant([0] * 64 + [1] * 64)
    assert float(coral_loss(f, dom, 2)) < 1e-6
    b = (a * 3.0).astype("float32")
    f2 = tf.constant(np.vstack([a, b]))
    assert float(coral_loss(f2, dom, 2)) > 1e-3


def test_mk_mmd_zero_for_identical_and_positive_for_shifted():
    import numpy as np
    import tensorflow as tf
    from pmda.train import mk_mmd
    rng = np.random.RandomState(0)
    f = rng.randn(128, 8).astype("float32")
    dom = tf.constant([0] * 64 + [1] * 64)
    same = np.concatenate([f[:64], f[:64]])
    assert float(mk_mmd(tf.constant(same), dom, 2)) < 1e-6
    shifted = np.concatenate([f[:64], f[64:] + 2.0])
    assert float(mk_mmd(tf.constant(shifted), dom, 2)) > 1e-2


def test_vae_mmd_outputs_and_loss_terms():
    import numpy as np
    from pmda.models import build_model
    from pmda.train import compute_loss
    m = build_model("vae_mmd", 30, 14)
    x = np.random.RandomState(0).randn(8, 30, 14).astype("float32")
    out = m(x, training=True)
    assert out["recon"].shape == (8, 30 * 14) and out["z_mu"].shape == (8, 64)
    batch = dict(x=x, y_rul=np.ones(8, "float32"), m_rul=np.ones(8, "float32"), y_health=np.zeros(8, "int32"),
                 m_health=np.ones(8, "float32"), y_domain=np.array([0, 1] * 4, "int32"))
    cfg = dict(loss_weights=dict(rul=1.0, health=1.0, domain=1.0, mmd=1.0, kl=1e-3, recon=1.0), target_scale=125)
    tot, comps = compute_loss(out, batch, cfg, 2)
    assert np.isfinite(float(tot)) and "domain" in comps
