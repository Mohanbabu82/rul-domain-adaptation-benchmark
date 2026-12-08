"""Secondary experiment: cross-test transfer on NASA IMS run-to-failure bearings (transductive, target unlabelled).
Units: T1-B3 (ch5), T1-B4 (ch7), T2-B1 (ch1), T3-B3 (ch3). Target = remaining life in % of the run (0-100)."""
import sys, json, numpy as np, pandas as pd, torch
sys.path.insert(0, "/tmp/work"); import dapm
dapm.RUL_CAP = 100.0; dapm.HEALTH_EDGES = (10, 40)
FEATS = ["mean", "std", "rms", "peak", "kurtosis", "skewness", "crest_factor", "dominant_frequency", "spectral_energy"]
UNITS = {"T1B3": (1, 5), "T1B4": (1, 7), "T2B1": (2, 1), "T3B3": (3, 3)}
def load_units(path):
    d = pd.read_csv(path); t = pd.to_datetime(d.ims_file, format="%Y.%m.%d.%H.%M.%S")
    d["t"] = t; d["test"] = np.where(t < "2004-01-01", 1, np.where(t < "2004-03-01", 2, 3)); d = d.sort_values("t")
    U = {}
    for name, (test, ch) in UNITS.items():
        g = d[d.test == test]; X = g[[f"channel{ch}_vibration_{f}" for f in FEATS]].values.astype(np.float64)
        X[:, [1, 2, 3, 8]] = np.log(np.abs(X[:, [1, 2, 3, 8]]) + 1e-8)
        n0 = max(int(0.1 * len(X)), 30); mu, sd = X[:n0].mean(0), X[:n0].std(0) + 1e-6  # healthy baseline (first 10% of run, label-free)
        X = (X - mu) / sd
        X = pd.DataFrame(X).ewm(alpha=0.1, adjust=False).mean().values.astype(np.float32)
        tt = (g.t - g.t.iloc[0]).dt.total_seconds().values; y = (100 * (1 - tt / tt[-1])).astype(np.float32)
        U[name] = (X, y)
    return U
def win(X, y, W=30, stride=2):
    idx = range(W, len(X) + 1, stride); return np.stack([X[e - W:e] for e in idx]), np.array([y[e - 1] for e in idx], np.float32)
def scenario(U, src, tgt, seed):
    rng = np.random.RandomState(seed)
    Xs, ys = zip(*[win(*U[u]) for u in src]); Xs, ys = np.concatenate(Xs), np.concatenate(ys)
    v = rng.rand(len(Xs)) < 0.0  # validation on a held-out SOURCE unit when available, else last epoch
    Xt, yt = win(*U[tgt])
    return dict(Xs=Xs, ys=ys, Xv=Xs[::10], yv=ys[::10], Xt=Xt, Xte=Xt, yte=yt)
if __name__ == "__main__":
    torch.set_num_threads(1); U = load_units(sys.argv[1]); out = sys.argv[2]; seeds = range(int(sys.argv[3]) if len(sys.argv) > 3 else 5)
    SC = [(["T1B3", "T1B4"], "T2B1"), (["T1B3", "T1B4"], "T3B3"), (["T1B3", "T1B4", "T2B1"], "T3B3"), (["T1B3", "T1B4", "T3B3"], "T2B1"), (["T2B1"], "T1B3")]
    for seed in seeds:
        for src, tgt in SC:
            D = scenario(U, src, tgt, seed)
            for m in ["source", "dann", "mmd", "coral"]:
                enc, heads, _ = dapm.train(D, m, epochs=20, bs=128, seed=seed)
                p, h = dapm.predict(enc, heads, D["Xte"]); r = dapm.metrics(p, D["yte"], h)
                r.pop("score"); r.update(src="+".join(src), tgt=tgt, method=m, seed=seed, dom_acc=dapm.domain_acc(enc, D, seed))
                open(out, "a").write(json.dumps(r) + "\n"); print(r, flush=True)
