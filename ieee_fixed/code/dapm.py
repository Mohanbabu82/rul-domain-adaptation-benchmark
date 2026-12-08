"""Leak-free unsupervised domain adaptation for RUL on NASA C-MAPSS.
Source: labelled train set of one subset. Target: UNLABELLED train set of another subset.
Evaluation: official target test set (last window of each unit, RUL from RUL_FDxxx.txt, capped at 125).
Methods: source-only, DANN, MMD, CORAL, ADDA. Multi-task: RUL regression + 3-class health stage.
"""
import os, math, json, time, argparse
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F

COLS = ["unit", "cycle", "os1", "os2", "os3"] + [f"s{i}" for i in range(1, 22)]
SENSORS = [f"s{i}" for i in (2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21)]
RUL_CAP, WIN, STRIDE, EPOCHS = 125, 30, 2, 20
HEALTH_EDGES = (30, 100)  # RUL<=30 critical(2), <=100 degraded(1), else healthy(0)

def health_of(r):
    r = np.asarray(r)
    return np.where(r <= HEALTH_EDGES[0], 2, np.where(r <= HEALTH_EDGES[1], 1, 0))

def load(root, fd):
    rd = lambda p: pd.read_csv(os.path.join(root, f"{p}_{fd}.txt"), sep=r"\s+", header=None, names=COLS)
    tr, te = rd("train"), rd("test")
    tr["rul"] = (tr.groupby("unit").cycle.transform("max") - tr.cycle).clip(upper=RUL_CAP)
    rul_te = pd.read_csv(os.path.join(root, f"RUL_{fd}.txt"), header=None).iloc[:, 0].values
    return tr, te, np.minimum(rul_te, RUL_CAP)

class Normalizer:
    """Operating-condition-aware z-score: conditions found by clustering os1..os3 (6 for FD002/FD004).
    Fitted on each domain's own TRAIN data only (no test, no labels)."""
    def fit(self, df):
        ops = df[["os1", "os2", "os3"]].round(0).values if False else df[["os1", "os2", "os3"]].values
        from sklearn.cluster import KMeans
        k = 6 if len(np.unique(np.round(df.os1.values))) > 3 else 1
        self.km = KMeans(k, n_init=10, random_state=0).fit(ops) if k > 1 else None
        c = self._cond(df)
        self.stats = {i: (df.loc[c == i, SENSORS].mean(), df.loc[c == i, SENSORS].std().replace(0, 1) + 1e-6) for i in np.unique(c)}
        return self
    def _cond(self, df):
        return np.zeros(len(df), int) if self.km is None else self.km.predict(df[["os1", "os2", "os3"]].values)
    def transform(self, df):
        df = df.copy(); c = self._cond(df); X = df[SENSORS].astype(float).values
        for i, (m, s) in self.stats.items():
            X[c == i] = (X[c == i] - m.values) / s.values
        df[SENSORS] = X
        return df

def windows(df, labelled=True, stride=1):
    X, y = [], []
    for _, g in df.groupby("unit"):
        a = g[SENSORS].values.astype(np.float32)
        if len(a) < WIN:
            a = np.vstack([np.repeat(a[:1], WIN - len(a), 0), a])
        r = g.rul.values if labelled else None
        for e in range(len(a), WIN - 1, -stride):
            X.append(a[e - WIN:e])
            if labelled: y.append(r[min(e - 1 - (WIN - len(g)) if len(g) < WIN else e - 1, len(r) - 1)])
    return np.stack(X), (np.array(y, np.float32) if labelled else None)

def last_windows(df):
    X = []
    for _, g in df.groupby("unit"):
        a = g[SENSORS].values.astype(np.float32)
        if len(a) < WIN: a = np.vstack([np.repeat(a[:1], WIN - len(a), 0), a])
        X.append(a[-WIN:])
    return np.stack(X)

def smooth(df, alpha=0.3):  # per-unit exponential smoothing (causal)
    df = df.copy()
    df[SENSORS] = df.groupby("unit")[SENSORS].transform(lambda s: s.ewm(alpha=alpha, adjust=False).mean())
    return df

def build_pair(root, src, tgt, val_frac=0.2, seed=0):
    rng = np.random.RandomState(seed)
    s_tr, _, _ = load(root, src); t_tr, t_te, t_rul = load(root, tgt)
    ns, nt = Normalizer().fit(s_tr), Normalizer().fit(t_tr)
    s_tr, t_tr, t_te = smooth(ns.transform(s_tr)), smooth(nt.transform(t_tr)), smooth(nt.transform(t_te))
    units = s_tr.unit.unique(); rng.shuffle(units); nv = int(len(units) * val_frac)
    s_val, s_fit = s_tr[s_tr.unit.isin(units[:nv])], s_tr[~s_tr.unit.isin(units[:nv])]  # split BY ENGINE
    Xs, ys = windows(s_fit, stride=STRIDE); Xv, yv = windows(s_val); Xt, _ = windows(t_tr, labelled=False, stride=STRIDE)
    Xte = last_windows(t_te)
    return dict(Xs=Xs, ys=ys, Xv=Xv, yv=yv, Xt=Xt, Xte=Xte, yte=t_rul.astype(np.float32))

# ---------------- model ----------------
class GRL(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, l): ctx.l = l; return x.view_as(x)
    @staticmethod
    def backward(ctx, g): return -ctx.l * g, None

class Encoder(nn.Module):
    def __init__(self, d_in=len(SENSORS), h=64):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(d_in, 32, 5, padding=2), nn.ReLU(), nn.Conv1d(32, 32, 5, padding=2), nn.ReLU())
        self.gru = nn.GRU(32, h, num_layers=2, batch_first=True, dropout=0.2)
        self.out = nn.Sequential(nn.Linear(h, 64), nn.ReLU())
    def forward(self, x):
        z = self.conv(x.transpose(1, 2)).transpose(1, 2)
        o, _ = self.gru(z); return self.out(o[:, -1])

class Heads(nn.Module):
    def __init__(self):
        super().__init__()
        self.rul = nn.Sequential(nn.Dropout(0.2), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))
        self.health = nn.Sequential(nn.Dropout(0.2), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 3))
    def forward(self, f): return self.rul(f).squeeze(-1), self.health(f)

def disc(): return nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, 1))

def mmd(a, b, scales=(0.5, 1, 2, 4, 8)):
    x = torch.cat([a, b]); d = torch.cdist(x, x) ** 2
    bw = d.detach().mean()
    K = sum(torch.exp(-d / (bw * s)) for s in scales); n = len(a)
    return K[:n, :n].mean() + K[n:, n:].mean() - 2 * K[:n, n:].mean()

def coral(a, b):
    ca, cb = torch.cov(a.T), torch.cov(b.T)
    return ((ca - cb) ** 2).sum() / (4 * a.shape[1] ** 2)

def score_phm(err):
    return float(np.sum(np.where(err < 0, np.exp(-err / 13) - 1, np.exp(err / 10) - 1)))

def metrics(pred, y, hlogits=None):
    pred = np.clip(pred, 0, RUL_CAP); e = pred - y
    out = dict(rmse=float(np.sqrt(np.mean(e ** 2))), mae=float(np.mean(np.abs(e))), score=score_phm(e))
    if hlogits is not None:
        from sklearn.metrics import accuracy_score, f1_score
        hp, ht = hlogits.argmax(1), health_of(y)
        out.update(h_acc=float(accuracy_score(ht, hp)), h_f1=float(f1_score(ht, hp, average="macro")))
    return out

@torch.no_grad()
def predict(enc, heads, X, bs=2048):
    enc.eval(); heads.eval(); P, H = [], []
    for i in range(0, len(X), bs):
        r, h = heads(enc(torch.from_numpy(X[i:i + bs]))); P.append(r.numpy() * RUL_CAP); H.append(h.numpy())
    return np.concatenate(P), np.concatenate(H)

def batches(X, y, bs, rng):
    idx = rng.permutation(len(X))
    for i in range(0, len(idx) - bs + 1, bs):
        j = idx[i:i + bs]; yield torch.from_numpy(X[j]), (None if y is None else torch.from_numpy(y[j]))

def train(D, method="dann", epochs=EPOCHS, bs=256, lr=1e-3, w_da=1.0, w_h=0.5, seed=0, adapt=True, log=None):
    torch.manual_seed(seed); rng = np.random.RandomState(seed)
    enc, heads = Encoder(D["Xs"].shape[2]), Heads(); dis = disc()
    params = list(enc.parameters()) + list(heads.parameters()) + (list(dis.parameters()) if method == "dann" else [])
    opt = torch.optim.Adam(params, lr=lr, weight_decay=1e-5)
    ys_n = D["ys"] / RUL_CAP; hs = torch.from_numpy(health_of(D["ys"]))
    best, best_state = 1e9, None; n_steps = epochs * (len(D["Xs"]) // bs); step = 0
    hs_all = health_of(D["ys"]).astype(np.int64)
    for ep in range(epochs):
        enc.train(); heads.train(); dis.train()
        tgt_iter = batches(D["Xt"], None, bs, rng)
        idx = rng.permutation(len(D["Xs"]))
        for i in range(0, len(idx) - bs + 1, bs):
            j = idx[i:i + bs]; xs = torch.from_numpy(D["Xs"][j]); y = torch.from_numpy(ys_n[j]); h = torch.from_numpy(hs_all[j])
            p = step / max(n_steps, 1); step += 1
            fs = enc(xs); r, hl = heads(fs)
            loss = F.mse_loss(r, y) + w_h * F.cross_entropy(hl, h)
            if method != "source" and adapt:
                try: xt, _ = next(tgt_iter)
                except StopIteration: tgt_iter = batches(D["Xt"], None, bs, rng); xt, _ = next(tgt_iter)
                ft = enc(xt); lam = 2 / (1 + math.exp(-10 * p)) - 1
                if method == "dann":
                    d = dis(GRL.apply(torch.cat([fs, ft]), lam)).squeeze(-1)
                    lab = torch.cat([torch.zeros(len(fs)), torch.ones(len(ft))])
                    loss = loss + w_da * F.binary_cross_entropy_with_logits(d, lab)
                elif method == "mmd": loss = loss + w_da * lam * mmd(fs, ft)
                elif method == "coral": loss = loss + w_da * lam * coral(fs, ft)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(params, 5.0); opt.step()
        pv, _ = predict(enc, heads, D["Xv"]); v = float(np.sqrt(np.mean((np.clip(pv, 0, RUL_CAP) - D["yv"]) ** 2)))
        # model selection uses SOURCE validation engines only (no target labels)
        if v < best: best, best_state = v, ({k: x.clone() for k, x in enc.state_dict().items()}, {k: x.clone() for k, x in heads.state_dict().items()})
    enc.load_state_dict(best_state[0]); heads.load_state_dict(best_state[1])
    return enc, heads, best

def train_adda(D, epochs=EPOCHS, adda_epochs=10, bs=256, seed=0):
    enc_s, heads, _ = train(D, "source", epochs=epochs, bs=bs, seed=seed)
    torch.manual_seed(seed); rng = np.random.RandomState(seed)
    enc_t = Encoder(D["Xs"].shape[2]); enc_t.load_state_dict(enc_s.state_dict()); dis = disc()
    ot, od = torch.optim.Adam(enc_t.parameters(), 1e-4, betas=(0.5, 0.999)), torch.optim.Adam(dis.parameters(), 1e-4, betas=(0.5, 0.999))
    enc_s.eval()
    for ep in range(adda_epochs):
        enc_t.train(); dis.train(); tit = batches(D["Xt"], None, bs, rng)
        for xs, _ in batches(D["Xs"], None, bs, rng):
            try: xt, _ = next(tit)
            except StopIteration: tit = batches(D["Xt"], None, bs, rng); xt, _ = next(tit)
            with torch.no_grad(): fs = enc_s(xs)
            ft = enc_t(xt)
            ld = F.binary_cross_entropy_with_logits(dis(torch.cat([fs, ft.detach()])).squeeze(-1), torch.cat([torch.ones(len(fs)), torch.zeros(len(ft))]))
            od.zero_grad(); ld.backward(); od.step()
            lg = F.binary_cross_entropy_with_logits(dis(ft).squeeze(-1), torch.ones(len(ft)))
            ot.zero_grad(); lg.backward(); ot.step()
    return enc_t, heads

@torch.no_grad()
def domain_acc(enc, D, seed=0, n=3000):
    """Post-hoc domain discriminability of learned features (logistic regression, 5-fold CV). ~0.5 = aligned."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score
    rng = np.random.RandomState(seed); enc.eval()
    a = enc(torch.from_numpy(D["Xs"][rng.choice(len(D["Xs"]), min(n, len(D["Xs"])), False)])).numpy()
    b = enc(torch.from_numpy(D["Xt"][rng.choice(len(D["Xt"]), min(n, len(D["Xt"])), False)])).numpy()
    X = np.vstack([a, b]); y = np.r_[np.zeros(len(a)), np.ones(len(b))]
    return float(cross_val_score(LogisticRegression(max_iter=2000), X, y, cv=5).mean())

def run(root, src, tgt, method, seed, epochs=EPOCHS, out=None, **kw):
    t0 = time.time(); D = build_pair(root, src, tgt, seed=seed)
    if method == "adda": enc, heads = train_adda(D, epochs=epochs, seed=seed)
    else: enc, heads, _ = train(D, method, epochs=epochs, seed=seed, **kw)
    p, h = predict(enc, heads, D["Xte"])
    m = metrics(p, D["yte"], h); m.update(src=src, tgt=tgt, method=method, seed=seed, dom_acc=domain_acc(enc, D, seed), secs=round(time.time() - t0, 1), **{k: v for k, v in kw.items()})
    if out:
        with open(out, "a") as f: f.write(json.dumps(m) + "\n")
    return m

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root"); ap.add_argument("--src"); ap.add_argument("--tgt"); ap.add_argument("--method", default="dann")
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--epochs", type=int, default=20); ap.add_argument("--out")
    a = ap.parse_args(); torch.set_num_threads(1)
    print(run(a.root, a.src, a.tgt, a.method, a.seed, a.epochs, a.out))
