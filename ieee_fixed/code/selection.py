"""Label-free model selection for unsupervised DA in RUL prognostics.
Trains each DA method and logs, for EVERY epoch checkpoint:
  - label-free criteria: source-val RMSE (SV), DEV-style importance-weighted source-val error,
    degradation-consistency violation on unlabelled target engines (DCV), predicted-RUL spread stats,
  - the true target-test RMSE / score (used ONLY for evaluating the criteria, never for selection).
"""
import sys, math, json, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, "/tmp/work"); import dapm, hybrid
METHODS = {"source": {}, "dann": dict(w_adv=1.0), "mmd": dict(w_mmd=1.0), "coral": dict(w_coral=1.0), "hybrid": dict(w_adv=0.3, w_mmd=1.0)}

@torch.no_grad()
def feats(enc, X, bs=4096):
    enc.eval(); return np.concatenate([enc(torch.from_numpy(X[i:i + bs])).numpy() for i in range(0, len(X), bs)])

def dev_risk(enc, heads, D, rng):
    """Deep Embedded Validation (You et al., ICML 2019), regression version: importance-weighted source-val squared error
    with density ratio from a source-vs-target classifier on features, plus the control-variate correction."""
    from sklearn.linear_model import LogisticRegression
    fs = feats(enc, D["Xs"][rng.choice(len(D["Xs"]), 3000, False)]); ft = feats(enc, D["Xt"][rng.choice(len(D["Xt"]), 3000, False)])
    clf = LogisticRegression(max_iter=1000).fit(np.vstack([fs, ft]), np.r_[np.zeros(len(fs)), np.ones(len(ft))])
    fv = feats(enc, D["Xv"]); pt = clf.predict_proba(fv)[:, 1].clip(1e-3, 1 - 1e-3); w = pt / (1 - pt) * len(fs) / len(ft)
    pv, _ = dapm.predict(enc, heads, D["Xv"]); l = (np.clip(pv, 0, dapm.RUL_CAP) - D["yv"]) ** 2
    cov = np.cov(np.vstack([w * l, w]))[0, 1]; eta = -cov / (np.var(w) + 1e-12)
    return float(np.sqrt(max(np.mean(w * l) + eta * np.mean(w) - eta, 0)))

def rcv(pa, pb, delta=hybrid.DELTA, cap=dapm.RUL_CAP):
    """Rate-consistency violation (cycles): in the linear-degradation phase RUL must fall by exactly 1 per cycle.
    Expected drop over Delta cycles given the later prediction pb: Delta if pb <= cap - Delta, less near the cap.
    Uses only the time order of unlabelled target windows, never failure times or labels."""
    expected = np.clip(cap - pb, 0, delta)
    return float(np.mean(np.abs((pa - pb) - expected)))

def train_log(D, w_adv=0.0, w_mmd=0.0, w_coral=0.0, w_h=0.5, epochs=dapm.EPOCHS, bs=256, lr=1e-3, seed=0):
    torch.manual_seed(seed); rng = np.random.RandomState(seed); erng = np.random.RandomState(seed + 100)
    enc, heads, dis = dapm.Encoder(D["Xs"].shape[2]), dapm.Heads(), dapm.disc()
    params = list(enc.parameters()) + list(heads.parameters()) + list(dis.parameters())
    opt = torch.optim.Adam(params, lr=lr, weight_decay=1e-5)
    ys_n = D["ys"] / dapm.RUL_CAP; hs_all = dapm.health_of(D["ys"]).astype(np.int64)
    n_steps = epochs * (len(D["Xs"]) // bs); step = 0; log = []
    ok = np.where(D["pt"] >= 0)[0]; pair_idx = np.random.RandomState(0).choice(ok, min(1500, len(ok)), False)
    for ep in range(epochs):
        enc.train(); heads.train(); dis.train(); idx = rng.permutation(len(D["Xs"]))
        for i in range(0, len(idx) - bs + 1, bs):
            j = idx[i:i + bs]; p = step / max(n_steps, 1); step += 1; lam = 2 / (1 + math.exp(-10 * p)) - 1
            xs = torch.from_numpy(D["Xs"][j]); fs = enc(xs); r, hl = heads(fs)
            loss = F.mse_loss(r, torch.from_numpy(ys_n[j])) + w_h * F.cross_entropy(hl, torch.from_numpy(hs_all[j]))
            if w_adv or w_mmd or w_coral:
                ft = enc(torch.from_numpy(D["Xt"][rng.randint(0, len(D["Xt"]), bs)]))
                if w_adv:
                    d = dis(dapm.GRL.apply(torch.cat([fs, ft]), lam)).squeeze(-1)
                    loss = loss + w_adv * F.binary_cross_entropy_with_logits(d, torch.cat([torch.zeros(bs), torch.ones(bs)]))
                if w_mmd: loss = loss + lam * w_mmd * dapm.mmd(fs, ft)
                if w_coral: loss = loss + lam * w_coral * dapm.coral(fs, ft)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(params, 5.0); opt.step()
        pv, _ = dapm.predict(enc, heads, D["Xv"]); sv = float(np.sqrt(np.mean((np.clip(pv, 0, dapm.RUL_CAP) - D["yv"]) ** 2)))
        ptg, _ = dapm.predict(enc, heads, D["Xt"]); ptg = np.clip(ptg, 0, dapm.RUL_CAP)
        pa, pb = ptg[pair_idx], ptg[D["pt"][pair_idx]]  # same unlabelled target engine, Delta cycles apart
        p_te, h_te = dapm.predict(enc, heads, D["Xte"]); m = dapm.metrics(p_te, D["yte"], h_te)
        log.append(dict(epoch=ep, sv=sv, dcv=hybrid.dcv(enc, heads, D), dev=dev_risk(enc, heads, D, erng),
                        t_pred_mean=float(ptg.mean()), t_pred_std=float(ptg.std()), rcv=rcv(pa, pb),
                        pa=[round(float(x), 1) for x in pa], pb=[round(float(x), 1) for x in pb],
                        test_rmse=m["rmse"], test_score=m["score"], test_hf1=m["h_f1"], test_pred=[round(float(x), 2) for x in p_te]))
    return log

def job(a):
    torch.set_num_threads(1); s, t, mth, seed = a
    try:
        D = hybrid.build_pair("/tmp/data/cmapss", s, t, seed=seed); t0 = time.time()
        log = train_log(D, seed=seed, **METHODS[mth])
        open("/tmp/work/results_selection.jsonl", "a").write(json.dumps(dict(src=s, tgt=t, method=mth, seed=seed, secs=round(time.time() - t0), yte=D["yte"].tolist(), log=log)) + "\n")
    except Exception as e: open("/tmp/work/errors_sel.log", "a").write(f"{a} {e!r}\n")

if __name__ == "__main__":
    import os
    from concurrent.futures import ProcessPoolExecutor
    OUT = "/tmp/work/results_selection.jsonl"; FDS = ["FD001", "FD002", "FD003", "FD004"]
    done = set()
    if os.path.exists(OUT):
        for l in open(OUT): d = json.loads(l); done.add((d["src"], d["tgt"], d["method"], d["seed"]))
    jobs = [(s, t, m, seed) for seed in range(3) for s in FDS for t in FDS if s != t for m in METHODS if (s, t, m, seed) not in done]
    print(len(jobs), "jobs", flush=True)
    with ProcessPoolExecutor(4) as ex: list(ex.map(job, jobs))
    print("ALL DONE", flush=True)
