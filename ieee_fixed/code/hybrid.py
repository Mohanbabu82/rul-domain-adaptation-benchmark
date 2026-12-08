"""HCDA: Health-stage Conditional, Degradation-consistent Domain Adaptation for cross-condition RUL.
Loss = RUL MSE + w_h*health CE (source labels)
     + lam(p) * [ w_adv*adversarial (GRL) + w_mmd*MK-MMD + w_cond*health-stage-conditional MMD (target pseudo-labels)
                  + w_cons*degradation-consistency on unlabelled target engines ]
Degradation consistency: for two target windows of the SAME engine, Delta cycles apart, the capped RUL must
decrease by between 0 and Delta cycles. This needs no target labels, only the time order of the target data."""
import sys, math, json, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, "/tmp/work"); import dapm
DELTA = 10  # cycles between paired target windows

def target_windows(df, stride):
    X, U, E = [], [], []
    for u, g in df.groupby("unit"):
        a = g[dapm.SENSORS].values.astype(np.float32)
        for e in range(len(a), dapm.WIN - 1, -stride):
            X.append(a[e - dapm.WIN:e]); U.append(u); E.append(e)
    X, U, E = np.stack(X), np.array(U), np.array(E)
    key = {(u, e): i for i, (u, e) in enumerate(zip(U, E))}
    partner = np.array([key.get((u, e + DELTA), -1) for u, e in zip(U, E)])  # later window of same engine
    return X, partner

def build_pair(root, src, tgt, seed=0, val_frac=0.2):
    D = dapm.build_pair(root, src, tgt, seed=seed, val_frac=val_frac)
    t_tr, _, _ = dapm.load(root, tgt); nt = dapm.Normalizer().fit(t_tr); t_tr = dapm.smooth(nt.transform(t_tr))
    D["Xt"], D["pt"] = target_windows(t_tr, dapm.STRIDE)
    return D

def cond_mmd(fs, hs, ft, ht_logits, thr=0.9, min_n=8):
    p = F.softmax(ht_logits.detach(), 1); conf, ht = p.max(1); terms = []
    for c in range(3):
        a, b = fs[hs == c], ft[(ht == c) & (conf > thr)]
        if len(a) >= min_n and len(b) >= min_n: terms.append(dapm.mmd(a, b))
    return torch.stack(terms).mean() if terms else fs.sum() * 0

def consistency(enc, heads, Xt, pt, idx):
    idx = idx[pt[idx] >= 0]
    if len(idx) < 4: return torch.zeros(())
    a, b = torch.from_numpy(Xt[idx]), torch.from_numpy(Xt[pt[idx]])
    was = enc.training; enc.eval(); heads.eval()  # deterministic pass: dropout noise would violate the ordering by chance
    ra, _ = heads(enc(a)); rb, _ = heads(enc(b)); d = ra - rb; dn = DELTA / dapm.RUL_CAP
    enc.train(was); heads.train(was)
    return ((F.relu(-d) + F.relu(d - dn)) / dn).mean()

@torch.no_grad()
def dcv(enc, heads, D):
    """Label-free target score in cycles: how much predicted RUL violates 0 <= RUL(t) - RUL(t+Delta) <= Delta
    for windows of the same unlabelled target engine, plus how much it fails to decrease over the engine's life."""
    ok = np.where(D["pt"] >= 0)[0]
    if len(ok) == 0: return 0.0
    p, _ = dapm.predict(enc, heads, D["Xt"]); p = np.clip(p, 0, dapm.RUL_CAP); d = p[ok] - p[D["pt"][ok]]
    return float(np.mean(np.maximum(-d, 0) + np.maximum(d - DELTA, 0)))

def train(D, w_adv=0.3, w_mmd=1.0, w_cond=0.0, w_cons=0.0, w_h=0.5, epochs=dapm.EPOCHS, bs=256, lr=1e-3, seed=0):
    torch.manual_seed(seed); rng = np.random.RandomState(seed)
    enc, heads, dis = dapm.Encoder(D["Xs"].shape[2]), dapm.Heads(), dapm.disc()
    params = list(enc.parameters()) + list(heads.parameters()) + list(dis.parameters())
    opt = torch.optim.Adam(params, lr=lr, weight_decay=1e-5)
    ys_n = D["ys"] / dapm.RUL_CAP; hs_all = dapm.health_of(D["ys"]).astype(np.int64)
    n_steps = epochs * (len(D["Xs"]) // bs); step = 0; best, state, best_d, state_d = 1e9, None, 1e9, None
    for ep in range(epochs):
        enc.train(); heads.train(); dis.train(); idx = rng.permutation(len(D["Xs"]))
        for i in range(0, len(idx) - bs + 1, bs):
            j = idx[i:i + bs]; p = step / max(n_steps, 1); step += 1; lam = 2 / (1 + math.exp(-10 * p)) - 1
            xs = torch.from_numpy(D["Xs"][j]); y = torch.from_numpy(ys_n[j]); h = torch.from_numpy(hs_all[j])
            tj = rng.randint(0, len(D["Xt"]), bs); xt = torch.from_numpy(D["Xt"][tj])
            fs, ft = enc(xs), enc(xt); r, hl = heads(fs); _, htl = heads(ft)
            loss = F.mse_loss(r, y) + w_h * F.cross_entropy(hl, h)
            da = 0.0
            if w_adv: 
                d = dis(dapm.GRL.apply(torch.cat([fs, ft]), lam)).squeeze(-1)
                da = da + w_adv * F.binary_cross_entropy_with_logits(d, torch.cat([torch.zeros(bs), torch.ones(bs)])) / max(lam, 1e-3)
            if w_mmd: da = da + w_mmd * dapm.mmd(fs, ft)
            if w_cond and p > 0.2: da = da + w_cond * cond_mmd(fs, h, ft, htl)
            if w_cons: da = da + w_cons * consistency(enc, heads, D["Xt"], D["pt"], tj[: bs // 2])
            loss = loss + lam * da  # adversarial term: GRL already scales its gradient by lam, so divide it out above
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(params, 5.0); opt.step()
        pv, _ = dapm.predict(enc, heads, D["Xv"]); v = float(np.sqrt(np.mean((np.clip(pv, 0, dapm.RUL_CAP) - D["yv"]) ** 2)))
        c = dcv(enc, heads, D); snap = ({k: x.clone() for k, x in enc.state_dict().items()}, {k: x.clone() for k, x in heads.state_dict().items()})
        if v < best: best, state = v, snap               # rule 1: source validation RMSE (standard)
        if v + c < best_d: best_d, state_d = v + c, snap  # rule 2: + degradation-consistency violation on unlabelled target (DCV)
    sel = {}
    for name, st in [("src", state), ("dcv", state_d)]:
        enc.load_state_dict(st[0]); heads.load_state_dict(st[1]); sel[name] = dapm.predict(enc, heads, D["Xte"])
    return enc, heads, sel

def run(root, src, tgt, seed, variant="hcda", out=None, **kw):
    t0 = time.time(); D = build_pair(root, src, tgt, seed=seed)
    enc, heads, sel = train(D, seed=seed, **kw); dom = dapm.domain_acc(enc, D, seed); res = []
    for rule, (p, h) in sel.items():
        m = dapm.metrics(p, D["yte"], h); m.update(src=src, tgt=tgt, method=variant, select=rule, seed=seed, dom_acc=dom, secs=round(time.time() - t0, 1), **kw)
        if out: open(out, "a").write(json.dumps(m) + "\n")
        res.append(m)
    return res

if __name__ == "__main__":
    torch.set_num_threads(1); print(run("/tmp/data/cmapss", sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 0, out=sys.argv[4] if len(sys.argv) > 4 else None))
