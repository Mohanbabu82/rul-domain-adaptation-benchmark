"""Ablations of DANN on three pairs: no health head, no per-domain normalisation, constant lambda, DA weight 0.3/3."""
import sys, json, numpy as np, torch
sys.path.insert(0, "/tmp/work"); import dapm
from concurrent.futures import ProcessPoolExecutor
OUT = "/tmp/work/results_ablation.jsonl"
PAIRS = [("FD001", "FD002"), ("FD001", "FD004"), ("FD003", "FD001")]
def build_global_norm(root, src, tgt, seed):
    """Variant: one normaliser fitted on SOURCE train, applied to target (no per-domain/per-condition normalisation)."""
    import pandas as pd
    s_tr, _, _ = dapm.load(root, src); t_tr, t_te, t_rul = dapm.load(root, tgt)
    m, s = s_tr[dapm.SENSORS].mean(), s_tr[dapm.SENSORS].std() + 1e-6
    f = lambda d: d.assign(**{c: (d[c] - m[c]) / s[c] for c in dapm.SENSORS})
    s_tr, t_tr, t_te = dapm.smooth(f(s_tr)), dapm.smooth(f(t_tr)), dapm.smooth(f(t_te))
    rng = np.random.RandomState(seed); u = s_tr.unit.unique(); rng.shuffle(u); nv = int(len(u) * .2)
    sv, sf = s_tr[s_tr.unit.isin(u[:nv])], s_tr[~s_tr.unit.isin(u[:nv])]
    Xs, ys = dapm.windows(sf, stride=dapm.STRIDE); Xv, yv = dapm.windows(sv); Xt, _ = dapm.windows(t_tr, False, stride=dapm.STRIDE)
    return dict(Xs=Xs, ys=ys, Xv=Xv, yv=yv, Xt=Xt, Xte=dapm.last_windows(t_te), yte=t_rul.astype(np.float32))
def job(a):
    torch.set_num_threads(1); src, tgt, var, seed = a
    if var.startswith("nonorm"): D = build_global_norm("/tmp/data/cmapss", src, tgt, seed)
    else: D = dapm.build_pair("/tmp/data/cmapss", src, tgt, seed=seed)
    kw = dict(full=dict(), no_health=dict(w_h=0.0), wda_0_3=dict(w_da=0.3), wda_3=dict(w_da=3.0), nonorm_source=dict(), nonorm_dann=dict())[var]
    m = "source" if var == "nonorm_source" else "dann"
    enc, heads, _ = dapm.train(D, m, seed=seed, **kw); p, h = dapm.predict(enc, heads, D["Xte"])
    r = dapm.metrics(p, D["yte"], h); r.update(src=src, tgt=tgt, variant=var, seed=seed, dom_acc=dapm.domain_acc(enc, D, seed))
    open(OUT, "a").write(json.dumps(r) + "\n")
if __name__ == "__main__":
    jobs = [(s, t, v, seed) for seed in range(3) for s, t in PAIRS for v in ["no_health", "wda_0_3", "wda_3", "nonorm_source", "nonorm_dann"]]
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 1) as ex: list(ex.map(job, jobs))
    print("ABL DONE")
