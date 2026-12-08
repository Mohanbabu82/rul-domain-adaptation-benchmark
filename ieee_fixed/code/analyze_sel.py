import json, sys, numpy as np, pandas as pd
from scipy.stats import spearmanr, wilcoxon, rankdata
DEV_PAIR = ("FD001", "FD002")
def load(p="/tmp/work/results_selection.jsonl"):
    R = []
    for l in open(p):
        d = json.loads(l); y = np.array(d["yte"])
        for e in d["log"]:
            R.append(dict(src=d["src"], tgt=d["tgt"], method=d["method"], seed=d["seed"], epoch=e["epoch"], sv=e["sv"], dev=e["dev"], dcv=e["dcv"], rcv=e["rcv"],
                          tstd=e["t_pred_std"], rmse=e["test_rmse"], score=e["test_score"], pred=np.array(e["test_pred"]), y=y))
    return pd.DataFrame(R)
def crit(g, name, a=1.0):
    r = lambda x: rankdata(x) / len(x)
    if name == "sv": return g.sv.values
    if name == "dev": return g.dev.values
    if name == "dcv": return g.dcv.values
    if name == "rcv": return g.rcv.values
    if name == "sv+rcv": return g.sv.values + a * g.rcv.values
    if name == "rank(sv,rcv)": return r(g.sv.values) + r(g.rcv.values)
    if name == "rank(sv,dcv)": return r(g.sv.values) + r(g.dcv.values)
    if name == "rank(sv,dcv,dev)": return r(g.sv.values) + r(g.dcv.values) + r(g.dev.values)
CRITS = ["sv", "dev", "dcv", "rcv", "sv+rcv", "rank(sv,rcv)"]
def rmse(p, y): return float(np.sqrt(np.mean((np.clip(p, 0, 125) - y) ** 2)))
def evaluate(df, pool="all", k_ens=5, last_frac=0.5):
    out = []
    for (s, t, seed), g in df.groupby(["src", "tgt", "seed"]):
        if pool != "all": g = g[g.method == pool]
        if len(g) == 0: continue
        g = g[g.epoch >= int(g.epoch.max() * last_frac)] if last_frac else g  # skip warm-up checkpoints (lambda still ~0)
        g = g.reset_index(drop=True); orc = g.rmse.min()
        row = dict(src=s, tgt=t, seed=seed, oracle=orc, last_fixed=g[g.epoch == g.epoch.max()].rmse.mean())
        for c in CRITS:
            v = crit(g, c); i = int(np.argmin(v)); row[c] = g.rmse[i]; row[c + "_rho"] = spearmanr(v, g.rmse).correlation
            top = np.argsort(v)[:k_ens]; row[c + "_ens"] = rmse(np.mean(np.stack(g.pred[top]), 0), g.y[0])
        out.append(row)
    return pd.DataFrame(out)
if __name__ == "__main__":
    df = load(); print("runs:", df.groupby(["src", "tgt", "method", "seed"]).ngroups)
    held = lambda e: e[~((e.src == DEV_PAIR[0]) & (e.tgt == DEV_PAIR[1]))]
    for pool in ["all", "dann", "mmd", "hybrid"]:
        e = held(evaluate(df, pool)); print(f"\n=== pool: {pool}  (n={len(e)} transfer×seed, held-out) ===")
        print(e[["oracle", "last_fixed"] + CRITS].mean().round(2).to_string())
        print("ensemble top-5:", e[[c + "_ens" for c in CRITS]].mean().round(2).to_dict())
        print("Spearman rho (criterion vs true RMSE):", e[[c + "_rho" for c in CRITS]].mean().round(3).to_dict())
        for c in CRITS[1:]:
            x = e[[c, "sv"]].dropna()
            if len(x) > 5: print(f"  {c} vs sv: diff {np.mean(x[c]-x.sv):+.2f}, p={wilcoxon(x[c], x.sv, alternative='less').pvalue:.3g}")
