import json, sys, numpy as np, pandas as pd
from scipy.stats import wilcoxon, friedmanchisquare, rankdata
L = lambda p: pd.DataFrame([json.loads(l) for l in open(p)])
DEV = ("FD001", "FD002")
def collect(select="dcv"):
    b = L("/tmp/work/results_main.jsonl"); b = b[(b.src != b.tgt) & b.seed.isin([0, 1, 2])][["src", "tgt", "method", "seed", "rmse", "score", "h_f1"]]
    h = L("/tmp/work/results_hcda.jsonl"); h = h[h.select == select][["src", "tgt", "method", "seed", "rmse", "score", "h_f1"]]
    return pd.concat([b, h])
if __name__ == "__main__":
    sel = sys.argv[1] if len(sys.argv) > 1 else "dcv"; d = collect(sel)
    held = d[~((d.src == DEV[0]) & (d.tgt == DEV[1]))]
    piv = held.pivot_table(index=["src", "tgt", "seed"], columns="method", values="rmse").dropna(axis=1, thresh=1)
    print("matched (pair,seed) samples:", piv.dropna().shape[0])
    print("\nMean RMSE on 11 held-out transfers:\n", piv.mean().sort_values().round(2).to_string())
    for b in ["source", "adda", "coral", "mmd", "dann", "adv_only", "mmd_only"]:
        if b in piv and "hcda" in piv:
            x = piv[["hcda", b]].dropna(); st = wilcoxon(x.hcda, x[b], alternative="less")
            print(f"HCDA < {b:9s}: n={len(x)}, mean diff {np.mean(x.hcda - x[b]):+.2f}, wins {int((x.hcda < x[b]).sum())}/{len(x)}, Wilcoxon one-sided p={st.pvalue:.2e}")
    m = held.groupby(["src", "tgt", "method"]).rmse.mean().unstack()[[c for c in ["source", "adda", "coral", "mmd", "dann", "hcda"] if c in piv]].dropna()
    r = m.apply(lambda row: pd.Series(rankdata(row), index=m.columns), axis=1)
    print("\nAverage rank over transfers (1 = best):\n", r.mean().sort_values().round(2).to_string())
    print("Friedman p =", friedmanchisquare(*[m[c] for c in m.columns]).pvalue)
